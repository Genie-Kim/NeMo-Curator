"""Repeat disjoint, single-entry/single-exit sections of one job's path."""

import json
from collections.abc import Callable
from dataclasses import dataclass, replace
from threading import Event

from pydantic import ValidationError

from ..backend import Backend, BackendError, EndpointError
from ..config import PipelineSettings, RolloutSettings
from ..quality.policies import check_candidate
from ..recipe import Caption, Solution
from ..rubrics.registry import RUBRICS
from ..workflow import WorkflowNode
from ..workflow.compiler import Block
from .debug import DebugPlan
from .export import preview_text, public_decision
from .node_requests import NodeInputs
from .scoring import evaluate
from .telemetry import rollout_context


@dataclass
class PathState:
    """The candidate and its checks travel together across a section boundary."""

    record: dict
    candidate: Solution | Caption | None = None
    checked: bool = False
    generation: int | None = None
    range_id: str | None = None
    draw_index: int | None = None
    reviewed: frozenset[str] = frozenset()

    def fork(self) -> "PathState":
        # Prior steps and validated candidates are immutable to downstream nodes.
        # Each invocation appends its own steps and replaces top-level fields.
        record = {**self.record, "nodes": self.record["nodes"].copy()}
        return replace(self, record=record)

    def adopt(self, other: "PathState"):
        self.record.clear()
        self.record.update(other.record)
        self.candidate, self.checked = other.candidate, other.checked
        self.generation, self.reviewed = other.generation, other.reviewed


Execute = Callable[[list[WorkflowNode], PathState], str | None]


def _rank(row: dict) -> tuple[int, float]:
    # If all draws fail, prefer a resumable error to a permanent rejection.
    priority = {"accepted": 2, "failed": 1, "rejected": 0}
    return priority[row["status"]], row["score"] if row["score"] is not None else -1


@dataclass
class Sections:
    settings: PipelineSettings
    backend: Backend
    inputs: NodeInputs
    stop: Event
    report: Callable[[str, int], None]
    debug: DebugPlan | None

    def run(
        self, blocks: tuple[Block, ...], state: PathState, execute: Execute, ranges: list[dict]
    ) -> str | None:
        """Each compiled block executes once except an explicit repeated section."""
        for block in blocks:
            nodes = list(block.nodes)
            if block.rollout:
                reason = self._repeat(nodes, block.rollout, state, execute, ranges)
            else:
                reason = execute(nodes, state)
            if reason:
                return reason
        return None

    def _repeat(
        self,
        nodes: list[WorkflowNode],
        spec: RolloutSettings,
        state: PathState,
        execute: Execute,
        ranges: list[dict],
    ) -> str | None:
        comparison = dict(
            input=spec.input,
            output=spec.output,
            selected_rollout=None,
            rollouts=[],
            rollout_judge_calls=0,
        )
        ranges.append(comparison)
        best = None
        events = self.debug.events if self.debug else []
        prefix = len(events)

        def on_judge():
            comparison["rollout_judge_calls"] += 1
            if self.debug:
                self.debug.calls += 1

        for index in range(1, spec.count + 1):
            if self.stop.is_set():
                return "interrupted"
            range_id = f"{spec.input}..{spec.output}"
            with rollout_context(range_id, index):
                self.report("rollout", index)
                draw = state.fork()
                draw.range_id, draw.draw_index = range_id, index
                del events[prefix:]
                row = dict(index=index, attempts=1, status="failed", text="", score=None, scores=[])
                comparison["rollouts"].append(row)
                try:
                    reason = execute(nodes, draw)
                    if reason == "interrupted" or self.stop.is_set():
                        return "interrupted"
                    self._rate(draw, spec, row, reason, on_judge)
                except EndpointError:
                    # Never publish an earlier winner when the provider went offline.
                    state.adopt(draw)
                    raise EndpointError("Rollout endpoint unavailable") from None
                except (BackendError, ValidationError):
                    # A malformed generation or grade only invalidates this draw.
                    row["status"] = "failed"
            if self.stop.is_set():
                return "interrupted"
            if best is None or _rank(row) > _rank(best):
                best, selected, trace = row, draw, events[prefix:]

        # Ties keep the first draw. Retain only the chosen path for node debugging.
        state.adopt(selected)
        events[prefix:] = trace
        if best["status"] == "failed":
            raise BackendError("No valid rollout could be selected")
        if best["status"] == "rejected":
            if events:
                events[-1].rejection = best["rejection"]
            if not state.record.get("rejected_by"):
                state.record["rejected_by"] = "score_rollout"
            return best["rejection"]
        comparison["selected_rollout"] = best["index"]
        return None

    def _rate(
        self,
        draw: PathState,
        spec: RolloutSettings,
        row: dict,
        reason: str | None,
        on_judge: Callable[[], None],
    ) -> None:
        last = draw.record["nodes"][-1]
        if reason:
            row.update(status="rejected", rejection=reason)
        if last["id"] != spec.output:
            # A gate rejected an intermediate step. No output crossed this port.
            return

        candidate = draw.record["candidate"]
        decision = None
        if "candidate" in last:
            row["text"] = preview_text(self.inputs.job, candidate)
        else:
            raw = last.get("review") or last.get("condition_review") or {"passed": not reason}
            decision = public_decision(raw)
            row["text"] = json.dumps(decision, ensure_ascii=False)

        if not reason:
            self.report("score_rollout", row["index"])
            reason = check_candidate(
                draw.candidate,
                self.inputs.job,
                self.settings,
                filters=spec.filters,
                strict_review=True,
            )
            if reason:
                row.update(status="rejected", rejection=reason)
        score, scores = evaluate(
            self.backend,
            self.inputs.job,
            self.inputs.images,
            candidate,
            self.settings,
            self.stop,
            eligible=not reason,
            on_judge=on_judge,
            spec=spec,
            decision=decision,
        )
        row.update(score=score, scores=scores)
        if reason or self.stop.is_set():
            return
        if any(RUBRICS[s["kind"]].required and not s["score"] for s in scores):
            row.update(status="rejected", rejection="answer_mismatch")
        elif score is None:
            raise BackendError("Missing rollout score")
        elif score < spec.min_score:
            row.update(status="rejected", rejection="below_threshold")
        else:
            row["status"] = "accepted"
