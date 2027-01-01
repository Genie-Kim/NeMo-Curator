"""Repeat disjoint, single-entry/single-exit sections of one job's path."""

import json
from collections.abc import Callable
from dataclasses import dataclass
from threading import Event

from pydantic import ValidationError

from ..backend import Backend, BackendError, EndpointError
from ..config import PipelineSettings, RolloutSettings
from ..recipe import Caption, Solution
from ..workflow import WorkflowNode
from .debug import DebugPlan
from .export import preview_text, public_decision
from .node_requests import NodeInputs
from .scoring import evaluate


@dataclass
class PathState:
    """The candidate and its checks travel together across a section boundary."""

    record: dict
    candidate: Solution | Caption | None = None
    checked: bool = False

    def fork(self) -> "PathState":
        # Prior steps and validated candidates are immutable to downstream nodes.
        # Each invocation appends its own steps and replaces top-level fields.
        record = {**self.record, "nodes": self.record["nodes"].copy()}
        return PathState(record, self.candidate, self.checked)

    def adopt(self, other: "PathState"):
        self.record.clear()
        self.record.update(other.record)
        self.candidate, self.checked = other.candidate, other.checked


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
        self, path: list[WorkflowNode], state: PathState, execute: Execute, ranges: list[dict]
    ) -> str | None:
        """Walk the graph once. Only the nodes between each pair of ports repeat."""
        starts = {spec.input: spec for spec in self.settings.rollouts}
        ids = [node.id for node in path]
        cursor = 0
        for i, node in enumerate(path):
            spec = starts.get(node.id)
            if not spec:
                continue
            if cursor < i and (reason := execute(path[cursor:i], state)):
                return reason
            cursor = ids.index(spec.output, i) + 1
            if reason := self._repeat(path[i:cursor], spec, state, execute, ranges):
                return reason
        return execute(path[cursor:], state) if cursor < len(path) else None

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
            self.report("rollout", index)
            draw = state.fork()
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
        if any(s["kind"] == "answer" and not s["score"] for s in scores):
            row.update(status="rejected", rejection="answer_mismatch")
        elif score is None:
            raise BackendError("Missing rollout score")
        elif score < spec.min_score:
            row.update(status="rejected", rejection="below_threshold")
        else:
            row["status"] = "accepted"
