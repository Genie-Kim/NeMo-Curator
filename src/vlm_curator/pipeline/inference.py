"""Traverse one sample's workflow once, including any explicit rollout sections."""

from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass, field
from functools import cached_property, partial
from pathlib import Path
from threading import Event

from pydantic import ValidationError

from ..backend import Backend, BackendError, EndpointError
from ..conditioning import check_conditions, leaks_reference
from ..config import PipelineSettings
from ..models import Job
from ..quality.policies import check_candidate
from ..quality.repair import normalize_answer, repair_trigger
from ..recipe import (
    Caption,
    ConditionReview,
    Prompts,
    Review,
    Solution,
    StandaloneReview,
)
from ..workflow import WorkflowNode
from ..workflow.compiler import ExecutionPlan, compile_plan
from ..workflow.registry import LOCAL, NODES
from .debug import DebugPlan
from .export import training_text
from .media import load_images
from .node_requests import NodeInputs
from .rollout import PathState, Sections

Reporter = Callable[[str, int], None]


def _review_failure(review: Review) -> str | None:
    if isinstance(review, StandaloneReview):
        if review.source_mention:
            return "reference_leak"
        if not review.standalone:
            return "not_standalone"
    if not (review.visual and review.logic and review.coverage):
        return "judge_rejected"
    return None


@dataclass(frozen=True)
class Generator:
    backend: Backend
    prompts: Prompts
    settings: PipelineSettings
    root: Path
    stop: Event = field(default_factory=Event)

    plan: ExecutionPlan | None = None

    @cached_property
    def compiled(self) -> ExecutionPlan:
        return self.plan or compile_plan(self.settings)

    def run(
        self, job: Job, report: Reporter = lambda *_: None, *, debug: DebugPlan | None = None
    ) -> dict:
        if debug:
            debug.events.clear()
            debug.calls = 0
        if self.stop.is_set():
            return {"status": "pending", "attempts": []}
        plan = self.compiled
        if not debug:
            plan.require_valid()
        path = list(plan.path)
        if plan.task != job.task:
            raise ValueError("The selected task is disabled in this workflow")
        candidate = None
        if debug:
            path, candidate = debug.select(path, job)
        report("loading", 0)
        try:
            images = load_images(self.root, job)
        except (ValueError, OSError):
            return {"status": "failed", "attempts": [], "error": "Image changed or unreadable"}
        inputs = NodeInputs(job, images, self.prompts)
        # Partial debugging visits its slice once, even inside a rollout range.
        ranged = bool(self.settings.rollouts) and (not debug or debug.mode == "all")
        ranges = []
        generations = []
        record = {"attempt": debug.attempt if debug else 1}

        def finish(status, **fields):
            result = dict(status=status, attempts=[record], **fields)
            if ranges:
                result["rollout_ranges"] = ranges
            if generations:
                result["generations"] = generations
                if state.generation is not None:
                    result["final_generation"] = state.generation
            return result

        feedback = debug.feedback if debug else ""
        if self.settings.workflow or debug or ranged:
            record["nodes"] = []
        if candidate is not None:
            record["candidate"] = candidate.model_dump()
        state = PathState(record, candidate)
        execute = partial(self._execute, inputs, feedback, report, debug, generations)
        try:
            if ranged:
                sections = Sections(self.settings, self.backend, inputs, self.stop, report, debug)
                reason = sections.run(plan.blocks, state, execute, ranges)
            else:
                reason = execute(path, state)
        except EndpointError as exc:
            self.stop.set()
            return finish("failed", error=str(exc), fatal=True)
        except BackendError as exc:
            return finish("failed", error=str(exc))
        except ValidationError:
            return finish("failed", error="Invalid model response")
        if reason == "interrupted" or ((debug or ranged) and self.stop.is_set()):
            return finish("pending")
        if reason is None and debug and debug.partial:
            return finish("completed")
        # Check the final text even after a rewrite or an omitted local gate.
        if not reason and not state.checked:
            reason = self._check(state.candidate, job, record)
            if reason:
                record["rejected_by"] = "exporting"
        if (
            reason is None
            and not debug
            and plan.mode == "production"
            and not state.reviewed.issuperset(plan.required_reviews)
        ):
            reason = "missing_final_review"
            record["rejected_by"] = "exporting"
        if reason is None:
            return finish("accepted")
        record["rejection"] = reason
        return finish("rejected")

    def _execute(
        self,
        inputs: NodeInputs,
        feedback: str,
        report: Reporter,
        debug: DebugPlan | None,
        generations: list[dict],
        path: list[WorkflowNode],
        state: PathState,
    ) -> str | None:
        """Execute a contiguous path without resetting state or exporting midway."""
        record = state.record
        attempt = record["attempt"]
        for node in path:
            candidate = state.candidate
            local = node.op in LOCAL
            if (not local or debug) and self.stop.is_set():
                return "interrupted"
            step = {"id": node.id}
            if "nodes" in record:
                record["nodes"].append(step)
            if node.op in {"normalize-answer", "retry-solve"}:
                sample = inputs.job.sample
                if node.op == "normalize-answer":
                    answer = normalize_answer(sample.question, candidate.answer)
                    trigger = "numeric_format" if answer != candidate.answer else None
                else:
                    trigger = repair_trigger(
                        sample.question, candidate, len(inputs.images), sample.requires_both
                    )
                step["applied"] = bool(trigger)
                if not trigger:
                    report(node.id, attempt)
                    with debug.trace(node, record, feedback) if debug else nullcontext() as trace:
                        step["candidate"] = record["candidate"]
                        if trace:
                            trace.output = step["candidate"]
                    continue
                step["trigger"] = trigger

            if NODES[node.op].kind == "check":
                report("check", attempt)
                with debug.trace(node, record, feedback) if debug else nullcontext() as trace:
                    reason = self._check(candidate, inputs.job, record)
                    if trace:
                        trace.output = {"passed": reason is None}
                state.checked = True
            else:
                stage = node.id
                if stage == "normalize-answer":
                    request = None
                elif stage == "retry-solve":
                    request = inputs.retry(trigger)
                elif candidate is None:
                    request = inputs.generate(
                        stage,
                        attempt=attempt,
                        feedback=feedback,
                        include_reference=self.settings.conditioning == "reference",
                    )
                else:
                    request = inputs.downstream(node, candidate)
                report(stage, attempt)
                with (
                    debug.trace(node, record, feedback, request.prompt if request else None)
                    if debug
                    else nullcontext() as trace
                ):
                    if request is None:
                        result = candidate.model_copy(update={"answer": answer})
                    else:
                        result = request.schema.model_validate(self.backend.generate(request))
                    output = result.model_dump()
                    if trace:
                        trace.output = output
                if isinstance(result, Solution | Caption):
                    state.candidate = result
                    state.checked = False
                    state.reviewed = frozenset()
                    state.generation = len(generations)
                    generations.append(
                        {
                            "node_id": node.id,
                            "range_id": state.range_id,
                            "draw_index": state.draw_index,
                            "text": training_text(inputs.job, output),
                            "leak_flag": leaks_reference(result),
                        }
                    )
                    # A review of an earlier draft cannot certify the rewritten text.
                    for key in ("review", "condition_review", "chars"):
                        record.pop(key, None)
                    step["candidate"] = record["candidate"] = output
                    continue
                if isinstance(result, ConditionReview):
                    step["condition_review"] = record["condition_review"] = output
                    reason = check_conditions(
                        result, candidate.text, len(inputs.job.sample.caption_conditions)
                    )
                else:
                    step["review"] = output
                    if not NODES[node.op].repeated:
                        record["review"] = step["review"]
                    reason = _review_failure(result)
                if not reason:
                    verdict = (
                        "judge_conditions"
                        if isinstance(result, ConditionReview)
                        else self.compiled.required_reviews[0]
                    )
                    state.reviewed = state.reviewed | {verdict}
            if reason:
                if "nodes" in record:
                    record["rejected_by"] = node.id
                if trace:
                    trace.rejection = reason
                return reason

        return None

    def _check(self, candidate: Solution | Caption, job: Job, record: dict) -> str | None:
        return check_candidate(
            candidate,
            job,
            self.settings,
            record=record,
            strict_review=issubclass(self.prompts.review_schema, StandaloneReview),
        )
