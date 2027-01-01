"""Run a single job's ordered workflow with bounded retries and local export checks."""

from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from threading import Event

from pydantic import ValidationError

from ..backend import Backend, BackendError, EndpointError
from ..conditioning import check_conditions, leaks_reference
from ..config import PipelineSettings
from ..models import Job
from ..profiles import check_text
from ..recipe import (
    Caption,
    ConditionReview,
    Prompts,
    Review,
    Solution,
    StandaloneReview,
    check_caption,
    check_solution,
)
from ..workflow import WorkflowNode, resolve_workflow
from .debug import DebugPlan
from .media import load_images
from .node_requests import NodeInputs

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

    @cached_property
    def _paths(self) -> dict[str, list[WorkflowNode]]:
        return resolve_workflow(self.settings).paths()

    def run(
        self, job: Job, report: Reporter = lambda *_: None, *, debug: DebugPlan | None = None
    ) -> dict:
        attempts = []
        if debug:
            debug.events.clear()
        if self.stop.is_set():
            return {"status": "pending", "attempts": attempts}
        path = self._paths.get("solve" if job.kind == "sft" else "caption")
        if not path:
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
        retry = (
            job.kind == "sft"
            or self.settings.conditioning == "reference"
            or job.profile is not None
        )
        count = self.settings.candidates if retry else 1
        # A slice never falls back to regenerating its upstream inputs on rejection.
        numbers = (debug.attempt,) if debug and debug.mode != "all" else range(1, count + 1)
        feedback = debug.feedback if debug and not self.settings.blind_retry else ""
        for attempt in numbers:
            if self.stop.is_set():
                return {"status": "pending", "attempts": attempts}
            record = {"attempt": attempt}
            attempts.append(record)
            try:
                reason = self._execute(path, inputs, record, feedback, report, candidate, debug)
            except EndpointError as exc:
                self.stop.set()
                return {"status": "failed", "attempts": attempts, "error": str(exc), "fatal": True}
            except BackendError as exc:
                return {"status": "failed", "attempts": attempts, "error": str(exc)}
            except ValidationError:
                return {"status": "failed", "attempts": attempts, "error": "Invalid model response"}
            if reason == "interrupted" or (debug and self.stop.is_set()):
                return {"status": "pending", "attempts": attempts}
            if reason is None:
                status = "completed" if debug and debug.partial else "accepted"
                return {"status": status, "attempts": attempts}
            record["rejection"] = reason
            feedback = record.get("feedback", "")
        return {"status": "rejected", "attempts": attempts}

    def _execute(
        self,
        path: list[WorkflowNode],
        inputs: NodeInputs,
        record: dict,
        feedback: str,
        report: Reporter,
        candidate: Solution | Caption | None,
        debug: DebugPlan | None,
    ) -> str | None:
        attempt = record["attempt"]
        retry = self.settings.blind_retry and attempt > 1
        if self.settings.blind_retry:
            record["generation_mode"] = "blind" if retry else "reference"
        # Debug runs always retain intermediate results. Preserve the flat record
        # for ordinary runs of legacy recipes.
        if self.settings.workflow or debug:
            record["nodes"] = []
        if candidate is not None:
            record["candidate"] = candidate.model_dump()
        checked = False
        for node in path:
            local = node.op in {"check-solve", "check-caption"}
            if (not local or debug) and self.stop.is_set():
                return "interrupted"
            step = {"id": node.id}
            if "nodes" in record:
                record["nodes"].append(step)
            if local:
                report("check", attempt)
                with debug.trace(node, record, feedback) if debug else nullcontext() as trace:
                    reason = self._check(candidate, inputs.job, record)
                    if trace:
                        trace.output = {"passed": reason is None}
                checked = True
            else:
                stage = node.id
                if candidate is None:
                    if retry:
                        stage = "retry_" + node.op
                    request = inputs.generate(
                        stage,
                        attempt=attempt,
                        feedback=feedback,
                        include_reference=self.settings.conditioning == "reference" and not retry,
                    )
                else:
                    request = inputs.downstream(node, candidate)
                report(stage, attempt)
                with (
                    debug.trace(node, record, feedback, request.prompt)
                    if debug
                    else nullcontext() as trace
                ):
                    result = request.schema.model_validate(self.backend.generate(request))
                    output = result.model_dump()
                    if trace:
                        trace.output = output
                if isinstance(result, Solution | Caption):
                    candidate = result
                    checked = False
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
                    if node.op != "review":
                        record["review"] = step["review"]
                    reason = _review_failure(result)
            if reason:
                if "nodes" in record:
                    record["rejected_by"] = node.id
                if trace:
                    trace.rejection = reason
                return reason

        if debug and debug.partial:
            return None
        # A graph can remove the early local gate or rewrite after it. Only a
        # candidate that itself passed the deterministic checks may be exported.
        if not checked and (reason := self._check(candidate, inputs.job, record)):
            record["rejected_by"] = "exporting"
            return reason
        return None

    def _check(self, candidate: Solution | Caption, job: Job, record: dict) -> str | None:
        reason = (
            check_solution(candidate, job.sample, tolerance=self.settings.tolerance)
            if isinstance(candidate, Solution)
            else check_caption(candidate)
        )
        if reason:
            return reason
        if (
            self.settings.conditioning == "reference"
            and isinstance(candidate, Solution)
            and candidate.explanation == candidate.answer
        ):
            return "not_standalone"
        if issubclass(self.prompts.review_schema, StandaloneReview) and leaks_reference(candidate):
            return "reference_leak"
        if profile := job.profile:
            body = candidate.body if isinstance(candidate, Solution) else candidate.text
            record["chars"] = len(body)
            if reason := check_text(body, profile, job.kind):
                if not self.settings.blind_retry and record["attempt"] < self.settings.candidates:
                    record["feedback"] = profile.retry_note(body, job.kind)
                return reason
        return None
