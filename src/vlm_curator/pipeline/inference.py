"""One job owns at most one in-flight generation, including its judge calls."""

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from threading import Event

from pydantic import ValidationError

from ..backend import Backend, BackendError, EndpointError, Request
from ..conditioning import caption_conditions, check_conditions, leaks_reference, solution_reference
from ..config import PipelineSettings
from ..models import Job
from ..profiles import check_text
from ..recipe import (
    Caption,
    ConditionReview,
    Prompts,
    Solution,
    StandaloneReview,
    check_caption,
    check_solution,
)
from .media import load_images

Reporter = Callable[[str, int], None]


@dataclass(frozen=True)
class Generator:
    backend: Backend
    prompts: Prompts
    settings: PipelineSettings
    root: Path
    stop: Event = field(default_factory=Event)

    def run(self, job: Job, report: Reporter = lambda *_: None) -> dict:
        attempts = []
        if self.stop.is_set():
            return {"status": "pending", "attempts": attempts}
        report("loading", 0)
        try:
            images = load_images(self.root, job)
        except (ValueError, OSError):
            return {"status": "failed", "attempts": [], "error": "Image changed or unreadable"}
        retry = (
            job.kind == "sft"
            or self.settings.conditioning == "reference"
            or job.profile is not None
        )
        count = self.settings.candidates if retry else 1
        for attempt in range(1, count + 1):
            if self.stop.is_set():
                return {"status": "pending", "attempts": attempts}
            feedback = attempts[-1].get("feedback", "") if attempts else ""
            record = {"attempt": attempt}
            attempts.append(record)
            try:
                reason = self._generate_and_review(job, images, attempt, record, feedback, report)
            except EndpointError as exc:
                self.stop.set()
                return {"status": "failed", "attempts": attempts, "error": str(exc), "fatal": True}
            except BackendError as exc:
                return {"status": "failed", "attempts": attempts, "error": str(exc)}
            except ValidationError:
                return {"status": "failed", "attempts": attempts, "error": "Invalid model response"}
            if reason == "interrupted":
                return {"status": "pending", "attempts": attempts}
            if reason is None:
                return {"status": "accepted", "attempts": attempts}
            record["rejection"] = reason
        return {"status": "rejected", "attempts": attempts}

    def _generate_and_review(
        self,
        job: Job,
        images: tuple[str, ...],
        attempt: int,
        record: dict,
        feedback: str,
        report: Reporter,
    ) -> str | None:
        sample = job.sample
        profile = job.profile
        effort = profile.effort(job.kind) if profile else None
        conditioned = self.settings.conditioning == "reference"
        # A fresh retry must not see the previous candidate, its review, or annotations.
        retry = self.settings.blind_retry and attempt > 1
        if self.settings.blind_retry:
            record["generation_mode"] = "blind" if retry else "reference"
        # 'context' is shared with the blind reviewer. Keep references out of it.
        if job.kind == "sft":
            context = dict(
                question=sample.question,
                requires_both=sample.requires_both,
                image_count=len(images),
            )
            private = {"reference": solution_reference(sample)} if conditioned and not retry else {}
            teacher_op, teacher_schema, judge_op = "solve", Solution, "judge_solution"
        else:
            context = dict(kind=job.kind, image_count=len(images))
            private = (
                {"conditions": caption_conditions(sample)} if conditioned and not retry else {}
            )
            teacher_op, teacher_schema, judge_op = "caption", Caption, "judge_caption"

        operation = f"retry_{teacher_op}" if retry else teacher_op
        prompt = self.prompts.render(
            operation, profile=profile, feedback=feedback, attempt=attempt, **context, **private
        )
        request = Request(
            "teacher", teacher_op, prompt, images, teacher_schema, reasoning_effort=effort
        )
        if self.stop.is_set():
            return "interrupted"
        report(operation, attempt)
        response = self.backend.generate(request)
        report("check", attempt)
        candidate = teacher_schema.model_validate(response)
        reason = (
            check_solution(candidate, sample, tolerance=self.settings.tolerance)
            if isinstance(candidate, Solution)
            else check_caption(candidate)
        )
        record["candidate"] = candidate.model_dump()
        if reason:
            return reason
        if (
            conditioned
            and isinstance(candidate, Solution)
            and candidate.explanation == candidate.answer
        ):
            return "not_standalone"
        if issubclass(self.prompts.review_schema, StandaloneReview) and leaks_reference(candidate):
            return "reference_leak"
        if profile:
            body = candidate.body if isinstance(candidate, Solution) else candidate.text
            record["chars"] = len(body)
            if reason := check_text(body, profile, job.kind):
                if not self.settings.blind_retry and attempt < self.settings.candidates:
                    record["feedback"] = profile.retry_note(body, job.kind)
                return reason
        prompt = self.prompts.render(
            judge_op, profile=profile, candidate=candidate.model_dump_json(), **context
        )
        schema = self.prompts.review_schema
        request = Request("judge", judge_op, prompt, images, schema)
        if self.stop.is_set():
            return "interrupted"
        report(judge_op, attempt)
        review = schema.model_validate(self.backend.generate(request))
        record["review"] = review.model_dump()
        if isinstance(review, StandaloneReview):
            if review.source_mention:
                return "reference_leak"
            if not review.standalone:
                return "not_standalone"
        if not (review.visual and review.logic and review.coverage):
            return "judge_rejected"
        if conditioned and isinstance(candidate, Caption):
            prompt = self.prompts.render(
                "judge_conditions",
                candidate=candidate.model_dump_json(),
                **context,
                conditions=caption_conditions(sample),
            )
            request = Request("judge", "judge_conditions", prompt, images, ConditionReview)
            if self.stop.is_set():
                return "interrupted"
            report("judge_conditions", attempt)
            coverage = ConditionReview.model_validate(self.backend.generate(request))
            record["condition_review"] = coverage.model_dump()
            return check_conditions(coverage, candidate.text, len(sample.caption_conditions))
        return None
