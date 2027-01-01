"""Evaluate a one-sample debug slice from either CLI or monitor input."""

from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from time import perf_counter

from ..config import Config
from ..models import Job
from ..recipe import Prompts
from ..workflow.registry import LOCAL
from . import runner
from .debug import DebugPlan, Mode
from .debug_cache import NodeInput, RecipePath, Trace
from .export import rollout_results
from .inference import Generator, Reporter
from .manifest import with_profile
from .media import identify


def verified_images(root: Path, config: Config, job: Job, sample_id: str) -> list[bool]:
    if job.sample.sample_id != sample_id:
        raise ValueError("Sample selection changed")
    local = []
    for ref, expected in zip(job.sample.images, job.image_ids, strict=True):
        actual, mime = identify(root, ref)
        if actual != expected:
            raise ValueError("Selected image changed")
        if mime is None and config.pipeline.backend == "codex":
            raise ValueError("The Codex CLI requires local images")
        local.append(mime is not None)
    return local


def variant(job: Job, config: Config, name: str | None) -> Job:
    """Keep the selected image subset and task while applying the draft's profile."""
    settings = config.pipeline
    if not (settings.sft if job.kind == "sft" else job.kind in settings.captions):
        raise ValueError("The selected task is disabled")
    if settings.workflow and job.task not in settings.workflow.paths():
        raise ValueError("The selected task is disabled in this workflow")
    if (
        job.kind != "sft"
        and settings.conditioning == "reference"
        and not job.sample.caption_conditions
    ):
        raise ValueError("The original job lacks caption conditions")
    return with_profile(job, settings, name)


@dataclass
class DebugSession:
    root: Path
    config: Config
    prompts: Prompts
    job: Job
    key: str
    path: RecipePath
    value: NodeInput

    def plan(self, mode: Mode) -> DebugPlan:
        value = self.value
        if mode in {"node", "from"}:
            if value.issue:
                raise ValueError(value.issue)
            return DebugPlan(mode, value.node, value.candidate, value.attempt, value.feedback)
        return DebugPlan(mode, value.node)

    def local_only(self, mode: Mode) -> bool:
        return self.value.node in LOCAL and (
            mode == "node" or mode == "from" and self.path.nodes[-1].id == self.value.node
        )

    def run(self, plan: DebugPlan, stop: Event, report: Reporter) -> tuple[dict, Trace | None]:
        started = perf_counter()
        # Never initialize a model client for a local check.
        provider = (
            nullcontext(None) if self.local_only(plan.mode) else runner.open_backend(self.config)
        )
        with provider as backend:
            generator = Generator(backend, self.prompts, self.config.pipeline, self.root, stop)
            result = generator.run(self.job, report, debug=plan)
        elapsed = round((perf_counter() - started) * 1000, 2)
        prefix = self.value.prefix if plan.mode in {"node", "from"} else ()
        steps, trace = self.path.collect(self.job, self.key, plan.events, prefix)
        if result["status"] not in {"completed", "accepted", "rejected"}:
            trace = None
        # No partial result flows into training exports or a normal checkpoint.
        response = {
            "status": result["status"],
            "mode": plan.mode,
            "after": next((s for s in steps if s["id"] == plan.node), None),
            "steps": steps,
            "elapsed_ms": elapsed,
            "calls": plan.calls,
            **rollout_results(result),
        }
        if result.get("error") and not steps:
            raise ValueError("입력 이미지를 다시 확인하세요.")
        return response, trace
