"""Prepare a single-sample debugging session from trusted traces or a saved run."""

from contextlib import nullcontext
from dataclasses import dataclass
from threading import Event
from time import perf_counter

from pydantic import Field

from ..config import Config
from ..datasets import Dataset
from ..models import Job
from ..pipeline import runner
from ..pipeline.debug import DebugPlan, Mode
from ..pipeline.inference import Generator, Reporter
from ..pipeline.manifest import digest
from ..recipe import Prompts
from . import queries, recipes, trials
from .controller import ConflictError, backend_issue
from .debug_cache import (
    LOCAL,
    NodeInput,
    RecipePath,
    Trace,
    TraceCache,
    checkpoint,
    job_key,
    visible_candidate,
)


class Selection(trials.SampleSelection):
    node: str = Field(max_length=32)
    cache: str | None = Field(default=None, max_length=80)
    pinned: bool = False


class Execute(Selection):
    mode: Mode


@dataclass
class Session:
    ds: Dataset
    config: Config
    prompts: Prompts
    job: Job
    key: str
    path: RecipePath
    value: NodeInput
    pin: str | None
    response: dict

    @classmethod
    def prepare(cls, ds: Dataset, request: Selection, cache: TraceCache, action: str):
        config, prompts = recipes.validated(ds, request.draft)
        original, result, meta = trials.selection(
            ds, request.run, request.job_id, request.sample_id
        )
        images = trials.verified_images(ds, config, original, request.sample_id)
        job = trials.variant(original, config, request.profile)
        path = RecipePath.for_job(job, config.model_dump(mode="json"), prompts.templates)
        ids = list(path.signatures)
        node = request.node
        if node not in ids:
            if request.pinned or action != "inspect":
                raise ConflictError("이 작업의 생성 경로에 있는 노드를 선택하세요.")
            node = ids[0]
        key = job_key(request.run, request.job_id, job)
        profile = digest(job.profile.model_dump(mode="json") if job.profile else None)
        token = request.cache
        source = None
        pin = None
        if request.pinned:
            if not token or action == "pin":
                raise ConflictError("고정한 입력을 다시 선택하세요.")
            value = cache.pinned(token, key, profile, node)
            pin = token
        else:
            trace = cache.latest(key)
            if trace:
                source = "trial"
            elif result and meta:
                trace = checkpoint(key, original, result, meta)
                source = "checkpoint" if trace else None
            if token and (not trace or trace.id != token):
                raise ConflictError("다른 테스트로 캐시가 교체됐습니다. 샘플을 다시 확인하세요.")
            token = trace.id if trace else None
            value = NodeInput.resolve(path, node, trace)
            if action == "pin":
                if node != ids[0] and not value.candidate:
                    raise ConflictError("고정할 입력이 없습니다. 먼저 이 노드까지 실행하세요.")
                item = cache.pin(key, profile, value, trace)
                pin = token = item.token
                value = item.value
        response = dict(
            kind=job.kind,
            question=job.sample.question,
            images=images,
            nodes=ids,
            node=node,
            source=source,
            cache=token,
            ready=not value.issue,
            input=visible_candidate(value.candidate, job),
            before=value.before,
        )
        if value.issue:
            response["issue"] = value.issue
        return cls(ds, config, prompts, job, key, path, value, pin, response)

    def plan(self, mode: Mode) -> DebugPlan:
        value = self.value
        if self.pin and mode in {"all", "to"}:
            raise ConflictError("처음부터 실행하려면 입력 고정을 해제하세요.")
        if mode in {"node", "from"} and value.issue:
            raise ConflictError(value.issue)
        # Only a strictly local slice may run without a configured provider.
        if not self.local_only(mode) and (issue := backend_issue(self.config.pipeline.backend)):
            raise ConflictError(issue)
        if mode in {"node", "from"}:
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
            generator = Generator(backend, self.prompts, self.config.pipeline, self.ds.data, stop)
            result = generator.run(self.job, report, debug=plan)
        elapsed = round((perf_counter() - started) * 1000, 2)
        prefix = self.value.prefix if plan.mode in {"node", "from"} else ()
        steps, trace = self.path.collect(self.job, self.key, plan.events, prefix)
        # A retry can stop before the selected node. Older attempts belong only
        # in the history, never in the current output comparison.
        after = (
            next((s.view for s in reversed(trace.steps) if s.id == plan.node), None)
            if trace
            else None
        )
        if result["status"] not in {"completed", "accepted", "rejected"}:
            trace = None
        # No partial result flows into training exports or a normal checkpoint.
        response = {
            **self.response,
            "status": result["status"],
            "mode": plan.mode,
            "cache": (self.pin or trace.id) if trace else None,
            "after": after,
            "steps": steps,
            "elapsed_ms": elapsed,
            "calls": plan.calls,
            **queries.rollout_results(result),
        }
        if result.get("error") and not steps:
            raise ConflictError("입력 이미지를 다시 확인하세요.")
        return response, trace
