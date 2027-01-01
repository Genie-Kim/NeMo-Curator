"""Prepare web debugging sessions from server-owned traces or saved runs."""

from dataclasses import dataclass
from threading import Event

from pydantic import Field

from ..datasets import Dataset
from ..pipeline.debug import DebugPlan, Mode
from ..pipeline.debug_cache import (
    NodeInput,
    RecipePath,
    Trace,
    checkpoint,
    job_key,
    visible_candidate,
)
from ..pipeline.debug_session import DebugSession, variant, verified_images
from ..pipeline.inference import Reporter
from ..pipeline.manifest import digest
from . import recipes, trials
from .controller import ConflictError, backend_issue
from .debug_cache import TraceCache


class Selection(trials.SampleSelection):
    node: str = Field(max_length=32)
    cache: str | None = Field(default=None, max_length=80)
    pinned: bool = False


class Execute(Selection):
    mode: Mode


@dataclass
class Session(DebugSession):
    pin: str | None
    response: dict

    @classmethod
    def prepare(cls, ds: Dataset, request: Selection, cache: TraceCache, action: str):
        config, prompts = recipes.validated(ds, request.draft)
        original, result, meta = trials.selection(
            ds, request.run, request.job_id, request.sample_id, config=config
        )
        images = verified_images(ds.data, config, original, request.sample_id)
        job = variant(original, config, request.profile)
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
        return cls(ds.data, config, prompts, job, key, path, value, pin, response)

    def plan(self, mode: Mode) -> DebugPlan:
        if self.pin and mode in {"all", "to"}:
            raise ConflictError("처음부터 실행하려면 입력 고정을 해제하세요.")
        try:
            plan = super().plan(mode)
        except ValueError as exc:
            raise ConflictError(str(exc)) from None
        if not self.local_only(mode) and (issue := backend_issue(self.config.pipeline.backend)):
            raise ConflictError(issue)
        return plan

    def run(self, plan: DebugPlan, stop: Event, report: Reporter) -> tuple[dict, Trace | None]:
        result, trace = super().run(plan, stop, report)
        token = (self.pin or trace.id) if trace else None
        return {**self.response, **result, "cache": token}, trace
