"""Dataset editor mutations, isolated previews and draft pipeline optimization."""

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from threading import Event, Lock, Thread
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from ..backend import BackendError
from ..datasets import Dataset
from ..optimizer.engine import SearchSettings
from ..optimizer.rsi import PipelineError, PipelineExperiment
from ..pipeline.debug_cache import RecipePath, Trace, job_key
from ..pipeline.inference import Reporter
from . import debugger, recipes, trials
from .controller import ConflictError, backend_issue
from .debug_cache import TraceCache


class Mutation(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Publish(Mutation):
    name: str = Field(min_length=1, max_length=80)
    note: str = Field(default="", max_length=500)
    draft: recipes.Draft


class Activate(Mutation):
    name: str = Field(min_length=1, max_length=80)
    expected_active: str = Field(min_length=1, max_length=80)


class Preview(trials.SampleSelection):
    baseline: bool = False
    reuse: str | None = None


class Optimize(Mutation):
    draft: recipes.Draft
    learn: int = Field(default=6, ge=1)
    test: int = Field(default=3, ge=1)
    name: str | None = Field(default=None, min_length=1, max_length=80)


@dataclass(frozen=True)
class _Result:
    data: dict
    trace: Trace | None = None
    pin: str | None = None


@dataclass
class _EditorJob:
    info: dict
    revision: str
    stop: Event = field(default_factory=Event)
    thread: Thread = field(init=False)

    @property
    def running(self):
        return self.info["state"] in {"running", "stopping"}

    def cancel(self):
        if self.running:
            self.info["state"] = "stopping"
            self.stop.set()

    def reuse_baseline(self, previous: "_EditorJob | None", token: str) -> dict:
        """Reuse a generated baseline only for the same input and source revision."""
        if (
            previous is None
            or self.info["baseline"]
            or previous.info["id"] != token
            or previous.revision != self.revision
            or previous.info.get("result", {}).get("source") != "generated"
            or any(
                previous.info[k] != self.info[k] for k in ("run", "job_id", "sample_id", "version")
            )
        ):
            raise ConflictError("비교할 기준 결과가 바뀌었습니다. 샘플을 다시 선택하세요.")
        return previous.info["result"]["before"]


class Editor:
    """Retain the latest job of each kind per dataset, with one shared execution slot."""

    ACTIONS = ("trials", "debug", "rsi")

    def __init__(self):
        self._lock = Lock()
        self._jobs: dict[str, dict[Path, _EditorJob]] = {action: {} for action in self.ACTIONS}
        self._caches: dict[Path, TraceCache] = {}
        self._closed = False

    def mutate(self, ds: Dataset, action: str, body: bytearray):
        if action == "versions":
            save = Publish.model_validate_json(body)
            return recipes.publish(ds, save.draft, save.name, save.note)
        if action == "activate":
            activate = Activate.model_validate_json(body)
            return recipes.activate(ds, activate.name, activate.expected_active)
        if action == "trials":
            return self._preview(ds, Preview.model_validate_json(body))
        if action in {"rsi", "rsi-plan"}:
            request = Optimize.model_validate_json(body)
            try:
                return self._optimize(ds, request, plan_only=action == "rsi-plan")
            except PipelineError as exc:
                raise ConflictError(str(exc)) from None
        if action in {"debug", "inspect", "pin"}:
            model = debugger.Execute if action == "debug" else debugger.Selection
            request = model.model_validate_json(body)
            with self._lock:
                if action == "pin":
                    self._check_busy(ds)
                cache = self._caches.setdefault(ds.root, TraceCache())
            session = debugger.Session.prepare(ds, request, cache, action)
            if isinstance(request, debugger.Execute):
                return self._debug(ds, session, request)
            return session.response
        raise ValueError("Unknown editor action")

    def _check_busy(self, ds):
        if self._closed or any(
            jobs[ds.root].running for jobs in self._jobs.values() if ds.root in jobs
        ):
            raise ConflictError("이 데이터셋에서 이미 테스트나 최적화가 진행 중입니다.")

    def _optimize(self, ds: Dataset, request: Optimize, *, plan_only: bool):
        config, prompts = recipes.validated(ds, request.draft)
        settings = SearchSettings.load(ds.optimizer_path)
        experiment = PipelineExperiment(
            ds,
            learn=request.learn,
            test=request.test,
            seed=settings.seed,
            max_calls=settings.max_calls,
            version=request.draft.version,
            recipe=(config, prompts),
        )
        if plan_only:
            return experiment.execute(request.name, plan_only=True)
        experiment.experiment_path(request.name)
        if issue := backend_issue(config.pipeline.backend):
            raise ConflictError(issue)

        def execute(stop, report):
            return _Result(experiment.execute(request.name, stop=stop, report=report))

        return self._launch(
            "rsi",
            ds,
            request.draft,
            execute,
            version=request.draft.version,
            name=request.name,
            learn=request.learn,
            test=request.test,
        )

    def _debug(self, ds: Dataset, session: debugger.Session, request: debugger.Execute):
        plan = session.plan(request.mode)

        def execute(stop, report):
            result, trace = session.run(plan, stop, report)
            return _Result(result, trace, session.pin)

        return self._launch("debug", ds, request.draft, execute)

    def _preview(self, ds: Dataset, preview: Preview) -> dict:
        config, prompts = recipes.validated(ds, preview.draft)
        if issue := backend_issue(config.pipeline.backend):
            raise ConflictError(issue)
        args = preview.model_dump(exclude={"draft", "reuse"})
        args["version"] = preview.draft.version

        def execute(stop, report):
            trace = None

            def capture(target, plan):
                nonlocal trace
                path = RecipePath.for_job(target, config.model_dump(mode="json"), prompts.templates)
                key = job_key(preview.run, preview.job_id, target)
                _, trace = path.collect(target, key, plan.events)

            result = trials.compare(
                ds, config, prompts, **args, stop=stop, report=report, capture=capture
            )
            return _Result(result, trace)

        return self._launch("trials", ds, preview.draft, execute, reuse=preview.reuse, **args)

    def _launch(
        self,
        action: str,
        ds: Dataset,
        draft: recipes.Draft,
        execute: Callable[[Event, Reporter], _Result],
        *,
        reuse: str | None = None,
        **details,
    ) -> dict:
        """Check the shared slot and replace the last job of this kind atomically."""
        info = dict(id=uuid4().hex, state="running", stage="loading", attempt=0, **details)
        job = _EditorJob(info, draft.revision)
        with self._lock:
            self._check_busy(ds)
            jobs = self._jobs[action]
            baseline = job.reuse_baseline(jobs.get(ds.root), reuse) if reuse else None
            job.thread = Thread(
                target=self._perform,
                args=(action, ds.root, job, execute, baseline),
                name=f"editor-{action}",
            )
            job.thread.start()
            jobs[ds.root] = job
            return job.info.copy()

    def _perform(self, action, root, job, execute, baseline):
        def report(stage, attempt):
            with self._lock:
                job.info.update(stage=stage, attempt=attempt)

        result = None
        try:
            result = execute(job.stop, report)
            if baseline and not (result.data["before"] and result.data["before"]["text"]):
                result.data.update(before=baseline, source="generated")
            outcome = dict(state="completed", result=result.data)
        except (ConflictError, PipelineError) as exc:
            outcome = dict(state="error", error=str(exc))
        except InterruptedError:
            outcome = dict(state="stopped")
        except (ValueError, FileNotFoundError):
            outcome = dict(state="error", error="입력 샘플, 이미지와 프로필을 다시 확인하세요.")
        except BackendError:
            outcome = dict(
                state="error", error="모델 요청에 실패했습니다. 연결과 모델 설정을 확인하세요."
            )
        except Exception:
            # Never pass through provider responses, filesystem paths or input data.
            outcome = dict(
                state="error", error="테스트에 실패했습니다. 데이터와 서버 구성을 확인하세요."
            )
        with self._lock:
            # A stop request may have arrived after a version was already saved.
            published = action == "rsi" and outcome.get("result", {}).get("version")
            if job.info["state"] == "stopping" and not published:
                job.info.update(state="stopped")
            else:
                if result and result.trace and outcome["state"] == "completed":
                    self._caches.setdefault(root, TraceCache()).save(result.trace, result.pin)
                job.info.update(outcome)

    def status(self, ds: Dataset, action: str, token: str | None = None, *, stop: bool = False):
        with self._lock:
            job = self._jobs[action].get(ds.root)
            if token is None and not stop:
                return job.info.copy() if job else None
            if not job or job.info["id"] != token:
                raise FileNotFoundError
            if stop:
                job.cancel()
            return job.info.copy()

    def shutdown(self):
        with self._lock:
            self._closed = True
            jobs = [job for group in self._jobs.values() for job in group.values()]
            for job in jobs:
                job.cancel()
        for job in jobs:
            job.thread.join()
