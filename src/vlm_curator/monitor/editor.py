"""Dataset editor mutations and isolated, single-job previews."""

from dataclasses import dataclass, field
from pathlib import Path
from threading import Event, Lock, Thread
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from ..backend import BackendError
from ..datasets import Dataset
from . import recipes, trials
from .controller import ConflictError, backend_issue

MAX_PREVIEW_ID = 2**53 - 1  # The browser must represent the selected job ID exactly.


class Mutation(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Publish(Mutation):
    name: str = Field(min_length=1, max_length=80)
    note: str = Field(default="", max_length=500)
    draft: recipes.Draft


class Activate(Mutation):
    name: str = Field(min_length=1, max_length=80)
    expected_active: str = Field(min_length=1, max_length=80)


class Preview(Mutation):
    draft: recipes.Draft
    job_id: int = Field(gt=0, le=MAX_PREVIEW_ID)
    sample_id: str = Field(min_length=1)
    profile: str | None = None
    run: str | None = None
    baseline: bool = False
    reuse: str | None = None


@dataclass
class _PreviewJob:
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

    def reuse_baseline(self, previous: "_PreviewJob | None", token: str) -> dict:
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
    """Keep only the latest preview per dataset. Never persist draft results to runs/."""

    def __init__(self):
        self._lock = Lock()
        self._jobs: dict[Path, _PreviewJob] = {}
        self._closed = False

    def mutate(self, ds: Dataset, action: str, body: bytearray):
        if action == "versions":
            save = Publish.model_validate_json(body)
            return recipes.publish(ds, save.draft, save.name, save.note)
        if action == "activate":
            activate = Activate.model_validate_json(body)
            return recipes.activate(ds, activate.name, activate.expected_active)
        if action == "trials":
            return self._start(ds, Preview.model_validate_json(body))
        raise ValueError("Unknown editor action")

    def _start(self, ds: Dataset, preview: Preview) -> dict:
        config, prompts = recipes.validated(ds, preview.draft)
        if issue := backend_issue(config.pipeline.backend):
            raise ConflictError(issue)
        args = preview.model_dump(exclude={"draft", "reuse"})
        args["version"] = preview.draft.version
        info = dict(id=uuid4().hex, state="running", stage="loading", attempt=0, **args)
        job = _PreviewJob(info, preview.draft.revision)
        with self._lock:
            previous = self._jobs.get(ds.root)
            if self._closed or (previous and previous.running):
                raise ConflictError("이 데이터셋에서 이미 테스트가 진행 중입니다.")
            baseline = job.reuse_baseline(previous, preview.reuse) if preview.reuse else None
            job.thread = Thread(
                target=self._compare,
                args=(job, ds, config, prompts, args, baseline),
                name="sample-preview",
            )
            job.thread.start()
            self._jobs[ds.root] = job
            return info.copy()

    def _compare(self, job, ds, config, prompts, options, baseline):
        def report(stage, attempt):
            with self._lock:
                job.info.update(stage=stage, attempt=attempt)

        try:
            result = trials.compare(ds, config, prompts, **options, stop=job.stop, report=report)
            if baseline and not (result["before"] and result["before"]["text"]):
                result.update(before=baseline, source="generated")
            outcome = dict(state="completed", result=result)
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
            job.info.update(dict(state="stopped") if job.info["state"] == "stopping" else outcome)

    def status(self, ds: Dataset, token: str | None = None, *, stop: bool = False):
        with self._lock:
            job = self._jobs.get(ds.root)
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
            jobs = list(self._jobs.values())
            for job in jobs:
                job.cancel()
        for job in jobs:
            job.thread.join()
