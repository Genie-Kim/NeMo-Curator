"""Cooperative dataset runs owned by one monitor process, independent of HTTP requests."""

import json
import shutil
import time
from contextlib import ExitStack
from dataclasses import dataclass, field
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Lock, Thread

from ..backend import BackendError
from ..curation.engine import require as require_engine
from ..datasets import Dataset
from ..datasets.workspace import select_profile
from ..pipeline.lease import exclusive, file_busy
from ..pipeline.runner import run
from ..recipes.versions import Registry, named_path
from ..workflow.compiler import compile_plan

MAX_WORKERS = 128
_ACTIVE = {"starting", "running", "stopping"}


class ConflictError(ValueError):
    """The requested transition cannot be applied to this run."""


def backend_issue(backend: str) -> str | None:
    """Detect missing executables or optional packages without contacting any model."""
    if backend == "codex" and not shutil.which("codex"):
        return (
            "이 서버에 Codex CLI가 없습니다. Codex에 로그인한 호스트에서 "
            "vlm-curator monitor --port 8789 명령으로 실행하세요."
        )
    packages = {"curator": "nemo_curator", "designer": "data_designer"}
    if backend in packages and find_spec(packages[backend]) is None:
        return f"이 백엔드에는 {backend} 패키지가 필요합니다. Docker 빌드에 VLM_EXTRA={backend} 설정을 적용하세요."
    return None


def dataset_path(root: Path, name: str) -> Path:
    """Dataset directory names, unlike CLI run names, can include spaces."""
    if (
        not name.strip()
        or name.startswith(".")
        or "/" in name
        or "\\" in name
        or not name.isprintable()
        or (root / name).is_symlink()
    ):
        raise ValueError("올바른 데이터셋 이름을 지정해 주세요.")
    path = root / name
    if not path.is_dir():
        raise FileNotFoundError("데이터셋을 찾을 수 없습니다.")
    return path


def _monitor_dir(dataset: Path) -> Path:
    directory = named_path(dataset, "runs") / ".monitor"
    if directory.is_symlink():
        raise ValueError("Invalid monitor directory")
    return directory


def _store(directory: Path, info: dict, *, latest: bool = False) -> None:
    # Metadata lives outside the pipeline output, which must start empty.
    with TemporaryDirectory(dir=directory) as tmp:
        data = Path(tmp) / "info"
        data.write_text(json.dumps(info, ensure_ascii=False), encoding="utf-8")
        data.replace(directory / f"{info['name']}.json")
        if latest:
            data.write_text(info["name"], encoding="utf-8")
            data.replace(directory / "latest")


def _read(directory: Path, name: str | None) -> dict | None:
    if name is None:
        pointer = named_path(directory, "latest")
        if not pointer.is_file():
            return None
        name = pointer.read_text(encoding="utf-8")
    named_path(directory, name)
    path = directory / f"{name}.json"
    if path.is_symlink() or not path.is_file():
        return None
    info = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(info, dict) or info.get("name") != name:
        raise ValueError("Invalid monitor state")
    return info


def _check_output(output: Path, resume: bool) -> None:
    if output.exists() and (not output.is_dir() or any(p.is_symlink() for p in output.iterdir())):
        raise ConflictError("실행 폴더를 확인해 주세요.")
    if file_busy(output / ".lock"):
        raise ConflictError("이미 실행 중인 작업입니다.")
    if resume:
        if not (output / "state.sqlite3").is_file():
            raise ConflictError("재개할 체크포인트가 없습니다.")
    elif output.exists() and any(p.name != ".lock" for p in output.iterdir()):
        raise ConflictError("이미 사용 중인 실행 이름입니다. 다른 이름을 지정해 주세요.")


@dataclass
class _Task:
    info: dict
    lease: ExitStack
    stop: Event = field(default_factory=Event)
    thread: Thread = field(init=False)


class Controller:
    def __init__(self, root: Path):
        self.root = root.resolve()
        self._lock = Lock()
        self._tasks: dict[Path, _Task] = {}
        self._closed = False

    def state(self, dataset: str, name: str | None = None) -> dict | None:
        directory = _monitor_dir(dataset_path(self.root, dataset))
        with self._lock:
            task = self._tasks.get(directory)
            if task and (name is None or name == task.info["name"]):
                return task.info.copy()
            info = _read(directory, name)
            if info and info["state"] in _ACTIVE:
                # A service crash leaves its last durable marker. No PID is ever signalled.
                latest = name is None or info == _read(directory, None)
                if not latest or not file_busy(named_path(directory, "lease")):
                    info.update(state="stopped", error="모니터링 서비스가 중단되었습니다.")
            return info

    def start(
        self,
        dataset: str,
        *,
        name: str,
        workers: int | None = None,
        profile: str | None = None,
        version: str | None = None,
        limit: int | None = None,
        resume: bool = False,
    ) -> dict:
        ds = Dataset(dataset_path(self.root, dataset))
        if ds.kind == "mixed":
            raise ConflictError(
                "이전 혼합 데이터셋은 조회 전용입니다. SFT와 캡션을 별도 데이터셋으로 만드세요."
            )
        directory = _monitor_dir(ds.root)
        output = named_path(ds.runs, name)
        with self._lock:
            if self._closed or directory in self._tasks:
                raise ConflictError("이미 실행 중이거나 서비스가 종료 중입니다.")
            _check_output(output, resume)
            saved = _read(directory, name) if resume else None
            if resume and not saved and (output / "run.json").is_file():
                # Pick up CLI overrides without weakening the checkpoint fingerprint check.
                previous = json.loads((output / "run.json").read_text(encoding="utf-8"))
                selected = previous["config"]["pipeline"].get("profiles", [])
                if len(selected) == 1 and profile is None:
                    profile = selected[0]["name"]
                if limit is None:
                    limit = previous.get("limit")
                version = version or previous.get("prompt_version")
            if saved:
                for key, value in (("profile", profile), ("version", version), ("limit", limit)):
                    if value is not None and value != saved[key]:
                        raise ConflictError("재개하려면 기존 실행 옵션을 사용해 주세요.")
                profile, version, limit = saved["profile"], saved["version"], saved["limit"]
                if workers is None:
                    workers = saved["workers"]
            registry = Registry(ds)
            version = registry.active if version is None else version
            config, prompts = registry.load(version)
            select_profile(config, profile)
            plan = compile_plan(config.pipeline)
            if plan.mode == "production" and plan.missing_reviews:
                raise ConflictError(
                    "마지막 생성 또는 다듬기 뒤에 검수 노드가 필요합니다. "
                    + ", ".join(plan.missing_reviews)
                )
            try:
                require_engine(config.pipeline.curation)
            except ValueError as exc:
                raise ConflictError(str(exc)) from None
            if issue := backend_issue(config.pipeline.backend):
                raise ConflictError(issue)
            if workers is None:
                workers = config.pipeline.workers
            if type(workers) is not int or not 1 <= workers <= MAX_WORKERS:
                raise ValueError(f"동시 작업 수는 1~{MAX_WORKERS} 사이로 지정해 주세요.")
            if limit is not None and (type(limit) is not int or limit < 1):
                raise ValueError("샘플 수는 1 이상이어야 합니다.")
            config.pipeline.workers = workers
            info = dict(
                name=name,
                state="starting",
                started_at=time.time(),
                ended_at=None,
                error=None,
                workers=workers,
                profile=profile,
                version=version,
                limit=limit,
            )
            directory.mkdir(exist_ok=True, parents=True)
            lease = ExitStack()
            try:
                try:
                    lease.enter_context(exclusive(named_path(directory, "lease")))
                except BlockingIOError as exc:
                    raise ConflictError("다른 서비스에서 이 데이터셋을 실행 중입니다.") from exc
                _store(directory, info, latest=True)
                task = _Task(info, lease)
                task.thread = Thread(
                    target=self._execute,
                    args=(directory, task, ds, output, config, prompts, resume),
                    name=f"generate-{name}",
                )
                self._tasks[directory] = task
                task.thread.start()
            except Exception:
                self._tasks.pop(directory, None)
                lease.close()
                raise
            return info.copy()

    def _execute(self, directory: Path, task: _Task, ds: Dataset, output, config, prompts, resume):
        info = task.info
        error = None
        try:
            counts = ds.check_splits()
            if not counts["train"]:
                error = "data/train.jsonl에 생성할 샘플이 없습니다."
                return
            with self._lock:
                if not task.stop.is_set():
                    info["state"] = "running"
                    _store(directory, info)
            run(
                config,
                ds.manifest("train"),
                output,
                limit=info["limit"],
                resume=resume,
                prompts=prompts,
                prompt_version=info["version"],
                stop=task.stop,
            )
        except BackendError as exc:
            error = str(exc)  # Pipeline backend errors are explicitly safe for audit logs.
        except ValueError as exc:
            if "Input or recipe changed" in str(exc):
                error = "입력이나 생성 설정이 변경되었습니다. 새 실행을 시작해 주세요."
            else:
                error = "데이터셋 입력과 체크포인트를 확인해 주세요. dataset check로 검증할 수 있습니다."
        except Exception as exc:
            error = f"실행 중 오류가 발생했습니다. ({type(exc).__name__})"
        finally:
            with self._lock:
                state = "error" if error else ("stopped" if task.stop.is_set() else "completed")
                info.update(state=state, ended_at=time.time(), error=error)
                try:
                    _store(directory, info)
                finally:
                    task.lease.close()
                    self._tasks.pop(directory)

    def owns(self, dataset: str, name: str) -> bool:
        """Only an in-process task has a stop signal this service can deliver."""
        directory = _monitor_dir(dataset_path(self.root, dataset))
        with self._lock:
            task = self._tasks.get(directory)
            return task is not None and task.info["name"] == name

    def stop(self, dataset: str, name: str) -> dict:
        directory = _monitor_dir(dataset_path(self.root, dataset))
        with self._lock:
            task = self._tasks.get(directory)
            if not task or name != task.info["name"]:
                raise ConflictError("이 서비스에서 실행 중인 작업이 아닙니다.")
            task.stop.set()
            task.info["state"] = "stopping"
            _store(directory, task.info)
            return task.info.copy()

    def shutdown(self) -> None:
        with self._lock:
            self._closed = True
            tasks = list(self._tasks.values())
            for task in tasks:
                task.stop.set()
                task.info["state"] = "stopping"
        for task in tasks:
            task.thread.join()
