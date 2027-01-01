"""Exercise the monitor's real scheduler and checkpoints against an in-memory model."""

import json
import time
from contextlib import nullcontext
from threading import Event

import pytest

from vlm_curator.backend import EndpointError
from vlm_curator.datasets import create
from vlm_curator.monitor.controller import MAX_WORKERS, ConflictError, Controller
from vlm_curator.pipeline import runner
from vlm_curator.pipeline.store import locked_output

DATASET = "수학 23sft데이터"


class Model:
    def __init__(self):
        self.calls = []
        self.generating = Event()
        self.release = Event()

    def generate(self, request):
        self.calls.append(request.operation)
        if request.role == "teacher":
            self.generating.set()
            if not self.release.wait(timeout=5):
                raise TimeoutError
            return dict(
                answerable=True,
                explanation="둘에 하나를 더하면 셋이다.",
                evidence=[{"image_index": 1, "fact": "two + one"}],
                answer="3",
            )
        return dict(
            visual=True, logic=True, coverage=True, standalone=True, source_mention="", reason="ok"
        )


@pytest.fixture()
def dataset(tmp_path):
    ds = create(tmp_path / DATASET, kind="sft")
    rows = [
        dict(
            sample_id=f"q{n}",
            images=[f"https://example.org/{n}.png"],
            question="모두 몇 개인가요?",
            gold_answer="3",
        )
        for n in range(3)
    ]
    ds.manifest("train").write_text("".join(json.dumps(row) + "\n" for row in rows))
    return ds


@pytest.fixture()
def model(monkeypatch):
    backend = Model()
    monkeypatch.setattr(runner, "open_backend", lambda config: nullcontext(backend))
    yield backend
    backend.release.set()


def wait(controller, state):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        info = controller.state(DATASET)
        if info["state"] == state:
            return info
        time.sleep(0.01)
    pytest.fail(f"Expected {state}, got {info}")


def test_stop_and_resume_after_restart(tmp_path, dataset, model):
    first = Controller(tmp_path)
    other = Controller(tmp_path)
    assert first.state(DATASET) is None
    info = first.start(DATASET, name="첫실행", workers=1, limit=2)
    assert info["state"] == "starting"
    assert model.generating.wait(timeout=5)
    assert first.state(DATASET)["state"] == "running"
    assert first.owns(DATASET, "첫실행") and not other.owns(DATASET, "첫실행")
    assert other.state(DATASET, "첫실행")["state"] == "running"
    for controller in (first, other):
        with pytest.raises(ConflictError):
            controller.start(DATASET, name="new")
        with pytest.raises(ConflictError):
            controller.stop(DATASET, "wrong")
    assert first.stop(DATASET, "첫실행")["state"] == "stopping"
    assert first.stop(DATASET, "첫실행")["state"] == "stopping"
    model.release.set()
    first.shutdown()
    assert model.calls == ["solve"]
    assert not first.owns(DATASET, "첫실행")
    assert other.state(DATASET)["state"] == "stopped"
    output = dataset.runs / "첫실행"
    assert json.loads((output / "summary.json").read_text())["counts"] == {"pending": 2}
    with pytest.raises(ConflictError):
        first.start(DATASET, name="new")
    with pytest.raises(ConflictError):
        other.start(DATASET, name="첫실행", resume=True, limit=3)
    resumed = other.start(DATASET, name="첫실행", resume=True)
    assert resumed["workers"] == 1 and resumed["limit"] == 2 and resumed["version"] == "base"
    completed = wait(other, "completed")
    assert completed["ended_at"] >= completed["started_at"]
    assert json.loads((output / "summary.json").read_text())["counts"] == {"accepted": 2}
    assert first.state(DATASET, "첫실행") == completed
    with pytest.raises(ConflictError):
        other.start(DATASET, name="첫실행")
    with pytest.raises(ConflictError):
        other.stop(DATASET, "첫실행")
    other.shutdown()


def test_resume_cli_and_prevent_input_changes(tmp_path, dataset, model):
    output = dataset.runs / "cli"
    stop = Event()
    stop.set()
    runner.run(dataset.config(), dataset.manifest("train"), output, stop=stop)
    ctl = Controller(tmp_path)
    with locked_output(output), pytest.raises(ConflictError):
        ctl.start(DATASET, name="cli", resume=True)
    assert ctl.state(DATASET) is None
    model.release.set()
    ctl.start(DATASET, name="cli", resume=True)
    wait(ctl, "completed")
    assert len(model.calls) == 6
    path = dataset.manifest("train")
    path.write_text(path.read_text().replace("q0", "new-id"))
    ctl.start(DATASET, name="cli", resume=True)
    assert "변경" in wait(ctl, "error")["error"]
    assert len(model.calls) == 6
    ctl.shutdown()


def test_validation_errors_and_restart(tmp_path, dataset, model):
    ctl = Controller(tmp_path)
    path = dataset.manifest("train")
    original = path.read_text()
    path.write_text("sensitive-content")
    ctl.start(DATASET, name="bad")
    result = wait(ctl, "error")
    assert result["error"] and "sensitive-content" not in str(result)
    assert not model.calls
    path.write_text("")
    ctl.start(DATASET, name="empty")
    assert "train.jsonl" in wait(ctl, "error")["error"]
    assert ctl.state(DATASET, "bad") == result
    path.write_text(original)
    model.release.set()
    ctl.start(DATASET, name="bad")
    wait(ctl, "completed")
    # Simulate a hard stop after the last status publication and before cleanup.
    record = dataset.runs / ".monitor/bad.json"
    record.write_text(json.dumps({**ctl.state(DATASET), "state": "running", "ended_at": None}))
    assert Controller(tmp_path).state(DATASET)["state"] == "stopped"
    ctl.shutdown()


def test_fatal_error_is_not_a_manual_stop(tmp_path, dataset, model, monkeypatch):
    def unavailable(request):
        raise EndpointError("teacher: HTTP 401")

    monkeypatch.setattr(model, "generate", unavailable)
    ctl = Controller(tmp_path)
    ctl.start(DATASET, name="auth", workers=1)
    assert "401" in wait(ctl, "error")["error"]
    ctl.shutdown()


@pytest.mark.parametrize("name", ["", "..", "/etc", "a/b", "a\\b", ".hidden", "bad\n"])
def test_invalid_dataset(tmp_path, name):
    with pytest.raises(ValueError):
        Controller(tmp_path).start(name, name="ok")


def test_invalid_options_and_symlink_escape(tmp_path, dataset):
    ctl = Controller(tmp_path)
    for options in (
        dict(workers=0),
        dict(workers=True),
        dict(workers=MAX_WORKERS + 1),
        dict(limit=0),
        dict(profile="missing"),
        dict(version="../no"),
        dict(resume=True),
    ):
        with pytest.raises(ValueError):
            ctl.start(DATASET, name="ok", **options)
    with pytest.raises(ValueError):
        ctl.start(DATASET, name="../test")
    (tmp_path / "link").symlink_to(dataset.root)
    (dataset.runs / "escape").symlink_to(tmp_path)
    with pytest.raises(ValueError):
        ctl.start("link", name="ok")
    with pytest.raises(ValueError):
        ctl.start(DATASET, name="escape")
    test = dataset.runs / "injected"
    test.mkdir()
    (test / "run.json.tmp").symlink_to(tmp_path / "outside")
    with pytest.raises(ValueError):
        ctl.start(DATASET, name="injected", resume=True)
    (dataset.runs / ".monitor").symlink_to(tmp_path)
    with pytest.raises(ValueError):
        ctl.start(DATASET, name="ok")
    assert not (tmp_path / "outside").exists()


def test_monitor_recovers_cli_limit(tmp_path, dataset, model):
    output = dataset.runs / "limited"
    stop = Event()
    stop.set()
    runner.run(dataset.config(), dataset.manifest("train"), output, stop=stop, limit=1)
    ctl = Controller(tmp_path)
    model.release.set()
    assert ctl.start(DATASET, name="limited", resume=True)["limit"] == 1
    wait(ctl, "completed")
    assert model.calls == ["solve", "judge_solution"]
    ctl.shutdown()


def test_missing_codex_does_not_create_a_checkpoint(tmp_path, dataset, monkeypatch):
    from vlm_curator.monitor import controller

    monkeypatch.setattr(controller.shutil, "which", lambda _: None)
    dataset.config_path.write_text(
        '[pipeline]\nbackend="codex"\nconditioning="reference"\n[teacher]\nmodel="test"\n[judge]\nmodel="test"\n'
    )
    with pytest.raises(ConflictError, match="Codex CLI"):
        Controller(tmp_path).start(DATASET, name="without-cli")
    assert not list(dataset.runs.iterdir())
