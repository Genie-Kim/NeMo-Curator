"""Monitor a running checkpoint from a separate connection, then verify recovery."""

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from threading import Event
from time import monotonic, sleep

import pytest

from vlm_curator.backend import BackendError, EndpointError
from vlm_curator.config import Config
from vlm_curator.pipeline.runner import run

ROOT = Path(__file__).parents[1]
SOLUTION = dict(
    answerable=True,
    answer="2",
    explanation="Two circles are visible.",
    evidence=[{"image_index": 1, "fact": "Two circles"}],
)
REVIEW = dict(
    visual=True, logic=True, coverage=True, standalone=True, source_mention="", reason="Visible"
)


@pytest.fixture()
def cfg():
    config = Config.load(ROOT / "configs/local.toml")
    config.pipeline.conditioning = "reference"
    config.pipeline.captions = []
    config.pipeline.workers = 1
    return config


def manifest(tmp_path, count=1):
    path = tmp_path / "train.jsonl"
    with path.open("w") as stream:
        for i in range(count):
            row = {
                "sample_id": f"private-id-{i}",
                "images": ["https://example.org/image.png"],
                "question": f"How many circles? {i}",
                "gold_answer": "2",
                "hints": ["hidden information"],
                "caption_conditions": [{"fact": "two red circles"}],
            }
            print(json.dumps(row), file=stream)
    return path


def query(out, sql):
    uri = (out / "state.sqlite3").as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        return db.execute(sql).fetchall()


def history(out):
    return [row[0] for row in query(out, "SELECT stage FROM events ORDER BY id")]


class Script:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.calls = []

    def generate(self, request):
        self.calls.append(request.operation)
        return next(self.responses)


def test_live_stage_cooperative_stop_and_resume(cfg, tmp_path):
    waiting, release, stop = Event(), Event(), Event()

    class Blocking(Script):
        def generate(self, request):
            if len(self.calls) == 2:
                waiting.set()
                assert release.wait(8)
            return super().generate(request)

    out = tmp_path / "run"
    path = manifest(tmp_path, 3)
    backend = Blocking(SOLUTION, REVIEW, SOLUTION)
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(run, cfg, path, out, backend=backend, stop=stop)
        try:
            assert waiting.wait(5)
            deadline = monotonic() + 4
            while history(out)[-1] != "solve" and monotonic() < deadline:
                sleep(0.025)
            assert query(out, "SELECT status, stage, attempt FROM jobs ORDER BY id") == [
                ("accepted", "accepted", 1),
                ("pending", "solve", 1),
                ("pending", "pending", 0),
            ]
            assert query(out, "SELECT updated_at FROM jobs WHERE id=2")[0][0] > 0
            stop.set()
        finally:
            release.set()
        assert future.result()["counts"] == {"accepted": 1, "pending": 2}
    assert history(out)[-4:] == ["check", "pending", "exporting", "stopped"]
    assert query(out, "SELECT stage FROM jobs WHERE id=2") == [("pending",)]
    assert backend.calls == ["solve", "judge_solution", "solve"]
    assert len((out / "sft.jsonl").read_text().splitlines()) == 1
    rest = Script(SOLUTION, REVIEW, SOLUTION, REVIEW)
    assert run(cfg, path, out, backend=rest, resume=True)["counts"] == {"accepted": 3}
    assert rest.calls == ["solve", "judge_solution"] * 2
    assert query(out, "SELECT stage FROM events WHERE job_id IS NULL ORDER BY id") == [
        ("started",),
        ("exporting",),
        ("stopped",),
        ("resumed",),
        ("exporting",),
        ("completed",),
    ]


def test_retry_stages_and_no_private_event_payload(cfg, tmp_path):
    cfg.pipeline.candidates = 2
    cfg.pipeline.blind_retry = True
    cfg.pipeline.captions = ["dense"]
    caption = {"text": "There are two red circles."}
    check = dict(condition_id=1, covered=True, visible=True, position_matches=True, quote="circles")
    backend = Script(
        SOLUTION | {"answer": "3"},
        SOLUTION,
        REVIEW,
        caption,
        REVIEW | {"visual": False},
        caption,
        REVIEW,
        {"checks": [check], "reason": "ok"},
    )
    out = tmp_path / "run"
    assert run(cfg, manifest(tmp_path), out, backend=backend)["counts"] == {"accepted": 2}
    assert history(out) == [
        "started",
        "loading",
        "solve",
        "check",
        "retry_solve",
        "check",
        "judge_solution",
        "accepted",
        "loading",
        "caption",
        "check",
        "judge_caption",
        "retry_caption",
        "check",
        "judge_caption",
        "judge_conditions",
        "accepted",
        "exporting",
        "completed",
    ]
    assert query(out, "SELECT stage, attempt FROM jobs") == [("accepted", 2)] * 2
    assert query(out, "SELECT job_id, attempt FROM events WHERE stage LIKE 'retry_%'") == [
        (1, 2),
        (2, 2),
    ]
    events = query(out, "SELECT * FROM events")
    assert all(len(event) == 5 and event[1] > 0 for event in events)
    assert "private" not in str(events) and "circles" not in str(events)


def test_pre_signalled_stop_never_opens_backend(cfg, tmp_path, monkeypatch):
    def unavailable(*args):
        pytest.fail("A pre-signalled stop must not open a provider")

    monkeypatch.setattr("vlm_curator.pipeline.runner.open_backend", unavailable)
    out = tmp_path / "run"
    stop = Event()
    stop.set()
    assert run(cfg, manifest(tmp_path), out, stop=stop)["counts"] == {"pending": 1}
    assert history(out) == ["started", "exporting", "stopped"]


@pytest.mark.parametrize(
    ("error", "raised", "state", "last"),
    [
        (EndpointError("unauthorized"), BackendError, "failed", "error"),
        (KeyboardInterrupt(), KeyboardInterrupt, "pending", "stopped"),
        (RuntimeError("unexpected"), RuntimeError, "pending", "error"),
    ],
)
def test_interruption_never_leaves_live_stage(cfg, tmp_path, error, raised, state, last):
    class Interrupted:
        def generate(self, request):
            raise error

    out = tmp_path / "run"
    stop = Event()
    with pytest.raises(raised):
        run(cfg, manifest(tmp_path, 2), out, backend=Interrupted(), stop=stop)
    assert stop.is_set()
    assert query(out, "SELECT stage FROM jobs ORDER BY id") == [(state,), ("pending",)]
    assert history(out)[-3:] == [state, "exporting", last]


def test_legacy_checkpoint_migrates_only_after_validation(cfg, tmp_path):
    cfg.pipeline.candidates = 1
    path = manifest(tmp_path, 2)
    out = tmp_path / "run"
    backend = Script(SOLUTION, REVIEW, SOLUTION | {"answer": "0"})
    run(cfg, path, out, backend=backend)
    original = (out / "audit.jsonl").read_bytes()
    with closing(sqlite3.connect(out / "state.sqlite3")) as db:
        db.executescript("""
            DROP TABLE events;
            CREATE TABLE legacy AS SELECT id,key,kind,label,payload,status,result FROM jobs;
            DROP TABLE jobs;
            ALTER TABLE legacy RENAME TO jobs;
        """)
    with pytest.raises(ValueError, match="changed"):
        run(cfg, path, out, resume=True, backend=backend, limit=1)
    assert not query(out, "SELECT name FROM sqlite_master WHERE name='events'")
    run(cfg, path, out, resume=True, backend=backend)
    assert history(out) == ["resumed", "exporting", "completed"]
    assert query(out, "SELECT sample_id FROM jobs ORDER BY id") == [
        ("private-id-0",),
        ("private-id-1",),
    ]
    assert query(out, "SELECT stage, attempt, updated_at FROM jobs ORDER BY id") == [
        ("accepted", 1, None),
        ("rejected", 1, None),
    ]
    assert (out / "audit.jsonl").read_bytes() == original


def test_concurrent_history_spans_pending_batches(cfg, tmp_path):
    class Mock:
        def generate(self, request):
            return SOLUTION if request.role == "teacher" else REVIEW

    cfg.pipeline.workers = 10
    out = tmp_path / "run"
    run(cfg, manifest(tmp_path, 270), out, backend=Mock())
    assert query(out, "SELECT count(*) FROM jobs WHERE stage='accepted'") == [(270,)]
    assert query(out, "SELECT count(*) FROM events WHERE job_id IS NOT NULL") == [(270 * 5,)]


def test_monitor_sees_writer_when_docker_does_not_forward_flock(tmp_path, monkeypatch):
    import os
    from time import time

    from vlm_curator.pipeline import lease

    marker = tmp_path / ".lock"
    with lease.exclusive(marker):
        monkeypatch.setattr(lease.fcntl, "flock", lambda *args: None)
        assert lease.file_busy(marker)
        with pytest.raises(BlockingIOError), lease.exclusive(marker):
            pass
        interrupted = marker.read_bytes()
    assert not lease.file_busy(marker)
    marker.write_bytes(interrupted)
    old = time() - 60
    os.utime(marker, (old, old))
    assert not lease.file_busy(marker)
    with lease.exclusive(marker):
        assert lease.file_busy(marker)
