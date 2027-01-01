"""HTTP integration over real dataset workspaces. No external model or credentials required."""

import json
import sqlite3
import time
from contextlib import closing, nullcontext
from threading import Event

import pytest
from PIL import Image

from vlm_curator.datasets import create
from vlm_curator.pipeline import runner

pytest.importorskip("starlette")
from starlette.testclient import TestClient  # noqa: E402

from vlm_curator.monitor.app import create_app  # noqa: E402

NAME = "수학23 SFT"
DATASET = f"/api/datasets/{NAME}"
RUN = f"{DATASET}/runs/v1"
HEADERS = {"X-Curator": "1"}


class TeacherAndJudge:
    def generate(self, request):
        if request.operation == "caption":
            return {"text": "왼쪽은 남색이고 오른쪽은 붉은색이다."}
        if request.operation == "judge_conditions":
            checks = [
                dict(condition_id=i, visible=True, covered=True, position_matches=True, quote=color)
                for i, color in enumerate(["남색", "붉은색"], 1)
            ]
            return {"checks": checks, "reason": "colors match"}
        if request.role == "judge":
            return dict(
                visual=True,
                logic=True,
                coverage=True,
                reason="ok",
                standalone=True,
                source_mention="",
            )
        return dict(
            answerable=True,
            explanation="Two dots and one more make three.",
            answer="3",
            evidence=[{"image_index": 1, "fact": "three dots"}],
        )


@pytest.fixture()
def dataset(tmp_path):
    ds = create(tmp_path / NAME, kind="sft")
    Image.new("RGB", (32, 24), "navy").save(ds.data / "images/one.png")
    manifest = [
        {"sample_id": "그림-01", "images": ["images/one.png"]},
        {"sample_id": "remote-02", "images": ["https://example.org/a.png?signature=private-url"]},
    ]
    private = dict(
        question="How many?",
        gold_answer="private-label",
        hints=["private-hint"],
        answer_aliases=["3"],
    )
    ds.manifest("train").write_text(
        "".join(json.dumps({**item, **private}) + "\n" for item in manifest), encoding="utf-8"
    )
    config = ds.config_path.read_text().replace('api_key_env = ""', 'api_key_env = "PRIVATE_ENV"')
    ds.config_path.write_text(config)
    return ds


@pytest.fixture()
def finished(dataset):
    output = dataset.runs / "v1"
    summary = runner.run(
        dataset.config(),
        dataset.manifest("train"),
        output,
        backend=TeacherAndJudge(),
        prompt_version="base",
    )
    assert summary["counts"] == {"accepted": 2}
    return output


@pytest.fixture()
def client(tmp_path):
    with TestClient(create_app(tmp_path), base_url="http://localhost") as test:
        yield test


def get(client, path, **params):
    response = client.get(path, params=params)
    assert response.status_code == 200, response.text
    for private in (
        "private-label",
        "private-hint",
        "private-url",
        "PRIVATE_ENV",
        "127.0.0.1:8000",
        "base_url",
    ):
        assert private not in response.text
    return response.json()


def test_existing_run_snapshots_and_results(dataset, finished, client):
    overview = get(client, "/api/overview")
    assert overview["read_only"] is False
    (workspace,) = overview["datasets"]
    assert workspace["name"] == NAME and workspace["kind"] == "sft"
    (run,) = workspace["runs"]
    assert run["name"] == "v1" and run["state"] == "completed" and run["owned"] is False
    assert run["total"] == run["stages"]["accepted"] == run["counts"]["accepted"] == 2

    # Changing today's prompt must not rewrite the historical view.
    path = dataset.prompts / "solve.txt"
    path.write_text(path.read_text() + "\nNew instruction.")
    detail = get(client, DATASET, run="v1")
    assert "New instruction." in detail["templates"]["solve"]
    assert "New instruction." not in detail["run"]["templates"]["solve"]
    assert detail["run"]["config"]["teacher"]["model"] == "teacher-vlm"
    assert "judge_solution" in detail["run"]["templates"]

    jobs = get(client, RUN + "/jobs", status="accepted", q="REMOTE", limit=10, offset=0)
    assert jobs["total"] == 1 and jobs["items"][0]["sample_id"] == "remote-02"
    page = get(client, RUN + "/jobs", limit=1, offset=1)
    assert page["total"] == 2 and [row["id"] for row in page["items"]] == [2]
    assert get(client, RUN + "/jobs", status="failed")["total"] == 0
    assert get(client, RUN + "/jobs", q="' or 1=1 --")["total"] == 0
    local = get(client, RUN + "/jobs/1")
    assert local["stage"] == "accepted" and local["images"] == [True]
    assert local["attempts"][0]["review"]["standalone"] is True
    assert local["training"]["messages"][-1]["content"].endswith("\n3")
    assert get(client, RUN + "/jobs/2")["images"] == [False]
    assert client.get(RUN + "/export/sft").content == (finished / "sft.jsonl").read_bytes()
    assert client.post(DATASET + "/stop", json={"name": "v1"}, headers=HEADERS).status_code == 409


def test_images_checked_against_original_hash(dataset, finished, client):
    path = dataset.data / "images/one.png"
    image = client.get(RUN + "/jobs/1/images/0")
    assert image.headers["content-type"] == "image/png"
    assert image.content == path.read_bytes()
    Image.new("RGB", (15, 15), "red").save(path)
    for suffix in ("1/images/0", "1/images/1", "2/images/0", "999"):
        assert client.get(RUN + "/jobs/" + suffix).status_code == 404


def test_comparative_caption_with_two_images_and_pretrain_export(tmp_path, client):
    ds = create(tmp_path / NAME, kind="caption")
    config = ds.config_path.read_text()
    ds.config_path.write_text(config.replace('["dense", "comparative"]', '["comparative"]'))
    images = ["images/a.png", "images/b.png"]
    for path, color in zip(images, ["navy", "red"], strict=True):
        Image.new("RGB", (16, 16), color).save(ds.data / path)
    conditions = [
        dict(image_index=1, fact="private-label H", bbox=[0, 0, 1, 1]),
        dict(image_index=2, fact="private-label L"),
    ]
    row = dict(sample_id="pair", images=images, compare=True, caption_conditions=conditions)
    ds.manifest("train").write_text(json.dumps(row))
    output = ds.runs / "v1"
    runner.run(ds.config(), ds.manifest("train"), output, backend=TeacherAndJudge())
    item = get(client, RUN + "/jobs/1")
    assert item["kind"] == "comparative" and item["images"] == [True, True]
    assert item["training"]["text"].startswith("왼쪽은 남색")
    assert client.get(RUN + "/jobs/1/images/1").content == (ds.data / images[1]).read_bytes()
    assert client.get(RUN + "/export/pretrain").content == (output / "pretrain.jsonl").read_bytes()
    assert client.get(RUN + "/export/sft").status_code == 404


def test_event_cursor_no_gaps_or_repeats(finished, client):
    events = get(client, RUN + "/events", limit=3)
    rows = events["items"]
    assert len(rows) == 3 and rows[0]["stage"] == "completed"
    while events["next"] is not None:
        cursor = events["next"]
        events = get(client, RUN + "/events", before=cursor, limit=3)
        assert all(row["id"] < cursor for row in events["items"])
        rows.extend(events["items"])
    assert [row["id"] for row in rows] == list(range(len(rows), 0, -1))
    stages = [row["stage"] for row in rows]
    assert stages[-1] == "started"
    assert stages.count("solve") == stages.count("judge_solution") == stages.count("accepted") == 2
    filtered = get(client, RUN + "/events", job=1, stage="judge_solution")["items"]
    assert len(filtered) == 1 and filtered[0]["sample_id"] == "그림-01"


def test_read_legacy_checkpoints_without_writing(finished, client):
    checkpoint = finished / "state.sqlite3"
    with closing(sqlite3.connect(checkpoint)) as db:
        db.executescript(
            "DROP TABLE events;"
            "CREATE TABLE old AS SELECT id,key,kind,label,payload,status,result FROM jobs;"
            "DROP TABLE jobs; ALTER TABLE old RENAME TO jobs;"
        )
    original = checkpoint.read_bytes()
    run = get(client, DATASET, run="v1")["run"]
    assert run["history"] is False and run["counts"]["accepted"] == 2
    assert get(client, RUN + "/events") == {"items": [], "next": None}
    assert get(client, RUN + "/jobs", status="accepted")["total"] == 2
    assert get(client, RUN + "/jobs/1")["attempt"] == 1
    assert checkpoint.read_bytes() == original


def test_basic_auth_read_only_and_post_guard(tmp_path, dataset, client):
    with TestClient(
        create_app(tmp_path, token="secret", read_only=True), base_url="http://localhost"
    ) as service:
        assert service.get("/api/overview").status_code == 401
        service.auth = ("curator", "wrong")
        assert service.get(DATASET).status_code == 401
        service.auth = ("curator", "secret")
        assert get(service, "/api/overview")["read_only"] is True
        for action in ("start", "stop"):
            response = service.post(f"{DATASET}/{action}", headers=HEADERS, json={"name": "v1"})
            assert response.status_code == 403
    assert client.post(DATASET + "/start", json={"name": "v1"}).status_code == 403
    assert client.get("/api/overview", headers={"Host": "example.org"}).status_code == 403
    headers = {**HEADERS, "Origin": "https://example.org"}
    response = client.post(DATASET + "/start", json={"name": "v1"}, headers=headers)
    assert response.status_code == 403
    oversized = client.post(DATASET + "/start", content=b"a" * 8193, headers=HEADERS)
    assert oversized.status_code == 413
    assert not list(dataset.runs.iterdir())


def test_disallow_arbitrary_files_and_invalid_options(dataset, finished, client, tmp_path):
    secret = tmp_path / "secret"
    secret.write_text("sensitive-data")
    (tmp_path / "alias").symlink_to(dataset.root)
    (dataset.runs / "alias").symlink_to(finished)
    (finished / "sft.jsonl").unlink()
    (finished / "sft.jsonl").symlink_to(secret)
    for route in (
        "/api/datasets/alias",
        DATASET + "/runs/alias/jobs",
        RUN + "/export/sft",
        RUN + "/export/audit",
        RUN + "/export/failed",
        RUN + "/export/state.sqlite3",
        RUN + "/jobs/0",
        RUN + "/jobs?offset=-1",
        RUN + "/events?limit=-1",
    ):
        response = client.get(route)
        assert 400 <= response.status_code < 500, route
        assert "sensitive-data" not in response.text and str(tmp_path) not in response.text
    for body in ({"name": "../secret"}, {"name": "other", "workers": 0}):
        status = client.post(DATASET + "/start", json=body, headers=HEADERS).status_code
        assert status in (400, 422)
    assert secret.read_text() == "sensitive-data"


def wait_for(client, state, stage=None):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        run = get(client, DATASET, run="v1")["run"]
        if run and run["state"] == state and (not stage or run["stages"].get(stage)):
            return run
        time.sleep(0.03)
    pytest.fail(f"Expected {state} at {stage}, got {run}")


def test_web_control_live_events_stop_and_resume(dataset, client, monkeypatch):
    started = Event()
    release = Event()

    class SlowModel(TeacherAndJudge):
        def generate(self, request):
            started.set()
            if not release.wait(10):
                raise TimeoutError
            return super().generate(request)

    monkeypatch.setattr(runner, "open_backend", lambda config: nullcontext(SlowModel()))

    def post(action, **options):
        return client.post(DATASET + "/" + action, headers=HEADERS, json={"name": "v1", **options})

    assert get(client, DATASET)["run"] is None
    try:
        assert post("start", workers=1, limit=2).status_code == 202
        assert started.wait(timeout=5)
        live = wait_for(client, "running", "solve")
        assert live["owned"] is True
        assert live["counts"]["active"] == live["counts"]["pending"] == 1
        assert get(client, RUN + "/jobs", status="active")["items"][0]["stage"] == "solve"
        assert get(client, RUN + "/events")["items"][0]["stage"] == "solve"
        assert post("start").status_code == 409
        assert post("stop").status_code == 202
        wait_for(client, "stopping")
    finally:
        release.set()
    stopped = wait_for(client, "stopped")
    assert stopped["counts"]["pending"] == 2
    assert post("start", resume=True).status_code == 202
    done = wait_for(client, "completed")
    assert done["counts"]["accepted"] == 2
    assert done["owned"] is False
    assert post("start").status_code == 409


def test_throughput_records_terminal_events(client, finished):
    series = get(client, RUN + "/throughput")
    assert series["start"] <= series["end"]
    assert sum(bucket["accepted"] for bucket in series["buckets"]) == 2
    assert all(not bucket["failed"] for bucket in series["buckets"])
    assert client.get(RUN + "/throughput?window=-1").status_code == 400
    assert client.get(RUN + "/jobs/9223372036854775808").status_code == 404


def test_live_stage_not_cached_when_mount_keeps_old_mtime(finished, client):
    import os

    from vlm_curator.pipeline.store import locked_output

    path = finished / "state.sqlite3"
    before = path.stat()
    with locked_output(finished), closing(sqlite3.connect(path)) as conn:
        for stage in ("solve", "judge_solution"):
            with conn:
                conn.execute("UPDATE jobs SET stage=?,status='pending' WHERE id=1", (stage,))
                conn.execute(
                    "INSERT INTO events(ts,job_id,stage,attempt) VALUES (?,1,?,1)",
                    (time.time(), stage),
                )
            os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
            info = get(client, DATASET)["run"]
            assert info["state"] == "running" and info["stages"][stage] == 1


@pytest.mark.parametrize("explicit_graph", [False, True])
def test_legacy_mixed_runs_remain_readable_but_never_executable(
    dataset, finished, client, explicit_graph
):
    from vlm_curator.workflow import recorded_workflow

    # Simulate a pre-migration workspace. No writable settings can instantiate this graph.
    (dataset.root / "dataset.toml").write_text('kind = "mixed"\n')
    with closing(sqlite3.connect(finished / "state.sqlite3")) as db, db:
        meta = json.loads(db.execute("SELECT meta FROM run").fetchone()[0])
        pipeline = meta["config"]["pipeline"]
        pipeline.update(captions=["short", "dense", "comparative"], candidates=3, blind_retry=True)
        if explicit_graph:
            pipeline["workflow"] = recorded_workflow(pipeline).model_dump(mode="json")
        db.execute("UPDATE run SET meta=?", (json.dumps(meta),))

    detail = get(client, DATASET, run="v1")
    assert detail["kind"] == "mixed" and "config" not in detail and not detail["unavailable"]
    archived = detail["run"]["config"]["pipeline"]
    assert archived["candidates"] == 3 and archived["blind_retry"]
    assert {
        edge["target"] for edge in archived["workflow"]["edges"] if edge["source"] == "loading"
    } == {"solve", "caption"}
    assert get(client, RUN + "/jobs/1")["stage"] == "accepted"
    for options in ({"name": "new"}, {"name": "v1", "resume": True}):
        response = client.post(DATASET + "/start", json=options, headers=HEADERS)
        assert response.status_code == 409 and "조회 전용" in response.text
    assert not (dataset.runs / "new").exists()
