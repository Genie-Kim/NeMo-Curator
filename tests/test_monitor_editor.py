"""HTTP lifecycle of the dataset editor, backed by a controllable offline VLM."""

import json
import time
from contextlib import nullcontext
from itertools import pairwise
from threading import Event

import pytest
from PIL import Image

from vlm_curator.backend import EndpointError
from vlm_curator.datasets import create
from vlm_curator.pipeline import runner

pytest.importorskip("starlette")
from starlette.testclient import TestClient  # noqa: E402

from vlm_curator.monitor.app import create_app  # noqa: E402

API = "/api/datasets/도형"
HEADERS = {"X-Curator": "1"}
BASE = "http://localhost"


class OfflineModel:
    def __init__(self):
        self.calls = []
        self.started = Event()
        self.release = Event()
        self.release.set()
        self.offline = False

    def generate(self, request):
        self.calls.append(request)
        self.started.set()
        if not self.release.wait(10):
            raise TimeoutError
        if self.offline:
            raise EndpointError("private-provider-message")
        if request.role == "judge":
            return dict(
                visual=True,
                logic=True,
                coverage=True,
                reason="private-review",
                standalone=True,
                source_mention="",
            )
        return dict(
            answerable=True,
            explanation="Counting each corner gives three."
            if "DRAFT" in request.prompt
            else "The figure has three corners.",
            answer="3",
            evidence=[dict(image_index=1, fact="private-evidence")],
        )


@pytest.fixture
def ds(tmp_path):
    dataset = create(tmp_path / "도형", kind="sft")
    Image.new("RGB", (12, 9), "blue").save(dataset.data / "images/local.png")
    rows = [
        dict(sample_id="local", images=["images/local.png"]),
        dict(sample_id="remote", images=["https://example.org/p.png?sig=private-url"]),
    ]
    labels = dict(
        question="How many corners?",
        gold_answer="private-answer",
        answer_aliases=["3"],
        hints=["private-hint"],
    )
    dataset.manifest("train").write_text("".join(json.dumps(row | labels) + "\n" for row in rows))
    return dataset


@pytest.fixture
def model(monkeypatch):
    backend = OfflineModel()
    monkeypatch.setattr(runner, "open_backend", lambda _: nullcontext(backend))
    return backend


@pytest.fixture
def client(ds, model):
    with TestClient(create_app(ds.root.parent), base_url=BASE) as client:
        yield client


def checked(response, status=200):
    assert response.status_code == status, response.text
    for private in ("private-", "api_key_env", "base_url", "127.0.0.1:8000"):
        assert private not in response.text
    assert response.headers["cache-control"] == "no-store"
    return response.json()


def post(client, path, body, status=200):
    return checked(client.post(API + path, headers=HEADERS, json=body), status)


def draft(client):
    recipe = checked(client.get(API + "/recipe"))
    proposal = {k: recipe[k] for k in ("version", "revision", "templates", "settings")}
    proposal["templates"]["solve"] += "\nDRAFT"
    proposal["settings"]["teacher"]["model"] = "preview-teacher"
    proposal["settings"]["pipeline"]["workers"] = 2
    return proposal


def preview(client, **params):
    (choice,) = checked(client.get(API + "/choices", params={"q": "local", **params}))["items"]
    return dict(
        sample_id=choice["sample_id"],
        job_id=choice["id"],
        run=params.get("run"),
        draft=draft(client),
    )


def finished(client, token, state="completed"):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        status = checked(client.get(API + "/trials/" + token))
        if status["state"] not in {"running", "stopping"}:
            assert status["state"] == state, status
            assert checked(client.get(API + "/trials")) == status
            return status
        time.sleep(0.01)
    pytest.fail(f"Trial did not settle: {status}")


def test_train_choice_thumbnail_and_temporary_comparison(client, ds, model):
    assert checked(client.get(API + "/trials")) is None
    payload = preview(client)
    image = client.get(API + f"/choices/{payload['job_id']}/images/0")
    assert image.headers["content-type"] == "image/png"
    assert image.content == (ds.data / "images/local.png").read_bytes()
    (remote,) = checked(client.get(API + "/choices?q=REMOTE"))["items"]
    checked(client.get(API + f"/choices/{remote['id']}/images/0"), 404)
    job = post(client, "/trials", payload | {"baseline": True}, 202)
    result = finished(client, job["id"])["result"]
    assert result["source"] == "generated" and result["images"] == [True]
    assert result["before"]["text"] == "The figure has three corners.\n3"
    assert result["after"]["text"] == "Counting each corner gives three.\n3"
    assert result["after"]["model"] == "preview-teacher"
    assert [r.operation for r in model.calls] == ["solve", "judge_solution"] * 2
    assert "private-hint" in model.calls[2].prompt and "private-hint" not in model.calls[3].prompt
    assert not list(ds.runs.iterdir())
    assert "DRAFT" not in checked(client.get(API + "/recipe"))["templates"]["solve"]
    rerun = post(client, "/trials", payload | {"reuse": job["id"]}, 202)
    second = finished(client, rerun["id"])["result"]
    assert second["before"] == result["before"]
    assert len(model.calls) == 6
    post(client, "/trials", payload | {"reuse": job["id"]}, 409)


def test_checkpoint_reuses_previous_answer_and_image(client, ds, model):
    runner.run(ds.config(), ds.manifest("train"), ds.runs / "done", backend=model, limit=1)
    model.calls.clear()
    payload = preview(client, run="done")
    image = client.get(API + f"/choices/{payload['job_id']}/images/0?run=done")
    assert image.content == (ds.data / "images/local.png").read_bytes()
    job = post(client, "/trials", payload, 202)
    result = finished(client, job["id"])["result"]
    assert result["source"] == "checkpoint" and len(model.calls) == 2
    assert result["before"]["model"] == "teacher-vlm"
    assert result["after"]["model"] == "preview-teacher"


def test_live_progress_conflict_cancellation_and_restart(client, model):
    payload = preview(client)
    model.release.clear()
    try:
        job = post(client, "/trials", payload, 202)
        assert job["state"] == "running" and model.started.wait(5)
        path = "/trials/" + job["id"]
        live = checked(client.get(API + path))
        assert live == checked(client.get(API + "/trials"))
        assert live["stage"] == "solve" and live["attempt"] == 1
        post(client, "/trials", payload, 409)
        post(client, "/trials/unknown/stop", {}, 404)
        assert post(client, path + "/stop", {})["state"] == "stopping"
        post(client, "/trials", payload, 409)
    finally:
        model.release.set()
    assert "result" not in finished(client, job["id"], "stopped")
    assert [r.operation for r in model.calls] == ["solve"]
    restarted = post(client, "/trials", payload, 202)
    assert restarted["id"] != job["id"]
    checked(client.get(API + path), 404)
    assert finished(client, restarted["id"])["result"]["after"]["status"] == "accepted"


def test_failed_endpoint_is_distinct_from_stop_and_keeps_secrets_private(client, model):
    model.offline = True
    job = post(client, "/trials", preview(client), 202)
    assert finished(client, job["id"], "error")["error"]


def test_save_activate_stale_guard_and_rollback_per_dataset(client, ds):
    create(ds.root.parent / "other", kind="sft")
    original = checked(client.get(API + "/recipe"))
    changed = draft(client)
    body = dict(name="revision-1", note="Shorter explanation", draft=changed)
    saved = post(client, "/versions", body)
    assert saved["version"] == "revision-1" and saved["active"] == "base"
    assert saved["templates"] == changed["templates"] and saved["settings"] == changed["settings"]
    assert saved["versions"][-1]["note"] == body["note"]
    post(client, "/versions", body, 409)
    assert checked(client.get(API + "/recipe"))["revision"] == original["revision"]

    activate = dict(name="revision-1", expected_active="base")
    live = post(client, "/activate", activate)
    assert live["active"] == "revision-1" and live["revision"] == saved["revision"]
    assert checked(client.get(API))["config"]["teacher"]["model"] == "preview-teacher"
    untouched = checked(client.get("/api/datasets/other/recipe"))
    assert untouched["active"] == "base" and len(untouched["versions"]) == 1
    post(client, "/activate", dict(name="base", expected_active="base"), 409)
    assert checked(client.get(API + "/recipe"))["active"] == "revision-1"
    restored = post(client, "/activate", dict(name="base", expected_active="revision-1"))
    assert restored["active"] == "base"
    for key in ("revision", "templates", "settings"):
        assert restored[key] == original[key]
    assert checked(client.get(API + "/recipe?version=revision-1"))["revision"] == saved["revision"]


def test_invalid_drafts_fail_before_dispatch_or_write(client, ds, model):
    payload = preview(client)
    payload["draft"]["templates"]["solve"] = "missing variables"
    post(client, "/trials", payload, 409)
    retry = preview(client)
    retry["draft"]["settings"]["pipeline"]["candidates"] = 2
    post(client, "/trials", retry, 409)
    post(client, "/versions", {"name": "retry", "draft": retry["draft"]}, 409)
    proposal = draft(client)
    proposal["settings"]["teacher"]["base_url"] = "https://private-provider.example.org"
    post(client, "/versions", {"name": "unsafe", "draft": proposal}, 409)
    stale = draft(client)
    stale["revision"] = "obsolete"
    post(client, "/versions", {"name": "stale", "draft": stale}, 409)
    assert not list((ds.root / "prompts/versions").iterdir())
    assert not model.calls


def test_editor_body_limit_and_trial_tokens_are_route_specific(client, model):
    for route in ("/trials", "/versions", "/activate"):
        oversized = client.post(API + route, headers=HEADERS, content=b"x" * (512 * 1024 + 1))
        checked(oversized, 413)
    for token in ("recipe", "choices"):
        checked(client.get(API + "/trials/" + token), 404)
    assert not model.calls


def test_running_production_job_keeps_published_recipe_across_rollback(client, ds, model):
    change = draft(client)
    pipeline = change["settings"]["pipeline"]
    pipeline["workers"] = 7
    pipeline["node_models"] = {"solve": dict(change["settings"]["teacher"], model="math-node")}
    post(client, "/versions", {"name": "math", "draft": change})
    post(client, "/activate", {"name": "math", "expected_active": "base"})
    model.release.clear()
    try:
        started = post(client, "/start", {"name": "v2", "limit": 1}, 202)
        assert started["workers"] == 7 and model.started.wait(5)
        post(client, "/activate", {"name": "base", "expected_active": "math"})
    finally:
        model.release.set()
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        run = checked(client.get(API + "?run=v2"))["run"]
        if run["state"] == "completed":
            break
        time.sleep(0.02)
    assert run["state"] == "completed"
    assert run["version"] == "math" and run["counts"]["accepted"] == 1
    assert "DRAFT" in run["templates"]["solve"]
    assert "DRAFT" not in checked(client.get(API + "/recipe"))["templates"]["solve"]
    job = post(client, "/trials", preview(client, run="v2"), 202)
    result = finished(client, job["id"])["result"]
    assert result["before"]["model"] == "math-node"
    assert result["after"]["model"] == "preview-teacher"


def test_restore_base_when_current_snapshot_is_damaged(client, ds):
    post(client, "/versions", {"name": "v2", "draft": draft(client)})
    post(client, "/activate", {"name": "v2", "expected_active": "base"})
    (ds.root / "prompts/versions/v2/solve.txt").write_text("damaged")
    checked(client.get(API + "/recipe"), 409)
    fallback = checked(client.get(API + "/recipe?version=base"))
    post(client, "/activate", {"name": "base", "expected_active": fallback["active"]})
    assert checked(client.get(API + "/recipe"))["active"] == "base"


def test_workflow_preview_publish_activate_run_and_rollback(client, model):
    payload = preview(client)
    graph = checked(client.get(API + "/recipe"))["default_workflow"]
    payload["draft"]["settings"]["pipeline"]["workflow"] = graph
    graph["nodes"].extend(
        [
            dict(id="rewrite-1", op="rewrite", x=10, y=10, prompt="Verify units."),
            dict(id="review-1", op="review", x=0, y=40, prompt="Verify counts."),
        ]
    )
    path = [
        "loading",
        "solve",
        "rewrite-1",
        "review-1",
        "judge_solution",
        "check-solve",
        "exporting",
    ]
    graph["edges"] = [dict(source=a, target=b) for a, b in pairwise(path)]
    token = post(client, "/trials", payload, 202)["id"]
    preview_result = finished(client, token)["result"]["after"]
    assert preview_result["attempts"][0]["steps"] == path[1:-1]
    assert [c.operation for c in model.calls] == path[1:-2]
    assert "Verify units." in model.calls[1].prompt
    assert "Verify counts." in model.calls[2].prompt
    saved = post(client, "/versions", {"name": "graph", "draft": payload["draft"]})
    assert saved["settings"]["pipeline"]["workflow"] == graph
    assert next(v for v in saved["versions"] if v["name"] == "graph")["node_count"] == len(path)
    assert "workflow" not in checked(client.get(API + "/recipe"))["settings"]["pipeline"]
    post(client, "/activate", {"name": "graph", "expected_active": "base"})
    assert "Verify counts." not in client.get("/api/overview").text
    assert "Verify counts." in client.get(API).text
    post(client, "/start", {"name": "graph-run", "limit": 1}, 202)
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        run = checked(client.get(API + "?run=graph-run"))["run"]
        if run["state"] == "completed":
            break
        time.sleep(0.02)
    assert run["state"] == "completed" and run["counts"]["accepted"] == 1
    assert [c.operation for c in model.calls] == path[1:-2] * 2
    post(client, "/activate", {"name": "base", "expected_active": "graph"})
    detail = checked(client.get(API + "?run=graph-run"))
    assert detail["config"]["pipeline"]["workflow"] != graph
    assert detail["run"]["config"]["pipeline"]["workflow"] == graph
    events = checked(client.get(API + "/runs/graph-run/events"))["items"]
    assert [e["stage"] for e in reversed(events) if e["job_id"]] == [
        *path[:-2],
        "check",
        "accepted",
    ]


def test_dangling_graph_rejected_before_preview_or_publication(client, model):
    payload = preview(client)
    graph = checked(client.get(API + "/recipe"))["default_workflow"]
    graph["edges"].pop()
    payload["draft"]["settings"]["pipeline"]["workflow"] = graph
    post(client, "/trials", payload, 409)
    post(client, "/versions", {"name": "orphan", "draft": payload["draft"]}, 409)
    assert not model.calls
    assert checked(client.get(API + "/recipe?version=base"))["active"] == "base"


def test_read_only_and_missing_mutation_header_block_editor_routes(client, ds, model):
    with TestClient(create_app(ds.root.parent, read_only=True), base_url=BASE) as readonly:
        assert checked(readonly.get(API + "/recipe"))["version"] == "base"
        for path in ("/versions", "/activate", "/trials", "/trials/unknown/stop"):
            assert readonly.post(API + path, headers=HEADERS, json={}).status_code == 403
            assert client.post(API + path, json={}).status_code == 403
    assert not model.calls
