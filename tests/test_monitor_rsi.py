"""Run the optimizer on an unsaved editor recipe through the monitor HTTP API."""

from contextlib import nullcontext
from threading import Event

import pytest

from vlm_curator.pipeline import runner
from vlm_curator.recipes.versions import Registry

pytest.importorskip("starlette")
import test_monitor_editor as editor  # noqa: E402
from test_monitor_editor import API, BASE, HEADERS, checked, draft, post, preview  # noqa: E402
from test_pipeline_rsi import Script, write_rows  # noqa: E402

ds, client, model = editor.ds, editor.client, editor.model


def _finish(client, job, expected="completed"):
    return editor.finished(client, job["id"], expected, url=API + "/rsi")


def test_plan_and_execute_draft_without_activating(client, ds, monkeypatch):
    write_rows(ds, "dev", 6)
    write_rows(ds, "holdout", 3)
    ds.optimizer_path.write_text("max_calls = 77\nseed = 17\n")
    backend = Script()
    monkeypatch.setattr(runner, "_provider", lambda _: nullcontext(backend))
    payload = dict(draft=draft(client))
    assert checked(client.get(API + "/rsi")) is None
    plan = post(client, "/rsi-plan", payload)
    assert (plan["target"], plan["learn"], plan["test"]) == ("solve", 6, 3)
    assert plan["full_search_max_calls"] == 66 and plan["max_calls"] == 77 and plan["seed"] == 17
    assert not backend.requests and not list(ds.experiments.iterdir())
    post(client, "/rsi-plan", dict(payload, learn=7), 409)

    body = dict(payload, learn=6, test=3, name="rsi-1")
    job = post(client, "/rsi", body, 202)
    assert job["name"] == "rsi-1" and job["version"] == "base"
    assert (job["learn"], job["test"]) == (6, 3)
    result = _finish(client, job)["result"]
    assert result["version"] == "rsi-1"
    assert "PRIVATE_" not in str(result)
    saved = checked(client.get(API + "/recipe?version=rsi-1"))
    assert saved["active"] == "base"
    assert "DRAFT" in saved["templates"]["solve"]
    assert saved["settings"]["teacher"]["model"] == "preview-teacher"
    edges = saved["settings"]["pipeline"]["workflow"]["edges"]
    assert {"source": "solve", "target": "rewrite-1"} in edges
    assert not list(ds.runs.iterdir())
    post(client, "/rsi", body, 409)


def test_progress_stop_and_single_editor_slot(client, ds, model, monkeypatch):
    write_rows(ds, "dev", 1)
    write_rows(ds, "holdout", 1)
    monkeypatch.setattr(runner, "_provider", lambda _: nullcontext(model))
    body = dict(draft=draft(client), name="rsi-job", learn=1, test=1)
    model.release.clear()
    try:
        job = post(client, "/rsi", body, 202)
        path = "/rsi/" + job["id"]
        assert model.started.wait(5)
        live = checked(client.get(API + path))
        assert live["stage"] == "baseline" and live["attempt"] == 0
        assert checked(client.get(API + "/trials")) is None
        checked(client.get(API + "/trials/" + job["id"]), 404)
        post(client, "/rsi", dict(body, name="other"), 409)
        post(client, "/trials", preview(client), 409)
        post(client, "/rsi/missing/stop", {}, 404)
        assert post(client, path + "/stop", {})["state"] == "stopping"
    finally:
        model.release.set()
    assert "result" not in _finish(client, job, "stopped")
    assert [call.operation for call in model.calls] == ["solve"]

    model.offline = True
    retry = post(client, "/rsi", dict(body, name="retry"), 202)
    checked(client.get(API + path), 404)
    assert _finish(client, retry, "error")["error"]


def test_late_stop_preserves_published_version_and_preview_cache(client, ds, monkeypatch):
    """A stop arriving after publication must not hide the saved version from the UI."""
    write_rows(ds, "dev", 6)
    write_rows(ds, "holdout", 3)
    sample = preview(client)
    trial = post(client, "/trials", sample, 202)
    editor.finished(client, trial["id"])
    selected = dict(sample, node="judge_solution")
    before = post(client, "/debug/inspect", selected)
    assert before["source"] == "trial" and before["cache"]

    monkeypatch.setattr(runner, "_provider", lambda _: nullcontext(Script()))
    publish = Registry.publish
    published, release = Event(), Event()

    def publish_and_wait(*args, **kwargs):
        publish(*args, **kwargs)
        published.set()
        assert release.wait(5)

    monkeypatch.setattr(Registry, "publish", publish_and_wait)
    try:
        job = post(client, "/rsi", dict(draft=sample["draft"], name="saved"), 202)
        assert published.wait(5)
        post(client, "/rsi/" + job["id"] + "/stop", {})
    finally:
        release.set()
    assert _finish(client, job)["result"]["version"] == "saved"
    assert post(client, "/debug/inspect", selected) == before


def test_validate_controls_before_execution(client, ds):
    body = dict(draft=draft(client), name="rsi-job")
    for path in ("/rsi", "/rsi-plan"):
        for invalid in (dict(learn=0), dict(test=True), dict(max_calls=9999)):
            post(client, path, body | invalid, 400)
        post(client, path, dict(body, draft=dict(body["draft"], revision="stale")), 409)
    for name in (None, "../escape", "base"):
        post(client, "/rsi", dict(body, name=name), 400)
    with editor.TestClient(editor.create_app(ds.root.parent, read_only=True), base_url=BASE) as ro:
        for path in ("/rsi-plan", "/rsi", "/rsi/job/stop"):
            assert client.post(API + path, json=body).status_code == 403
            assert ro.post(API + path, headers=HEADERS, json=body).status_code == 403
    assert checked(client.get(API + "/rsi")) is None
