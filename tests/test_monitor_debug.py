"""Exercise the node debugger through HTTP with the editor's offline VLM."""

import shutil
import time
from itertools import pairwise
from unittest.mock import Mock

import pytest
from PIL import Image

pytest.importorskip("starlette")
import test_monitor_editor as editor  # noqa: E402
import test_monitor_trials as trials  # noqa: E402
from test_monitor_editor import API, BASE, HEADERS, checked, post, preview  # noqa: E402

from vlm_curator.backend import record_usage  # noqa: E402
from vlm_curator.pipeline import runner  # noqa: E402

# Use the same dataset, controllable provider and redaction assertions as /trials.
ds, model, client = editor.ds, editor.model, editor.client
caption_ds, script = trials.caption_ds, trials.script


def _input(client, node="judge_solution", **params):
    return dict(preview(client, **params), profile=None, node=node)


def _add_rewrite(client, draft):
    graph = checked(client.get(API + "/recipe"))["default_workflow"]
    graph["nodes"].append(dict(id="rewrite-1", op="rewrite", prompt="Shorten.", x=90, y=20))
    order = ["loading", "solve", "rewrite-1", "check-solve", "judge_solution", "exporting"]
    graph["edges"] = [dict(source=a, target=b) for a, b in pairwise(order)]
    draft["settings"]["pipeline"]["workflow"] = graph
    return graph


def _wait(client, token, state="completed", *, url=API + "/debug"):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        job = checked(client.get(url + "/" + token))
        if job["state"] not in {"running", "stopping"}:
            assert job["state"] == state, job
            return job
        time.sleep(0.01)
    pytest.fail(f"Debug job did not settle: {job}")


def _run(client, selection, mode):
    job = post(client, "/debug", dict(selection, mode=mode), 202)
    result = _wait(client, job["id"])["result"]
    assert result["mode"] == mode
    assert result["elapsed_ms"] >= 0
    return result


def test_debug_train_preserves_draft_hints_when_active_version_changes(client, ds, model):
    selection = _input(client, "solve")
    trials.activate_blind(ds)
    choices = checked(client.get(API + "/choices?version=base&q=local"))
    assert choices["items"][0]["id"] == selection["job_id"]
    assert _run(client, selection, "all")["status"] == "accepted"
    assert "private-hint" in model.calls[0].prompt
    assert "private-hint" not in model.calls[1].prompt


def test_cold_cache_and_all_four_execution_ranges(client, ds, model, monkeypatch):
    selection = _input(client)
    cold = post(client, "/debug/inspect", selection)
    assert not cold["ready"] and cold["input"] is None and cold["before"] is None
    for mode in ("node", "from"):
        post(client, "/debug", dict(selection, mode=mode), 409)
    assert not model.calls

    local = dict(selection, node="check-solve")
    prefix = _run(client, local, "to")
    assert [s["id"] for s in prefix["steps"]] == ["solve", "check-solve"]
    assert prefix["calls"] == 1 and prefix["after"]["output"]["passed"]
    assert prefix["status"] == "completed"
    assert post(client, "/debug/inspect", selection)["input"]["answer"] == "3"
    with monkeypatch.context() as patch:
        provider = Mock(side_effect=RuntimeError("Local steps must work without credentials"))
        patch.setattr(runner, "open_backend", provider)
        only = _run(client, local, "node")
        provider.assert_not_called()
    assert only["calls"] == 0 and only["after"]["output"]["passed"]
    suffix = _run(client, local, "from")
    assert [s["id"] for s in suffix["steps"]] == ["check-solve", "judge_solution"]
    assert suffix["calls"] == 1 and suffix["status"] == "accepted"

    full = _run(client, selection, "all")
    assert [s["id"] for s in full["steps"]] == ["solve", "check-solve", "judge_solution"]
    assert full["calls"] == 2 and full["status"] == "accepted"
    assert [r.operation for r in model.calls] == ["solve", "judge_solution"] * 2
    assert "private-hint" in model.calls[0].prompt
    assert "private-evidence" in model.calls[1].prompt
    assert not list(ds.runs.iterdir())


def test_replacing_the_one_cached_sample_also_expires_its_pin(client, model):
    local = _input(client, "solve")
    first = _run(client, local, "all")
    previous = dict(local, cache=first["cache"])
    pin = post(client, "/debug/pin", previous)

    other = checked(client.get(API + "/choices?q=remote"))["items"][0]
    remote = dict(local, sample_id=other["sample_id"], job_id=other["id"])
    assert post(client, "/debug/inspect", remote)["before"] is None
    # Looking at a different sample is harmless. Running it replaces the slot.
    assert post(client, "/debug/inspect", previous)["before"] == first["after"]
    second = _run(client, remote, "node")
    assert second["before"] is None
    assert post(client, "/debug/inspect", remote)["before"] == second["after"]
    assert post(client, "/debug/inspect", local)["cache"] is None
    assert not post(client, "/debug/inspect", dict(local, node="judge_solution"))["ready"]
    post(client, "/debug", dict(previous, mode="node"), 409)
    post(client, "/debug", dict(local, mode="node", pinned=True, cache=pin["cache"]), 409)
    assert [r.operation for r in model.calls] == ["solve", "judge_solution", "solve"]


def test_replacing_one_node_drops_later_outputs_and_uses_the_new_candidate(client):
    selection = _input(client, "solve")
    first = _run(client, selection, "all")
    templates = selection["draft"]["templates"]
    templates["solve"] = templates["solve"].replace("DRAFT", "ALT")
    new = _run(client, dict(selection, cache=first["cache"]), "node")
    assert new["before"] == first["after"]
    assert new["before"]["output"] != new["after"]["output"]
    local = post(client, "/debug/inspect", dict(selection, node="check-solve"))
    assert local["before"] is None and local["input"] == new["after"]["output"]
    downstream = dict(selection, node="judge_solution")
    missing = post(client, "/debug/inspect", downstream)
    assert not missing["ready"] and missing["input"] is None
    post(client, "/debug/pin", downstream, 409)
    post(client, "/debug", dict(selection, cache=first["cache"], mode="node"), 409)


def test_pin_keeps_the_input_and_original_comparison_across_edits(client, model, monkeypatch):
    selection = _input(client)
    generate = model.generate

    def respond(request):
        answer = generate(request)
        record_usage({"total_tokens": 50})
        if request.role == "judge" and "STRICT" in request.prompt:
            answer["logic"] = False
        return answer

    monkeypatch.setattr(model, "generate", respond)
    full = _run(client, selection, "all")
    pin = post(client, "/debug/pin", dict(selection, cache=full["cache"]))
    assert pin["cache"] and pin["ready"] and pin["before"]["output"]["logic"]
    assert pin["input"]["explanation"] == "Counting each corner gives three."
    templates = selection["draft"]["templates"]
    templates["solve"] = templates["solve"].replace("DRAFT", "UPSTREAM CHANGE")
    stale = post(client, "/debug/inspect", selection)
    assert not stale["ready"]
    post(client, "/debug", dict(selection, mode="node"), 409)
    assert len(model.calls) == 2

    pinned = dict(selection, cache=pin["cache"], pinned=True)
    for edit in ("STRICT", "STRICT AGAIN"):
        templates["judge_solution"] += "\n" + edit
        current = _run(client, pinned, "node")
        assert current["calls"] == 1 and len(current["steps"]) == 1
        assert current["before"]["output"]["logic"]
        assert current["before"]["input"] == current["after"]["input"] == pin["input"]
        assert not current["after"]["output"]["logic"]
        assert current["after"]["usage"] == {"total_tokens": 50}
        assert edit in current["after"]["prompt"] and edit in model.calls[-1].prompt
        assert pin["input"]["explanation"] in model.calls[-1].prompt
    assert [r.operation for r in model.calls] == ["solve"] + ["judge_solution"] * 3


def test_rejection_stops_once_and_explicit_rerun_drops_earlier_review(client, model, monkeypatch):
    generate = model.generate

    def respond(request):
        reply = generate(request)
        if request.role == "judge":
            reply["logic"] = False
        elif len(model.calls) > 1:
            reply["answer"] = "4"
        return reply

    monkeypatch.setattr(model, "generate", respond)
    selection = _input(client)
    first = _run(client, selection, "all")
    assert first["status"] == "rejected"
    assert first["steps"][-1]["id"] == "judge_solution"
    assert [r.operation for r in model.calls] == ["solve", "judge_solution"]
    result = _run(client, selection, "all")
    assert result["status"] == "rejected" and result["calls"] == 1
    assert result["before"] == first["after"]
    assert result["steps"][-1]["id"] == "check-solve"
    assert result["after"] is None
    assert post(client, "/debug/inspect", selection)["before"] is None
    post(client, "/debug/pin", selection, 409)


def test_generator_pin_freezes_first_output_when_no_baseline_exists(client, model):
    fresh = _input(client, "solve")
    pin = post(client, "/debug/pin", fresh)
    assert pin["ready"] and pin["before"] is None
    pinned = dict(fresh, cache=pin["cache"], pinned=True)
    for mode in ("to", "all"):
        post(client, "/debug", dict(pinned, mode=mode), 409)
    baseline = _run(client, pinned, "node")["after"]
    templates = pinned["draft"]["templates"]
    templates["solve"] = templates["solve"].replace("DRAFT", "ALT")
    for suffix in ["A", "B"]:
        templates["solve"] += "\nVariant " + suffix
        result = _run(client, pinned, "node")
        assert result["before"]["output"] == baseline["output"]
        assert result["after"]["output"] != baseline["output"]
    assert [r.operation for r in model.calls] == ["solve"] * 3


def test_conditional_caption_hides_annotations_in_cache_and_rendered_prompts(caption_ds, script):
    url = "/api/datasets/" + caption_ds.root.name + "/debug"
    with editor.TestClient(editor.create_app(caption_ds.root.parent), base_url=BASE) as browser:
        recipe = checked(browser.get("/api/datasets/" + caption_ds.root.name + "/recipe"))
        draft = {k: recipe[k] for k in ("version", "revision", "templates", "settings")}
        args = trials.select(caption_ds, kind="dense")
        selection = dict(args, draft=draft, node="judge_conditions", mode="all")
        token = checked(browser.post(url, json=selection, headers=HEADERS), 202)["id"]
        step = _wait(browser, token, url=url)["result"]["after"]
        assert step["input"]["text"] == "A blue rectangle."
        assert "quote" not in step["output"]["checks"][0]
        assert "private-fact-1" in script.calls[-1].prompt
        assert "0.1, 0.2, 0.9, 0.8" not in step["prompt"]


def test_regular_trial_supplies_custom_rewrite_input_without_rerunning_teacher(client, model):
    trial = preview(client)
    graph = _add_rewrite(client, trial["draft"])
    editor.finished(client, post(client, "/trials", trial, 202)["id"])
    model.calls.clear()
    selection = dict(trial, profile=None, node="rewrite-1")
    graph["nodes"][-1]["prompt"] = "Try another wording. DRAFT"
    inspect = post(client, "/debug/inspect", selection)
    assert inspect["ready"] and inspect["before"]["output"]["answer"] == "3"
    result = _run(client, dict(selection, cache=inspect["cache"]), "node")
    assert [r.operation for r in model.calls] == ["rewrite-1"]
    assert result["before"]["input"] == result["after"]["input"] == inspect["input"]
    assert result["before"]["output"]["explanation"] != result["after"]["output"]["explanation"]


def test_new_node_can_use_a_cached_prefix_but_rewiring_invalidates_it(client, model):
    selection = _input(client, "solve")
    first = _run(client, selection, "to")
    graph = _add_rewrite(client, selection["draft"])
    graph["nodes"][0]["x"] += 50
    selection.update(node="rewrite-1", cache=first["cache"])
    inspected = post(client, "/debug/inspect", selection)
    assert inspected["ready"] and inspected["before"] is None
    assert inspected["input"] == first["after"]["output"]
    suffix = _run(client, selection, "from")
    assert [s["id"] for s in suffix["steps"]] == ["rewrite-1", "check-solve", "judge_solution"]
    selection["cache"] = suffix["cache"]
    order = ["loading", "solve", "check-solve", "rewrite-1", "judge_solution", "exporting"]
    graph["edges"] = [dict(source=a, target=b) for a, b in pairwise(order)]
    assert not post(client, "/debug/inspect", selection)["ready"]
    post(client, "/debug", dict(selection, mode="node"), 409)
    assert [r.operation for r in model.calls] == ["solve", "rewrite-1", "judge_solution"]


def test_failure_redacts_diagnostics_and_leaves_the_prior_cache_intact(client, model):
    selection = _input(client)
    baseline = _run(client, selection, "all")
    model.offline = True
    result = _run(client, selection, "node")
    assert result["status"] == "failed" and result["after"]["error"]
    assert result["cache"] is None and result["calls"] == 1
    assert post(client, "/debug/inspect", selection)["cache"] == baseline["cache"]


def test_legacy_checkpoint_reuses_candidate_and_review_without_running_upstream(client, ds, model):
    runner.run(ds.config(), ds.manifest("train"), ds.runs / "done", backend=model, limit=1)
    model.calls.clear()
    selection = _input(client, run="done")
    recipe = checked(client.get(API + "/recipe"))
    selection["draft"] = {k: recipe[k] for k in selection["draft"]}
    inspect = post(client, "/debug/inspect", selection)
    assert inspect["ready"] and inspect["before"]["output"]["visual"]
    assert inspect["input"]["explanation"] == "The figure has three corners."
    result = _run(client, dict(selection, cache=inspect["cache"]), "node")
    assert result["after"]["input"] == inspect["input"]
    assert [r.operation for r in model.calls] == ["judge_solution"]


def test_pin_cannot_cross_dataset_or_sample_or_survive_modified_image(client, ds, model):
    selection = _input(client)
    _run(client, selection, "all")
    pin = post(client, "/debug/pin", selection)
    pinned = dict(selection, cache=pin["cache"], pinned=True, mode="node")
    model.calls.clear()
    post(client, "/debug", dict(pinned, node="check-solve"), 409)
    settings = pinned["draft"]["settings"]["pipeline"]
    settings["profiles"] = [{"name": "english", "language": "en"}]
    post(client, "/debug", dict(pinned, profile="english"), 409)
    settings["profiles"] = []
    shutil.copytree(ds.root, ds.root.parent / "other")
    response = client.post("/api/datasets/other/debug", headers=HEADERS, json=pinned)
    assert response.status_code in (404, 409)
    remote = checked(client.get(API + "/choices?q=remote"))["items"][0]
    different = dict(pinned, sample_id=remote["sample_id"], job_id=remote["id"])
    response = client.post(API + "/debug", headers=HEADERS, json=different)
    assert response.status_code in (404, 409)
    Image.new("RGB", (12, 9), "red").save(ds.data / "images/local.png")
    response = client.post(API + "/debug", headers=HEADERS, json=pinned)
    assert response.status_code in (400, 404, 409)
    assert not model.calls


def test_stop_debug_job_blocks_further_steps_and_concurrent_trials(client, model):
    trial = preview(client)
    payload = dict(trial, node="solve", mode="all")
    model.release.clear()
    try:
        job = post(client, "/debug", payload, 202)
        assert model.started.wait(5)
        post(client, "/debug", payload, 409)
        post(client, "/debug/pin", dict(trial, node="solve"), 409)
        post(client, "/trials", trial, 409)
        stop = post(client, "/debug/" + job["id"] + "/stop", {})
        assert stop["state"] == "stopping"
    finally:
        model.release.set()
    assert "result" not in _wait(client, job["id"], "stopped")
    assert [r.operation for r in model.calls] == ["solve"]


def test_debug_routes_enforce_post_authorization_and_body_validation(client, ds, model):
    with editor.TestClient(editor.create_app(ds.root.parent, read_only=True), base_url=BASE) as ro:
        for path in ("/debug", "/debug/pin", "/debug/inspect", "/debug/token/stop"):
            assert ro.post(API + path, headers=HEADERS, json={}).status_code == 403
            assert client.post(API + path, json={}).status_code == 403
    payload = dict(_input(client), mode="node")
    post(client, "/debug", dict(payload, candidate={"answer": "untrusted"}), 400)
    post(client, "/debug", dict(payload, mode="invalid"), 400)
    assert not model.calls
