"""Exercise the complete rollout lifecycle through the offline monitor API."""

import json
import time

import pytest

pytest.importorskip("starlette")
import test_monitor_editor as editor  # noqa: E402
from test_monitor_debug import _run  # noqa: E402
from test_monitor_editor import API, checked, finished, post, preview  # noqa: E402

ds, model, client = editor.ds, editor.model, editor.client
CRITERION = "Reward a clear count of the corners."
WINNER = "I count three corners clockwise."
OPERATIONS = ["solve", "score_rollout"] * 3 + ["judge_solution"]


@pytest.fixture
def ranked(client, model, monkeypatch):
    """Make the middle sample win so neither the first nor last trace is usable."""
    generate = model.generate
    texts = iter(["Three corners.", WINNER, "The three vertices are visible."])
    scores = iter([20, 96, 84, 61, 90])

    def respond(request):
        result = generate(request)
        if request.operation == "solve":
            result["explanation"] = next(texts, "All three corners are visible.")
        elif request.operation == "score_rollout":
            return {"score": next(scores)}
        elif "STRICT" in request.prompt:
            result["logic"] = False
        return result

    monkeypatch.setattr(model, "generate", respond)
    payload = preview(client)
    payload["draft"]["settings"]["pipeline"]["rollouts"] = [
        dict(
            input="solve",
            output="solve",
            count=3,
            min_score=80,
            rubrics=[dict(kind="answer", weight=1), dict(kind="judge", prompt=CRITERION, weight=3)],
        )
    ]
    return payload


def _check_winner(result):
    (segment,) = result["rollout_ranges"]
    assert segment["input"] == segment["output"] == "solve"
    assert segment["selected_rollout"] == 2
    assert segment["rollout_judge_calls"] == 3
    rows = segment["rollouts"]
    assert [r["score"] for r in rows] == [40, 97, 88]
    assert rows[0]["rejection"] == "below_threshold"
    assert rows[1]["text"] == WINNER + "\n3"
    assert [s["score"] for s in rows[1]["scores"]] == [100, 96]
    assert all(r["attempts"] == 1 and "nodes" not in r for r in rows)
    assert "private-" not in json.dumps(rows)


def test_sample_preview_scores_public_outputs_and_caches_only_winning_path(
    client, ds, model, ranked
):
    task = post(client, "/trials", ranked, 202)
    after = finished(client, task["id"])["result"]["after"]
    _check_winner(after)
    assert after["text"] == WINNER + "\n3"
    assert [call.operation for call in model.calls] == OPERATIONS
    for scorer in model.calls[1::2]:
        assert CRITERION in scorer.prompt and "private-" not in scorer.prompt
        assert scorer.images == model.calls[0].images
    assert WINNER in model.calls[3].prompt and WINNER in model.calls[-1].prompt
    view = post(client, "/debug/inspect", dict(ranked, node="judge_solution"))
    assert view["ready"] and view["input"]["explanation"] == WINNER
    assert not list(ds.runs.iterdir())


def test_run_all_counts_every_judge_but_pinned_node_only_rechecks_winner(client, model, ranked):
    selection = dict(ranked, node="judge_solution")
    full = _run(client, selection, "all")
    _check_winner(full)
    assert full["calls"] == 7 and [r.operation for r in model.calls] == OPERATIONS
    assert [s["id"] for s in full["steps"]] == ["solve", "check-solve", "judge_solution"]
    assert full["steps"][0]["output"]["explanation"] == WINNER
    pin = post(client, "/debug/pin", dict(selection, cache=full["cache"]))
    selection["draft"]["templates"]["judge_solution"] += "\nSTRICT"
    replay = _run(client, dict(selection, pinned=True, cache=pin["cache"]), "node")
    assert replay["calls"] == 1 and "rollout_ranges" not in replay
    assert replay["before"] == full["after"]
    assert replay["before"]["input"] == replay["after"]["input"] == pin["input"]
    assert replay["before"]["output"]["logic"] and not replay["after"]["output"]["logic"]
    assert [r.operation for r in model.calls] == OPERATIONS + ["judge_solution"]
    assert WINNER in model.calls[-1].prompt


def test_disjoint_ranges_repeat_only_included_nodes_and_share_the_first_winner(
    client, model, ranked
):
    # Deliberately specify the later range first. The workflow determines execution order.
    segments = ranked["draft"]["settings"]["pipeline"]["rollouts"]
    segments.insert(
        0,
        dict(
            input="check-solve",
            output="judge_solution",
            count=2,
            rubrics=[dict(kind="judge", prompt="Verify the decision.")],
        ),
    )
    result = _run(client, dict(ranked, node="judge_solution"), "all")
    first, second = result["rollout_ranges"]
    assert first["input"] == "solve" and first["selected_rollout"] == 2
    assert second["input"] == "check-solve" and second["output"] == "judge_solution"
    assert second["selected_rollout"] == 2 and second["rollout_judge_calls"] == 2
    assert [row["score"] for row in second["rollouts"]] == [61, 90]
    assert result["calls"] == 10
    assert [r.operation for r in model.calls] == OPERATIONS[:-1] + [
        "judge_solution",
        "score_rollout",
    ] * 2
    assert all(WINNER in r.prompt for r in model.calls[-4:])
    for scorer in model.calls[-3::2]:
        assert "private-" not in scorer.prompt and '"decision"' in scorer.prompt
    assert [s["id"] for s in result["steps"]] == ["solve", "check-solve", "judge_solution"]


def test_invalid_rollout_and_client_supplied_score_rejected_before_calls(client, model, ranked):
    post(client, "/trials", dict(ranked, selected_rollout=1), 400)
    rules = ranked["draft"]["settings"]["pipeline"]["rollouts"][0]["rubrics"]
    rules.append({"kind": "script", "code": "private-code"})
    post(client, "/trials", ranked, 409)
    post(client, "/debug", dict(ranked, node="solve", mode="all"), 409)
    post(client, "/versions", dict(name="invalid", draft=ranked["draft"]), 409)
    assert not model.calls


def test_saved_rollout_produces_one_training_row_and_reusable_checkpoint(client, model, ranked):
    saved = post(client, "/versions", dict(name="rank", draft=ranked["draft"]))
    post(client, "/activate", dict(name="rank", expected_active="base"))
    assert CRITERION not in client.get("/api/overview").text
    post(client, "/start", dict(name="best", limit=1), 202)
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        run = checked(client.get(API + "?run=best"))["run"]
        if run["state"] in {"completed", "error"}:
            break
        time.sleep(0.02)
    assert run["state"] == "completed" and run["total"] == run["counts"]["accepted"] == 1
    assert run["config"]["pipeline"]["rollouts"] == saved["settings"]["pipeline"]["rollouts"]
    path = API + "/runs/best"
    detail = client.get(path + "/jobs/1").raise_for_status().json()
    _check_winner(detail)
    (line,) = client.get(path + "/export/sft").raise_for_status().text.splitlines()
    assert json.loads(line)["messages"][-1]["content"] == WINNER + "\n3"
    assert "rollout" not in line and "private-" not in line
    events = checked(client.get(path + "/events?stage=score_rollout"))["items"]
    assert [e["attempt"] for e in reversed(events)] == [1, 2, 3]
    source = preview(client, run="best")
    source["draft"] = {key: saved[key] for key in source["draft"]}
    view = post(client, "/debug/inspect", dict(source, node="judge_solution"))
    assert view["source"] == "checkpoint" and view["ready"]
    assert view["input"]["explanation"] == WINNER
    assert [r.operation for r in model.calls] == OPERATIONS
    # A new single-pass draft can still compare with a ranked historical run.
    source["draft"]["settings"]["pipeline"].pop("rollouts")
    task = post(client, "/trials", source, 202)
    compared = finished(client, task["id"])["result"]
    assert compared["source"] == "checkpoint"
    _check_winner(compared["before"])
    assert "rollout_ranges" not in compared["after"]
    assert [r.operation for r in model.calls] == OPERATIONS + ["solve", "judge_solution"]
