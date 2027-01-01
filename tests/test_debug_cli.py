"""CLI node debugging reuses private inputs without a running monitor or training exports."""

import json
import sqlite3
from contextlib import closing, nullcontext
from unittest.mock import Mock

import pytest
from test_debug_runtime import Script
from test_workflow_runner import CAPTION, COVERAGE, REVIEW, ROW, SOLUTION

from vlm_curator.backend import BackendError
from vlm_curator.cli import main
from vlm_curator.datasets import create
from vlm_curator.datasets.workspace import select_profile
from vlm_curator.pipeline import runner
from vlm_curator.recipe import Prompts
from vlm_curator.recipes.versions import Registry


@pytest.fixture
def ds(tmp_path):
    dataset = create(tmp_path / "ds")
    row = ROW | {"images": ["https://example.com/image.png?PRIVATE_TOKEN"]}
    dataset.manifest("train").write_text(json.dumps(row) + "\n", encoding="utf-8")
    return dataset


@pytest.fixture
def run_debug(monkeypatch, capsys):
    def run(ds, *args, results=(), sample="sample", code=0):
        model = Script(*results)
        factory = Mock(return_value=nullcontext(model))
        monkeypatch.setattr(runner, "open_backend", factory)
        actual = main(["debug", str(ds.root), "--sample", sample, *args])
        output = capsys.readouterr()
        assert actual == code, output
        assert "PRIVATE_" not in output.out + output.err
        if not results:
            factory.assert_not_called()
        if code == 2:
            assert output.err and not output.out
            return output.err
        assert not output.err
        response = json.loads(output.out)
        assert "prompt" not in output.out and "evidence" not in output.out
        assert response["calls"] == len(model.calls) == len(results)
        assert response["elapsed_ms"] >= 0
        return response, model.calls

    return run


def test_four_modes_and_private_cache(ds, run_debug):
    judge = ("--mode", "node", "--node", "judge_solution")
    run_debug(ds, *judge, code=2)
    prefix, calls = run_debug(ds, "--mode", "to", "--node", "check-solve", results=[SOLUTION])
    assert prefix["source"] is None and prefix["status"] == "completed"
    assert [s["id"] for s in prefix["steps"]] == ["solve", "check-solve"]
    assert "PRIVATE_HINT" in calls[0].prompt

    local, _ = run_debug(ds, "--mode", "node", "--node", "check-solve")
    assert local["source"] == "cache" and local["after"]["output"] == {"passed": True}
    assert local["before"]["input"]["answer"] == "2"

    suffix, calls = run_debug(ds, "--mode", "from", "--node", "check-solve", results=[REVIEW])
    assert suffix["status"] == "accepted"
    assert [s["id"] for s in suffix["steps"]] == ["check-solve", "judge_solution"]
    assert "Two red circles" in calls[0].prompt

    full, _ = run_debug(ds, results=[SOLUTION, REVIEW | {"reason": "PRIVATE_COMMENT"}])
    assert full["node"] == "solve" and full["status"] == "accepted"
    assert full["before"]["output"] == full["after"]["output"]
    cache = ds.runs / ".debug" / "latest.json"
    assert cache.stat().st_mode & 0o777 == 0o600
    assert [p.name for p in ds.runs.iterdir()] == [".debug"]
    data = cache.read_text()
    for value in ("PRIVATE_", "prompt", "gold_answer", ROW["question"], "https://"):
        assert value not in data


def test_pin_keeps_comparison_across_edits_and_failures(ds, run_debug):
    judge = ("--mode", "node", "--node", "judge_solution")
    run_debug(ds, results=[SOLUTION, REVIEW])
    latest = ds.runs / ".debug" / "latest.json"
    saved = latest.read_bytes()
    with (ds.prompts / "judge_solution.txt").open("a") as prompt:
        prompt.write("\nAdditional instruction.")
    change = REVIEW | {"visual": False}
    single, calls = run_debug(ds, *judge, "--pin", results=[change])
    assert single["before"]["output"]["visual"] and not single["after"]["output"]["visual"]
    assert "Additional instruction." in calls[0].prompt
    assert single["status"] == "rejected" and single["pinned"]
    assert latest.read_bytes() == saved
    with (ds.prompts / "solve.txt").open("a") as prompt:
        prompt.write("\nUpstream edit.")
    run_debug(ds, *judge, code=2)
    pinned, _ = run_debug(ds, *judge, "--pin", results=[REVIEW])
    assert pinned["before"] == single["before"]
    failure, _ = run_debug(ds, *judge, "--pin", results=[BackendError("PRIVATE_LOG")], code=1)
    assert failure["status"] == "failed" and failure["after"]["error"]
    assert latest.read_bytes() == saved


def test_cache_replaced_on_other_sample_and_invalidated_by_edit(ds, run_debug):
    judge = ("--mode", "node", "--node", "judge_solution", "--pin")
    other = ROW | {"sample_id": "other"}
    with ds.manifest("train").open("a") as manifest:
        manifest.write(json.dumps(other) + "\n")
    run_debug(ds, results=[SOLUTION, REVIEW])
    run_debug(ds, *judge, sample="other", code=2)
    run_debug(ds, sample="other", results=[SOLUTION, REVIEW])
    run_debug(ds, *judge, code=2)
    other["hints"] = ["PRIVATE_CHANGED"]
    ds.manifest("train").write_text(json.dumps(other))
    run_debug(ds, *judge, sample="other", code=2)


def test_new_pinned_node_establishes_baseline_and_corrupt_cache_stays_cold(ds, run_debug):
    run_debug(ds, "--mode", "to", "--node", "check-solve", results=[SOLUTION])
    args = ("--mode", "node", "--node", "judge_solution", "--pin")
    first, _ = run_debug(ds, *args, results=[REVIEW])
    assert first["before"] is None
    later, _ = run_debug(ds, *args, results=[REVIEW])
    assert later["before"]["output"] == first["after"]["output"]
    latest = ds.runs / ".debug" / "latest.json"
    latest.write_bytes(b"corrupt")
    run_debug(ds, *args, code=2)
    run_debug(ds, results=[SOLUTION, REVIEW])
    assert json.loads(latest.read_bytes())["version"] == 1


def test_cache_symlink_refused_before_model_call(ds, run_debug, tmp_path):
    target = tmp_path / "other"
    target.mkdir()
    (ds.runs / ".debug").symlink_to(target, target_is_directory=True)
    run_debug(ds, code=2)
    assert not list(target.iterdir())


def profiles(ds):
    with ds.config_path.open("a") as pipeline:
        pipeline.write(
            '\n[[pipeline.profiles]]\nname="long"\nlanguage="en"\nreasoning_effort="high"\n'
            '[[pipeline.profiles]]\nname="short"\nlanguage="en"\nreasoning_effort="low"\n'
        )


@pytest.mark.parametrize("profile", [None, "long", "short"])
def test_saved_run_baseline_is_read_only(ds, run_debug, profile):
    path = ds.runs / "pilot"
    if profile:
        profiles(ds)
    config = ds.config()
    select_profile(config, profile)
    runner.run(config, ds.manifest("train"), path, backend=Script(SOLUTION, REVIEW))
    before = {p.name: p.read_bytes() for p in path.iterdir() if p.is_file()}
    ds.manifest("train").write_text("")
    args = ("--run", "pilot", "--mode", "node", "--node", "judge_solution", "--pin")
    result, calls = run_debug(ds, *args, results=[REVIEW])
    assert result["source"] == "checkpoint"
    assert result["profile"] == profile
    assert result["before"]["output"] == result["after"]["output"]
    assert calls[0].operation == "judge_solution"
    for name, content in before.items():
        assert (path / name).read_bytes() == content


def test_legacy_checkpoint_requires_one_match_by_sample_id(ds, run_debug):
    path = ds.runs / "legacy"
    runner.run(ds.config(), ds.manifest("train"), path, backend=Script(SOLUTION, REVIEW))
    args = ("--run", "legacy", "--mode", "node", "--node", "check-solve")
    with closing(sqlite3.connect(path / "state.sqlite3")) as db:
        # Older checkpoints stored the sample ID only inside each job payload.
        with db:
            db.execute("ALTER TABLE jobs RENAME TO originals")
            db.execute("CREATE TABLE jobs AS SELECT id,payload,result FROM originals")
        result, _ = run_debug(ds, *args)
        assert result["source"] == "checkpoint"
        with db:
            db.execute("INSERT INTO jobs SELECT id+1,payload,result FROM originals")
        assert "exactly one job" in run_debug(ds, *args, code=2)


def test_version_and_condition_review_for_captions(tmp_path, run_debug):
    ds = create(tmp_path / "caption", kind="caption")
    ds.manifest("train").write_text(json.dumps(ROW))
    registry = Registry(ds)
    config, prompts = registry.load()
    registry.publish("v1", prompts, {}, config=config)
    registry.activate("v1")
    with (ds.prompts / "caption.txt").open("a") as prompt:
        prompt.write("\nLocal edit.")
    all_steps, calls = run_debug(ds, results=[CAPTION, REVIEW, COVERAGE])
    assert all_steps["version"] == "v1" and "Local edit." not in calls[0].prompt
    assert "PRIVATE_CONDITION" in calls[0].prompt
    condition, _ = run_debug(ds, "--mode", "node", "--node", "judge_conditions", results=[COVERAGE])
    assert condition["before"]["output"] == condition["after"]["output"]
    assert "PRIVATE_REPORT" not in (ds.runs / ".debug" / "latest.json").read_text()
    _, calls = run_debug(
        ds, "--version", "base", "--mode", "node", "--node", "caption", results=[CAPTION]
    )
    assert "Local edit." in calls[0].prompt


def test_selected_version_drives_train_job_and_pin_checks_profile_and_source(ds, run_debug):
    registry = Registry(ds)
    config = ds.config()
    config.pipeline.conditioning = "blind"
    registry.publish("blind", Prompts(conditioning="blind"), {}, config=config)
    registry.activate("blind")
    review = {key: REVIEW[key] for key in ("visual", "logic", "coverage", "reason")}
    _, calls = run_debug(ds, results=[SOLUTION, review])
    assert "PRIVATE_HINT" not in calls[0].prompt
    judge = ("--mode", "node", "--node", "judge_solution", "--pin")
    manifest = ds.manifest("train")
    manifest.write_text(manifest.read_text().replace("PRIVATE_HINT", "PRIVATE_EDIT"))
    run_debug(ds, *judge, code=2)
    profiles(ds)
    result, calls = run_debug(
        ds, "--version", "base", "--profile", "long", results=[SOLUTION, REVIEW]
    )
    assert result["profile"] == "long" and calls[0].reasoning_effort == "high"
    assert "PRIVATE_EDIT" in calls[0].prompt
    run_debug(ds, *judge, "--version", "base", "--profile", "short", code=2)


@pytest.mark.parametrize(
    "args",
    [
        ("--mode", "node"),
        ("--pin",),
        ("--run", "../pilot"),
        ("--node", "fake"),
        ("--profile", "missing"),
        ("--version", "missing"),
    ],
)
def test_invalid_selection_does_not_invoke_models(ds, run_debug, args):
    run_debug(ds, *args, code=2)
