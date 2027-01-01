"""Rollout settings are part of the recipe, separate from the task manifest."""

import json
import sqlite3
from contextlib import closing

import pytest
from pydantic import ValidationError

from vlm_curator.config import PipelineSettings, RolloutSettings
from vlm_curator.datasets import create
from vlm_curator.monitor.controller import ConflictError
from vlm_curator.monitor.recipes import Draft, activate, describe, publish, validated
from vlm_curator.optimizer.registry import Registry
from vlm_curator.pipeline.manifest import digest
from vlm_curator.pipeline.store import initialize
from vlm_curator.workflow import default_workflow


def _draft(ds):
    view = describe(ds)
    return Draft(**{key: view[key] for key in Draft.model_fields})


def _settings():
    return {
        "input": "solve",
        "output": "solve",
        "count": 3,
        "min_score": 75.5,
        "rubrics": [
            {"kind": "answer", "weight": 3},
            {"kind": "judge", "weight": 2, "prompt": "Check units."},
            {"kind": "length", "weight": 1, "min_chars": 20, "max_chars": 150},
        ],
    }


def _segment(start, end):
    return dict(input=start, output=end, count=1, rubrics=[dict(kind="judge", prompt="Check.")])


@pytest.mark.parametrize(
    "fields",
    [
        {"input": ""},
        {"input": True},
        {"output": " "},
        {"output": ["solve"]},
        {"count": 0},
        {"count": 65},
        {"count": True},
        {"min_score": -1},
        {"min_score": 101},
        {"min_score": float("nan")},
        {"rubrics": []},
        {"rubrics": [{"kind": "answer"}] * 9},
        {"rubrics": [{"kind": "judge"}]},
        {"rubrics": [{"kind": "judge", "prompt": " "}]},
        {"rubrics": [{"kind": "judge", "prompt": "a" * 4001}]},
        {"rubrics": [{"kind": "judge", "prompt": "a", "max_chars": 50}]},
        {"rubrics": [{"kind": "answer", "prompt": "PRIVATE"}]},
        {"rubrics": [{"kind": "answer", "weight": 0}]},
        {"rubrics": [{"kind": "answer", "weight": 101}]},
        {"rubrics": [{"kind": "answer", "weight": True}]},
        {"rubrics": [{"kind": "length"}]},
        {"rubrics": [{"kind": "length", "min_chars": -1}]},
        {"rubrics": [{"kind": "length", "min_chars": 50, "max_chars": 30}]},
        {"rubrics": [{"kind": "code", "script": "PRIVATE"}]},
        {"rubrics": [{"kind": "answer", "base_url": "PRIVATE"}]},
        {"extra": "PRIVATE"},
    ],
)
def test_rollout_settings_reject_invalid_rules(fields):
    with pytest.raises(ValidationError) as error:
        RolloutSettings.model_validate(_settings() | fields)
    assert "PRIVATE" not in str(error.value)


@pytest.mark.parametrize(
    "spans",
    [
        [("loading", "solve")],
        [("solve", "exporting")],
        [("missing", "solve")],
        [("solve", "caption")],
        [("judge_solution", "check-solve")],
        [("solve", "check-solve"), ("check-solve", "judge_solution")],
        [("check-solve", "check-solve"), ("solve", "judge_solution")],
        [("solve", "solve"), ("solve", "solve")],
        [("solve", "solve"), ("judge_solution", "judge_solution"), ("check-solve", "check-solve")],
    ],
)
def test_invalid_inclusive_segments(spans):
    with pytest.raises(ValidationError):
        PipelineSettings(rollouts=[_segment(*span) for span in spans])


def test_two_disjoint_segments_follow_connections_not_list_or_screen_order(tmp_path):
    ds = create(tmp_path / "sft")
    edit = _draft(ds)
    pipeline = edit.settings["pipeline"]
    graph = default_workflow(ds.config().pipeline).only("solve")
    graph.nodes.reverse()
    pipeline["workflow"] = graph.model_dump(mode="json")
    pipeline["rollouts"] = [_segment("check-solve", "judge_solution"), _settings()]
    first, second = validated(ds, edit)[0].pipeline.rollouts
    assert first.min_score == 0 and first.rubrics[0].weight == 1
    assert second.input == second.output == "solve"
    pipeline["rollouts"][0]["input"] = "solve"
    with pytest.raises(ConflictError, match="같은 노드"):
        validated(ds, edit)
    pipeline["rollouts"][0] = _segment("caption", "caption")
    with pytest.raises(ConflictError, match="경로"):
        validated(ds, edit)
    pipeline["rollouts"][0]["rubrics"].append({"kind": "judge", "api_key_env": "PRIVATE"})
    with pytest.raises(ConflictError, match="롤아웃") as error:
        publish(ds, edit, "broken")
    assert "PRIVATE" not in str(error.value)


@pytest.mark.parametrize("kind, task", [("sft", "solve"), ("caption", "caption")])
def test_rubrics_depend_on_the_selected_output_and_dataset_task(tmp_path, kind, task):
    ds = create(tmp_path / kind, kind=kind)
    edit = _draft(ds)
    graph = default_workflow(ds.config().pipeline).model_dump(mode="json")
    node = "rewrite-1"
    graph["nodes"].append(dict(id=node, op="rewrite", prompt="Clarify.", x=0, y=0))
    edge = next(e for e in graph["edges"] if e["source"] == task)
    graph["edges"].append(dict(source=node, target=edge["target"]))
    edge["target"] = node
    settings = edit.settings["pipeline"]
    settings["workflow"] = graph
    options = _settings() | {"input": task, "output": node}
    settings["rollouts"] = [options]
    if kind == "caption":
        with pytest.raises(ConflictError, match="정답"):
            validated(ds, edit)
    else:
        validated(ds, edit)
    options["rubrics"].pop(0)
    validated(ds, edit)
    options["output"] = "judge_caption" if kind == "caption" else "judge_solution"
    with pytest.raises(ConflictError, match="길이"):
        validated(ds, edit)
    options["rubrics"].pop()
    validated(ds, edit)
    options.update(output=f"check-{task}", rubrics=[dict(kind="answer")])
    with pytest.raises(ConflictError, match="정답"):
        validated(ds, edit)


def test_toml_import_preserves_only_segments_on_the_enabled_path(tmp_path):
    source = create(tmp_path / "source")
    with source.config_path.open("a") as file:
        file.write("""
[[pipeline.rollouts]]
input = "solve"
output = "solve"
count = 64
[[pipeline.rollouts.rubrics]]
kind = "answer"

[[pipeline.rollouts]]
input = "check-solve"
output = "judge_solution"
count = 2
rubrics = [{kind = "judge", prompt = "Verify the decision."}]
""")
    both = source.config().pipeline.rollouts
    assert [item.input for item in both] == ["solve", "check-solve"]
    target = create(tmp_path / "copy", kind="sft", config=source.config_path)
    assert target.config().pipeline.rollouts == both
    captions = create(tmp_path / "caption", kind="caption", config=source.config_path)
    assert not captions.config().pipeline.rollouts


def test_save_activate_and_restore_snapshot_without_rollouts(tmp_path):
    ds = create(tmp_path / "ds")
    old = _draft(ds)
    assert "rollouts" not in old.settings["pipeline"]
    old.settings["pipeline"]["rollouts"] = []
    assert publish(ds, old, "old")["revision"] == old.revision
    new = _draft(ds)
    new.settings["pipeline"]["rollouts"] = [_settings()]
    saved = publish(ds, new, "rank")
    assert saved["revision"] != old.revision
    assert saved["settings"]["pipeline"]["rollouts"] == [_settings()]
    assert activate(ds, "rank", "base")["settings"] == saved["settings"]
    with ds.config_path.open("a") as file:
        file.write("""
[[pipeline.rollouts]]
input = "solve"
output = "solve"
count = 2
rubrics = [{kind = "length", min_chars = 0}]
""")
    assert Registry(ds).load("base")[0].pipeline.rollouts[0].count == 2
    assert Registry(ds).load()[0].pipeline.rollouts[0].count == 3
    restored = activate(ds, "old", "rank")
    assert restored["revision"] == old.revision
    assert "rollouts" not in restored["settings"]["pipeline"]


def test_checkpoint_pins_rollout_parameters_without_changing_job_identity(tmp_path):
    ds = create(tmp_path / "ds", kind="sft")
    manifest = ds.manifest("train")
    sample = dict(sample_id="1", question="Q", gold_answer="A", images=["https://example.org/a"])
    manifest.write_text(json.dumps(sample) + "\n")
    config, prompts = Registry(ds).load()
    with closing(sqlite3.connect("")) as db:
        old = initialize(db, manifest, ds.data, config, prompts, None, False)
        assert "rollouts" not in old["config"]["pipeline"]
        assert old["recipe_sha256"] == digest(
            {"format": 2, "config": old["config"], "templates": prompts.templates}
        )
    config.pipeline.rollouts = [RolloutSettings.model_validate(_settings())]
    with closing(sqlite3.connect("")) as db:
        new = initialize(db, manifest, ds.data, config, prompts, None, False)
        assert new["input_sha256"] == old["input_sha256"]
        assert new["jobs"] == old["jobs"] == {"sft": 1}
        assert new["config"]["pipeline"]["rollouts"] == [_settings()]
        assert new["recipe_sha256"] != old["recipe_sha256"]
        assert initialize(db, manifest, ds.data, config, prompts, None, True) == new
        config.pipeline.rollouts[0].rubrics[1].prompt = "Check distances."
        with pytest.raises(ValueError, match="recipe changed"):
            initialize(db, manifest, ds.data, config, prompts, None, True)
