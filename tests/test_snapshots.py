"""CLI, web and optimizer share one effective recipe snapshot."""

import json

import pytest

from vlm_curator.cli import main
from vlm_curator.datasets import create
from vlm_curator.models import Sample
from vlm_curator.monitor.controller import ConflictError
from vlm_curator.monitor.recipes import Draft, describe, publish
from vlm_curator.pipeline.manifest import digest, job_for_sample
from vlm_curator.recipes.snapshots import editable_settings, frozen_settings, revision
from vlm_curator.recipes.versions import Registry
from vlm_curator.workflow import default_workflow, resolve_workflow


def seeded(ds):
    ds.config_path.write_text(
        ds.config_path.read_text().replace("profile_seed = 0", "profile_seed = 17")
        + """
[[pipeline.profiles]]
name = "english"
language = "en"
sft_length = "short"

[[pipeline.profiles]]
name = "korean"
language = "ko"
sft_length = "long"
"""
    )


def test_cli_snapshot_tracks_working_copy_even_when_other_version_active(tmp_path, capsys):
    ds = create(tmp_path / "sft")
    seeded(ds)
    root = str(ds.root)

    def cli(action, *options):
        assert main(["dataset", action, root, *options]) == 0
        return json.loads(capsys.readouterr().out)

    original = cli("show", "--templates")
    result = cli("snapshot", "--name", "first", "--note", "Quick comparison")
    assert result == dict(
        version="first", active="base", parent="base", revision=original["revision"]
    )
    assert Registry(ds).metadata("first")["note"] == "Quick comparison"
    assert cli("activate", "first")["active"] == "first"
    with (ds.prompts / "solve.txt").open("a") as stream:
        stream.write("\nDouble-check the explanation.\n")
    ds.config_path.write_text(
        ds.config_path.read_text().replace("profile_seed = 17", "profile_seed = 8")
    )
    assert cli("show", "--templates")["templates"] == original["templates"]
    second = cli("snapshot", "--name", "second")
    assert second["parent"] == "base" and second["active"] == "first"
    assert second["revision"] != original["revision"]
    assert cli("show", "--version", "second")["settings"]["pipeline"]["profile_seed"] == 8
    clone = cli("snapshot", "--version", "first", "--name", "copy")
    assert clone["revision"] == original["revision"]
    assert clone["parent"] == "first" and clone["active"] == "first"
    assert main(["dataset", "snapshot", root, "--name", "first"]) == 2
    assert "already exists" in capsys.readouterr().err
    assert main(["dataset", "snapshot", root, "--name", "bad", "--note", "n" * 501]) == 2
    assert "500" in capsys.readouterr().err


def test_seed_only_change_invalidates_web_edits_but_keeps_saved_language_assignment(tmp_path):
    ds = create(tmp_path / "sft")
    seeded(ds)
    reg = Registry(ds)
    before = describe(ds)
    draft = Draft(**{field: before[field] for field in Draft.model_fields})
    publish(ds, draft, "v1")
    sample = Sample(sample_id="test", images=["a.png"], question="Q", gold_answer="3")
    assignment = job_for_sample(sample, ["image"], reg.load("base")[0].pipeline)
    ds.config_path.write_text(
        ds.config_path.read_text().replace("profile_seed = 17", "profile_seed = 4")
    )
    assert describe(ds)["revision"] != before["revision"]
    with pytest.raises(ConflictError, match="변경"):
        publish(ds, draft, "stale")
    reg.activate("v1")
    config, prompts = reg.load()
    assert config.pipeline.profile_seed == 17
    assert job_for_sample(sample, ["image"], config.pipeline) == assignment
    assert revision(config, prompts) == before["revision"]
    assert reg.metadata("v1")["settings"]["pipeline"]["profile_seed"] == 17
    assert "profile_seed" not in editable_settings(config)["pipeline"]


def test_pin_conditioning_kind_graph_and_models_but_refresh_runtime(tmp_path, monkeypatch):
    ds = create(tmp_path / "caption", kind="caption")
    reg = Registry(ds)
    config, prompts = reg.load()
    graph = default_workflow(config.pipeline)
    reg.publish("v1", prompts, {}, config=config)
    data = reg.metadata("v1")["settings"]
    assert data["pipeline"]["workflow"] == graph.model_dump(mode="json", exclude_none=True)
    assert "base_url" not in data["teacher"] and "api_key_env" not in data["teacher"]
    assert "image_root" not in data["pipeline"] and "prompt_dir" not in data["pipeline"]
    assert "failure_limit" not in data["pipeline"]
    # An in-progress edit to the base recipe does not invalidate a named snapshot.
    ds.config_path.write_text(
        ds.config_path.read_text()
        .replace('"reference"', '"blind"')
        .replace('["dense", "comparative"]', '["short"]')
        .replace("failure_limit = 20", "failure_limit = 4")
        .replace("teacher-vlm", "new-teacher")
        .replace('response_format = "json_schema"', 'response_format = "prompt"')
        .replace("127.0.0.1:8000", "new-host:8181")
        .replace('api_key_env = ""', 'api_key_env = "VLM_KEY"')
        .replace("retries = 2", "retries = 1")
        .replace("timeout = 180.0", "timeout = 11.0")
    )
    # Simulate the next release changing the default graph.
    new_graph = default_workflow(ds.config().pipeline)
    assert new_graph != graph
    monkeypatch.setattr("vlm_curator.recipes.versions.default_workflow", lambda _: new_graph)
    loaded, templates = reg.load("v1")
    assert resolve_workflow(loaded.pipeline) == graph
    assert loaded.pipeline.conditioning == "reference"
    assert loaded.pipeline.captions == ["dense", "comparative"]
    assert loaded.pipeline.failure_limit == 4
    assert loaded.teacher.model == "teacher-vlm"
    assert loaded.teacher.response_format == "json_schema"
    assert loaded.teacher.base_url == "http://new-host:8181/v1"
    assert loaded.teacher.api_key_env == "VLM_KEY"
    assert loaded.teacher.retries == 1 and loaded.teacher.timeout == 11
    assert revision(loaded, templates) == reg.metadata("v1")["recipe_sha256"]
    assert "VLM_KEY" not in json.dumps(frozen_settings(loaded))
    ds.config_path.write_text(ds.config_path.read_text().replace('"openai"', '"designer"'))
    with pytest.raises(ValueError, match="backend"):
        reg.load("v1")


def test_legacy_editor_version_preserves_original_digest_and_can_be_upgraded(tmp_path):
    ds = create(tmp_path / "existing")
    seeded(ds)
    reg = Registry(ds)
    config, prompts = reg.load()
    path = reg.versions / "legacy"
    prompts.save(path, source=True)
    settings = editable_settings(config)
    settings["pipeline"]["workers"] = 4
    original = digest({"settings": settings, "templates": prompts.source_templates})
    manifest = dict(
        source="manual",
        settings=settings,
        recipe_sha256=original,
        prompt_sha256=digest(prompts.templates),
    )
    (path / "version.json").write_text(json.dumps(manifest))
    reg.activate("legacy")
    old, prompts = reg.load()
    assert old.pipeline.workers == 4
    reg.publish("frozen", prompts, {"parent": "legacy"}, config=old)
    ds.config_path.write_text(
        ds.config_path.read_text().replace("profile_seed = 17", "profile_seed = 4")
    )
    assert reg.load()[0].pipeline.profile_seed == 4
    assert reg.load("frozen")[0].pipeline.profile_seed == 17
    settings["pipeline"]["workers"] = 8
    (path / "version.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="snapshot changed"):
        reg.load("legacy")


@pytest.mark.parametrize("item", ["seed", "path", "connection", "task", "format", "workflow"])
def test_frozen_settings_cannot_pick_up_untrusted_runtime_overrides(tmp_path, item):
    ds = create(tmp_path / "sft")
    seeded(ds)
    reg = Registry(ds)
    config, prompts = reg.load()
    reg.publish("v1", prompts, {}, config=config)
    manifest = reg.metadata("v1")
    settings = manifest["settings"]
    if item == "seed":
        settings["pipeline"]["profile_seed"] = 12
    elif item == "path":
        settings["pipeline"]["image_root"] = "somewhere"
    elif item == "connection":
        settings["teacher"]["base_url"] = "http://other.invalid"
    elif item == "task":
        settings["pipeline"]["sft"] = False
    elif item == "format":
        manifest["snapshot_format"] = 99
    else:
        del settings["pipeline"]["workflow"]
    (reg.versions / "v1" / "version.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        reg.activate("v1")
    assert reg.active == "base"


def test_cli_snapshot_and_check_require_final_review_in_production(tmp_path, capsys):
    ds = create(tmp_path / "pipeline")
    root = str(ds.root)
    config = ds.config_path.read_text().replace(
        "[pipeline]", '[pipeline]\nsteps = ["solve", "judge_solution", "rewrite"]'
    )
    ds.config_path.write_text(config)
    for args in (["check", root], ["snapshot", root, "--name", "v1"]):
        assert main(["dataset", *args]) == 2
        assert "judge_solution" in capsys.readouterr().err
    assert Registry(ds).list()["versions"] == ["base"]
    ds.config_path.write_text(config.replace('"production"', '"experiment"'))
    assert main(["dataset", "snapshot", root, "--name", "trial"]) == 0
    ds.config_path.write_text(config)
    registry = Registry(ds)
    loaded, _ = registry.load("trial")
    assert loaded.pipeline.quality_mode == "experiment"
    assert registry.metadata("trial")["settings"]["pipeline"]["quality_mode"] == "experiment"
    view = describe(ds, "trial")
    draft = Draft(**{field: view[field] for field in Draft.model_fields})
    draft.settings["pipeline"]["quality_mode"] = "production"
    with pytest.raises(ConflictError):
        publish(ds, draft, "promoted")
