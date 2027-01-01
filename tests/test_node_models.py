"""Per-operation selection shares transport settings and preserves old recipes."""

import json
import sqlite3
from contextlib import closing

import pytest

from vlm_curator import codex
from vlm_curator.backend import Request
from vlm_curator.datasets import create
from vlm_curator.monitor.controller import ConflictError
from vlm_curator.monitor.recipes import Draft, describe, publish, validated
from vlm_curator.optimizer.registry import Registry
from vlm_curator.pipeline import runner
from vlm_curator.pipeline.manifest import digest
from vlm_curator.pipeline.store import initialize
from vlm_curator.recipe import Caption


def _model(name):
    return {"model": name, "temperature": 0.25, "max_tokens": 123}


def _draft(ds):
    source = describe(ds)
    return Draft(**{key: source[key] for key in Draft.model_fields})


@pytest.fixture
def ds(tmp_path):
    return create(tmp_path / "test")


@pytest.mark.parametrize(
    "models",
    [
        {"propose": _model("invalid")},
        {"retry_solve": _model("invalid")},
        {"../PRIVATE": _model("invalid")},
        {"judge_caption": {"model": "partial"}},
        {"solve": {"model": "codex", "effort": "high"}},
        {"caption": _model("--PRIVATE")},
        {"solve": {**_model("x"), "max_tokens": False}},
        {"caption": {**_model("x"), "temperature": 4}},
        {"judge_solution": {**_model("x"), "base_url": "https://PRIVATE"}},
        {"judge_conditions": {**_model("x"), "api_key_env": "PRIVATE"}},
        {"solve": {**_model("x"), "prompt_dir": "/PRIVATE"}},
        {"solve": {**_model("x"), "image_root": "/PRIVATE"}},
    ],
)
def test_node_allowlist_and_complete_generation_parameters(ds, models):
    edit = _draft(ds)
    edit.settings["pipeline"]["node_models"] = models
    with pytest.raises(ConflictError, match="노드") as exc:
        publish(ds, edit, "unsafe")
    assert "PRIVATE" not in str(exc.value)
    assert not (Registry(ds).versions / "unsafe").exists()


def test_node_dispatch_uses_correct_role_and_closes_all_clients(ds, monkeypatch):
    edit = _draft(ds)
    operations = ("solve", "caption", "judge_solution", "judge_caption", "judge_conditions")
    overrides = {op: _model(f"{op}-vlm") for op in operations}
    edit.settings["pipeline"]["node_models"] = overrides
    original = edit.revision
    saved = publish(ds, edit, "specialists")
    assert saved["revision"] != original
    assert saved["settings"]["pipeline"]["node_models"] == overrides
    cfg, _ = Registry(ds).load("specialists")
    cfg.teacher.api_key_env = "TEACHER_KEY"
    cfg.judge.api_key_env = "JUDGE_KEY"
    closed = []

    class Client:
        def __init__(self, teacher, judge):
            self.roles = {"teacher": teacher, "judge": judge}

        def generate(self, request):
            return self.roles[request.role].model_dump()

        def close(self):
            closed.append(self)

    monkeypatch.setattr(runner, "OpenAIBackend", Client)
    with runner.open_backend(cfg) as client:
        for operation in operations:
            role = "judge" if operation.startswith("judge") else "teacher"
            call = Request(role, operation, "test", (), Caption)
            expected = getattr(cfg, role).model_dump() | overrides[operation]
            assert client.generate(call) == expected
            assert client.generate(call) == expected
        proposal = Request("teacher", "propose", "test", (), Caption)
        assert client.generate(proposal) == cfg.teacher.model_dump()
        assert not closed
    assert len(set(closed)) == len(operations) + 1
    assert cfg.teacher.model == "teacher-vlm" and cfg.judge.model == "judge-vlm"


def test_codex_node_fallback_and_profile_effort(tmp_path, monkeypatch):
    source = tmp_path / "codex.toml"
    source.write_text("""
[pipeline]
backend = "codex"
[pipeline.node_models.solve]
model = "solver"
effort = "high"
[teacher]
model = "author"
[judge]
model = "reviewer"
""")
    ds = create(tmp_path / "codex", config=source)
    edit = _draft(ds)
    edit.settings["pipeline"]["node_models"]["judge_caption"] = {
        "model": "critic",
        "effort": "low",
    }
    cfg, _ = validated(ds, edit)

    class Client:
        def __init__(self, teacher, judge):
            self.roles = {"teacher": teacher, "judge": judge}

        def generate(self, request):
            role = self.roles[request.role]
            return (role.model, request.reasoning_effort or role.effort)

    monkeypatch.setattr(codex, "CodexBackend", Client)
    with runner.open_backend(cfg) as client:
        solve = Request("teacher", "solve", "test", (), Caption)
        profile = Request("teacher", "solve", "test", (), Caption, reasoning_effort="xhigh")
        caption = Request("teacher", "caption", "test", (), Caption)
        judge = Request("judge", "judge_caption", "test", (), Caption)
        assert client.generate(solve) == ("solver", "high")
        assert client.generate(profile) == ("solver", "xhigh")
        assert client.generate(caption) == ("author", "medium")
        assert client.generate(judge) == ("critic", "low")
    edit.settings["pipeline"]["node_models"] = {"solve": _model("openai")}
    with pytest.raises(ConflictError, match="노드"):
        validated(ds, edit)


def test_empty_overrides_preserve_legacy_versions_and_checkpoint_digest(ds):
    edit = _draft(ds)
    assert "node_models" not in edit.settings["pipeline"]
    # Recreate a V1 file as written before node overrides existed. The HTTP
    # revision now also covers the pinned settings that V1 did not store.
    registry = Registry(ds)
    _, prompts = registry.load()
    previous = digest({"templates": edit.templates, "settings": edit.settings})
    folder = registry.versions / "old"
    prompts.save(folder, source=True)
    manifest = dict(
        settings=edit.settings,
        recipe_sha256=previous,
        prompt_sha256=digest(prompts.templates),
        source="manual",
    )
    (folder / "version.json").write_text(json.dumps(manifest))
    edit.settings["pipeline"]["node_models"] = {}
    assert publish(ds, edit, "new")["revision"] == edit.revision
    assert registry.metadata("old")["recipe_sha256"] == previous
    assert "node_models" not in registry.metadata("old")["settings"]["pipeline"]

    ds.config_path.write_text(
        ds.config_path.read_text()
        + '\n[pipeline.node_models.solve]\nmodel = "new"\ntemperature = 0.1\nmax_tokens = 123\n'
    )
    assert describe(ds, "old")["revision"] == edit.revision
    assert describe(ds, "new")["revision"] == edit.revision
    config, prompts = registry.load("old")
    assert config.pipeline.node_models == {}
    newer, _ = registry.load()
    assert newer.pipeline.node_models["solve"].model == "new"
    edit = _draft(ds)
    edit.settings["pipeline"].pop("node_models")
    assert validated(ds, edit)[0].pipeline.node_models == {}

    manifest = ds.manifest("train")
    row = {
        "sample_id": "id",
        "images": ["https://example.org/1.png"],
        "question": "Q",
        "gold_answer": "A",
    }
    manifest.write_text(json.dumps(row) + "\n")
    with closing(sqlite3.connect("")) as db:
        meta = initialize(db, manifest, ds.data, config, prompts, None, False)
        assert "node_models" not in meta["config"]["pipeline"]
        assert initialize(db, manifest, ds.data, config, prompts, None, True) == meta
        with pytest.raises(ValueError, match="recipe changed"):
            initialize(db, manifest, ds.data, newer, prompts, None, True)
    with closing(sqlite3.connect("")) as db:
        changed = initialize(db, manifest, ds.data, newer, prompts, None, False)
        assert changed["config"]["pipeline"]["node_models"]["solve"]["model"] == "new"
        assert changed["recipe_sha256"] != meta["recipe_sha256"]
