"""Workflow validation, version persistence and checkpoint compatibility."""

import json
import sqlite3
from contextlib import closing
from itertools import pairwise

import pytest
from pydantic import ValidationError

from vlm_curator.config import Config, PipelineSettings
from vlm_curator.datasets import create
from vlm_curator.datasets.scaffold import pipeline_toml
from vlm_curator.monitor.controller import ConflictError
from vlm_curator.monitor.recipes import Draft, describe, publish
from vlm_curator.optimizer.registry import Registry, apply_settings, editable_settings, revision
from vlm_curator.pipeline.store import initialize
from vlm_curator.workflow import Workflow, default_workflow, resolve_workflow


def _chain(*ids):
    """An executable path whose node list, wire list and coordinates are in reverse order."""
    ids = ("loading", *ids, "exporting")
    nodes = []
    for i, name in enumerate(reversed(ids)):
        node = {"id": name, "op": name, "x": i * 200, "y": -i}
        if name.startswith(("rewrite-", "review-")):
            node.update(op=name.split("-")[0], prompt="Check visual details.")
        nodes.append(node)
    edges = [{"source": a, "target": b} for a, b in pairwise(ids)]
    return {"nodes": nodes, "edges": edges[::-1]}


def _order(workflow):
    return {key: [n.id for n in path] for key, path in workflow.paths().items()}


def test_default_workflow_uses_one_task_and_reference_conditioning():
    settings = PipelineSettings()
    assert _order(resolve_workflow(settings)) == {
        "solve": ["solve", "check-solve", "judge_solution"],
    }
    assert _order(resolve_workflow(PipelineSettings(sft=False))) == {
        "caption": ["caption", "check-caption", "judge_caption"],
    }
    assert settings.workflow is None
    assert _order(default_workflow(PipelineSettings(sft=False, conditioning="reference"))) == {
        "caption": ["caption", "check-caption", "judge_caption", "judge_conditions"]
    }
    with pytest.raises(ValidationError, match="separate"):
        PipelineSettings(sft=True, captions=["dense"])


def test_paths_follow_edges_and_support_multiple_custom_nodes():
    ids = ["solve", "rewrite-1", "review-5", "judge_solution", "check-solve", "rewrite-8"]
    data = _chain(*ids)
    data["nodes"][1]["model"] = {"model": "expert", "effort": "high"}
    settings = PipelineSettings(backend="codex", workflow=data)
    assert _order(resolve_workflow(settings)) == {"solve": ids}
    assert settings.workflow.paths()["solve"][-1].model.model == "expert"
    assert _order(Workflow.model_validate(_chain("caption"))) == {"caption": ["caption"]}


@pytest.mark.parametrize(
    "ids",
    [
        ("solve", "caption"),
        ("solve", "check-caption"),
        ("caption", "judge_solution"),
        ("solve", "judge_conditions"),
        ("check-solve", "solve"),
        ("review-1",),
        ("solve", "review-1", "review-1"),
        ("caption", "rewrite-0"),
        ("solve", "review-../x"),
        ("solve", "unsupported"),
        ("solve", *[f"review-{i}" for i in range(1, 31)]),
    ],
)
def test_invalid_operations_and_identities(ids):
    with pytest.raises(ValidationError):
        Workflow.model_validate(_chain(*ids))


@pytest.mark.parametrize(
    "edit",
    [
        lambda n, e: e.pop(0),  # No path to export
        lambda n, e: e.pop(-1),  # Missing input
        lambda n, e: e.append(e[0]),  # Duplicate wire
        lambda n, e: e.append(e[-1]),
        lambda n, e: e[0].update(target="missing"),
        lambda n, e: e[0].update(target="solve"),  # Loop
        lambda n, e: e[0].update(target="loading"),
        lambda n, e: e[0].update(source="exporting"),
        lambda n, e: e[1].update(target="exporting"),  # Disconnected review
        lambda n, e: n.insert(1, dict(n[1], id="review-2")),  # Orphan
        lambda n, e: n[0].update(id="out"),
        lambda n, e: n[2].update(prompt="Unexpected"),
        lambda n, e: n[2].update(op="caption"),
        lambda n, e: n[1].update(prompt=" "),
        lambda n, e: n[1].update(prompt="x" * 16_001),
        lambda n, e: n[1].update(y=float("inf")),
        lambda n, e: n[1].update(x=100_001),
        lambda n, e: n[1].update(base_url="PRIVATE"),
    ],
)
def test_invalid_wiring_or_parameters(edit):
    data = _chain("solve", "review-1")
    edit(data["nodes"], data["edges"])
    with pytest.raises(ValidationError):
        Workflow.model_validate(data)


@pytest.mark.parametrize("target", ["review-1", "exporting"])
def test_mixed_branches_are_forbidden_even_without_shared_nodes(target):
    data = _chain("solve", "review-1")
    data["nodes"].append(dict(id="caption", op="caption", x=80, y=90))
    data["edges"].extend(
        [{"source": "loading", "target": "caption"}, {"source": "caption", "target": target}]
    )
    with pytest.raises(ValidationError):
        Workflow.model_validate(data)


@pytest.mark.parametrize(
    "options, ids",
    [
        ({"sft": False}, ["solve"]),
        ({"captions": []}, ["caption"]),
        ({"sft": False, "conditioning": "blind"}, ["caption", "judge_conditions"]),
    ],
)
def test_task_restrictions_also_apply_to_saved_graphs(options, ids):
    with pytest.raises(ValidationError):
        PipelineSettings(**options, workflow=_chain(*ids))


@pytest.mark.parametrize(
    "model",
    [
        {"model": "PRIVATE", "effort": "high"},
        {"model": "other", "temperature": 0.5, "max_tokens": 123, "api_key_env": "PRIVATE"},
        {"model": "other", "temperature": 0.5, "max_tokens": 123, "base_url": "http://PRIVATE"},
    ],
)
def test_editor_rejects_custom_node_model_of_wrong_backend_or_transport(tmp_path, model):
    ds = create(tmp_path / "dataset")
    view = describe(ds)
    draft = Draft(**{k: view[k] for k in Draft.model_fields})
    graph = _chain("solve", "review-1")
    graph["nodes"][1]["model"] = model
    draft.settings["pipeline"]["workflow"] = graph
    with pytest.raises(ConflictError) as exc:
        publish(ds, draft, "bad")
    assert "PRIVATE" not in str(exc.value)
    assert Registry(ds).list()["versions"] == ["base"]


def test_workflows_are_versioned_per_dataset_and_detect_tampering(tmp_path):
    ds = create(tmp_path / "first", kind="caption")
    other = create(tmp_path / "second")
    registry = Registry(ds)
    config, prompts = registry.load()
    settings = editable_settings(config)
    assert "workflow" not in settings["pipeline"]
    original = revision(config, prompts)
    registry.publish("legacy", prompts, {}, config=config)
    graph = _chain("caption", "rewrite-1", "judge_conditions", "judge_caption")
    graph["nodes"][3]["model"] = {"model": "expert", "temperature": 0.2, "max_tokens": 500}
    settings["pipeline"]["workflow"] = graph
    modified = apply_settings(config, settings)
    registry.publish("custom", prompts, {"parent": "legacy"}, config=modified)
    registry.activate("custom")
    assert editable_settings(registry.load()[0]) == settings
    assert revision(*registry.load()) != original
    assert Registry(other).load()[0].pipeline.workflow is None

    # A new graph in the current TOML must not bleed into a pre-workflow version.
    ds.config_path.write_text(pipeline_toml(modified))
    registry.activate("legacy")
    assert registry.load()[0].pipeline.workflow is None
    assert revision(*registry.load()) == original
    assert registry.load("base")[0].pipeline.workflow == modified.pipeline.workflow

    meta = registry.metadata("custom")
    meta["settings"]["pipeline"]["workflow"]["nodes"][3]["prompt"] = "Unpublished change"
    (registry.versions / "custom/version.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="snapshot changed"):
        registry.activate("custom")
    assert registry.active == "legacy"


@pytest.mark.parametrize(
    "kind, task, other_kind, other_task",
    [("sft", "solve", "caption", "caption"), ("caption", "caption", "sft", "solve")],
)
def test_dataset_toml_graph_cannot_cross_task_types(tmp_path, kind, task, other_kind, other_task):
    src = create(tmp_path / "src", kind=kind)
    config = src.config()
    config.pipeline.workflow = default_workflow(config.pipeline)
    src.config_path.write_text(pipeline_toml(config))
    assert Config.load(src.config_path) == config
    ds = create(tmp_path / "target", kind=kind, config=src.config_path)
    scoped = ds.config().pipeline.workflow
    assert scoped == config.pipeline.workflow
    assert set(scoped.paths()) == {task}
    with pytest.raises(ValueError, match=f"no {other_task}"):
        create(tmp_path / "absent", kind=other_kind, config=ds.config_path)


def test_checkpoint_keeps_workflow_and_rejects_changed_connections(tmp_path):
    ds = create(tmp_path / "ds")
    manifest = ds.manifest("train")
    row = {
        "sample_id": "id",
        "images": ["https://example.org/1.png"],
        "question": "Q",
        "gold_answer": "A",
    }
    manifest.write_text(json.dumps(row) + "\n")
    config, prompts = Registry(ds).load()
    with closing(sqlite3.connect("")) as db:
        prior = initialize(db, manifest, ds.data, config, prompts, None, False)
        assert "workflow" not in prior["config"]["pipeline"]
        assert initialize(db, manifest, ds.data, config, prompts, None, True) == prior
    graph = _chain("solve", "review-1", "rewrite-2")
    config.pipeline.workflow = Workflow.model_validate(graph)
    with closing(sqlite3.connect("")) as db:
        meta = initialize(db, manifest, ds.data, config, prompts, None, False)
        assert meta["config"]["pipeline"]["workflow"] == graph
        assert initialize(db, manifest, ds.data, config, prompts, None, True) == meta
        graph["edges"] = _chain("solve", "rewrite-2", "review-1")["edges"]
        config.pipeline.workflow = Workflow.model_validate(graph)
        with pytest.raises(ValueError, match="recipe changed"):
            initialize(db, manifest, ds.data, config, prompts, None, True)
