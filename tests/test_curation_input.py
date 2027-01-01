"""CLI and web share the same train shards, filtering, identity and version controls."""

import json
import sqlite3
from contextlib import closing

import pytest
from test_workflow_runner import REVIEW, ROW, SOLUTION, Script

from vlm_curator.cli import main
from vlm_curator.curation import engine, nemo
from vlm_curator.curation.settings import Curation
from vlm_curator.datasets import create
from vlm_curator.datasets.scaffold import pipeline_toml
from vlm_curator.debug_cli import _train
from vlm_curator.monitor.trials import choices
from vlm_curator.pipeline.runner import run, validate
from vlm_curator.recipes.versions import Registry


def write(path, *rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def setup(tmp_path):
    ds = create(tmp_path / "qa")
    cfg = ds.config()
    cfg.pipeline.workers = 1
    cfg.pipeline.curation = Curation(
        batch_size=2, min_input_chars=6, dedup_input="whitespace", shard_rows=1
    )
    ds.config_path.write_text(pipeline_toml(cfg))
    parts = ds.data / "train"
    parts.mkdir()
    a, b = "https://example.org/one.png", "https://example.org/two.png"
    first = ROW | {"images": [a, b], "question": "Count  circles?"}
    write(
        parts / "b.jsonl",
        first | {"sample_id": "second", "question": "Count\tcircles?"},
        first | {"sample_id": "reverse", "images": [b, a]},
    )
    write(parts / "a.jsonl", first, first | {"sample_id": "short", "question": "How?"})
    return ds


def test_shards_across_batches_identity_preview_and_resume(tmp_path, capsys):
    ds = setup(tmp_path)
    assert ds.check_splits()["train"] == 4
    assert main(["plan", str(ds.root)]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert (plan["rows"], plan["input_filtered"], plan["duplicates"], plan["samples"]) == (
        4,
        1,
        1,
        2,
    )
    assert plan["max_calls"] == 4 and plan["curation"]["batch_size"] == 2
    assert main(["plan", str(ds.root), "--limit", "3"]) == 0
    assert json.loads(capsys.readouterr().out)["samples"] == 1
    assert _train(ds, "reverse").images[0].endswith("/two.png")
    assert choices(ds, None, q="reverse")["items"][0]["sample_id"] == "reverse"
    backend = Script(SOLUTION, REVIEW, SOLUTION, REVIEW)
    source = ds.manifest("train")
    out = ds.runs / "pilot"
    info = run(ds.config(), source, out, backend=backend)
    assert info["curation"]["exported"] == 2
    rows = [json.loads(line) for line in (out / "sft.jsonl").read_text().splitlines()]
    assert [r["sample_id"] for r in rows] == ["sample", "reverse"]
    assert rows[0]["messages"][0]["content"][-1]["text"] == "Count  circles?"
    with closing(sqlite3.connect(out / "state.sqlite3")) as db:
        assert dict(db.execute("SELECT * FROM input_exclusions")) == {
            "short": "input_length",
            "second": "input_duplicate",
        }
    assert (
        run(ds.config(), source, out, resume=True, backend=backend)["curation"] == info["curation"]
    )
    assert len(backend.requests) == 4
    f = source / "a.jsonl"
    f.write_text(f.read_text().replace("How?", "Why?"))
    with pytest.raises(ValueError, match="Input or recipe changed"):
        run(ds.config(), source, out, resume=True, backend=backend)


def test_all_filtered_never_opens_provider(tmp_path, monkeypatch):
    ds = setup(tmp_path)
    cfg = ds.config()
    cfg.pipeline.curation = Curation(min_input_chars=200)
    monkeypatch.setattr(
        "vlm_curator.pipeline.runner.open_backend", lambda *_: pytest.fail("provider opened")
    )
    out = ds.runs / "empty"
    stats = run(cfg, ds.manifest("train"), out)
    assert stats["curation"]["input_filtered"] == 4
    assert stats["curation"]["exported"] == stats["usage"]["totals"]["calls"] == 0
    assert not (out / "sft.jsonl").read_bytes()


def test_shared_engine_sees_only_public_text(tmp_path, monkeypatch):
    ds = setup(tmp_path)
    config = ds.config()
    config.pipeline.curation.engine = "nemo"
    seen = []
    monkeypatch.setattr(nemo, "require", lambda: None)

    def process(texts, minimum, maximum, collapse):
        seen.append(texts)
        return [None if len(t) < minimum else engine.normalize(t) if collapse else t for t in texts]

    monkeypatch.setattr(nemo, "process", process)
    run(
        config,
        ds.manifest("train"),
        ds.runs / "test",
        backend=Script(SOLUTION, REVIEW, SOLUTION, REVIEW),
    )
    assert seen[:2] == [["Count  circles?", "How?"], ["Count\tcircles?", "Count  circles?"]]
    assert seen[2] == ["There are two red circles.\n2"] * 2
    assert "PRIVATE" not in str(seen)


def test_missing_nemo_fails_closed_even_for_caption_only(tmp_path, monkeypatch):
    ds = create(tmp_path / "caps", kind="caption")
    cfg = ds.config()
    cfg.pipeline.curation = Curation(engine="nemo", min_input_chars=200)
    write(ds.manifest("train"), ROW)

    def unavailable():
        raise ValueError("missing SDK")

    monkeypatch.setattr(nemo, "require", unavailable)
    with pytest.raises(ValueError, match="missing SDK"):
        validate(cfg, ds.manifest("train"))
    cfg.pipeline.curation.engine = "local"
    assert validate(cfg, ds.manifest("train"))["jobs"] == {"dense": 1}


def test_mixed_manifest_conflict_and_split_checks(tmp_path):
    ds = setup(tmp_path)
    source = ds.manifest("train")
    f = source / "b.jsonl"
    f.write_text(f.read_text().replace("PRIVATE_LABEL", "another"))
    with pytest.raises(ValueError, match="Conflicting labels"):
        validate(ds.config(), source)
    write(ds.manifest("dev"), ROW | {"sample_id": "dev"})
    with pytest.raises(ValueError, match="duplicate image"):
        ds.check_splits()
    write(ds.data / "train.jsonl", ROW)
    with pytest.raises(ValueError, match="Choose data/train"):
        ds.manifest("train")


def test_snapshot_preserves_curation_and_cli_can_edit_base(tmp_path, capsys):
    ds = setup(tmp_path)
    assert main(["dataset", "snapshot", str(ds.root), "--name", "sharded"]) == 0
    capsys.readouterr()
    cfg = ds.config()
    cfg.pipeline.curation = None
    ds.config_path.write_text(pipeline_toml(cfg))
    assert Registry(ds).load("sharded")[0].pipeline.curation.dedup_input == "whitespace"
    assert main(["plan", str(ds.root)]) == 0
    assert json.loads(capsys.readouterr().out)["samples"] == 4


@pytest.mark.parametrize(
    "invalid",
    [
        {"batch_size": 0},
        {"max_output_chars": 0},
        {"min_input_chars": 5, "max_input_chars": 4},
        {"dedup_output": "auto"},
        {"engine": "magic"},
        {"shard_rows": -1},
        {"batch_size": True},
    ],
)
def test_strict_batch_settings(invalid):
    with pytest.raises(ValueError):
        Curation(**invalid)


def test_legacy_image_subdirectory_is_not_a_shard_manifest(tmp_path):
    ds = create(tmp_path / "dataset")
    path = ds.manifest("train")
    write(path, ROW)
    (ds.data / "train").mkdir()
    (ds.data / "train/example.png").touch()
    assert ds.manifest("train") == path
    assert ds.check_splits()["train"] == 1
