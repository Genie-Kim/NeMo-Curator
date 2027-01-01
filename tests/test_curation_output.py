"""Dataset-wide curation sees only public training rows, in input order across resumes."""

import json
from pathlib import Path

import pytest
from test_conditioned import CAPTION, COVERAGE, SCENE
from test_telemetry import REVIEW, SOLUTION, Script, manifest, query

from vlm_curator.backend import BackendError
from vlm_curator.curation import engine
from vlm_curator.curation.settings import Curation
from vlm_curator.datasets.scaffold import default_config
from vlm_curator.monitor.queries import job_detail, run_info
from vlm_curator.pipeline.runner import run


def config(**kwargs):
    cfg = default_config()
    cfg.pipeline.workers = 1
    cfg.pipeline.curation = Curation(**kwargs)
    return cfg


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def decisions(root):
    return query(root, "SELECT job_id, reason FROM curation_results ORDER BY job_id")


def check_shards(root, stream, sizes):
    directory = root / "shards"
    manifest = json.loads((directory / "manifest.json").read_text())
    assert manifest == {
        "version": 1,
        "shards": [
            {"stream": stream, "path": f"{stream}-{i:05d}.jsonl", "rows": count}
            for i, count in enumerate(sizes, 1)
        ],
    }
    files = sorted(directory.glob("*.jsonl"))
    assert [len(rows(path)) for path in files] == sizes
    assert b"".join(path.read_bytes() for path in files) == (root / f"{stream}.jsonl").read_bytes()


def test_batches_length_then_text_dedup_preserves_generated_bytes_and_splits(tmp_path, monkeypatch):
    cfg = config(
        batch_size=2, min_output_chars=6, max_output_chars=14, dedup_output="text", shard_rows=3
    )
    explanations = [
        "Two  circles",
        "Dots",
        "Too many characters",
        "Two circles",
        "ABC",
        "Arcs",
        "Two circles",
    ]
    source = manifest(tmp_path, len(explanations))
    inputs = rows(source)
    inputs[-1].update(split="dev", images=["https://example.org/dev.png"])
    inputs.append(inputs[0] | {"sample_id": "duplicate"})
    source.write_text("".join(json.dumps(row) + "\n" for row in inputs))
    root = tmp_path / "run"
    backend = Script(
        *(reply for text in explanations for reply in (SOLUTION | {"explanation": text}, REVIEW))
    )
    process = engine.process
    batches = []

    def inspect(settings, texts, *, output):
        if output:
            batches.append(texts)
        return process(settings, texts, output=output)

    monkeypatch.setattr(engine, "process", inspect)
    stats = run(cfg, source, root, backend=backend)
    assert [len(batch) for batch in batches] == [2, 2, 2, 1]
    assert [text for batch in batches for text in batch] == [s + "\n2" for s in explanations]
    assert stats["counts"] == {"accepted": 7}
    assert stats["curation"] == {
        "input_filtered": 0,
        "input_duplicates": 1,
        "output_filtered": 2,
        "output_duplicates": 1,
        "exported": 4,
        "shards": 2,
    }
    records = rows(root / "sft.jsonl")
    assert [r["sample_id"] for r in records] == [f"private-id-{i}" for i in (0, 1, 5, 6)]
    assert records[0]["messages"][-1]["content"] == "Two  circles\n2"
    assert records[-1]["split"] == "dev"
    assert "hidden information" not in (root / "sft.jsonl").read_text()
    check_shards(root, "sft", [3, 1])
    rejected = {3: "output_length", 4: "output_duplicate", 5: "output_length"}
    assert decisions(root) == [(i, rejected.get(i)) for i in range(1, 8)]
    audit = rows(root / "audit.jsonl")
    assert rows(root / "curation.jsonl") == [
        {"job_key": audit[i - 1]["job_key"], "reason": reason} for i, reason in rejected.items()
    ]
    assert run_info(root, None, False)["curation"] == stats["curation"]
    assert job_detail(root, 1)["training"]["sample_id"] == "private-id-0"
    for job_id, reason in rejected.items():
        detail = job_detail(root, job_id)
        assert detail["training"] is None and detail["curation_reason"] == reason


def test_empty_training_exports_after_input_and_output_filters(tmp_path):
    cfg = config(min_input_chars=8, min_output_chars=1000, shard_rows=1)
    source = manifest(tmp_path, 2)
    inputs = rows(source)
    inputs[0]["question"] = "Count?"
    source.write_text("".join(json.dumps(row) + "\n" for row in inputs))
    root = tmp_path / "run"
    result = run(cfg, source, root, backend=Script(SOLUTION, REVIEW))
    assert result["counts"] == {"accepted": 1}
    assert result["curation"]["input_filtered"] == result["curation"]["output_filtered"] == 1
    assert result["curation"]["exported"] == result["curation"]["shards"] == 0
    assert not run_info(root, None, False)["exports"]
    check_shards(root, "sft", [])


@pytest.mark.parametrize(
    "mode,kept", [("off", [0, 1, 2, 3]), ("context", [0, 2, 3]), ("text", [0])]
)
def test_context_uses_public_question_and_ordered_image_ids(tmp_path, mode, kept):
    source = manifest(tmp_path)
    sample = rows(source)[0]
    a, b = "https://example.org/a.png", "https://example.org/b.png"
    jobs = [
        ([a, b], "Count dots"),
        ([a, b], "Count  dots"),
        ([b, a], "Count dots"),
        ([a, b], "How many?"),
    ]
    source.write_text(
        "".join(
            json.dumps(sample | dict(images=images, question=question, sample_id=str(i))) + "\n"
            for i, (images, question) in enumerate(jobs)
        )
    )
    root = tmp_path / "run"
    run(
        config(dedup_output=mode, batch_size=1),
        source,
        root,
        backend=Script(*[SOLUTION, REVIEW] * 4),
    )
    assert [row["sample_id"] for row in rows(root / "sft.jsonl")] == [str(i) for i in kept]
    assert not (root / "shards").exists()


def test_caption_context_ignores_private_conditions(tmp_path):
    cfg = config(dedup_output="context", shard_rows=1)
    cfg.pipeline.sft = False
    cfg.pipeline.captions = ["dense"]
    source = tmp_path / "captions.jsonl"
    samples = []
    for i in range(2):
        first, second = SCENE["caption_conditions"]
        samples.append(
            dict(
                sample_id=str(i),
                images=["https://example.org/a.png"],
                caption_conditions=[first, second | {"fact": f"PRIVATE_{i}"}],
            )
        )
    source.write_text("".join(json.dumps(row) + "\n" for row in samples))
    root = tmp_path / "run"
    stats = run(cfg, source, root, backend=Script(*[CAPTION, REVIEW, COVERAGE] * 2))
    assert stats["counts"] == {"accepted": 2}
    assert stats["curation"]["output_duplicates"] == 1
    assert decisions(root) == [(1, None), (2, "output_duplicate")]
    (row,) = rows(root / "pretrain.jsonl")
    assert row["text"] == CAPTION["text"] and "PRIVATE_" not in str(row)
    check_shards(root, "pretrain", [1])


def test_experiment_does_not_export_even_when_curation_and_shards_are_enabled(tmp_path):
    cfg = config(dedup_output="text", shard_rows=1)
    cfg.pipeline.quality_mode = "experiment"
    root = tmp_path / "run"
    stats = run(cfg, manifest(tmp_path), root, backend=Script(SOLUTION, REVIEW))
    assert stats["counts"] == {"accepted": 1}
    assert stats["curation"]["exported"] == stats["curation"]["shards"] == 0
    assert not (root / "sft.jsonl").read_bytes() and not (root / "pretrain.jsonl").read_bytes()
    assert not (root / "shards").exists() and not (root / "curation.jsonl").exists()


def test_resume_never_removes_unrelated_files_in_shard_directory(tmp_path):
    root, source = tmp_path / "run", manifest(tmp_path)
    cfg = config(shard_rows=1)
    run(cfg, source, root, backend=Script(SOLUTION, REVIEW))
    unrelated = root / "shards/notes.txt"
    unrelated.write_text("keep")
    with pytest.raises(ValueError, match="Unrecognized shard directory"):
        run(cfg, source, root, backend=Script(), resume=True)
    assert unrelated.read_text() == "keep"
    check_shards(root, "sft", [1])


def test_resume_replaces_old_winner_and_rolls_back_files_and_decisions_on_error(
    tmp_path, monkeypatch
):
    class RetryFirst(Script):
        def generate(self, request):
            if not self.calls:
                self.calls.append(request.operation)
                raise BackendError("retry")
            return super().generate(request)

    cfg = config(dedup_output="text", shard_rows=1)
    root, source = tmp_path / "run", manifest(tmp_path, 2)
    stats = run(cfg, source, root, backend=RetryFirst(SOLUTION, REVIEW))
    assert stats["counts"] == {"failed": 1, "accepted": 1}
    assert decisions(root) == [(2, None)]
    old_files = {
        p: p.read_bytes()
        for p in [*root.glob("*.jsonl"), root / "summary.json", *(root / "shards").iterdir()]
    }
    replace = Path.replace

    def fail_last(path, target):
        if target == root / "summary.json" and path.parent.name.startswith(".export-"):
            raise OSError("publish failed")
        return replace(path, target)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", fail_last)
        with pytest.raises(OSError, match="publish failed"):
            run(cfg, source, root, backend=Script(SOLUTION, REVIEW), resume=True)
    assert decisions(root) == [(2, None)]
    assert all(path.read_bytes() == content for path, content in old_files.items())
    assert not list(root.glob(".export-*"))

    # Earlier jobs can displace the previous first occurrence. Retry export without inference.
    stale = root / "shards/sft-00002.jsonl"
    stale.write_text("stale")
    stats = run(cfg, source, root, backend=Script(), resume=True)
    assert stats["counts"] == {"accepted": 2}
    assert decisions(root) == [(1, None), (2, "output_duplicate")]
    assert rows(root / "sft.jsonl")[0]["sample_id"] == "private-id-0"
    assert not stale.exists()
    check_shards(root, "sft", [1])
