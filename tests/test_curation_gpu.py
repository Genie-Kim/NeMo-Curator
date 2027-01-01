"""Exercise the offline GPU bridge with a shuffle that keeps the *last* sample."""

import json
import re
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from vlm_curator.cli import main
from vlm_curator.curation import gpu
from vlm_curator.datasets import create
from vlm_curator.pipeline.inputs import rows
from vlm_curator.pipeline.runner import validate

A = "https://example.org/a.png"
B = "https://example.org/b.png"


def _write(path, *records):
    path.write_text("\n" + "".join(json.dumps(row) + "\n" for row in records), encoding="utf-8-sig")


def _sample(name, **overrides):
    return {
        "sample_id": name,
        "images": [A, B],
        "question": "몇 개?",
        "answer": "3",
        "hints": ["look here"],
        **overrides,
    }


@pytest.fixture
def sdk(monkeypatch):
    state = SimpleNamespace(events=[], ids=None, count=None, failure=False)

    @contextmanager
    def client(*, num_gpus, include_dashboard, ray_dashboard_host):
        assert not include_dashboard and ray_dashboard_host == "127.0.0.1"
        state.events.append(("start", num_gpus))
        try:
            yield
        finally:
            state.events.append("stop")

    def workflow(*, input_path, output_path, **options):
        assert options == {
            "input_filetype": "jsonl",
            "text_field": "text",
            "id_field": "id",
            "assign_id": False,
            "normalize_text": False,
            "perform_removal": False,
        }

        def run():
            state.events.append("run")
            if state.failure:
                raise RuntimeError("injected error")
            groups = {}
            for index, line in enumerate(rows(Path(input_path)), start=1):
                record = json.loads(line)
                assert set(record) == {"id", "text"}
                assert record["id"] == index
                assert re.fullmatch("[a-f0-9]{64}", record["text"])
                groups.setdefault(record["text"], []).append(index)
            if state.ids is None:
                state.ids = [i for members in groups.values() for i in members[:-1]]
            count = len(state.ids) if state.count is None else state.count
            return SimpleNamespace(get_metadata={"num_duplicates": count}.get)

        return SimpleNamespace(run=run)

    monkeypatch.setattr(gpu, "_runtime", lambda _: (client, workflow))
    monkeypatch.setattr(gpu, "_removals", lambda _: iter(state.ids))
    return state


def _run(ds, output):
    return gpu.identify_duplicates(ds, output, version=None, gpus=2, shard_rows=2)


def test_sharded_sft_preserves_first_occurrence_and_order(tmp_path, sdk):
    ds = create(tmp_path / "source")
    source = ds.data / "train"
    source.mkdir()
    first = _sample("first", source_id="doc-a", caption_conditions=[{"fact": "preserve"}])
    other = _sample("other", question="무슨 색?")
    swapped = _sample("reversed", images=[B, A])
    _write(source / "02.jsonl", swapped, _sample("repeat2"), _sample("repeat3"))
    _write(source / "01.jsonl", first, other, _sample("repeat1"))
    before = {file: file.read_bytes() for file in source.iterdir()}
    target = tmp_path / "new"
    summary = _run(ds, target)
    assert summary == {
        "dataset": "source",
        "version": "base",
        "rows": 6,
        "duplicates": 3,
        "kept": 3,
        "shards": 2,
        "output": str(target),
    }
    assert sdk.events == [("start", 2), "run", "stop"]
    assert sdk.ids == [1, 3, 5]
    assert [json.loads(record) for record in rows(target)] == [first, other, swapped]
    assert validate(ds.config(), target)["jobs"] == {"sft": 3}
    assert before == {file: file.read_bytes() for file in source.iterdir()}
    with pytest.raises(FileExistsError):
        _run(ds, target)


def test_caption_conditions_define_identity(tmp_path, sdk):
    ds = create(tmp_path / "ds", kind="caption")
    a = _sample("a", caption_conditions=[{"fact": "first"}])
    b = _sample("b", caption_conditions=[{"fact": "second"}])
    _write(ds.manifest("train"), a, b, {**a, "sample_id": "c"})
    target = tmp_path / "new"
    assert _run(ds, target)["duplicates"] == 1
    assert [json.loads(record) for record in rows(target)] == [a, b]


def test_whitespace_policy_respects_length_exclusions(tmp_path, sdk):
    ds = create(tmp_path / "ds")
    with ds.config_path.open("a") as config:
        config.write('\n[pipeline.curation]\ndedup_input = "whitespace"\nmax_input_chars = 5\n')
    a = _sample("excluded", question="몇    개?", answer="different")
    b = _sample("kept")
    _write(ds.manifest("train"), a, b, _sample("last", question="몇  개?"))
    target = tmp_path / "new"
    assert _run(ds, target)["duplicates"] == 1
    assert [json.loads(record) for record in rows(target)] == [a, b]
    assert validate(ds.config(), target)["input_filtered"] == 1


def test_split_leakage_and_conflicts_never_publish(tmp_path, sdk):
    ds = create(tmp_path / "ds")
    target = tmp_path / "new"
    _write(ds.manifest("train"), _sample("a"), _sample("b", answer="4"))
    _write(ds.manifest("dev"), _sample("leak"))
    with pytest.raises(ValueError, match="duplicate image"):
        _run(ds, target)
    assert not sdk.events
    ds.manifest("dev").write_text("")
    with pytest.raises(ValueError, match="Conflicting labels"):
        _run(ds, target)
    assert not target.exists()


@pytest.mark.parametrize(
    ("ids", "count", "message"),
    [
        ([], 1, "count"),
        ([], 0, "multiple representatives"),
        ([1, 1], 2, "Repeated"),
        ([1, 2], 2, "every member"),
        ([0], 1, "Invalid NeMo"),
        ([3], 1, "unknown"),
    ],
)
def test_reject_corrupt_removal_results(tmp_path, sdk, ids, count, message):
    ds = create(tmp_path / "ds")
    _write(ds.manifest("train"), _sample("a"), _sample("b"))
    sdk.ids, sdk.count = ids, count
    with pytest.raises(ValueError, match=message):
        _run(ds, tmp_path / "new")
    assert list(tmp_path.iterdir()) == [ds.root]


def test_sdk_failure_stops_ray_and_leaves_no_files(tmp_path, sdk):
    ds = create(tmp_path / "ds")
    _write(ds.manifest("train"), _sample("a"))
    sdk.failure = True
    with pytest.raises(ValueError, match="injected error"):
        _run(ds, tmp_path / "new")
    assert sdk.events == [("start", 2), "run", "stop"]
    assert list(tmp_path.iterdir()) == [ds.root]


def test_unavailable_gpu_is_explicit(tmp_path, monkeypatch):
    ds = create(tmp_path / "ds")
    _write(ds.manifest("train"), _sample("a"))
    monkeypatch.setattr(gpu.sys, "platform", "darwin")
    with pytest.raises(ValueError, match="NVIDIA GPUs"):
        _run(ds, tmp_path / "new")
    assert list(tmp_path.iterdir()) == [ds.root]


def test_cli_creates_shards_and_preserves_source(tmp_path, sdk, capsys):
    ds = create(tmp_path / "ds")
    _write(ds.manifest("train"), _sample("first"), _sample("second"))
    target = tmp_path / "new"
    assert main(["nemo-dedup", str(ds.root), "--output", str(target)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert (summary["kept"], summary["duplicates"]) == (1, 1)
    assert ds.check_splits()["train"] == 2
    assert [json.loads(line)["sample_id"] for line in rows(target)] == ["first"]
    assert sdk.events == [("start", 1), "run", "stop"]


def test_real_parquet_streaming_across_partitions(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    directory = tmp_path / "ExactDuplicateIds"
    directory.mkdir()
    for index, ids in enumerate(([], range(1, 70000), [100000])):
        table = pa.table({"id": pa.array(ids, type=pa.int64())})
        pq.write_table(table, directory / f"part.{index}.parquet")
    assert sorted(gpu._removals(tmp_path)) == [*range(1, 70000), 100000]
