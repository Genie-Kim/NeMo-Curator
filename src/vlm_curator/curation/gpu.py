"""Optional offline NeMo exact deduplication of a training manifest on one GPU host."""

import json
import os
import sqlite3
import sys
from collections.abc import Iterable, Iterator
from contextlib import closing
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

from ..config import PipelineSettings
from ..datasets import Dataset
from ..models import Sample
from ..pipeline.inputs import rows
from ..pipeline.manifest import digest, job_for_sample, job_key_label
from ..pipeline.media import identify
from ..recipes.versions import Registry
from .engine import normalize

_REQUIREMENTS = (
    "GPU exact deduplication requires Linux, visible NVIDIA GPUs and "
    "nemo-curator[cuda12,deduplication_cuda12]==1.4.0 with CUDA 12 RAPIDS."
)


def _runtime(gpus: int):
    """Resolve optional SDKs only in the dedicated CLI command."""
    if sys.platform != "linux":
        raise ValueError(_REQUIREMENTS)
    try:
        import cupy
        import ray
        from nemo_curator import __shortversion__
        from nemo_curator.core.client import RayClient
        from nemo_curator.stages.deduplication.exact.workflow import ExactDeduplicationWorkflow

        available = cupy.cuda.runtime.getDeviceCount()
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        raise ValueError(f"{_REQUIREMENTS} ({exc})") from exc
    if __shortversion__ != "1.4.0" or available < gpus:
        raise ValueError(f"{_REQUIREMENTS} Found {__shortversion__}, {available} GPUs.")
    # Scratch paths are private to this machine. RayClient ignores num_gpus when
    # attached to an existing cluster, whose lifecycle this command cannot own.
    if ray.is_initialized() or os.environ.get("RAY_ADDRESS"):
        raise ValueError("Run nemo-dedup from a fresh process with RAY_ADDRESS unset.")
    return RayClient, ExactDeduplicationWorkflow


def _run(runtime, gpus: int, keys: Path, results: Path) -> int:
    client, workflow = runtime
    try:
        with client(num_gpus=gpus, include_dashboard=False, ray_dashboard_host="127.0.0.1"):
            job = workflow(
                input_path=str(keys),
                output_path=str(results),
                input_filetype="jsonl",
                text_field="text",
                id_field="id",
                assign_id=False,
                normalize_text=False,
                perform_removal=False,
            )
            count = job.run().get_metadata("num_duplicates")
    except Exception as exc:
        raise ValueError(f"NeMo GPU exact deduplication failed ({exc}).") from exc
    if type(count) is not int or count < 0:
        raise ValueError("NeMo returned invalid duplicate metadata.")
    return count


def _removals(results: Path) -> Iterator[int]:
    import pyarrow.parquet as pq

    directory = results / "ExactDuplicateIds"
    for path in directory.glob("part.*.parquet"):
        with pq.ParquetFile(path) as table:
            if "id" not in table.schema_arrow.names:
                raise ValueError("NeMo removal file is missing its ID column.")
            for batch in table.iter_batches(columns=["id"], batch_size=65536):
                yield from batch.column("id").to_pylist()


def _write_shards(path: Path, records: Iterable[str], limit: int) -> int:
    path.mkdir()
    lines = iter(records)
    count = 0
    for first in lines:
        count += 1
        with (path / f"train-{count:08d}.jsonl").open("x", encoding="utf-8") as stream:
            stream.write(first + "\n")
            for record in islice(lines, limit - 1):
                stream.write(record + "\n")
    return count


def _keys(dataset: Dataset, settings: PipelineSettings, db: sqlite3.Connection) -> Iterator[str]:
    """Retain complete original rows locally. Ray sees only a synthetic ID and a digest."""
    policy = settings.curation
    for line in rows(dataset.manifest("train")):
        if not line.strip():
            continue
        sample = Sample.model_validate_json(line)
        if settings.backend == "codex" and any("://" in ref for ref in sample.images):
            raise ValueError("The Codex CLI requires local images")
        images = [identify(dataset.data, ref)[0] for ref in sample.images]
        job = job_for_sample(sample, images, settings)
        question = job.sample.question
        if question and policy and policy.dedup_input == "whitespace":
            question = normalize(question)
        key, label = job_key_label(job, question)
        # Let the eventual full run apply its length policy. An out-of-bounds
        # variant must never displace a valid question when spaces are folded.
        if policy and job.sample.question:
            length = len(job.sample.question)
            if length < policy.min_input_chars or (
                policy.max_input_chars is not None and length > policy.max_input_chars
            ):
                key = digest(["input_length", sample.sample_id])
        cursor = db.execute(
            "INSERT INTO source (key, label, original) VALUES (?,?,?)",
            (key, label if settings.sft else "", line.strip()),
        )
        yield json.dumps({"id": cursor.lastrowid, "text": key})


def _select(db: sqlite3.Connection, removals: Iterable[int], expected: int) -> None:
    """Validate the GPU's choices, then resolve arbitrary representatives to the first row."""
    db.execute("CREATE TABLE removed (id INTEGER PRIMARY KEY REFERENCES source(id))")
    count = 0
    try:
        for row_id in removals:
            if type(row_id) is not int or not 0 < row_id < 2**63:
                raise ValueError("Invalid NeMo removal ID.")
            db.execute("INSERT INTO removed VALUES (?)", (row_id,))
            count += 1
    except sqlite3.IntegrityError as exc:
        raise ValueError("Repeated or unknown NeMo removal ID.") from exc
    if count != expected:
        raise ValueError("NeMo duplicate count does not match its removal files.")

    db.execute("CREATE TABLE kept (key TEXT PRIMARY KEY, id INTEGER, label TEXT) WITHOUT ROWID")
    try:
        db.execute("INSERT INTO kept SELECT key,id,label FROM source WHERE id NOT IN removed")
    except sqlite3.IntegrityError as exc:
        raise ValueError("NeMo left multiple representatives for the same key.") from exc

    # Only GPU-flagged members need to be compared against a survivor.
    conflict = db.execute(
        "SELECT k.id FROM removed r JOIN source s ON s.id=r.id LEFT JOIN kept k ON k.key=s.key "
        "WHERE k.id IS NULL OR k.label<>s.label LIMIT 1"
    ).fetchone()
    if conflict is not None:
        if conflict[0] is None:
            raise ValueError("NeMo removed every member of an input group.")
        raise ValueError("Conflicting labels or settings for the same ordered images and question")
    db.execute(
        "INSERT INTO kept SELECT key,id,label FROM source WHERE id IN removed "
        "ON CONFLICT(key) DO UPDATE SET id=min(id, excluded.id)"
    )


def identify_duplicates(
    dataset: Dataset,
    output: Path,
    *,
    version: str | None,
    gpus: int,
    shard_rows: int,
) -> dict:
    """Identify exact duplicates and publish a fresh, ordered set of training shards."""
    if gpus < 1 or not 1 <= shard_rows <= sys.maxsize:
        raise ValueError("gpus and shard_rows must be positive.")
    if output.is_symlink() or output.exists():
        raise FileExistsError(f"Output must be a new directory: {output}")
    output = output.resolve()
    if output.is_relative_to(dataset.data / "train"):
        raise ValueError("Stage the output outside data/train to avoid changing the input.")
    registry = Registry(dataset)
    version = version or registry.active
    config, _ = registry.load(version)
    runtime = _runtime(gpus)
    size = dataset.check_splits()["train"]
    if not size:
        raise ValueError("No training samples to deduplicate.")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".nemo-dedup-") as tmp:
        keys, results, shards = (Path(tmp) / name for name in ("keys", "results", "shards"))
        with closing(sqlite3.connect(Path(tmp) / "index.sqlite")) as db:
            db.execute("PRAGMA foreign_keys=ON")
            db.execute(
                "CREATE TABLE source (id INTEGER PRIMARY KEY, key TEXT, label TEXT, original TEXT)"
            )
            _write_shards(keys, _keys(dataset, config.pipeline, db), shard_rows)
            if db.execute("SELECT count(*) FROM source").fetchone()[0] != size:
                raise ValueError("Training input changed during deduplication.")
            db.commit()
            count = _run(runtime, gpus, keys, results)
            _select(db, _removals(results), count)
            selected = db.execute(
                "SELECT original FROM source WHERE id IN (SELECT id FROM kept) ORDER BY id"
            )
            files = _write_shards(shards, (line for (line,) in selected), shard_rows)
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"Output already exists: {output}")
        shards.rename(output)
    return {
        "dataset": dataset.root.name,
        "version": version,
        "rows": size,
        "duplicates": count,
        "kept": size - count,
        "shards": files,
        "output": str(output),
    }
