"""Dataset-scoped experiment paths and frozen inputs shared by both optimizers."""

import shutil
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from ..datasets import Dataset
from ..datasets.splits import check
from ..models import Sample
from ..pipeline.inputs import rows
from ..pipeline.manifest import digest
from ..pipeline.media import identify
from ..recipes.versions import Registry, named_path
from ..workflow.registry import Task


class PipelineError(ValueError):
    """Safe for the monitor. Never interpolate raw input, model responses or paths."""


class ExperimentExists(ValueError):
    """The dataset already has this experiment or version."""


def experiment_path(registry: Registry, name: str | None) -> Path:
    """Check both namespaces before reserving the directory or calling a model."""
    if not name or name.casefold() == "base":
        raise ValueError("Choose a unique --name other than base")
    root = named_path(registry.dataset.experiments, name)
    if root.exists() or named_path(registry.versions, name).exists():
        raise ExperimentExists("Experiment or version already exists")
    return root


@contextmanager
def frozen_splits(dataset: Dataset) -> Iterator[Path]:
    """Validate the entire split before filtering, sampling or starting a trial."""
    with TemporaryDirectory(prefix="curator-splits-") as tmp:
        folder = Path(tmp)
        manifests = {"train": dataset.manifest("train")}
        for split in ("dev", "holdout"):
            source = dataset.manifest(split)
            if not source.is_file():
                raise PipelineError(f"{split}.jsonl이 필요합니다.")
            manifests[split] = folder / f"{split}.jsonl"
            shutil.copyfile(source, manifests[split])
        counts = check(dataset.data, manifests)
        if not counts["dev"] or not counts["holdout"]:
            raise PipelineError("dev.jsonl과 holdout.jsonl에 각각 샘플이 필요합니다.")
        yield folder


def _eligible(source: Path, target: Task) -> Iterator[Sample]:
    for line in rows(source):
        if not line.strip():
            continue
        sample = Sample.model_validate_json(line)
        if target == "solve" and (sample.answer_only or sample.question is None):
            continue
        sample.split = source.stem
        yield sample


def snapshot(source: Path, destination: Path, target: Task) -> None:
    """Keep all eligible rows in manifest order for prompt search."""
    with destination.open("x", encoding="utf-8") as out:
        for sample in _eligible(source, target):
            out.write(sample.model_dump_json() + "\n")


def select_sources(
    dataset: Dataset, source: Path, destination: Path, target: Task, count: int, seed: int
) -> list[str]:
    """Preserve seeded order while keeping only the selected sources in Python memory."""
    split = source.stem
    seen = set()
    selected = []
    with closing(sqlite3.connect("")) as db, destination.open("x", encoding="utf-8") as out:
        db.execute("CREATE TABLE pool (rank TEXT PRIMARY KEY, sample TEXT) WITHOUT ROWID")
        db.executemany(
            "INSERT INTO pool VALUES (?, ?)",
            (
                (digest([seed, split, sample.sample_id]), sample.model_dump_json())
                for sample in _eligible(source, target)
            ),
        )
        for (line,) in db.execute("SELECT sample FROM pool ORDER BY rank"):
            sample = Sample.model_validate_json(line)
            sources = {identify(dataset.data, ref)[0] for ref in sample.images}
            if sample.source_id:
                sources.add("source:" + sample.source_id)
            if sources & seen:
                continue
            seen.update(sources)
            out.write(line + "\n")
            selected.append(sample.sample_id)
            if len(selected) == count:
                return selected
    raise PipelineError(
        f"{split}.jsonl에 서로 다른 원본의 작업이 {count}건 필요합니다. 현재 {len(selected)}건입니다."
    )
