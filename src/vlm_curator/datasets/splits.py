"""Check all splits together without keeping the dataset in Python memory."""

import sqlite3
from contextlib import closing
from pathlib import Path

from PIL import Image

from ..models import Sample
from ..pipeline.media import identify

SPLITS = ("train", "dev", "holdout")


def _record(db: sqlite3.Connection, field: str, value: str, split: str, number: int) -> None:
    cursor = db.execute(
        "INSERT OR IGNORE INTO seen VALUES (?,?,?,?)", (field, value, split, number)
    )
    if cursor.rowcount:
        return
    first, line = db.execute(
        "SELECT split, line FROM seen WHERE field=? AND value=?", (field, value)
    ).fetchone()
    # Multiple questions about one image or source belong in the same split.
    if first != split:
        raise ValueError(
            f"duplicate {field} in {first} and {split} (first at {first}.jsonl:{line})"
        )
    if field == "sample_id":
        raise ValueError(f"duplicate sample_id (first at {first}.jsonl:{line})")


def _check(db: sqlite3.Connection, root: Path, split: str, path: Path) -> int:
    try:
        stream = path.open(encoding="utf-8-sig")
    except FileNotFoundError:
        # A checkout can omit the ignored private manifests.
        return 0
    count = 0
    with stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                sample = Sample.model_validate_json(line)
                if split == "train" and sample.split != "train":
                    raise ValueError("train.jsonl cannot include a non-training split label")
                _record(db, "sample_id", sample.sample_id, split, number)
                if sample.source_id:
                    _record(db, "source_id", sample.source_id, split, number)
                for ref in sample.images:
                    key, _ = identify(root, ref)
                    _record(db, "image", key, split, number)
            except (ValueError, OSError, Image.DecompressionBombError) as exc:
                raise ValueError(f"{path}:{number} {exc}") from exc
            count += 1
    return count


def check(root: Path, manifests: dict[str, Path]) -> dict[str, int]:
    """Use the manifest filename as the split, independent of optional row labels."""
    with closing(sqlite3.connect("")) as db:
        db.execute(
            "CREATE TABLE seen (field TEXT, value TEXT, split TEXT, line INTEGER,"
            " PRIMARY KEY(field, value)) WITHOUT ROWID"
        )
        return {split: _check(db, root, split, path) for split, path in manifests.items()}
