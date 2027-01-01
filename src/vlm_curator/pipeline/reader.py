"""Read-only checkpoint access for CLI commands and the web monitor."""

import json
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path

from ..models import Job


@contextmanager
def snapshot(directory: Path, *, timeout: float = 1) -> Iterator[sqlite3.Connection]:
    """Keep related reads consistent while the writer continues generating samples."""
    db_path = directory.resolve() / "state.sqlite3"
    if db_path.is_symlink():
        raise ValueError("Symlink not allowed: state.sqlite3")
    if not db_path.is_file():
        raise FileNotFoundError
    with closing(sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True, timeout=timeout)) as db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("BEGIN")
        yield db


def saved_job(db: sqlite3.Connection, key: int | str) -> tuple[Job, dict | None, dict]:
    """The monitor selects by job number. CLI sample IDs must match exactly once."""
    if isinstance(key, int):
        row = db.execute("SELECT payload,result FROM jobs WHERE id=?", (key,)).fetchone()
        if not row:
            raise FileNotFoundError
    else:
        column = "sample_id"
        if column not in {r[1] for r in db.execute("PRAGMA table_info(jobs)")}:
            column = "json_extract(payload, '$.sample.sample_id')"
        rows = db.execute(
            f"SELECT payload,result FROM jobs WHERE {column}=? LIMIT 2", (key,)
        ).fetchall()
        if len(rows) != 1:
            raise ValueError("Expected exactly one job for this sample ID in the run")
        row = rows[0]
    payload, result = row
    meta = json.loads(db.execute("SELECT meta FROM run").fetchone()[0])
    return Job.model_validate_json(payload), json.loads(result) if result else None, meta
