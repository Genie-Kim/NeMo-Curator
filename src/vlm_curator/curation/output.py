"""Batched training-row filters, in-order disk-backed deduplication and JSONL shards."""

import json
import os
import re
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
from itertools import islice
from pathlib import Path

from . import engine
from .settings import Curation


@dataclass(slots=True)
class _Row:
    job_id: int
    image_ids: list[str]
    public: dict

    @property
    def text(self) -> str:
        if "messages" in self.public:
            return self.public["messages"][-1]["content"]
        return self.public["text"]

    def identity(self, normalized: str, mode: str) -> bytes:
        # Compare public instructions (including any profile suffix), never labels or hints.
        parts = [self.public["split"], normalized]
        if mode == "context":
            question = None
            if "messages" in self.public:
                question = self.public["messages"][0]["content"][-1]["text"]
                question = engine.normalize(question)
            parts.extend((self.image_ids, self.public.get("kind", "sft"), question))
        return sha256(json.dumps(parts, ensure_ascii=False).encode()).digest()


class OutputFilter:
    """Keep only one public batch in memory. The scratch index spans every batch."""

    def __init__(
        self,
        settings: Curation,
        index: sqlite3.Connection,
        emit: Callable[[dict, str | None], None],
    ):
        self.settings = settings
        self.index = index
        self.emit = emit
        self.batch: list[_Row] = []
        index.execute("CREATE TABLE seen (digest BLOB PRIMARY KEY) WITHOUT ROWID")
        index.execute("CREATE TABLE decisions (job_id INTEGER PRIMARY KEY, reason TEXT)")

    def add(self, job_id: int, image_ids: list[str], public: dict):
        self.batch.append(_Row(job_id, image_ids, public))
        if len(self.batch) == self.settings.batch_size:
            self.flush()

    def flush(self):
        if not self.batch:
            return
        texts = engine.process(self.settings, [row.text for row in self.batch], output=True)
        mode = self.settings.dedup_output
        for row, text in zip(self.batch, texts, strict=True):
            reason = None
            if text is None:
                reason = "output_length"
            elif mode != "off":
                key = row.identity(text, mode)
                if not self.index.execute("INSERT OR IGNORE INTO seen VALUES (?)", (key,)).rowcount:
                    reason = "output_duplicate"
            self.index.execute("INSERT INTO decisions VALUES (?,?)", (row.job_id, reason))
            self.emit(row.public, reason)
        self.batch.clear()

    def publish(self, db: sqlite3.Connection):
        """Replace decisions only when all batches and exports are ready to publish."""
        db.execute(
            "CREATE TABLE IF NOT EXISTS curation_results (job_id INTEGER PRIMARY KEY, reason TEXT)"
        )
        db.execute("DELETE FROM curation_results")
        db.executemany(
            "INSERT INTO curation_results VALUES (?,?)",
            self.index.execute("SELECT job_id, reason FROM decisions ORDER BY job_id"),
        )


def write_shards(directory: Path, limit: int) -> int:
    """Split staged files verbatim. Stream even the manifest for small shard sizes."""
    root = directory / "shards"
    root.mkdir()
    total = 0
    with (root / "manifest.json").open("w", encoding="utf-8") as manifest:
        manifest.write('{"version":1,"shards":[')
        for stream in ("sft", "pretrain"):
            with (directory / f"{stream}.jsonl").open("rb") as rows:
                number = 0
                while first := rows.readline():
                    number += 1
                    name = f"{stream}-{number:05d}.jsonl"
                    with (root / name).open("wb") as output:
                        output.write(first)
                        count = 1
                        for line in islice(rows, limit - 1):
                            output.write(line)
                            count += 1
                    if total:
                        manifest.write(",")
                    json.dump({"path": name, "stream": stream, "rows": count}, manifest)
                    total += 1
        manifest.write("]}\n")
    return total


def check_shard_directory(path: Path) -> None:
    """A resume can replace stale managed shards, never a mixed-use directory."""
    allowed = re.compile(r"manifest\.json|(?:sft|pretrain)-[0-9]{5,}\.jsonl")
    if path.is_dir() and not path.is_symlink() and (path / "manifest.json").is_file():
        with os.scandir(path) as entries:
            if all(
                entry.is_file(follow_symlinks=False) and allowed.fullmatch(entry.name)
                for entry in entries
            ):
                return
    raise ValueError(f"Unrecognized shard directory: {path}")
