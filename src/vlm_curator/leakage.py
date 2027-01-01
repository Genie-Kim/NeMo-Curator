"""Blind audit of all public drafts, including rejected candidates and lost draws."""

import json
import sqlite3
from collections import Counter, defaultdict
from collections.abc import Iterator
from contextlib import ExitStack, closing
from dataclasses import dataclass
from pathlib import Path

from .models import Job
from .pipeline.export import exports_training, training_row, training_text
from .pipeline.manifest import digest
from .pipeline.store import encode
from .quality.measurement import DisclosureStats, Generation, trace


@dataclass
class _Case:
    key: str
    kind: str
    question: str | None
    generations: list[Generation]
    accepted: int | None
    legacy: bool

    def texts(self) -> Iterator[tuple[str, str]]:
        """Opaque, deterministic IDs keep equal texts from different calls distinct."""
        for index, item in enumerate(self.generations, 1):
            fields = [self.key, index, item.text]
            if not self.legacy:
                fields.extend([item.node_id, item.range_id, item.draw_index])
            yield digest(fields)[:24], item.text


def _case(entry: dict, job: Job) -> _Case:
    attempts = entry["attempts"]
    for i, attempt in enumerate(attempts, 1):
        if "candidate" not in attempt or attempt["attempt"] != i:
            raise ValueError("Missing or misordered candidate in audit log.")
    legacy = "generations" not in entry
    if legacy:
        # Historical IDs, labels and metrics count the recorded attempts only.
        generations = [
            Generation(
                node_id=job.task,
                range_id=None,
                draw_index=None,
                text=training_text(job, a["candidate"]),
                leak_flag=a.get("rejection") == "reference_leak",
            )
            for a in attempts
        ]
        final = len(generations) - 1
    else:
        generations, final = trace(entry)
        if final is not None:
            target = generations[final]
            if target.text != training_text(job, attempts[-1]["candidate"]):
                raise ValueError("Generation trace and final candidate disagree.")
            if attempts[-1].get("rejection") == "reference_leak":
                # A judge can still flag wording missed by the local detector.
                generations[final] = target.model_copy(update={"leak_flag": True})
    return _Case(
        entry["job_key"],
        job.kind,
        job.sample.question if job.kind == "sft" else None,
        generations,
        final if entry["status"] == "accepted" else None,
        legacy,
    )


def _cases(directory: Path, db: sqlite3.Connection) -> Iterator[_Case]:
    """Check one completed job at a time against the actual training files."""
    meta = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    experiment = not exports_training(meta)
    db.execute("CREATE TABLE jobs (id TEXT PRIMARY KEY) WITHOUT ROWID")
    jobs = Counter()
    with ExitStack() as stack:

        def stream(name):
            path = directory / f"{name}.jsonl"
            if experiment and name != "audit" and not path.exists():
                return iter(())
            handle = stack.enter_context(path.open(encoding="utf-8"))
            return (json.loads(line) for line in handle if line.strip())

        training = {kind: stream(kind) for kind in ("sft", "pretrain")}
        for entry in stream("audit"):
            if entry["status"] not in ("accepted", "rejected") or not entry["attempts"]:
                raise ValueError("Finish failed and pending jobs before measuring leakage.")
            job = Job.model_validate(entry)
            jobs[job.kind] += 1
            case = _case(entry, job)
            if not db.execute("INSERT OR IGNORE INTO jobs VALUES (?)", (case.key,)).rowcount:
                raise ValueError("Duplicate job in audit log.")
            if case.accepted is not None and not experiment:
                group = "sft" if job.kind == "sft" else "pretrain"
                rendered = training_row(job, entry["attempts"][-1]["candidate"])
                if {"job_key": case.key, **rendered} != next(training[group], None):
                    raise ValueError("Audit and training data disagree.")
            yield case
        if jobs != meta["jobs"] or any(next(it, None) is not None for it in training.values()):
            raise ValueError("Incomplete audit or unexpected training rows.")


def worksheet(directory: Path, output: Path) -> dict:
    """Sort on disk so reviewers cannot infer job order, stage or selection."""
    with closing(sqlite3.connect("")) as db:
        db.execute("CREATE TABLE reviews (id TEXT PRIMARY KEY, payload TEXT) WITHOUT ROWID")
        for case in _cases(directory, db):
            for rid, text in case.texts():
                if text.strip():
                    public = dict(id=rid, kind=case.kind, question=case.question, text=text)
                    body = encode({**public, "leak_quote": None})
                    db.execute("INSERT INTO reviews VALUES (?,?)", (rid, body))
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as stream:
            for (line,) in db.execute("SELECT payload FROM reviews ORDER BY id"):
                stream.write(line + "\n")
        return {"texts_to_review": db.execute("SELECT count(*) FROM reviews").fetchone()[0]}


def _labels(path: Path, db: sqlite3.Connection) -> None:
    """Stage unordered decisions for a bounded-memory join to the audit stream."""
    db.execute("CREATE TABLE labels (id TEXT PRIMARY KEY, line INTEGER, text TEXT, quote TEXT)")
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            label = json.loads(line)
            if not isinstance(label, dict) or not isinstance(label.get("id"), str):
                raise ValueError(f"{path}:{number} missing id")
            quote = label.get("leak_quote")
            if not isinstance(quote, str) or (quote and not quote.strip()):
                raise ValueError(f"{path}:{number} expected a verbatim leak_quote or empty string")
            if "text" in label and not isinstance(label["text"], str):
                raise ValueError(f"{path}:{number} candidate text was changed")
            data = (label["id"], number, label.get("text"), quote)
            if not db.execute("INSERT OR IGNORE INTO labels VALUES (?,?,?,?)", data).rowcount:
                raise ValueError(f"{path}:{number} duplicate id")


def _decision(db: sqlite3.Connection, path: Path, rid: str, text: str) -> bool:
    if not text.strip():
        return False
    row = db.execute("SELECT line,text,quote FROM labels WHERE id=?", (rid,)).fetchone()
    if not row:
        raise ValueError("Every nonempty candidate needs an independent label.")
    number, provided, quote = row
    if provided is not None and provided != text:
        raise ValueError(f"{path}:{number} candidate text was changed")
    if quote not in text:
        raise ValueError(f"{path}:{number} expected a verbatim leak_quote or empty string")
    db.execute("DELETE FROM labels WHERE id=?", (rid,))
    return bool(quote)


def measure(directory: Path, path: Path) -> dict:
    """Count independent labels by phase. Rejections remain in the initial denominator."""
    counts = defaultdict(DisclosureStats)
    with closing(sqlite3.connect("")) as db:
        _labels(path, db)
        for case in _cases(directory, db):
            labels = [_decision(db, path, rid, text) for rid, text in case.texts()]
            groups = ["all", case.kind]
            if case.kind != "sft":
                groups.append("captions")
            for name in groups:
                counts[name].add(case.generations, labels, case.accepted, legacy=case.legacy)
        if db.execute("SELECT 1 FROM labels LIMIT 1").fetchone():
            raise ValueError("Unknown candidate id in independent labels.")
    return {name: stats.independent() for name, stats in counts.items()}
