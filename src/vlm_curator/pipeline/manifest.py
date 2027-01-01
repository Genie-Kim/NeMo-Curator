"""Stream and validate JSONL into an indexed task plan before any model call."""

import json
import sqlite3
from collections.abc import Iterator
from hashlib import sha256
from pathlib import Path

from PIL import Image

from ..config import PipelineSettings
from ..models import Job, Sample
from .media import identify


def digest(value: object) -> str:
    return sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def _base_jobs(sample: Sample, ids: list[str], settings: PipelineSettings) -> Iterator[Job]:
    conditioned = settings.conditioning == "reference"
    if not conditioned:
        sample = sample.model_copy(update={"hints": [], "caption_conditions": []})
    enabled = {node.op for node in settings.workflow.nodes} if settings.workflow else None
    if settings.sft and sample.question is not None and (enabled is None or "solve" in enabled):
        yield Job(kind="sft", sample=sample, image_ids=ids)
    if enabled is not None and "caption" not in enabled:
        return
    if conditioned and not sample.caption_conditions:
        return
    for kind in settings.captions:
        if kind == "comparative":
            if len(ids) == 2 and (
                sample.compare if sample.compare is not None else sample.requires_both
            ):
                yield Job(kind=kind, sample=sample, image_ids=ids)
        else:
            for index, (ref, image_id) in enumerate(zip(sample.images, ids, strict=True), 1):
                conditions = [
                    item.model_copy(update={"image_index": 1})
                    for item in sample.caption_conditions
                    if item.image_index == index
                ]
                if conditioned and not conditions:
                    continue
                single = Sample(
                    sample_id=sample.sample_id,
                    images=[ref],
                    split=sample.split,
                    caption_conditions=conditions,
                )
                yield Job(kind=kind, sample=single, image_ids=[image_id])


def _check_split(db: sqlite3.Connection, key: str, split: str) -> None:
    cursor = db.execute("INSERT OR IGNORE INTO sources VALUES (?,?)", (key, split))
    if not cursor.rowcount:
        existing = db.execute("SELECT split FROM sources WHERE key=?", (key,)).fetchone()[0]
        if existing != split:
            raise ValueError(f"Same image or source in both '{existing}' and '{split}'")


def _identity(job: Job) -> list:
    sample = job.sample
    is_qa = job.kind == "sft"
    identity = [job.kind, job.image_ids, sample.question if is_qa else None]
    if not is_qa and sample.caption_conditions:
        identity.append([item.model_dump() for item in sample.caption_conditions])
    if job.profile:
        identity.append({"profile": job.profile.name})
    return identity


def jobs_for_sample(sample: Sample, ids: list[str], settings: PipelineSettings) -> Iterator[Job]:
    """Expand public task choices and select profiles identically for trials and runs."""
    for job in _base_jobs(sample, ids, settings):
        profiles = settings.profiles
        # Only a bare answer is exported here. Never duplicate it across prose styles.
        if not profiles or (job.kind == "sft" and sample.answer_only):
            yield job
            continue
        if settings.profile_mode == "sample":
            # Select on task content, independent of row order, workers and resume.
            bucket = int(digest([settings.profile_seed, _identity(job)]), 16)
            profiles = [profiles[bucket % len(profiles)]]
        for profile in profiles:
            yield job.model_copy(update={"profile": profile})


def _insert(db: sqlite3.Connection, job: Job) -> None:
    sample = job.sample
    is_qa = job.kind == "sft"
    key = digest(_identity(job))
    label = digest(
        [
            sample.gold_answer,
            sample.answer_aliases,
            sample.requires_both,
            sample.answer_only,
            sample.hints,
        ]
    )
    cursor = db.execute(
        "INSERT OR IGNORE INTO jobs (key, kind, label, payload, sample_id) VALUES (?,?,?,?,?)",
        (key, job.kind, label, job.model_dump_json(), sample.sample_id),
    )
    if is_qa and not cursor.rowcount:
        first = db.execute("SELECT label FROM jobs WHERE key=?", (key,)).fetchone()[0]
        if first != label:
            raise ValueError(
                "Conflicting labels or settings for the same ordered images and question"
            )


def prepare(
    db: sqlite3.Connection,
    path: Path,
    root: Path,
    settings: PipelineSettings,
    limit: int | None,
    *,
    resume: bool = False,
) -> dict:
    """A fresh plan uses disk-backed uniqueness checks. Resume only rechecks the fingerprint."""
    fingerprint = sha256()
    rows = 0
    proposed = 0
    with path.open(encoding="utf-8-sig") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                sample = Sample.model_validate_json(line)
                if settings.backend == "codex" and any("://" in ref for ref in sample.images):
                    raise ValueError("The Codex CLI requires local images")
                ids = [identify(root, ref)[0] for ref in sample.images]
                # Empty opt-in fields must not invalidate older unconditioned runs.
                empty = {k for k in ("hints", "caption_conditions") if not getattr(sample, k)}
                fingerprint.update(digest([sample.model_dump(exclude=empty), ids]).encode())
                if not resume:
                    db.execute("INSERT INTO samples VALUES (?)", (sample.sample_id,))
                    for image_id in ids:
                        _check_split(db, "image:" + image_id, sample.split)
                    if sample.source_id:
                        _check_split(db, "source:" + sample.source_id, sample.split)
                    for job in jobs_for_sample(sample, ids, settings):
                        proposed += 1
                        _insert(db, job)
            except sqlite3.IntegrityError as exc:
                raise ValueError(f"{path}:{line_no} duplicate sample_id") from exc
            except (ValueError, OSError, Image.DecompressionBombError) as exc:
                raise ValueError(f"{path}:{line_no} {exc}") from exc
            rows += 1
            if rows == limit:
                break
    counts = dict(db.execute("SELECT kind, COUNT(*) FROM jobs GROUP BY kind"))
    if not counts:
        raise ValueError("No jobs. Check input rows and enabled task types.")
    return {
        "input_sha256": fingerprint.hexdigest(),
        "rows": rows,
        "jobs": counts,
        "duplicates": proposed - sum(counts.values()) if not resume else None,
    }
