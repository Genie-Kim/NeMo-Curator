"""Stream and validate JSONL into an indexed task plan before any model call."""

import json
import sqlite3
from hashlib import sha256
from pathlib import Path

from PIL import Image

from ..config import PipelineSettings
from ..curation import engine
from ..models import Job, Sample
from .inputs import lines
from .media import identify


def digest(value: object) -> str:
    return sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def _check_split(db: sqlite3.Connection, key: str, split: str) -> None:
    cursor = db.execute("INSERT OR IGNORE INTO sources VALUES (?,?)", (key, split))
    if not cursor.rowcount:
        existing = db.execute("SELECT split FROM sources WHERE key=?", (key,)).fetchone()[0]
        if existing != split:
            raise ValueError(f"Same image or source in both '{existing}' and '{split}'")


def _identity(job: Job, question: str | None = None) -> list:
    sample = job.sample
    is_qa = job.kind == "sft"
    identity = [job.kind, job.image_ids, (question or sample.question) if is_qa else None]
    if not is_qa and sample.caption_conditions:
        identity.append([item.model_dump() for item in sample.caption_conditions])
    if job.profile:
        identity.append({"profile": job.profile.name})
    return identity


def with_profile(job: Job, settings: PipelineSettings, name: str | None = None) -> Job:
    """Assign one style from task content, independent of row order, workers and resume."""
    profiles = settings.profiles
    if name is not None:
        profile = next((p for p in profiles if p.name == name), None)
        if profile is None:
            raise ValueError("Unknown profile")
    elif profiles:
        plain = job.model_copy(update={"profile": None})
        question = plain.sample.question
        if question and settings.curation and settings.curation.dedup_input == "whitespace":
            question = engine.normalize(question)
        bucket = int(digest([settings.profile_seed, _identity(plain, question)]), 16)
        profile = profiles[bucket % len(profiles)]
    else:
        profile = None
    if job.kind == "sft" and job.sample.answer_only:
        profile = None
    return job.model_copy(update={"profile": profile})


def job_for_sample(sample: Sample, ids: list[str], settings: PipelineSettings) -> Job:
    """One complete input, one dataset task, one profile. Never split an image pair."""
    conditioned = settings.conditioning == "reference"
    if settings.sft:
        if sample.question is None:
            raise ValueError("SFT requires question and gold_answer on every sample")
        kind = "sft"
        sample = sample.model_copy(
            update={
                "caption_conditions": [],
                "hints": sample.hints if conditioned else [],
            }
        )
    else:
        if conditioned and not sample.caption_conditions:
            raise ValueError("Reference captioning requires caption_conditions on every sample")
        if len(ids) == 2 and "comparative" in settings.captions and sample.compare is not False:
            kind = "comparative"
        else:
            kind = next((k for k in settings.captions if k != "comparative"), None)
            if not kind:
                raise ValueError(
                    "Comparative captioning requires two images and compare must not be false"
                )
        # Do not carry unrelated QA references into a caption checkpoint or preview.
        sample = Sample(
            sample_id=sample.sample_id,
            images=sample.images,
            split=sample.split,
            source_id=sample.source_id,
            compare=sample.compare,
            requires_both=sample.requires_both,
            caption_conditions=sample.caption_conditions if conditioned else [],
        )
    return with_profile(Job(kind=kind, sample=sample, image_ids=ids), settings)


def job_key_label(job: Job, question: str | None = None) -> tuple[str, str]:
    """Shared identity and label consistency check for CPU and GPU deduplication."""
    sample = job.sample
    key = digest(_identity(job, question))
    label = digest(
        [
            sample.gold_answer,
            sample.answer_aliases,
            sample.requires_both,
            sample.answer_only,
            sample.hints,
        ]
    )
    return key, label


def _insert(db: sqlite3.Connection, job: Job, question: str | None = None) -> bool:
    key, label = job_key_label(job, question)
    sample = job.sample
    cursor = db.execute(
        "INSERT OR IGNORE INTO jobs (key, kind, label, payload, sample_id) VALUES (?,?,?,?,?)",
        (key, job.kind, label, job.model_dump_json(), sample.sample_id),
    )
    if job.kind == "sft" and not cursor.rowcount:
        first = db.execute("SELECT label FROM jobs WHERE key=?", (key,)).fetchone()[0]
        if first != label:
            raise ValueError(
                "Conflicting labels or settings for the same ordered images and question"
            )
    return bool(cursor.rowcount)


def _batch(db: sqlite3.Connection, settings: PipelineSettings, batch: list[Job]) -> int:
    # Only the public question is sent to the text engine. For captions the actual
    # input is the image pair, even when the source row also contains QA fields.
    policy = settings.curation
    if not policy:
        for job in batch:
            _insert(db, job)
        return 0
    if settings.sft:
        keys = engine.process(policy, [job.sample.question for job in batch], output=False)
    else:
        keys = [None] * len(batch)
    filtered = 0
    for job, key in zip(batch, keys, strict=True):
        if key is None and settings.sft:
            filtered += 1
            reason = "input_length"
        elif not _insert(db, job, key):
            reason = "input_duplicate"
        else:
            continue
        db.execute("INSERT INTO input_exclusions VALUES (?,?)", (job.sample.sample_id, reason))
    return filtered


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
    # Python callers can mutate nested settings after the original validation.
    settings = PipelineSettings.model_validate(settings.model_dump())
    policy = settings.curation
    engine.require(policy)
    if policy and not resume:
        db.execute(
            "CREATE TABLE input_exclusions (sample_id TEXT PRIMARY KEY, reason TEXT NOT NULL)"
        )
    batch_size = policy.batch_size if policy else 1
    batch = []
    fingerprint = sha256()
    rows = filtered = 0
    for file, line_no, line in lines(path):
        if not line.strip():
            continue
        try:
            sample = Sample.model_validate_json(line)
            if settings.backend == "codex" and any("://" in ref for ref in sample.images):
                raise ValueError("The Codex CLI requires local images")
            ids = [identify(root, ref)[0] for ref in sample.images]
            # Fingerprint every source row, including rows excluded by curation.
            empty = {k for k in ("hints", "caption_conditions") if not getattr(sample, k)}
            fingerprint.update(digest([sample.model_dump(exclude=empty), ids]).encode())
            if not resume:
                db.execute("INSERT INTO samples VALUES (?)", (sample.sample_id,))
                for image_id in ids:
                    _check_split(db, "image:" + image_id, sample.split)
                if sample.source_id:
                    _check_split(db, "source:" + sample.source_id, sample.split)
                batch.append(job_for_sample(sample, ids, settings))
                if len(batch) == batch_size:
                    filtered += _batch(db, settings, batch)
                    batch.clear()
        except sqlite3.IntegrityError as exc:
            raise ValueError(f"{file}:{line_no} duplicate sample_id") from exc
        except (ValueError, OSError, Image.DecompressionBombError) as exc:
            raise ValueError(f"{file}:{line_no} {exc}") from exc
        rows += 1
        if rows == limit:
            break
    if batch:
        filtered += _batch(db, settings, batch)
    counts = dict(db.execute("SELECT kind, COUNT(*) FROM jobs GROUP BY kind"))
    if not counts and not (policy and rows):
        raise ValueError("No jobs. Check input rows and enabled task types.")
    return {
        "input_sha256": fingerprint.hexdigest(),
        "rows": rows,
        "jobs": counts,
        "duplicates": rows - filtered - sum(counts.values()) if not resume else None,
        **({"input_filtered": filtered} if policy and not resume else {}),
    }
