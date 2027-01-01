"""Single-writer checkpoint store. Worker threads never open the database."""

import json
import sqlite3
from collections.abc import Iterator
from contextlib import ExitStack, closing, contextmanager
from pathlib import Path

from ..config import Config
from ..models import Job
from ..profiles import BANDS
from ..recipe import Prompts
from .lease import exclusive
from .manifest import digest, prepare
from .usage import prepare_usage

SCHEMA = """
CREATE TABLE samples (id TEXT PRIMARY KEY);
CREATE TABLE sources (key TEXT PRIMARY KEY, split TEXT);
CREATE TABLE jobs (
    id INTEGER PRIMARY KEY, key TEXT UNIQUE, kind TEXT, label TEXT, payload TEXT, sample_id TEXT NOT NULL,
    status TEXT DEFAULT 'pending', result TEXT,
    stage TEXT DEFAULT 'pending', attempt INTEGER DEFAULT 0, updated_at REAL
);
CREATE TABLE run (meta TEXT, usage_partial INTEGER DEFAULT 0);
"""


def encode(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _prepare_history(db: sqlite3.Connection) -> None:
    """Upgrade compatible checkpoints only after validating the input and recipe."""
    with db:
        db.execute("BEGIN")
        columns = {column[1] for column in db.execute("PRAGMA table_info(jobs)")}
        if "stage" not in columns:
            db.execute("ALTER TABLE jobs ADD COLUMN stage TEXT DEFAULT 'pending'")
            db.execute("ALTER TABLE jobs ADD COLUMN attempt INTEGER DEFAULT 0")
            db.execute("ALTER TABLE jobs ADD COLUMN updated_at REAL")
            db.execute(
                "UPDATE jobs SET stage=status, attempt=json_array_length(result, '$.attempts') "
                "WHERE result IS NOT NULL"
            )
        if "sample_id" not in columns:
            db.execute("ALTER TABLE jobs ADD COLUMN sample_id TEXT")
            db.execute("UPDATE jobs SET sample_id=json_extract(payload, '$.sample.sample_id')")
        db.execute(
            "CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY, ts REAL NOT NULL, "
            "job_id INTEGER, stage TEXT NOT NULL, attempt INTEGER NOT NULL)"
        )
        db.execute("CREATE INDEX IF NOT EXISTS events_job ON events(job_id)")
        db.execute("CREATE INDEX IF NOT EXISTS events_stage_time ON events(stage, ts)")
        prepare_usage(db)
        db.execute("CREATE INDEX IF NOT EXISTS jobs_status ON jobs(status, stage)")
        db.execute("CREATE INDEX IF NOT EXISTS jobs_stage ON jobs(stage)")
        db.execute("CREATE INDEX IF NOT EXISTS jobs_kind ON jobs(kind, status, stage)")
        db.execute("CREATE UNIQUE INDEX IF NOT EXISTS jobs_sample ON jobs(sample_id)")
        # An unclean shutdown may have left a pending job with an in-flight stage.
        db.execute(
            "UPDATE jobs SET stage='pending', attempt=0, updated_at=NULL "
            "WHERE status='pending' AND stage<>'pending'"
        )


@contextmanager
def locked_output(directory: Path):
    directory.mkdir(exist_ok=True, parents=True)
    with ExitStack() as stack:
        try:
            stack.enter_context(exclusive(directory / ".lock"))
        except BlockingIOError as exc:
            raise ValueError(f"Another run is using {directory}") from exc
        yield


def initialize(
    db: sqlite3.Connection,
    source: Path,
    root: Path,
    config: Config,
    prompts: Prompts,
    limit: int | None,
    resume: bool,
) -> dict:
    # Transient failures can be fixed by changing timeouts or credentials on resume.
    transport = {"timeout", "retries", "api_key_env"}
    settings = config.model_dump(
        mode="json",
        exclude={
            "pipeline": {"workers", "prompt_dir", "image_root", "failure_limit"},
            "teacher": transport,
            "judge": transport,
        },
    )
    # Keep pre-conditioning checkpoints resumable under the default recipe.
    if not config.pipeline.curation:
        settings["pipeline"].pop("curation")
    if config.pipeline.quality_mode == "production":
        settings["pipeline"].pop("quality_mode")
    if config.pipeline.conditioning == "blind":
        settings["pipeline"].pop("conditioning")
    if not config.pipeline.blind_retry:
        settings["pipeline"].pop("blind_retry")
    if not config.pipeline.node_models:
        settings["pipeline"].pop("node_models")
    if config.pipeline.workflow is None:
        settings["pipeline"].pop("workflow")
    else:
        settings["pipeline"]["workflow"] = config.pipeline.workflow.model_dump(
            mode="json", exclude_none=True
        )
    if config.pipeline.rollouts:
        settings["pipeline"]["rollouts"] = [
            r.model_dump(mode="json", exclude_none=True) for r in config.pipeline.rollouts
        ]
    else:
        settings["pipeline"].pop("rollouts")
    if not config.pipeline.profiles:
        for key in ("profiles", "profile_mode", "profile_seed"):
            settings["pipeline"].pop(key)
    # Reference v2 requires an explicit source-disclosure check from the reviewer.
    version = 2 if config.pipeline.conditioning == "reference" else 1
    if config.pipeline.profiles:
        version = 3  # Language, public SFT instructions and length/term checks.
    if not config.pipeline.sft:
        # Old caption plans could schedule multiple rows per sample or use a
        # single image of a pair. Never resume those with the joint caption policy.
        version = 5
    if config.pipeline.rollouts:
        version = 6  # Pre-selection filters affect both SFT and caption winners.
    if config.pipeline.curation:
        version = 7  # Optional dataset-wide input and export policy.
    recipe = {"format": version, "config": settings, "templates": prompts.templates}
    if config.pipeline.profiles:
        recipe["length_bands"] = BANDS
    if not resume:
        db.executescript(SCHEMA)
    with db:
        plan = prepare(db, source, root, config.pipeline, limit, resume=resume)
        if resume:
            meta = json.loads(db.execute("SELECT meta FROM run").fetchone()[0])
            if (
                plan["input_sha256"] != meta["input_sha256"]
                or digest(recipe) != meta["recipe_sha256"]
            ):
                raise ValueError("Input or recipe changed. Choose a new --output for this variant.")
            return meta
        meta = {
            **plan,
            **recipe,
            "recipe_sha256": digest(recipe),
            "prompt_sha256": digest(prompts.templates),
        }
        db.execute("INSERT INTO run (meta) VALUES (?)", (encode(meta),))
        return meta


@contextmanager
def checkpoint(
    directory: Path,
    source: Path,
    root: Path,
    config: Config,
    prompts: Prompts,
    limit: int | None,
    resume: bool,
):
    """Publish a new database only after validating the complete input."""
    with locked_output(directory):
        target = directory / "state.sqlite3"
        if resume and not target.is_file():
            raise ValueError("No checkpoint found for --resume")
        if not resume and any(p.name != ".lock" for p in directory.iterdir()):
            raise ValueError(
                "Output directory is not empty. Use --resume or choose another directory."
            )
        if not resume:
            staging = directory / ".preparing.sqlite3"
            try:
                with closing(sqlite3.connect(staging)) as db:
                    meta = initialize(db, source, root, config, prompts, limit, False)
                    _prepare_history(db)
                staging.replace(target)
            finally:
                staging.unlink(missing_ok=True)
        # Accommodate a monitor scanning a large checkpoint in a read transaction.
        with closing(sqlite3.connect(target, timeout=60)) as db:
            if resume:
                meta = initialize(db, source, root, config, prompts, limit, True)
                _prepare_history(db)
            yield db, meta


def pending(db: sqlite3.Connection) -> Iterator[tuple[int, Job]]:
    # Seek from the previous rowid. A status index would re-sort the entire remaining
    # queue for each batch, making long runs quadratic in the number of jobs.
    last = 0
    while rows := db.execute(
        "SELECT id, payload FROM jobs NOT INDEXED WHERE id>? AND status IN ('pending','failed') "
        "ORDER BY id LIMIT 256",
        (last,),
    ).fetchall():
        for last, payload in rows:
            yield last, Job.model_validate_json(payload)
