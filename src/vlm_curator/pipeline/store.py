"""Single-writer checkpoint store. Worker threads never open the database."""

import json
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path

from ..config import Config
from ..models import Job
from ..profiles import BANDS
from ..recipe import Prompts
from .manifest import digest, prepare

SCHEMA = """
CREATE TABLE samples (id TEXT PRIMARY KEY);
CREATE TABLE sources (key TEXT PRIMARY KEY, split TEXT);
CREATE TABLE jobs (
    id INTEGER PRIMARY KEY, key TEXT UNIQUE, kind TEXT, label TEXT, payload TEXT,
    status TEXT DEFAULT 'pending', result TEXT
);
CREATE TABLE run (meta TEXT);
"""


def encode(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


@contextmanager
def locked_output(directory: Path):
    import fcntl

    directory.mkdir(exist_ok=True, parents=True)
    with (directory / ".lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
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
    if config.pipeline.conditioning == "blind":
        settings["pipeline"].pop("conditioning")
    if not config.pipeline.blind_retry:
        settings["pipeline"].pop("blind_retry")
    if not config.pipeline.profiles:
        for key in ("profiles", "profile_mode", "profile_seed"):
            settings["pipeline"].pop(key)
    # Reference v2 requires an explicit source-disclosure check from the reviewer.
    version = 2 if config.pipeline.conditioning == "reference" else 1
    if config.pipeline.profiles:
        version = 3  # Language, public SFT instructions and length/term checks.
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
        db.execute("INSERT INTO run VALUES (?)", (encode(meta),))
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
                staging.replace(target)
            finally:
                staging.unlink(missing_ok=True)
        with closing(sqlite3.connect(target)) as db:
            if resume:
                meta = initialize(db, source, root, config, prompts, limit, True)
            yield db, meta


def pending(db: sqlite3.Connection) -> Iterator[tuple[int, Job]]:
    last = 0
    while rows := db.execute(
        "SELECT id, payload FROM jobs WHERE id>? AND status IN ('pending','failed') ORDER BY id LIMIT 256",
        (last,),
    ).fetchall():
        for last, payload in rows:
            yield last, Job.model_validate_json(payload)


def save(db: sqlite3.Connection, row_id: int, result: dict) -> None:
    with db:
        db.execute(
            "UPDATE jobs SET status=?, result=? WHERE id=?",
            (result["status"], encode(result), row_id),
        )
