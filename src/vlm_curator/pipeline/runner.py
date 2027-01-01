"""Bounded job scheduling and the public Python entry points."""

import sqlite3
import sys
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import closing, contextmanager
from pathlib import Path

from ..backend import Backend, BackendError, OpenAIBackend
from ..config import Config
from ..recipe import Prompts
from .export import export, write_json
from .inference import Generator
from .store import checkpoint, initialize, pending, save


@contextmanager
def open_backend(config: Config):
    if config.pipeline.backend == "openai":
        with closing(OpenAIBackend(config.teacher, config.judge)) as client:
            yield client
    elif config.pipeline.backend == "codex":
        from ..codex import CodexBackend

        yield CodexBackend(config.teacher, config.judge)
    else:
        from ..nvidia import NvidiaBackend

        yield NvidiaBackend(
            config.teacher, config.judge, curator=config.pipeline.backend == "curator"
        )


def _schedule(
    db: sqlite3.Connection, generator: Generator, progress: Callable[[int, int], None] | None
):
    workers = generator.settings.workers
    jobs = pending(db)
    query = "SELECT COUNT(*) FROM jobs WHERE status IN ('pending','failed')"
    total = db.execute(query).fetchone()[0]
    done = failures = 0
    active = {}
    halt = None
    with ThreadPoolExecutor(max_workers=workers) as pool:
        try:
            while True:
                while len(active) < workers and not generator.stop.is_set():
                    item = next(jobs, None)
                    if item is None:
                        break
                    row_id, job = item
                    active[pool.submit(generator.run, job)] = row_id
                if not active:
                    break
                finished, _ = wait(active, return_when=FIRST_COMPLETED)
                for future in finished:
                    result = future.result()
                    save(db, active.pop(future), result)
                    if result["status"] == "pending":
                        continue
                    failures = failures + 1 if result["status"] == "failed" else 0
                    if result.get("fatal"):
                        halt = result["error"]
                    elif failures >= generator.settings.failure_limit and not halt:
                        halt = f"{failures} consecutive failures. Last error: {result['error']}"
                        generator.stop.set()
                    done += 1
                    if progress:
                        progress(done, total)
        except KeyboardInterrupt:
            # Finish only requests already in progress. Leave partial jobs for --resume.
            generator.stop.set()
            for future, row_id in active.items():
                if not future.cancel():
                    save(db, row_id, future.result())
            raise
    if halt:
        raise BackendError(f"{halt} Check failed.jsonl before resuming.")


def validate(
    config: Config, source: Path, *, limit: int | None = None, prompts: Prompts | None = None
) -> dict:
    prompts = prompts or Prompts.from_settings(config.pipeline)
    root = config.pipeline.image_root or source.resolve().parent
    # SQLite's empty filename creates a temporary, automatically removed on-disk database.
    with closing(sqlite3.connect("")) as db:
        meta = initialize(db, source, root, config, prompts, limit, False)
    return {k: v for k, v in meta.items() if k not in {"config", "templates"}}


def run(
    config: Config,
    source: Path,
    output: Path,
    *,
    limit: int | None = None,
    resume: bool = False,
    backend: Backend | None = None,
    progress: Callable[[int, int], None] | None = None,
    prompts: Prompts | None = None,
    expected_input: str | None = None,
    prompt_version: str | None = None,
) -> dict:
    """Execute a manifest. Caller owns a supplied backend; otherwise connections are managed here."""
    prompts = prompts or Prompts.from_settings(config.pipeline)
    root = config.pipeline.image_root or source.resolve().parent
    with checkpoint(output, source, root, config, prompts, limit, resume) as (db, meta):
        if expected_input and meta["input_sha256"] != expected_input:
            raise ValueError("Input changed during the experiment")
        runtime = {
            role: getattr(config, role).model_dump(include={"timeout", "retries", "api_key_env"})
            for role in ("teacher", "judge")
        }
        write_json(
            output / "run.json",
            {
                **meta,
                **({"prompt_version": prompt_version} if prompt_version else {}),
                "workers": config.pipeline.workers,
                "failure_limit": config.pipeline.failure_limit,
                "transport": runtime,
            },
        )
        try:
            if backend is not None:
                _schedule(db, Generator(backend, prompts, config.pipeline, root), progress)
            else:
                with open_backend(config) as client:
                    _schedule(db, Generator(client, prompts, config.pipeline, root), progress)
        except (KeyboardInterrupt, Exception):
            # Already committed jobs remain valid. Make pending items visible to operators.
            export(db, output, meta)
            raise
        return export(db, output, meta)


def show_progress(done: int, total: int) -> None:
    if done == 1 or done % 100 == 0 or done == total:
        print(f"[{done}/{total}] jobs completed", file=sys.stderr, flush=True)
