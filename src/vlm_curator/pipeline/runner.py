"""Bounded job scheduling and the public Python entry points."""

import sqlite3
import sys
from collections.abc import Callable, Iterable
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack, closing, contextmanager, nullcontext
from dataclasses import dataclass, replace
from pathlib import Path
from threading import Event

from ..backend import Backend, BackendError, OpenAIBackend, Request
from ..config import Config
from ..recipe import Prompts
from ..workflow.compiler import compile_plan
from ..workflow.registry import node_spec
from .export import export, write_json
from .inference import Generator
from .store import checkpoint, initialize, pending
from .telemetry import MeteredJob, Stages, lifecycle


@contextmanager
def _provider(config: Config):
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


@dataclass(frozen=True)
class _NodeBackends:
    default: Backend
    clients: dict[str, Backend]

    def generate(self, request: Request) -> dict:
        return self.clients.get(request.operation, self.default).generate(request)


@contextmanager
def open_backend(config: Config, *, extra_operations: Iterable[str] = ()):
    """Share one client per configured operation across workers and retries."""
    with ExitStack() as stack:
        default = stack.enter_context(_provider(config))
        clients = {}
        variants = dict(config.pipeline.node_models)
        if workflow := config.pipeline.workflow:
            active = {node.id for node in workflow.nodes}
            active.update(extra_operations)
            variants = {op: model for op, model in variants.items() if op in active}
            variants.update({n.id: n.model for n in workflow.nodes if n.model is not None})
        for operation, model in variants.items():
            role = node_spec(operation).role
            if role is None:
                raise ValueError("Only model nodes can override an endpoint")
            endpoint = getattr(config, role).model_copy(update=model.model_dump())
            variant = config.model_copy(update={role: endpoint})
            clients[operation] = stack.enter_context(_provider(variant))
        yield _NodeBackends(default, clients) if clients else default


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
    stages = Stages()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        try:
            while True:
                while len(active) < workers and not generator.stop.is_set():
                    item = next(jobs, None)
                    if item is None:
                        break
                    row_id, job = item
                    # Each worker has a stage cursor. The compiled plan and providers are shared.
                    meter = MeteredJob(generator.backend, stages, row_id)
                    worker = replace(generator, backend=meter)
                    active[pool.submit(worker.run, job, meter.report)] = row_id
                if not active:
                    break
                # Publish stage changes even while all model calls are in flight.
                finished, _ = wait(active, timeout=0.15, return_when=FIRST_COMPLETED)
                results = {active[future]: future.result() for future in finished}
                stages.flush(db, results)
                for future in finished:
                    del active[future]
                for result in results.values():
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
        except (KeyboardInterrupt, Exception):
            # Finish only requests already in progress. Leave partial jobs for --resume.
            generator.stop.set()
            pool.shutdown(wait=True, cancel_futures=True)
            remaining = {}
            for future, row_id in active.items():
                if future.cancelled() or future.exception() is not None:
                    remaining[row_id] = {"status": "pending", "attempts": []}
                else:
                    remaining[row_id] = future.result()
            stages.flush(db, remaining)
            raise
    if halt:
        raise BackendError(f"{halt} Check failed.jsonl before resuming.")


def _image_root(config: Config, source: Path) -> Path:
    if config.pipeline.image_root:
        return config.pipeline.image_root
    path = source.resolve()
    return path if path.is_dir() else path.parent


def validate(
    config: Config, source: Path, *, limit: int | None = None, prompts: Prompts | None = None
) -> dict:
    compile_plan(config.pipeline).require_valid()
    prompts = prompts or Prompts.from_settings(config.pipeline)
    root = _image_root(config, source)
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
    stop: Event | None = None,
) -> dict:
    """Execute a manifest. Setting stop drains in-flight calls and exports resumable work."""
    plan = compile_plan(config.pipeline)
    plan.require_valid()
    stop = stop if stop is not None else Event()
    prompts = prompts or Prompts.from_settings(config.pipeline)
    root = _image_root(config, source)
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
                "limit": limit,
                "failure_limit": config.pipeline.failure_limit,
                "transport": runtime,
            },
        )
        lifecycle(db, "resumed" if resume else "started")
        try:
            try:
                if not stop.is_set() and meta["jobs"]:
                    provider = nullcontext(backend) if backend is not None else open_backend(config)
                    with provider as client:
                        generator = Generator(
                            client, prompts, config.pipeline, root, stop, plan=plan
                        )
                        _schedule(db, generator, progress)
            finally:
                # Include committed results and pending items even after a backend error.
                lifecycle(db, "exporting")
                summary = export(db, output, meta)
        except KeyboardInterrupt:
            lifecycle(db, "stopped")
            raise
        except Exception:
            lifecycle(db, "error")
            raise
        lifecycle(db, "stopped" if stop.is_set() else "completed")
        return summary


def show_progress(done: int, total: int) -> None:
    if done == 1 or done % 100 == 0 or done == total:
        print(f"[{done}/{total}] jobs completed", file=sys.stderr, flush=True)
