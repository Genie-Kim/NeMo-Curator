"""Workers enqueue stage transitions and measurements. Only the scheduler touches SQLite."""

import sqlite3
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from queue import Empty, SimpleQueue
from time import perf_counter, time

from ..backend import Backend, Request, capture_usage
from .store import encode
from .usage import record_calls

_INSERT = "INSERT INTO events (ts, job_id, stage, attempt) VALUES (?, ?, ?, ?)"
_RANGE: ContextVar[tuple[str, int] | None] = ContextVar("rollout_range", default=None)


@contextmanager
def rollout_context(range_id: str, draw_index: int):
    """Associate every stage, including local checks, with its current independent draw."""
    token = _RANGE.set((range_id, draw_index))
    try:
        yield
    finally:
        _RANGE.reset(token)


def lifecycle(db: sqlite3.Connection, stage: str) -> None:
    with db:
        db.execute(_INSERT, (time(), None, stage, 0))


@dataclass
class _Stage:
    ts: float
    job_id: int
    node: str
    attempt: int
    scope: tuple[str, int] | None
    # Set only by the scheduler. Completion records reference the queued stage
    # even when a long request finishes on a different scheduler tick.
    event_id: int | None = None


@dataclass(frozen=True)
class _Call:
    stage: _Stage
    elapsed_ms: float
    failed: bool
    usage: dict


class MeteredJob:
    """Pair the existing two-argument stage callback with a per-job backend decorator."""

    def __init__(self, backend: Backend, stages: "Stages", row_id: int):
        self.backend = backend
        self.stages = stages
        self.row_id = row_id
        self.current: _Stage | None = None

    def report(self, stage: str, attempt: int):
        self.current = self.stages.report(self.row_id, stage, attempt)

    def generate(self, request: Request) -> dict:
        if self.current is None or self.current.node != request.operation:
            self.report(request.operation, 1)
        started = perf_counter()
        failed = True
        with capture_usage() as usage:
            try:
                result = self.backend.generate(request)
                failed = False
                return result
            finally:
                duration = round((perf_counter() - started) * 1000, 3)
                self.stages.record(_Call(self.current, duration, failed, usage))


class Stages:
    def __init__(self):
        self._events: SimpleQueue[_Stage | _Call] = SimpleQueue()

    def report(self, row_id: int, stage: str, attempt: int) -> _Stage:
        event = _Stage(time(), row_id, stage, attempt, _RANGE.get())
        self._events.put(event)
        return event

    def record(self, call: _Call) -> None:
        self._events.put(call)

    def flush(self, db: sqlite3.Connection, results: dict[int, dict]) -> None:
        """Persist one scheduler tick. At most one indexed update per active job."""
        for row_id, result in results.items():
            self.report(row_id, result["status"], len(result["attempts"]))
        events = []
        while True:
            try:
                events.append(self._events.get_nowait())
            except Empty:
                break
        if not events:
            return
        latest = {}
        calls = []
        scopes = []
        with db:
            for event in events:
                if isinstance(event, _Call):
                    calls.append(
                        (
                            event.stage.event_id,
                            event.stage.node,
                            event.elapsed_ms,
                            event.failed,
                            event.usage,
                        )
                    )
                    continue
                latest[event.job_id] = event
                params = (event.ts, event.job_id, event.node, event.attempt)
                event.event_id = db.execute(_INSERT, params).lastrowid
                if event.scope:
                    scopes.append((event.event_id, *event.scope))
            db.executemany("INSERT INTO event_ranges VALUES (?,?,?)", scopes)
            if calls:
                record_calls(db, calls)
            rows = []
            for row_id, stage in latest.items():
                result = results.get(row_id)
                status = result["status"] if result else "pending"
                rows.append(
                    (
                        stage.ts,
                        stage.node,
                        stage.attempt,
                        status,
                        encode(result) if result else None,
                        row_id,
                    )
                )
            db.executemany(
                "UPDATE jobs SET updated_at=?, stage=?, attempt=?, status=?, result=? WHERE id=?",
                rows,
            )
