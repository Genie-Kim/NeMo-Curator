"""Workers report only stage names. The scheduler commits events and job state together."""

import sqlite3
from queue import Empty, SimpleQueue
from time import time

from .store import encode

_INSERT = "INSERT INTO events (ts, job_id, stage, attempt) VALUES (?, ?, ?, ?)"


def lifecycle(db: sqlite3.Connection, stage: str) -> None:
    with db:
        db.execute(_INSERT, (time(), None, stage, 0))


class Stages:
    def __init__(self):
        self._events: SimpleQueue[tuple[float, int, str, int]] = SimpleQueue()

    def report(self, row_id: int, stage: str, attempt: int) -> None:
        self._events.put((time(), row_id, stage, attempt))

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
        latest = {event[1]: event for event in events}
        rows = []
        for ts, row_id, stage, attempt in latest.values():
            result = results.get(row_id)
            status = result["status"] if result else "pending"
            rows.append((ts, stage, attempt, status, encode(result) if result else None, row_id))
        with db:
            db.executemany(_INSERT, events)
            db.executemany(
                "UPDATE jobs SET updated_at=?, stage=?, attempt=?, status=?, result=? WHERE id=?",
                rows,
            )
