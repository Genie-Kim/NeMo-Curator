"""Provider-reported usage shared by CLI reports, checkpoint exports and the monitor."""

import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

from .reader import snapshot

_FIELDS = ("input_tokens", "output_tokens", "total_tokens", "cost_usd")
_CALL = "c.elapsed_ms, c.failed, c.input_tokens, c.output_tokens, c.total_tokens, c.cost_usd"


def prepare_usage(db: sqlite3.Connection) -> None:
    """Add instrumentation without changing historical event rows or recipe fingerprints."""
    if "usage_partial" not in {col[1] for col in db.execute("PRAGMA table_info(run)")}:
        db.execute("ALTER TABLE run ADD COLUMN usage_partial INTEGER DEFAULT 1")
    previous = db.execute("SELECT stage FROM events ORDER BY id DESC LIMIT 1").fetchone()
    if previous and previous[0] not in ("completed", "stopped", "error"):
        # A crashed process can leave unreported requests in flight. Never turn a
        # subtotal into a fully attributed per-acceptance cost after resuming.
        db.execute("UPDATE run SET usage_partial = 1")
    db.execute(
        "CREATE TABLE IF NOT EXISTS event_ranges (event_id INTEGER PRIMARY KEY, "
        "range_id TEXT NOT NULL, draw_index INTEGER NOT NULL)"
    )
    # A single score_rollout event can invoke multiple independent judge rubrics.
    db.execute(
        "CREATE TABLE IF NOT EXISTS model_calls (id INTEGER PRIMARY KEY, event_id INTEGER NOT NULL, "
        "elapsed_ms REAL NOT NULL, failed INTEGER NOT NULL, input_tokens INTEGER, "
        "output_tokens INTEGER, total_tokens INTEGER, cost_usd REAL)"
    )
    db.execute("CREATE INDEX IF NOT EXISTS calls_by_event ON model_calls(event_id)")
    # Materialized totals bound the cost of polling and never include prompt text.
    db.execute(
        "CREATE TABLE IF NOT EXISTS node_usage (node TEXT PRIMARY KEY, counters TEXT NOT NULL)"
    )


def _count(elapsed_ms, failed, *fields) -> Counter:
    stats = Counter(calls=1, errors=int(failed), elapsed_ms=elapsed_ms)
    for key, value in zip(_FIELDS, fields, strict=True):
        if value is not None:
            stats[key] = value
            stats[key + "_reports"] = 1
    return stats


def record_calls(db: sqlite3.Connection, calls: list[tuple]) -> None:
    """Append individual measurements and update counters in the scheduler's transaction."""
    totals = defaultdict(Counter)
    rows = []
    for event_id, node, elapsed_ms, failed, usage in calls:
        values = (elapsed_ms, int(failed), *(usage.get(k) for k in _FIELDS))
        rows.append((event_id, *values))
        totals[node].update(_count(*values))
    db.executemany(
        "INSERT INTO model_calls (event_id,elapsed_ms,failed,input_tokens,output_tokens,"
        "total_tokens,cost_usd) VALUES (?,?,?,?,?,?,?)",
        rows,
    )
    for node, counts in totals.items():
        previous = db.execute("SELECT counters FROM node_usage WHERE node=?", (node,)).fetchone()
        if previous:
            counts.update(json.loads(previous[0]))
        db.execute("INSERT OR REPLACE INTO node_usage VALUES (?,?)", (node, json.dumps(counts)))


def _tracked(db: sqlite3.Connection) -> bool:
    return bool(
        db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='node_usage'"
        ).fetchone()
    )


def _summary(stats: Counter) -> dict:
    # Counters default to 0. Use get for optional measurements to distinguish absent from free.
    return {
        "calls": stats["calls"],
        "errors": stats["errors"],
        "elapsed_ms": round(stats["elapsed_ms"], 3),
        **{key: stats.get(key) for key in _FIELDS},
        "reported": {key: stats[key + "_reports"] for key in _FIELDS},
    }


def _call(row) -> dict:
    return {
        "elapsed_ms": row[0],
        "failed": bool(row[1]),
        **dict(zip(_FIELDS, row[2:], strict=True)),
    }


def attach_details(db: sqlite3.Connection, events: list[dict]) -> None:
    """Load just the requested page. Older timelines contain only the original stage data."""
    if not events or not _tracked(db):
        return
    by_id = {event["id"]: event for event in events}
    keys = ",".join("?" for _ in events)
    for event, section, draw in db.execute(
        f"SELECT event_id,range_id,draw_index FROM event_ranges WHERE event_id IN ({keys})",
        tuple(by_id),
    ):
        by_id[event].update(range_id=section, draw_index=draw)
    for row in db.execute(
        f"SELECT c.event_id,{_CALL} FROM model_calls c WHERE c.event_id IN ({keys}) "
        "ORDER BY c.event_id,c.id",
        tuple(by_id),
    ):
        by_id[row[0]].setdefault("calls", []).append(_call(row[1:]))


def usage_summary(db: sqlite3.Connection, accepted: int, *, job_id: int | None = None) -> dict:
    if not _tracked(db):
        return {"tracked": False}
    partial = bool(db.execute("SELECT usage_partial FROM run").fetchone()[0])
    per_node = defaultdict(Counter)
    history = []
    if job_id is None:
        for node, data in db.execute("SELECT node,counters FROM node_usage ORDER BY node"):
            per_node[node].update(json.loads(data))
    else:
        for row in db.execute(
            f"SELECT e.id,e.ts,e.stage,r.range_id,r.draw_index,{_CALL} "
            "FROM events e JOIN model_calls c ON c.event_id=e.id "
            "LEFT JOIN event_ranges r ON r.event_id=e.id "
            "WHERE e.job_id=? ORDER BY e.id,c.id",
            (job_id,),
        ):
            per_node[row[2]].update(_count(*row[5:]))
            history.append(
                {
                    "event_id": row[0],
                    "ts": row[1],
                    "node": row[2],
                    "range_id": row[3],
                    "draw_index": row[4],
                    **_call(row[5:]),
                }
            )
    totals = Counter()
    for stats in per_node.values():
        totals.update(stats)
    full_cost = not partial and totals["calls"] and totals["cost_usd_reports"] == totals["calls"]
    return {
        "tracked": True,
        "partial_history": partial,
        "totals": _summary(totals),
        "by_node": {node: _summary(stats) for node, stats in per_node.items()},
        "cost_per_accepted_usd": totals["cost_usd"] / accepted if accepted and full_cost else None,
        **({"history": history} if job_id is not None else {}),
    }


def usage_report(directory: Path, *, sample: str | None = None) -> dict:
    """Read a consistent live snapshot without opening any provider or creating a database."""
    if not (directory / "state.sqlite3").is_file():
        raise ValueError("Expected a run directory with a checkpoint")
    with snapshot(directory, timeout=5) as db:
        if not _tracked(db):
            return {"tracked": False}
        if sample is None:
            accepted = db.execute("SELECT count(*) FROM jobs WHERE status='accepted'").fetchone()[0]
            return usage_summary(db, accepted)
        job = db.execute("SELECT id,status FROM jobs WHERE sample_id=?", (sample,)).fetchone()
        if job is None:
            raise ValueError("Sample not found in this run")
        return usage_summary(db, int(job[1] == "accepted"), job_id=job[0])
