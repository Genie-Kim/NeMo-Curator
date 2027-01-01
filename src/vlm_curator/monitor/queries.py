"""Read checkpoint snapshots without touching the writer or copying whole audit logs."""

import json
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

from ..config import PipelineSnapshot
from ..models import Job
from ..pipeline.export import exports_training, rollout_results, training_row
from ..pipeline.lease import file_busy
from ..pipeline.media import identify
from ..pipeline.reader import snapshot
from ..pipeline.usage import attach_details, usage_summary
from ..recipes.versions import named_path
from ..workflow import recorded_workflow

TERMINAL = ("accepted", "rejected", "failed")
BUSY = ("starting", "running", "stopping")


def has_events(db):
    return bool(
        db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='events'").fetchone()
    )


def public_config(config, *, detail=True):
    """Allowlist display fields. Omit endpoint addresses, credentials and local paths."""
    pipeline = PipelineSnapshot.model_validate(config["pipeline"]).model_dump(
        mode="json", exclude_unset=True, exclude={"image_root", "prompt_dir"}
    )
    # Use the run snapshot, including for checkpoints from before graph editing.
    graph = recorded_workflow(pipeline)
    workflow = graph.model_dump(mode="json", exclude_none=True)
    if not detail:
        # Avoid polling every dataset's instructions on the dashboard.
        for node in workflow["nodes"]:
            node.pop("prompt", None)
        if specs := pipeline.get("rollouts"):
            pipeline["rollouts"] = [
                {
                    **spec,
                    "rubrics": [
                        {k: v for k, v in rule.items() if k != "prompt"} for rule in spec["rubrics"]
                    ],
                }
                for spec in specs
            ]
    return {
        "pipeline": {
            **pipeline,
            "workflow": workflow,
        },
        **{
            role: {
                k: v
                for k, v in config[role].items()
                if k in {"model", "effort", "temperature", "max_tokens"}
            }
            for role in ("teacher", "judge")
        },
    }


@lru_cache(maxsize=256)
def _stats(path: Path, generation: tuple):
    # Completed runs stay cacheable across polls. An atomic replacement changes the inode.
    with snapshot(path) as db:
        history = has_events(db)
        stages = dict(
            db.execute(
                "SELECT stage, count(*) FROM jobs GROUP BY stage"
                if history
                else "SELECT status, count(*) FROM jobs GROUP BY status"
            )
        )
        checks = {}
        if stages.get("check"):
            checks = dict(
                db.execute(
                    "SELECT CASE WHEN kind='sft' THEN 'check-solve' ELSE 'check-caption' END, "
                    "count(*) FROM jobs WHERE stage='check' GROUP BY 1"
                )
            )
        first = last = None
        if history:
            first = db.execute("SELECT ts FROM events ORDER BY id LIMIT 1").fetchone()
            last = db.execute("SELECT ts,stage FROM events ORDER BY id DESC LIMIT 1").fetchone()
        meta = json.loads(db.execute("SELECT meta FROM run").fetchone()[0])
        usage = usage_summary(db, stages.get("accepted", 0))
    return {
        "stages": stages,
        "checks": checks,
        "rows": meta["rows"],
        "jobs": meta["jobs"],
        "total": sum(stages.values()),
        "history": history,
        "start": first[0] if first else None,
        "update": last[0] if last else generation[1] / 1e9,
        "last": last[1] if last else None,
        "config": public_config(meta["config"]),
        "templates": meta["templates"],
        "hash": meta["prompt_sha256"],
        "recipe_hash": meta.get("recipe_sha256"),
        "usage": usage,
    }


def run_metadata(path: Path) -> dict:
    run_json = named_path(path, "run.json")
    return json.loads(run_json.read_text(encoding="utf-8")) if run_json.is_file() else {}


def _curation_report(path: Path, recipe_hash: str | None) -> dict | None:
    summary = named_path(path, "summary.json")
    if not summary.is_file() or not recipe_hash:
        return None
    saved = json.loads(summary.read_text(encoding="utf-8"))
    fields = (
        "input_filtered",
        "input_duplicates",
        "output_filtered",
        "output_duplicates",
        "exported",
        "shards",
    )
    counts = saved.get("curation")
    if saved.get("recipe_sha256") != recipe_hash or not isinstance(counts, dict):
        return None
    if not all(type(counts.get(key)) is int and counts[key] >= 0 for key in fields):
        return None
    return {key: counts[key] for key in fields}


def run_info(path: Path, marker: dict | None, owned: bool, *, detail=False):
    info = run_metadata(path)
    db = named_path(path, "state.sqlite3")
    stats = {}
    live = file_busy(path / ".lock")
    if db.is_file():
        stat = db.stat()
        # Bind mounts may not change mtime until the writer closes its handle.
        # An indexed event ID invalidates the cache even on those filesystems.
        change = None
        if live:
            with snapshot(path) as conn:
                if has_events(conn):
                    change = conn.execute("SELECT max(id) FROM events").fetchone()[0]
                else:
                    change = conn.execute(
                        "SELECT count(*) FROM jobs WHERE status='pending'"
                    ).fetchone()[0]
        stats = _stats(path, (stat.st_ino, stat.st_mtime_ns, stat.st_size, live, change))
    stages = stats.get("stages", {})
    counts = {key: stages.get(key, 0) for key in (*TERMINAL, "pending")}
    counts["active"] = sum(stages.values()) - sum(counts.values())
    status = "stopped"
    if live:
        status = "running"
    elif stats.get("last") == "error":
        status = "error"
    elif stats.get("last") == "completed" or (
        not stats.get("history") and stats and not counts["pending"]
    ):
        status = "completed"
    marker = marker or {}
    # CLI may have resumed a run since it was last managed by the service.
    if marker.get("ended_at") and stats.get("update", 0) > marker["ended_at"]:
        marker = {}
    status = marker.get("state", status)
    if status not in BUSY and counts["active"]:
        counts["pending"] += counts["active"]
        counts["active"] = 0
        stages = {k: v for k, v in counts.items() if k != "active"}
    result = {
        "name": path.name,
        "state": status,
        "owned": owned,
        "error": marker.get("error"),
        "version": info.get("prompt_version") or marker.get("version") or "base",
        "workers": info.get("workers", marker.get("workers")),
        "profile": marker.get("profile"),
        "limit": info.get("limit", marker.get("limit")),
        "started_at": stats.get("start") or marker.get("started_at"),
        "updated_at": max(
            filter(None, (stats.get("update"), marker.get("ended_at"), marker.get("started_at"))),
            default=None,
        ),
        "stages": stages,
        "checks": stats.get("checks", {}) if counts["active"] else {},
        "counts": counts,
        "total": stats.get("total", 0),
        "rows": stats.get("rows", 0),
        "jobs": stats.get("jobs", {}),
        "history": stats.get("history", False),
        "phase": stats.get("last"),
        "backend": stats.get("config", {}).get("pipeline", {}).get("backend"),
        "teacher": stats.get("config", {}).get("teacher", {}).get("model"),
        "exports": [
            key
            for key in ("sft", "pretrain")
            if status not in BUSY
            and (file := named_path(path, key + ".jsonl")).is_file()
            and file.stat().st_size
        ],
    }
    if not live and info.get("config", {}).get("pipeline", {}).get("curation"):
        if report := _curation_report(path, stats.get("recipe_hash")):
            result["curation"] = report
    if detail and stats:
        result.update(
            {k: stats[k] for k in ("config", "templates", "hash", "recipe_hash", "usage")}
        )
    return result


def _columns(history, live):
    if history:
        # After an unclean exit, in-flight work goes back to the queue on resume.
        stage = "stage" if live else "status AS stage"
        return stage + ",attempt,updated_at"
    return "status AS stage,coalesce(json_array_length(result,'$.attempts'),0) AS attempt,NULL AS updated_at"


def _job_filter(history, kind, term, *, status="", live=False):
    """Apply the same sample search rules to result lists and editor choices."""
    tracking = history and live
    clauses, args = [], []
    if status == "active":
        clauses.append("status='pending' AND stage<>'pending'" if tracking else "0")
    elif status:
        clauses.append("stage=?" if tracking else "status=?")
        args.append(status)
    if kind == "caption":
        clauses.append("kind <> 'sft'")
    elif kind:
        clauses.append("kind=?")
        args.append(kind)
    if term:
        column = "sample_id" if history else "json_extract(payload,'$.sample.sample_id')"
        clauses.append(f"instr(lower({column}),lower(?))>0")
        args.append(term)
    return (" WHERE " + " AND ".join(clauses) if clauses else ""), args


def job_choices(
    path: Path, kind: str, term: str, offset: int, limit: int
) -> list[tuple[int, Job, str]]:
    """Read one page without counting all jobs or loading previous generations."""
    with snapshot(path) as db:
        history = has_events(db)
        stage = "stage" if history and file_busy(path / ".lock") else "status"
        where, args = _job_filter(history, kind, term)
        rows = db.execute(
            f"SELECT id,payload,{stage} FROM jobs{where} ORDER BY id LIMIT ? OFFSET ?",
            (*args, limit, offset),
        )
        return [(i, Job.model_validate_json(payload), s) for i, payload, s in rows]


def jobs(path, status, kind, term, offset, limit):
    live = file_busy(path / ".lock")
    with snapshot(path) as db:
        history = has_events(db)
        where, args = _job_filter(history, kind, term, status=status, live=live)
        count = db.execute("SELECT count(*) FROM jobs" + where, args).fetchone()[0]
        select = f"""SELECT id,kind,{_columns(history, live)},
            json_extract(payload,'$.sample.sample_id') AS sample_id,
            json_extract(payload,'$.profile.name') AS profile,
            json_extract(payload,'$.sample.question') AS question,
            json_extract(result,'$.attempts[#-1].rejection') AS rejection,
            substr(coalesce(json_extract(result,'$.attempts[#-1].candidate.text'),
                     json_extract(result,'$.attempts[#-1].candidate.explanation'),json_extract(result,'$.error')),1,240) AS preview
            FROM jobs"""
        rows = db.execute(select + where + " ORDER BY id LIMIT ? OFFSET ?", (*args, limit, offset))
        return {"total": count, "items": [dict(row) for row in rows]}


def events(path, before, limit, job_id=None, stage=""):
    with snapshot(path) as db:
        if not has_events(db):
            return {"items": [], "next": None}
        clauses, args = [], []
        for sql, value in (("e.id<?", before), ("e.job_id=?", job_id), ("e.stage=?", stage)):
            if value:
                clauses.append(sql)
                args.append(value)
        where = " WHERE " + " AND ".join(clauses) if clauses else ""
        rows = db.execute(
            """SELECT e.*,j.kind,j.sample_id
                          FROM events e LEFT JOIN jobs j ON e.job_id=j.id"""
            + where
            + " ORDER BY e.id DESC LIMIT ?",
            (*args, limit + 1),
        ).fetchall()
        items = [dict(row) for row in rows[:limit]]
        attach_details(db, items)
        return {
            "items": items,
            "next": rows[limit - 1]["id"] if len(rows) > limit else None,
        }


def job_detail(path, job_id):
    live = file_busy(path / ".lock")
    with snapshot(path) as db:
        row = db.execute(
            f"SELECT payload,result,status,{_columns(has_events(db), live)} FROM jobs WHERE id=?",
            (job_id,),
        ).fetchone()
        if not row:
            raise FileNotFoundError
        job = Job.model_validate_json(row["payload"])
        result = json.loads(row["result"]) if row["result"] else {}
        training = None
        reason = None
        if row["status"] == "accepted":
            meta = json.loads(db.execute("SELECT meta FROM run").fetchone()[0])
            if exports_training(meta) and meta["config"]["pipeline"].get("curation"):
                # Accepted generation does not imply inclusion in the curated training file.
                reason = "pending"
                if (
                    not live
                    and db.execute(
                        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='curation_results'"
                    ).fetchone()
                ):
                    saved = db.execute(
                        "SELECT reason FROM curation_results WHERE job_id=?", (job_id,)
                    ).fetchone()
                    if saved and saved[0] in (None, "output_length", "output_duplicate"):
                        reason = saved[0]
            if exports_training(meta) and not reason:
                training = training_row(job, result["attempts"][-1]["candidate"])
        # Never forward signed image URLs, even in an accepted training row.
        if training:
            training.pop("images")
            for part in training.get("messages", [{}])[0].get("content", []):
                part.pop("image", None)
        return {
            "id": job_id,
            "kind": job.kind,
            "sample_id": job.sample.sample_id,
            "question": job.sample.question,
            "profile": job.profile.name if job.profile else None,
            "stage": row["stage"],
            "attempt": row["attempt"],
            "updated_at": row["updated_at"],
            "images": ["://" not in ref for ref in job.sample.images],
            "training": training,
            **({"curation_reason": reason} if reason else {}),
            "attempts": result.get("attempts", []),
            **rollout_results(result),
            "error": result.get("error"),
        }


def image_data(path, data, job_id, index):
    with snapshot(path) as db:
        row = db.execute("SELECT payload FROM jobs WHERE id=?", (job_id,)).fetchone()
        if not row:
            raise FileNotFoundError
        job = Job.model_validate_json(row[0])
    return verified_image(data, job.sample.images, job.image_ids, index)


def verified_image(
    data: Path, images: list[str], image_ids: list[str], index: int
) -> tuple[bytes, str]:
    """Serve only local bytes matching the selected image, even after a file change."""
    if not 0 <= index < len(images):
        raise FileNotFoundError
    ref = images[index]
    expected, mime = identify(data, ref)
    if not mime or expected != image_ids[index]:
        raise FileNotFoundError
    content = (data / ref).read_bytes()
    if sha256(content).hexdigest() != expected:
        raise FileNotFoundError
    return content, mime


def throughput(path, window):
    """Bucket terminal events over the last active interval, including retried failures."""
    with snapshot(path) as db:
        if not has_events(db):
            return {"buckets": []}
        start = db.execute("SELECT ts FROM events ORDER BY id LIMIT 1").fetchone()
        end = db.execute("SELECT ts FROM events ORDER BY id DESC LIMIT 1").fetchone()
        if not start or not end or end[0] <= start[0]:
            return {"buckets": []}
        left = max(start[0], end[0] - window) if window else start[0]
        # Use the covering index on (stage, ts). Bound the number of rows returned
        # independently of the number of samples or time elapsed.
        rows = db.execute(
            """SELECT stage, min(31, cast(32.0*(ts-?)/? AS INTEGER)), count(*)
               FROM events WHERE stage IN ('accepted','rejected','failed') AND ts >= ?
               GROUP BY 1, 2""",
            (left, end[0] - left, left),
        )
        buckets = [dict.fromkeys(TERMINAL, 0) for _ in range(32)]
        for stage, index, count in rows:
            buckets[index][stage] = count
        return {"start": left, "end": end[0], "buckets": buckets}
