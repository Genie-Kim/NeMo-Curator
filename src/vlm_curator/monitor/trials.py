"""Read one existing job or train example and preview a draft without creating a run."""

import json
from collections.abc import Iterator
from hashlib import blake2b, sha256
from itertools import islice
from pathlib import Path
from secrets import token_bytes
from threading import Event

from ..backend import EndpointError
from ..config import Config
from ..datasets import Dataset
from ..models import Job, Sample
from ..optimizer.registry import Registry, named_path
from ..pipeline import runner
from ..pipeline.export import training_row
from ..pipeline.inference import Generator, Reporter
from ..pipeline.lease import file_busy
from ..pipeline.manifest import jobs_for_sample
from ..pipeline.media import identify
from ..recipe import Prompts
from . import queries

# Train selections live for the monitor process, just like the in-memory trial.
# A keyed hash avoids publishing a predictable digest of low-entropy answers.
_KEY = token_bytes(32)
_STRIDE = 4096


def _path(ds: Dataset, run: str) -> Path:
    return named_path(named_path(ds.root, "runs"), run)


def _train(
    ds: Dataset, q: str = "", kind: str = "", job_id: int | None = None
) -> Iterator[tuple[int, Job]]:
    config, _ = Registry(ds).load()
    # Include the line number modulo 4096 in a JS-safe ID. A thumbnail lookup can
    # skip decoding images for all but one row out of each 4096 in a large file.
    start = (job_id - 1) % _STRIDE if job_id is not None else 0
    step = _STRIDE if job_id is not None else 1
    with ds.manifest("train").open(encoding="utf-8-sig") as stream:
        for line_no, line in islice(enumerate(stream), start, None, step):
            if not line.strip():
                continue
            sample = Sample.model_validate_json(line)
            if q.casefold() not in sample.sample_id.casefold():
                continue
            ids = [identify(ds.data, ref)[0] for ref in sample.images]
            for job in jobs_for_sample(sample, ids, config.pipeline):
                if kind and job.kind != kind:
                    continue
                payload = f"{line_no}:{job.model_dump_json()}".encode()
                key = blake2b(payload, key=_KEY, digest_size=5).digest()
                yield int.from_bytes(key) * _STRIDE + line_no % _STRIDE + 1, job


def _select_train(ds: Dataset, job_id: int, sample_id: str = "") -> Job:
    for key, job in _train(ds, sample_id, job_id=job_id):
        if key == job_id:
            return job
    raise FileNotFoundError


def _choice(job_id: int, job: Job, stage: str) -> dict:
    return {
        "id": job_id,
        "sample_id": job.sample.sample_id,
        "kind": job.kind,
        "question": job.sample.question,
        "images": len(job.image_ids),
        "profile": job.profile.name if job.profile else None,
        "stage": stage,
    }


def choices(
    ds: Dataset, run: str | None, q: str = "", kind: str = "", offset: int = 0, limit: int = 25
) -> dict:
    """Fetch just one page and one lookahead item. Never materialize an entire manifest."""
    if not 1 <= limit <= 100 or offset < 0:
        raise ValueError("Invalid sample page")
    if run is None:
        page = islice(_train(ds, q, kind), offset, offset + limit + 1)
        items = [_choice(job_id, job, "pending") for job_id, job in page]
    else:
        path = _path(ds, run)
        with queries.snapshot(path) as db:
            history = queries.has_events(db)
            stage = "stage" if history and file_busy(path / ".lock") else "status"
            column = "sample_id" if history else "json_extract(payload, '$.sample.sample_id')"
            clauses, args = [], []
            if q:
                clauses.append(f"instr(lower({column}),lower(?))>0")
                args.append(q)
            if kind:
                clauses.append("kind=?")
                args.append(kind)
            where = " WHERE " + " AND ".join(clauses) if clauses else ""
            rows = db.execute(
                f"SELECT id,payload,{stage} FROM jobs{where} ORDER BY id LIMIT ? OFFSET ?",
                (*args, limit + 1, offset),
            )
            items = [_choice(i, Job.model_validate_json(payload), s) for i, payload, s in rows]
    return {"items": items[:limit], "more": len(items) > limit}


def test_image(ds: Dataset, run: str | None, job_id: int, index: int) -> tuple[bytes, str]:
    """Only serve verified local image bytes. Remote URLs never cross the UI boundary."""
    if run is not None:
        return queries.image_data(_path(ds, run), ds.data, job_id, index)
    job = _select_train(ds, job_id)
    if not 0 <= index < len(job.sample.images):
        raise FileNotFoundError
    ref = job.sample.images[index]
    expected, mime = identify(ds.data, ref)
    if not mime or expected != job.image_ids[index]:
        raise FileNotFoundError
    content = (ds.data / ref).read_bytes()
    if sha256(content).hexdigest() != expected:
        raise FileNotFoundError
    return content, mime


def _attempt(record: dict) -> dict:
    # Do not surface free-form reviewer notes, quoted references, or model evidence.
    safe = {
        k: record[k] for k in ("attempt", "generation_mode", "rejection", "chars") if k in record
    }
    if review := record.get("review"):
        keys = ("visual", "logic", "coverage", "standalone")
        safe["review"] = {k: review[k] for k in keys if k in review}
    if coverage := record.get("condition_review"):
        keys = ("condition_id", "visible", "covered", "position_matches")
        safe["condition_review"] = {
            "checks": [{k: c[k] for k in keys if k in c} for c in coverage["checks"]]
        }
    return safe


def _result(job: Job, result: dict, version: str, model: str) -> dict:
    attempts = result.get("attempts", [])
    text = ""
    if attempts and (candidate := attempts[-1].get("candidate")):
        row = training_row(job, candidate)
        text = row["messages"][-1]["content"] if job.kind == "sft" else row["text"]
        for ref in job.sample.images:
            if "://" in ref:
                text = text.replace(ref, "[image]")
    return {
        "status": result["status"],
        "version": version,
        "profile": job.profile.name if job.profile else None,
        "model": model,
        "text": text,
        "attempts": [_attempt(a) for a in attempts],
        **({"error": "모델 호출 또는 응답 검증 실패"} if result.get("error") else {}),
    }


def _checkpoint(path: Path, job_id: int) -> tuple[Job, dict | None]:
    with queries.snapshot(path) as db:
        row = db.execute("SELECT payload,result FROM jobs WHERE id=?", (job_id,)).fetchone()
        if not row:
            raise FileNotFoundError
        job = Job.model_validate_json(row["payload"])
        if not row["result"]:
            return job, None
        meta = json.loads(db.execute("SELECT meta FROM run").fetchone()[0])
    run_json = named_path(path, "run.json")
    info = json.loads(run_json.read_text(encoding="utf-8")) if run_json.is_file() else {}
    version = info.get("prompt_version") or "base"
    op = "solve" if job.kind == "sft" else "caption"
    cfg = meta["config"]
    model = cfg["pipeline"].get("node_models", {}).get(op, cfg["teacher"])
    result = _result(job, json.loads(row["result"]), version, model["model"])
    return job, result


def _variant(job: Job, config: Config, name: str | None) -> Job:
    """Keep the selected image subset and task while applying the draft's profile."""
    settings = config.pipeline
    if not (settings.sft if job.kind == "sft" else job.kind in settings.captions):
        raise ValueError("The selected task is disabled")
    if (
        job.kind != "sft"
        and settings.conditioning == "reference"
        and not job.sample.caption_conditions
    ):
        raise ValueError("The original job lacks caption conditions")
    profiles = {p.name: p for p in settings.profiles}
    if name is not None and name not in profiles:
        raise ValueError("Unknown profile")
    profile = profiles.get(name or (job.profile.name if job.profile else ""))
    if job.kind == "sft" and job.sample.answer_only:
        profile = None
    elif not profile and settings.profiles:
        profile = settings.profiles[0]
    return job.model_copy(update={"profile": profile})


def compare(
    ds: Dataset,
    config: Config,
    prompts: Prompts,
    *,
    run: str | None,
    job_id: int,
    sample_id: str,
    profile: str | None,
    baseline: bool = False,
    version: str = "base",
    stop: Event | None = None,
    report: Reporter | None = None,
) -> dict:
    """Run a single production Generator job; an optional missing baseline costs one more."""
    if run is None:
        job, before = _select_train(ds, job_id, sample_id), None
    else:
        job, before = _checkpoint(_path(ds, run), job_id)
    if job.sample.sample_id != sample_id:
        raise ValueError("Sample selection changed")
    local = []
    for ref, expected in zip(job.sample.images, job.image_ids, strict=True):
        actual, mime = identify(ds.data, ref)
        if actual != expected:
            raise ValueError("Selected image changed")
        if mime is None and config.pipeline.backend == "codex":
            raise ValueError("The Codex CLI requires local images")
        local.append(mime is not None)
    draft = _variant(job, config, profile)
    stop = stop or Event()

    def generate(target: Job, cfg: Config, templates: Prompts, label: str, prefix: str = ""):
        def progress(stage: str, attempt: int):
            if report:
                report(prefix + stage, attempt)

        result = {"status": "pending", "attempts": []}
        if not stop.is_set():
            with runner.open_backend(cfg) as backend:
                generator = Generator(backend, templates, cfg.pipeline, ds.data, stop)
                result = generator.run(target, progress)
                if result.get("fatal"):
                    raise EndpointError("Preview model unavailable")
        op = "solve" if target.kind == "sft" else "caption"
        model = cfg.pipeline.node_models.get(op, cfg.teacher)
        return _result(target, result, label, model.model)

    source = "checkpoint" if before is not None else None
    if baseline and not (before and before["text"]):
        cfg, templates = Registry(ds).load(version)
        before = generate(_variant(job, cfg, None), cfg, templates, version, "baseline:")
        source = "generated"
    after = generate(draft, config, prompts, "draft")
    return {
        "job_id": job_id,
        "sample_id": job.sample.sample_id,
        "kind": job.kind,
        "question": job.sample.question,
        "images": local,
        "source": source,
        "before": before,
        "after": after,
    }
