"""Read one existing job or train example and preview a draft without creating a run."""

import json
from collections.abc import Callable, Iterator
from hashlib import blake2b
from itertools import islice
from pathlib import Path
from secrets import token_bytes
from threading import Event

from pydantic import BaseModel, ConfigDict, Field

from ..backend import EndpointError
from ..config import Config
from ..datasets import Dataset
from ..models import Job, Sample
from ..optimizer.registry import Registry, named_path
from ..pipeline import runner
from ..pipeline.debug import DebugPlan
from ..pipeline.export import training_row
from ..pipeline.inference import Generator, Reporter
from ..pipeline.manifest import jobs_for_sample
from ..pipeline.media import identify
from ..recipe import Prompts
from . import queries, recipes

# Train selections live for the monitor process, just like the in-memory trial.
# A keyed hash avoids publishing a predictable digest of low-entropy answers.
_KEY = token_bytes(32)
_STRIDE = 4096
MAX_PREVIEW_ID = 2**53 - 1  # The browser must represent the selected job ID exactly.


class SampleSelection(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)

    draft: recipes.Draft
    run: str | None = None
    job_id: int = Field(gt=0, le=MAX_PREVIEW_ID)
    sample_id: str = Field(min_length=1)
    profile: str | None = None


def _path(ds: Dataset, run: str) -> Path:
    return named_path(named_path(ds.root, "runs"), run)


def _train(
    ds: Dataset, q: str = "", kind: str = "", job_id: int | None = None
) -> Iterator[tuple[int, Job]]:
    config, _ = Registry(ds).load()
    # The draft can restore a branch omitted from the currently active graph.
    # Expand all dataset-supported tasks for selection, then validate against
    # the actual draft before performing inference.
    settings = config.pipeline.model_copy(update={"workflow": None})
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
            for job in jobs_for_sample(sample, ids, settings):
                if kind and job.kind != kind and not (kind == "caption" and job.kind != "sft"):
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
        rows = queries.job_choices(_path(ds, run), kind, q, offset, limit + 1)
        items = [_choice(job_id, job, stage) for job_id, job, stage in rows]
    return {"items": items[:limit], "more": len(items) > limit}


def test_image(ds: Dataset, run: str | None, job_id: int, index: int) -> tuple[bytes, str]:
    """Only serve verified local image bytes. Remote URLs never cross the UI boundary."""
    if run is not None:
        return queries.image_data(_path(ds, run), ds.data, job_id, index)
    return queries.verified_image(ds.data, _select_train(ds, job_id), index)


def _attempt(record: dict) -> dict:
    # Do not surface free-form reviewer notes, quoted references, or model evidence.
    safe = {
        k: record[k]
        for k in ("attempt", "generation_mode", "rejection", "rejected_by", "chars")
        if k in record
    }
    if nodes := record.get("nodes"):
        safe["steps"] = [node["id"] for node in nodes]
    if review := record.get("review"):
        keys = ("visual", "logic", "coverage", "standalone")
        safe["review"] = {k: review[k] for k in keys if k in review}
    if coverage := record.get("condition_review"):
        keys = ("condition_id", "visible", "covered", "position_matches")
        safe["condition_review"] = {
            "checks": [{k: c[k] for k in keys if k in c} for c in coverage["checks"]]
        }
    return safe


def _result(job: Job, result: dict, version: str, config: dict) -> dict:
    attempts = result.get("attempts", [])
    pipeline = config["pipeline"]
    teacher = config["teacher"]
    op = "solve" if job.kind == "sft" else "caption"
    models = [pipeline.get("node_models", {}).get(op, teacher)["model"]]
    text = ""
    if attempts and (candidate := attempts[-1].get("candidate")):
        workflow = pipeline.get("workflow") or {}
        overrides = {n["id"]: n.get("model") or teacher for n in workflow.get("nodes", [])}
        for node in attempts[-1].get("nodes", []):
            if node["id"].startswith("rewrite-") and node.get("candidate"):
                models.append(overrides[node["id"]]["model"])
        row = training_row(job, candidate)
        text = row["messages"][-1]["content"] if job.kind == "sft" else row["text"]
        for ref in job.sample.images:
            if "://" in ref:
                text = text.replace(ref, "[image]")
    return {
        "status": result["status"],
        "version": version,
        "profile": job.profile.name if job.profile else None,
        "model": " → ".join(models),
        "text": text,
        "attempts": [_attempt(a) for a in attempts],
        **({"error": "모델 호출 또는 응답 검증 실패"} if result.get("error") else {}),
    }


def selection(
    ds: Dataset, run: str | None, job_id: int, sample_id: str
) -> tuple[Job, dict | None, dict | None]:
    """Resolve a server-owned sample. Never accept candidate or image data in a request."""
    if run is None:
        return _select_train(ds, job_id, sample_id), None, None
    path = _path(ds, run)
    with queries.snapshot(path) as db:
        row = db.execute("SELECT payload,result FROM jobs WHERE id=?", (job_id,)).fetchone()
        if not row:
            raise FileNotFoundError
        job = Job.model_validate_json(row["payload"])
        if not row["result"]:
            return job, None, None
        meta = json.loads(db.execute("SELECT meta FROM run").fetchone()[0])
    return job, json.loads(row["result"]), meta


def verified_images(ds: Dataset, config: Config, job: Job, sample_id: str) -> list[bool]:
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
    return local


def variant(job: Job, config: Config, name: str | None) -> Job:
    """Keep the selected image subset and task while applying the draft's profile."""
    settings = config.pipeline
    if not (settings.sft if job.kind == "sft" else job.kind in settings.captions):
        raise ValueError("The selected task is disabled")
    branch = "solve" if job.kind == "sft" else "caption"
    if settings.workflow and branch not in settings.workflow.paths():
        raise ValueError("The selected task is disabled in this workflow")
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
    capture: Callable[[Job, DebugPlan], None] | None = None,
) -> dict:
    """Run a single production Generator job; an optional missing baseline costs one more."""
    job, previous, meta = selection(ds, run, job_id, sample_id)
    before = None
    if previous and meta and run:
        saved = queries.run_metadata(_path(ds, run)).get("prompt_version") or "base"
        before = _result(job, previous, saved, meta["config"])
    local = verified_images(ds, config, job, sample_id)
    draft = variant(job, config, profile)
    stop = stop or Event()

    def generate(target: Job, cfg: Config, templates: Prompts, label: str, prefix: str = ""):
        def progress(stage: str, attempt: int):
            if report:
                report(prefix + stage, attempt)

        result = {"status": "pending", "attempts": []}
        if not stop.is_set():
            with runner.open_backend(cfg) as backend:
                generator = Generator(backend, templates, cfg.pipeline, ds.data, stop)
                trace = DebugPlan() if capture and not prefix else None
                result = generator.run(target, progress, debug=trace)
                if result.get("fatal"):
                    raise EndpointError("Preview model unavailable")
                if trace and not stop.is_set() and result["status"] in {"accepted", "rejected"}:
                    capture(target, trace)
        return _result(target, result, label, cfg.model_dump(mode="json"))

    source = "checkpoint" if before is not None else None
    if baseline and not (before and before["text"]):
        cfg, templates = Registry(ds).load(version)
        before = generate(variant(job, cfg, None), cfg, templates, version, "baseline:")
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
