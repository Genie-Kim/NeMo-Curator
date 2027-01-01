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
from ..pipeline import runner
from ..pipeline.debug import DebugPlan
from ..pipeline.debug_session import variant, verified_images
from ..pipeline.export import preview_text, public_decision, rollout_results
from ..pipeline.inference import Generator, Reporter
from ..pipeline.inputs import rows
from ..pipeline.manifest import job_for_sample
from ..pipeline.media import identify
from ..pipeline.reader import saved_job, snapshot
from ..recipe import Prompts
from ..recipes.versions import Registry, named_path
from ..workflow.registry import node_spec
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


def _train_rows(
    ds: Dataset, q: str = "", job_id: int | None = None
) -> Iterator[tuple[int, Sample, list[str]]]:
    """Bind selection to the source row and images before a recipe strips private fields."""
    # Include the line number modulo 4096 in a JS-safe ID. A thumbnail lookup can
    # skip decoding images for all but one row out of each 4096 in a large file.
    start = (job_id - 1) % _STRIDE if job_id is not None else 0
    step = _STRIDE if job_id is not None else 1
    stream = rows(ds.manifest("train"))
    for line_no, line in islice(enumerate(stream), start, None, step):
        if not line.strip():
            continue
        sample = Sample.model_validate_json(line)
        if q.casefold() not in sample.sample_id.casefold():
            continue
        ids = [identify(ds.data, ref)[0] for ref in sample.images]
        payload = json.dumps([line_no, sample.model_dump(mode="json"), ids]).encode()
        key = blake2b(payload, key=_KEY, digest_size=5).digest()
        yield int.from_bytes(key) * _STRIDE + line_no % _STRIDE + 1, sample, ids


def _select_train(ds: Dataset, job_id: int, sample_id: str = "") -> tuple[Sample, list[str]]:
    for key, sample, ids in _train_rows(ds, sample_id, job_id=job_id):
        if key == job_id:
            return sample, ids
    raise FileNotFoundError


def _train(ds: Dataset, config: Config, q: str, kind: str) -> Iterator[tuple[int, Job]]:
    for key, sample, ids in _train_rows(ds, q):
        job = job_for_sample(sample, ids, config.pipeline)
        if not kind or job.kind == kind or (kind == "caption" and job.kind != "sft"):
            yield key, job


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
    ds: Dataset,
    run: str | None,
    q: str = "",
    kind: str = "",
    offset: int = 0,
    limit: int = 25,
    *,
    version: str | None = None,
) -> dict:
    """Fetch just one page and one lookahead item. Never materialize an entire manifest."""
    if not 1 <= limit <= 100 or offset < 0:
        raise ValueError("Invalid sample page")
    if run is None:
        config, _ = Registry(ds).load(version)
        page = islice(_train(ds, config, q, kind), offset, offset + limit + 1)
        items = [_choice(job_id, job, "pending") for job_id, job in page]
    else:
        rows = queries.job_choices(_path(ds, run), kind, q, offset, limit + 1)
        items = [_choice(job_id, job, stage) for job_id, job, stage in rows]
    result = {"items": items[:limit], "more": len(items) > limit}
    if run is None:
        result["captions"] = config.pipeline.captions
    return result


def test_image(ds: Dataset, run: str | None, job_id: int, index: int) -> tuple[bytes, str]:
    """Only serve verified local image bytes. Remote URLs never cross the UI boundary."""
    if run is not None:
        return queries.image_data(_path(ds, run), ds.data, job_id, index)
    sample, ids = _select_train(ds, job_id)
    return queries.verified_image(ds.data, sample.images, ids, index)


def _attempt(record: dict) -> dict:
    # Do not surface free-form reviewer notes, quoted references, or model evidence.
    safe = {
        k: record[k]
        for k in ("attempt", "generation_mode", "rejection", "rejected_by", "chars")
        if k in record
    }
    if nodes := record.get("nodes"):
        safe["steps"] = [node["id"] for node in nodes]
    for field in ("review", "condition_review"):
        if decision := record.get(field):
            safe[field] = public_decision(decision)
    return safe


def _result(job: Job, result: dict, version: str, config: dict) -> dict:
    attempts = result.get("attempts", [])
    pipeline = config["pipeline"]
    teacher = config["teacher"]
    overrides = dict(pipeline.get("node_models", {}))
    models = [overrides.get(job.task, teacher)["model"]]
    text = ""
    if attempts and (candidate := attempts[-1].get("candidate")):
        workflow = pipeline.get("workflow") or {}
        overrides.update({n["id"]: n["model"] for n in workflow.get("nodes", []) if n.get("model")})
        for node in attempts[-1].get("nodes", []):
            key = node["id"]
            # A skipped repair copies the candidate without calling the teacher.
            if key == job.task or not node.get("applied", node.get("candidate")):
                continue
            if node_spec(key).role == "teacher":
                models.append(overrides.get(key, teacher)["model"])
        text = preview_text(job, candidate)
    return {
        "status": result["status"],
        "version": version,
        "profile": job.profile.name if job.profile else None,
        "model": " → ".join(models),
        "text": text,
        "attempts": [_attempt(a) for a in attempts],
        **rollout_results(result),
        **({"error": "모델 호출 또는 응답 검증 실패"} if result.get("error") else {}),
    }


def selection(
    ds: Dataset, run: str | None, job_id: int, sample_id: str, *, config: Config
) -> tuple[Job, dict | None, dict | None]:
    """Resolve a server-owned sample. Never accept candidate or image data in a request."""
    if run is None:
        if config.pipeline.sft != (ds.kind == "sft"):
            raise ValueError("The selected task is disabled for this dataset")
        sample, ids = _select_train(ds, job_id, sample_id)
        return job_for_sample(sample, ids, config.pipeline), None, None
    with snapshot(_path(ds, run)) as db:
        return saved_job(db, job_id)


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
    job, previous, meta = selection(ds, run, job_id, sample_id, config=config)
    before = None
    if previous and meta and run:
        saved = queries.run_metadata(_path(ds, run)).get("prompt_version") or "base"
        before = _result(job, previous, saved, meta["config"])
    local = verified_images(ds.data, config, job, sample_id)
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
