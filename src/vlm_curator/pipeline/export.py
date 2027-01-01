"""Stable input order and a clean separation of training targets and audit metadata."""

import json
import sqlite3
from collections import Counter
from contextlib import ExitStack, closing
from pathlib import Path
from tempfile import TemporaryDirectory

from ..curation.output import OutputFilter, check_shard_directory, write_shards
from ..curation.settings import Curation
from ..models import Job
from ..quality.measurement import DisclosureStats
from .store import encode
from .usage import usage_summary


def rollout_results(result: dict) -> dict:
    """Only the compact comparison belongs in the API, never other node caches."""
    return {"rollout_ranges": result["rollout_ranges"]} if result.get("rollout_ranges") else {}


def public_decision(output: dict) -> dict:
    """Expose only verdict fields when a review is an output port."""
    if "checks" in output:
        fields = ("condition_id", "visible", "covered", "position_matches")
        return {"checks": [{k: c[k] for k in fields} for c in output["checks"]]}
    flags = ("passed", "visual", "logic", "coverage", "standalone")
    return {k: output[k] for k in flags if k in output}


def training_text(job: Job, picked: dict) -> str:
    """The same public text is scored, shown in comparisons and exported."""
    if job.kind != "sft":
        return picked["text"]
    answer = picked["answer"]
    if job.sample.answer_only:
        return answer
    # Some VLMs already finish the explanation with a standalone final answer.
    explanation = picked["explanation"].rstrip()
    if explanation == answer or explanation.endswith("\n" + answer):
        return explanation
    return f"{explanation}\n{answer}"


def preview_text(job: Job, picked: dict) -> str:
    text = training_text(job, picked)
    for ref in job.sample.images:
        if "://" in ref:
            text = text.replace(ref, "[image]")
    return text


def training_row(job: Job, picked: dict) -> dict:
    sample = job.sample
    common = dict(sample_id=sample.sample_id, split=sample.split, images=sample.images)
    if job.profile:
        common.update(profile=job.profile.name, language=job.profile.language)
    answer = training_text(job, picked)
    if job.kind != "sft":
        return {**common, "kind": job.kind, "text": answer}
    parts = [{"type": "image", "image": ref} for ref in sample.images]
    question = sample.question
    if job.profile and not sample.answer_only:
        question = f"{question}\n\n{job.profile.question_instruction()}"
    parts.append({"type": "text", "text": question})
    return {
        **common,
        "messages": [{"role": "user", "content": parts}, {"role": "assistant", "content": answer}],
    }


def write_json(path: Path, value: object) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def exports_training(meta: dict) -> bool:
    """Experiments can inspect drafts but only production runs produce training rows."""
    return meta["config"]["pipeline"].get("quality_mode", "production") == "production"


class _GenerationMetrics:
    """Count all model results independently of downstream training exclusions."""

    def __init__(self, meta: dict):
        self.flags = DisclosureStats()
        self.counts = Counter()
        self.rejects = Counter()
        self.rollouts = Counter()
        self.by_kind = {kind: Counter() for kind in meta["jobs"]}
        self.by_profile = {}

    def record(self, job: Job, status: str, data: dict):
        self.flags.add_auto(data)
        self.counts[status] += 1
        for section in data.get("rollout_ranges", []):
            draws = section["rollouts"]
            self.rollouts["ranges"] += 1
            self.rollouts["total"] += len(draws)
            self.rollouts["judge_calls"] += section["rollout_judge_calls"]
            self.rollouts["selected"] += int(section["selected_rollout"] is not None)
            for draw in draws:
                self.rollouts[draw["status"]] += 1
                self.rollouts["attempts"] += draw["attempts"]
        group = self.by_kind[job.kind]
        group[status] += 1
        group["total"] += 1
        if job.profile:
            stats = self.by_profile.setdefault(job.profile.name, {}).setdefault(job.kind, Counter())
            stats["total"] += 1
            stats[status] += 1
            if status == "accepted":
                size = data["attempts"][-1]["chars"]
                stats["min_chars"] = min(stats.get("min_chars", size), size)
                stats["max_chars"] = max(stats.get("max_chars", size), size)
        for record in data["attempts"]:
            group["attempts"] += 1
            for step in record.get("nodes", [record]):
                if "review" in step:
                    group["reviews"] += 1
                    group["visual_failures"] += int(not step["review"]["visual"])
                if "condition_review" in step:
                    group["condition_reviews"] += 1
            if "rejection" in record:
                self.rejects[record["rejection"]] += 1

    def summary(self, db: sqlite3.Connection, meta: dict) -> dict:
        summary = {
            "input_sha256": meta["input_sha256"],
            "recipe_sha256": meta["recipe_sha256"],
            "prompt_sha256": meta["prompt_sha256"],
            "rows": meta["rows"],
            "duplicates": meta["duplicates"],
            "counts": self.counts,
            "by_kind": self.by_kind,
            "rejection_reasons": self.rejects,
        }
        if self.by_profile:
            summary["by_profile"] = self.by_profile
        if self.rollouts:
            summary["rollouts"] = self.rollouts
        if self.flags.jobs:
            summary["leakage_flags"] = self.flags.automatic()
        summary["usage"] = usage_summary(db, self.counts["accepted"])
        return summary


def _stage(
    db: sqlite3.Connection, directory: Path, meta: dict, index: sqlite3.Connection | None
) -> tuple[dict, OutputFilter | None]:
    production = exports_training(meta)
    metrics = _GenerationMetrics(meta)
    names = ["sft", "pretrain", "audit", "failed"]
    curator = None
    options = meta["config"]["pipeline"].get("curation")
    curation = {
        "input_filtered": meta.get("input_filtered", 0),
        "input_duplicates": meta["duplicates"],
        "output_filtered": 0,
        "output_duplicates": 0,
        "exported": 0,
        "shards": 0,
    }
    if index is not None:
        names.append("curation")
    with ExitStack() as stack:
        streams = {
            n: stack.enter_context((directory / f"{n}.jsonl").open("w", encoding="utf-8"))
            for n in names
        }

        def emit(row: dict, reason: str | None):
            if reason is None:
                curation["exported"] += 1
                stream = "sft" if "messages" in row else "pretrain"
                streams[stream].write(encode(row) + "\n")
            else:
                metric = "output_duplicates" if reason == "output_duplicate" else "output_filtered"
                curation[metric] += 1
                exclusion = {"job_key": row["job_key"], "reason": reason}
                streams["curation"].write(encode(exclusion) + "\n")

        if index is not None:
            curator = OutputFilter(Curation.model_validate(options), index, emit)
        for job_id, key, payload, status, result in db.execute(
            "SELECT id, key, payload, status, result FROM jobs ORDER BY id"
        ):
            job = Job.model_validate_json(payload)
            data = json.loads(result) if result else {"status": "pending", "attempts": []}
            metrics.record(job, status, data)
            fields = job.model_dump(exclude={"profile"} if job.profile is None else set())
            audit = {"job_key": key, **fields, **data}
            streams["audit"].write(encode(audit) + "\n")
            if status == "accepted" and production:
                row = {"job_key": key, **training_row(job, data["attempts"][-1]["candidate"])}
                if curator:
                    curator.add(job_id, job.image_ids, row)
                else:
                    emit(row, None)
            elif status == "failed":
                streams["failed"].write(encode(audit) + "\n")
        if curator:
            curator.flush()
    summary = metrics.summary(db, meta)
    if not production:
        summary["quality_mode"] = "experiment"
    if curator and curator.settings.shard_rows:
        curation["shards"] = write_shards(directory, curator.settings.shard_rows)
    if options is not None:
        summary["curation"] = curation
    write_json(directory / "summary.json", summary)
    return summary, curator


def _publish(staged: Path, directory: Path, rollback: ExitStack):
    """Swap complete files and the entire shard set, restoring the prior run on failure."""
    files = sorted(staged.iterdir(), key=lambda p: p.name == "summary.json")
    previous = staged / ".previous"
    previous.mkdir()
    for source in files:
        target = directory / source.name
        if target.is_symlink():
            raise ValueError(f"Refusing to overwrite linked export: {target}")
        if target.exists():
            backup = previous / source.name
            if source.name == "shards":
                check_shard_directory(target)
                target.replace(backup)
            else:
                if not target.is_file():
                    raise ValueError(f"Expected a regular export file: {target}")
                try:
                    backup.hardlink_to(target)
                except OSError:
                    # A mounted dataset volume may not support hard links.
                    target.replace(backup)
            rollback.callback(backup.replace, target)
        source.replace(target)
        rollback.callback(target.replace, source)


def export(db: sqlite3.Connection, directory: Path, meta: dict) -> dict:
    """A resume always rebuilds in input order, even if earlier jobs just succeeded."""
    with TemporaryDirectory(dir=directory, prefix=".export-") as tmp, ExitStack() as stack:
        staged = Path(tmp)
        index = None
        if exports_training(meta) and meta["config"]["pipeline"].get("curation") is not None:
            # The scratch DB stays off the live checkpoint until publication.
            index = stack.enter_context(closing(sqlite3.connect("")))
        summary, curator = _stage(db, staged, meta, index)
        with ExitStack() as rollback:
            with db:
                if curator:
                    db.execute("BEGIN")
                    curator.publish(db)
                _publish(staged, directory, rollback)
            rollback.pop_all()
        return summary
