"""Stable input order and a clean separation of training targets and audit metadata."""

import json
import sqlite3
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

from ..models import Job
from .store import encode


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


def export(db: sqlite3.Connection, directory: Path, meta: dict) -> dict:
    counts = Counter()
    rejects = Counter()
    rollouts = Counter()
    metrics = {kind: Counter() for kind in meta["jobs"]}
    by_profile = {}
    names = ["sft", "pretrain", "audit", "failed"]
    with ExitStack() as stack:
        streams = {
            n: stack.enter_context((directory / f"{n}.jsonl.tmp").open("w", encoding="utf-8"))
            for n in names
        }
        for key, payload, status, result in db.execute(
            "SELECT key, payload, status, result FROM jobs ORDER BY id"
        ):
            job = Job.model_validate_json(payload)
            data = json.loads(result) if result else {"status": "pending", "attempts": []}
            counts[status] += 1
            for section in data.get("rollout_ranges", []):
                draws = section["rollouts"]
                rollouts["ranges"] += 1
                rollouts["total"] += len(draws)
                rollouts["judge_calls"] += section["rollout_judge_calls"]
                rollouts["selected"] += int(section["selected_rollout"] is not None)
                for draw in draws:
                    rollouts[draw["status"]] += 1
                    rollouts["attempts"] += draw["attempts"]
            group = metrics[job.kind]
            group[status] += 1
            group["total"] += 1
            if job.profile:
                stats = by_profile.setdefault(job.profile.name, {}).setdefault(job.kind, Counter())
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
                    rejects[record["rejection"]] += 1
            fields = job.model_dump(exclude={"profile"} if job.profile is None else set())
            audit = {"job_key": key, **fields, **data}
            streams["audit"].write(encode(audit) + "\n")
            if status == "accepted":
                stream = "sft" if job.kind == "sft" else "pretrain"
                row = training_row(job, data["attempts"][-1]["candidate"])
                streams[stream].write(encode({"job_key": key, **row}) + "\n")
            elif status == "failed":
                streams["failed"].write(encode(audit) + "\n")
    for name in names:
        (directory / f"{name}.jsonl.tmp").replace(directory / f"{name}.jsonl")
    summary = {
        "input_sha256": meta["input_sha256"],
        "recipe_sha256": meta["recipe_sha256"],
        "prompt_sha256": meta["prompt_sha256"],
        "rows": meta["rows"],
        "duplicates": meta["duplicates"],
        "counts": counts,
        "by_kind": metrics,
        "rejection_reasons": rejects,
    }
    if by_profile:
        summary["by_profile"] = by_profile
    if rollouts:
        summary["rollouts"] = rollouts
    write_json(directory / "summary.json", summary)
    return summary
