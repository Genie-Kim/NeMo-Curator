"""Plan profile variants and read them back without contacting a model."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from pydantic import ValidationError

from vlm_curator.config import PipelineSettings
from vlm_curator.pipeline.manifest import digest, prepare
from vlm_curator.pipeline.store import SCHEMA, pending

BRIEF = {
    "name": "brief",
    "language": "ko",
    "sft_length": "short",
    "caption_length": "short",
    "reasoning_effort": "low",
}
FULL = {
    "name": "full",
    "language": "en",
    "sft_length": "long",
    "caption_length": "long",
    "reasoning_effort": "high",
}
PAIR = {
    "sample_id": "pair",
    "images": ["https://example.org/a.png", "https://example.org/b.png"],
    "question": "증가량은?",
    "gold_answer": "4",
    "requires_both": True,
}


def plan(tmp_path: Path, rows, **options):
    path = tmp_path / "input.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    settings = PipelineSettings(captions=["dense", "comparative"], **options)
    with closing(sqlite3.connect(":memory:")) as db:
        db.executescript(SCHEMA)
        meta = prepare(db, path, tmp_path, settings, None)
        keys = dict(db.execute("SELECT id, key FROM jobs"))
        return meta, {keys[row_id]: job for row_id, job in pending(db)}


def test_no_profiles_preserves_original_job_keys(tmp_path):
    meta, jobs = plan(tmp_path, [PAIR])
    assert meta["jobs"] == {"sft": 1, "dense": 2, "comparative": 1}
    for key, job in jobs.items():
        assert job.profile is None
        question = PAIR["question"] if job.kind == "sft" else None
        assert key == digest([job.kind, job.image_ids, question])


def test_profile_names_must_be_unique_even_with_different_settings():
    with pytest.raises(ValidationError, match="(?i)duplicate|unique"):
        PipelineSettings(profiles=[BRIEF, {**FULL, "name": BRIEF["name"]}])


def test_default_all_expands_each_distinct_job_once_per_profile(tmp_path):
    settings = PipelineSettings(profiles=[BRIEF, FULL])
    assert settings.profile_mode == "all"
    assert settings.profile_seed == 0
    rows = [PAIR, {**PAIR, "sample_id": "duplicate"}]
    meta, jobs = plan(tmp_path, rows, profiles=[BRIEF, FULL])
    assert meta["jobs"] == {"sft": 2, "dense": 4, "comparative": 2}
    assert len(jobs) == 8
    a, b = PAIR["images"]
    for profile in settings.profiles:
        selected = [job for job in jobs.values() if job.profile == profile]
        assert {(job.kind, tuple(job.sample.images)) for job in selected} == {
            ("sft", (a, b)),
            ("dense", (a,)),
            ("dense", (b,)),
            ("comparative", (a, b)),
        }


def test_reference_profiles_keep_distinct_caption_conditions_for_the_same_image(tmp_path):
    facts = ["원은 빨간색이다.", "원은 왼쪽에 있다."]
    rows = [
        {
            "sample_id": str(index),
            "images": PAIR["images"],
            "caption_conditions": [{"image_index": 2, "fact": fact}],
        }
        for index, fact in enumerate(facts)
    ]
    meta, jobs = plan(tmp_path, rows, conditioning="reference", profiles=[BRIEF, FULL])
    assert meta["jobs"] == {"dense": 4}
    assert {(job.profile.name, job.sample.caption_conditions[0].fact) for job in jobs.values()} == {
        (name, fact) for name in ("brief", "full") for fact in facts
    }
    assert all(job.sample.images == PAIR["images"][1:] for job in jobs.values())


def test_sample_assigns_one_profile_per_job_independent_of_order_and_workers(tmp_path):
    rows = [
        {**PAIR, "sample_id": f"{prefix}-{i}", "question": f"{i}번 항목의 증가량은?"}
        for prefix in ("original", "duplicate")
        for i in range(32)
    ]

    def assignments(records, workers, seed):
        meta, jobs = plan(
            tmp_path,
            records,
            profiles=[BRIEF, FULL],
            profile_mode="sample",
            profile_seed=seed,
            workers=workers,
        )
        assert meta["jobs"] == {"sft": 32, "dense": 2, "comparative": 1}
        result = {}
        for job in jobs.values():
            question = job.sample.question if job.kind == "sft" else None
            identity = (job.kind, tuple(job.sample.images), question)
            assert identity not in result
            result[identity] = job.profile.name
        assert set(result.values()) == {"brief", "full"}
        return result

    original = assignments(rows, workers=1, seed=17)
    assert original == assignments(reversed(rows), workers=10, seed=17)
    assert original != assignments(rows, workers=1, seed=42)


@pytest.mark.parametrize("mode", ["all", "sample"])
def test_profile_selection_cannot_hide_conflicting_answers(tmp_path, mode):
    conflicting = {**PAIR, "sample_id": "conflict", "gold_answer": "5"}
    with pytest.raises(ValueError, match="(?i)conflict"):
        plan(tmp_path, [PAIR, conflicting], profiles=[BRIEF, FULL], profile_mode=mode)
