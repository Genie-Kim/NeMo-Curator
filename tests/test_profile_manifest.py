"""Assign one deterministic style per sample without contacting a model."""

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
    settings = PipelineSettings(**options)
    with closing(sqlite3.connect(":memory:")) as db:
        db.executescript(SCHEMA)
        meta = prepare(db, path, tmp_path, settings, None)
        keys = dict(db.execute("SELECT id, key FROM jobs"))
        return meta, {keys[row_id]: job for row_id, job in pending(db)}


@pytest.mark.parametrize("sft, kind", [(True, "sft"), (False, "comparative")])
def test_no_profiles_preserves_original_job_keys(tmp_path, sft, kind):
    meta, jobs = plan(tmp_path, [PAIR], sft=sft)
    assert meta["jobs"] == {kind: 1}
    ((key, job),) = jobs.items()
    assert job.profile is None
    assert key == digest([kind, job.image_ids, PAIR["question"] if sft else None])


def test_profile_names_must_be_unique_even_with_different_settings():
    with pytest.raises(ValidationError, match="(?i)duplicate|unique"):
        PipelineSettings(profiles=[BRIEF, {**FULL, "name": BRIEF["name"]}])


@pytest.mark.parametrize("sft, kind", [(True, "sft"), (False, "comparative")])
def test_default_selects_one_profile_per_unique_task_and_preserves_both_images(tmp_path, sft, kind):
    settings = PipelineSettings(profiles=[BRIEF, FULL])
    assert settings.profile_mode == "sample"
    assert settings.profile_seed == 0
    rows = [PAIR, {**PAIR, "sample_id": "duplicate"}]
    meta, jobs = plan(tmp_path, rows, sft=sft, profiles=[BRIEF, FULL])
    assert meta["jobs"] == {kind: 1} and meta["duplicates"] == 1
    (job,) = jobs.values()
    assert job.profile in settings.profiles
    assert job.sample.images == PAIR["images"]


def test_reject_profile_expansion_but_allow_legacy_single_profile():
    with pytest.raises(ValidationError, match="profile_mode"):
        PipelineSettings(profiles=[BRIEF, FULL], profile_mode="all")
    assert PipelineSettings(profiles=[BRIEF], profile_mode="all").profiles[0].name == "brief"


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
    meta, jobs = plan(tmp_path, rows, sft=False, conditioning="reference", profiles=[BRIEF, FULL])
    assert meta["jobs"] == {"comparative": 2}
    for job, fact in zip(jobs.values(), facts, strict=True):
        assert job.profile.name in {"brief", "full"}
        assert job.sample.images == PAIR["images"]
        (condition,) = job.sample.caption_conditions
        assert condition.fact == fact and condition.image_index == 2


@pytest.mark.parametrize("sft, kind", [(True, "sft"), (False, "comparative")])
def test_sample_assigns_one_profile_per_job_independent_of_order_and_workers(tmp_path, sft, kind):
    rows = [
        {
            **PAIR,
            "sample_id": f"{prefix}-{i}",
            "question": f"{i}번 항목의 증가량은?",
            "images": [PAIR["images"][0], f"https://example.org/b-{i}.png"],
        }
        for prefix in ("original", "duplicate")
        for i in range(32)
    ]

    def assignments(records, workers, seed):
        meta, jobs = plan(
            tmp_path,
            records,
            sft=sft,
            profiles=[BRIEF, FULL],
            profile_mode="sample",
            profile_seed=seed,
            workers=workers,
        )
        assert meta["jobs"] == {kind: 32} and meta["duplicates"] == 32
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


@pytest.mark.parametrize("profiles", [[BRIEF], [BRIEF, FULL]])
def test_profile_selection_cannot_hide_conflicting_answers(tmp_path, profiles):
    conflicting = {**PAIR, "sample_id": "conflict", "gold_answer": "5"}
    with pytest.raises(ValueError, match="(?i)conflict"):
        plan(tmp_path, [PAIR, conflicting], profiles=profiles)
