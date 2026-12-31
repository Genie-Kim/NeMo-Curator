"""Reference conditioning must respect annotation scope and job identity."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from pydantic import ValidationError

from vlm_curator.config import PipelineSettings
from vlm_curator.models import Sample
from vlm_curator.pipeline.manifest import prepare
from vlm_curator.pipeline.store import SCHEMA, pending

ONE = {"sample_id": "a", "images": ["https://example.org/a.png"]}
PAIR = {**ONE, "images": [*ONE["images"], "https://example.org/b.png"]}
QA = {**PAIR, "question": "증가량은?", "gold_answer": "4", "requires_both": True}
FACT = {"fact": "빨간 원이 있다."}
SECOND = {"fact": "파란 사각형이 있다.", "image_index": 2, "bbox": [0.15, 0.2, 0.5, 0.9]}


def plan(tmp_path: Path, *rows, mode="reference", captions=("dense", "comparative")):
    path = tmp_path / "input.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    settings = PipelineSettings(conditioning=mode, captions=list(captions))
    with closing(sqlite3.connect(":memory:")) as db:
        db.executescript(SCHEMA)
        prepare(db, path, tmp_path, settings, None)
        return [job for _, job in pending(db)]


@pytest.mark.parametrize(
    "condition",
    [
        {},
        {"fact": "  "},
        {**FACT, "image_index": 0},
        SECOND,  # Only one image in the input.
        {**FACT, "bbox": [0, 0, 1]},
        {**FACT, "bbox": [-0.1, 0, 1, 1]},
        {**FACT, "bbox": [0, 0, 1, 1.1]},
        {**FACT, "bbox": [0.4, 0, 0.4, 1]},
        {**FACT, "bbox": [0, 0.8, 1, 0.2]},
    ],
)
def test_invalid_caption_condition(condition):
    with pytest.raises(ValidationError):
        Sample.model_validate_json(json.dumps({**ONE, "caption_conditions": [condition]}))


def test_annotations_support_whole_image_and_unboxed_facts():
    row = {**ONE, "caption_conditions": [FACT, {**FACT, "bbox": [0, 0, 1, 1]}]}
    plain, full = Sample.model_validate_json(json.dumps(row)).caption_conditions
    assert plain.image_index == 1 and plain.bbox is None
    assert list(full.bbox) == [0, 0, 1, 1]


def test_hints_require_question_and_nonempty_text():
    with pytest.raises(ValidationError):
        Sample.model_validate({**ONE, "hints": ["보조선을 긋는다."]})
    with pytest.raises(ValidationError):
        Sample.model_validate({**QA, "hints": ["  "]})


def test_reference_without_hints_or_caption_conditions_is_sft_only(tmp_path):
    (job,) = plan(tmp_path, QA)
    assert job.kind == "sft" and job.sample.gold_answer == "4"
    assert not job.sample.hints


def test_reference_job_localizes_second_image_and_preserves_pair_indices(tmp_path):
    row = {**QA, "hints": ["두 값을 뺀다."], "caption_conditions": [SECOND]}
    jobs = plan(tmp_path, row, captions=("short", "dense", "comparative"))
    assert sorted(job.kind for job in jobs) == ["comparative", "dense", "sft", "short"]
    by_kind = {job.kind: job for job in jobs}
    assert by_kind["sft"].sample.hints == row["hints"]
    pair = by_kind["comparative"]
    assert pair.sample.images == row["images"]
    assert pair.sample.caption_conditions[0].image_index == 2
    for kind in ("short", "dense"):
        single = by_kind[kind]
        assert single.image_ids == pair.image_ids[1:]
        assert single.sample.images == row["images"][1:]
        (condition,) = single.sample.caption_conditions
        assert condition.image_index == 1
        assert condition.fact == SECOND["fact"] and list(condition.bbox) == SECOND["bbox"]


@pytest.mark.parametrize("flag", [False, None])
def test_pair_caption_requires_comparison_request(tmp_path, flag):
    row = {**PAIR, "compare": flag, "caption_conditions": [FACT, SECOND]}
    jobs = plan(tmp_path, row)
    assert [job.kind for job in jobs] == ["dense", "dense"]
    assert [job.sample.caption_conditions[0].fact for job in jobs] == [FACT["fact"], SECOND["fact"]]
    assert all(len(job.sample.caption_conditions) == 1 for job in jobs)


def test_caption_identity_includes_fact_and_bbox_only_when_conditioned(tmp_path):
    entries = [FACT, {**FACT, "bbox": [0.1, 0.2, 0.4, 0.6]}, {"fact": "파란 원이 있다."}, FACT]
    rows = [{**ONE, "sample_id": str(i), "caption_conditions": [x]} for i, x in enumerate(entries)]
    assert len(plan(tmp_path, *rows)) == 3
    assert len(plan(tmp_path, *rows, mode="blind")) == 1


def test_qa_hint_conflict_in_reference_but_blind_ignores_annotations(tmp_path):
    rows = [
        {**QA, "sample_id": "b", "hints": ["두 값을 뺀다."], "caption_conditions": [SECOND]},
        QA,
    ]
    with pytest.raises(ValueError, match="(?i)conflict"):
        plan(tmp_path, *rows)
    assert PipelineSettings().conditioning == "blind"
    jobs = plan(tmp_path, *rows, mode="blind")
    assert sorted(job.kind for job in jobs) == ["comparative", "dense", "dense", "sft"]
    assert all(not job.sample.hints and not job.sample.caption_conditions for job in jobs)


def test_comparison_caption_can_be_requested_without_qa(tmp_path):
    row = {**PAIR, "compare": True, "caption_conditions": [FACT, SECOND]}
    (pair,) = plan(tmp_path, row, captions=("comparative",))
    assert pair.kind == "comparative"
    assert [c.image_index for c in pair.sample.caption_conditions] == [1, 2]
    with pytest.raises(ValueError, match="No jobs"):
        plan(tmp_path, {**PAIR, "compare": True}, captions=("comparative",))
