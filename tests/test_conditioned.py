"""Exercise the boundary between privileged teacher data and student-facing output."""

import json
from pathlib import Path

import pytest

from vlm_curator.cli import main
from vlm_curator.compare import compare
from vlm_curator.conditioning import check_conditions, leaks_reference
from vlm_curator.config import Config
from vlm_curator.pipeline.runner import run
from vlm_curator.recipe import Caption, ConditionReview, Prompts

ROOT = Path(__file__).parents[1]
QA = {
    "sample_id": "sample",
    "images": ["https://example.org/one.png"],
    "question": "원은 몇 개인가?",
    "gold_answer": "GOLD_ONLY",
    "answer_aliases": ["2"],
    "hints": ["HINT_ONLY $attempt"],
}
SCENE = {
    "caption_conditions": [
        {"fact": "SCENE_ONLY", "bbox": [0.1, 0.25, 0.5, 0.75]},
        {"fact": "UNBOXED_ONLY"},
    ]
}
SOLUTION = {
    "answerable": True,
    "evidence": [{"image_index": 1, "fact": "왼쪽에 원 두 개"}],
    "explanation": "왼쪽에 같은 크기의 원 두 개가 있다.",
    "answer": "2",
}
CAPTION = {"text": "왼쪽에 빨간 원 두 개가 있다."}
REVIEW = dict(
    visual=True, logic=True, coverage=True, standalone=True, source_mention="", reason="Reviewed"
)
CHECK = dict(
    condition_id=1, covered=True, visible=True, position_matches=True, quote="왼쪽에 빨간 원"
)
SECOND = CHECK | {"condition_id": 2, "quote": "원 두 개"}
COVERAGE = {"checks": [CHECK, SECOND], "reason": "Matched"}


class Script:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.requests = []

    def generate(self, request):
        self.requests.append(request)
        return next(self.responses)


@pytest.fixture
def cfg():
    config = Config.load(ROOT / "configs/local.toml")
    config.pipeline.conditioning = "reference"
    config.pipeline.captions = ["dense"]
    config.pipeline.candidates = 1
    config.pipeline.workers = 1
    return config


def source(tmp_path, row):
    path = tmp_path / "example.jsonl"
    path.write_text(json.dumps(row), encoding="utf-8")
    return path


def test_teacher_and_condition_judge_receive_only_their_own_inputs(cfg, tmp_path):
    backend = Script(SOLUTION, REVIEW, CAPTION, REVIEW, COVERAGE)
    out = tmp_path / "output"
    stats = run(cfg, source(tmp_path, QA | SCENE), out, backend=backend)
    assert stats["counts"] == {"accepted": 2}
    assert stats["by_kind"]["dense"]["condition_reviews"] == 1
    assert [r.operation for r in backend.requests] == [
        "solve",
        "judge_solution",
        "caption",
        "judge_caption",
        "judge_conditions",
    ]
    for req in backend.requests:
        assert ("GOLD_ONLY" in req.prompt) is (req.operation == "solve")
        assert ("HINT_ONLY $attempt" in req.prompt) is (req.operation == "solve")
        assert (QA["question"] in req.prompt) is (req.operation in {"solve", "judge_solution"})
        for value in ("SCENE_ONLY", "UNBOXED_ONLY", "0.25"):
            assert (value in req.prompt) is (req.operation in {"caption", "judge_conditions"})
    assert SOLUTION["explanation"] in backend.requests[1].prompt
    for filename in ["sft.jsonl", "pretrain.jsonl"]:
        data = (out / filename).read_text(encoding="utf-8")
        assert "_ONLY" not in data and "0.25" not in data and "Reviewed" not in data
    row = json.loads((out / "sft.jsonl").read_text(encoding="utf-8"))
    assert row["messages"][-1]["content"] == SOLUTION["explanation"] + "\n2"
    assert row["messages"][0]["content"][-1]["text"] == QA["question"]
    qa, scene = [json.loads(line) for line in (out / "audit.jsonl").read_text().splitlines()]
    assert qa["sample"]["hints"] == QA["hints"]
    assert scene["attempts"][0]["condition_review"] == COVERAGE


@pytest.mark.parametrize(
    "replies, reason",
    [
        ([SOLUTION | {"answer": "4"}], "answer_mismatch"),
        ([SOLUTION | {"explanation": "주어진 정답을 이용하면 2이다."}], "reference_leak"),
        ([SOLUTION | {"explanation": "힌트에 따라 센다."}], "reference_leak"),
        (
            [SOLUTION | {"explanation": "정답을 2라고 했으므로 그림을 보니 원이 두 개다."}],
            "reference_leak",
        ),
        (
            [
                SOLUTION | {"explanation": "앞서 귀띔받은 대로 원은 두 개다."},
                REVIEW | {"source_mention": "앞서 귀띔받은 대로"},
            ],
            "reference_leak",
        ),
        ([SOLUTION | {"explanation": "2"}], "not_standalone"),
        ([SOLUTION, REVIEW | {"standalone": False}], "not_standalone"),
        ([SOLUTION, REVIEW | {"visual": False}], "judge_rejected"),
    ],
)
def test_reference_must_not_override_evidence(cfg, tmp_path, replies, reason):
    backend = Script(*replies)
    output = tmp_path / "out"
    stats = run(cfg, source(tmp_path, QA), output, backend=backend)
    assert stats["rejection_reasons"] == {reason: 1}
    assert not (output / "sft.jsonl").read_bytes()


@pytest.mark.parametrize(
    "checks, reason",
    [
        ([CHECK], "invalid_condition_ids"),
        ([CHECK, CHECK], "invalid_condition_ids"),
        ([CHECK, SECOND | {"condition_id": 3}], "invalid_condition_ids"),
        ([CHECK, SECOND | {"quote": ""}], "invalid_condition_quote"),
        ([CHECK, SECOND | {"quote": "실제로 없는 인용문"}], "invalid_condition_quote"),
        ([CHECK, SECOND | {"visible": False}], "condition_not_visible"),
        ([CHECK, SECOND | {"covered": False}], "condition_missing"),
        ([CHECK | {"position_matches": False}, SECOND], "condition_position_mismatch"),
    ],
)
def test_all_conditions_need_matching_visual_evidence_and_exact_citation(checks, reason):
    review = ConditionReview(checks=checks, reason="")
    assert check_conditions(review, CAPTION["text"], 2) == reason


@pytest.mark.parametrize(
    "leak",
    [
        "[0.1, .25, 0.5, 1]",
        "bbox가",
        "바운딩 박스",
        "condition_id에",
        "provided hints",
        "gold_answer는",
    ],
)
def test_caption_metadata_is_not_prose(leak):
    assert leaks_reference(Caption(text="오른쪽에 빨간 원이 있다. " + leak))


def test_condition_failure_retries_then_stops(cfg, tmp_path):
    cfg.pipeline.sft = False
    cfg.pipeline.candidates = 3
    missing = COVERAGE | {"checks": [CHECK]}
    backend = Script(CAPTION, REVIEW, missing, CAPTION, REVIEW, COVERAGE)
    stats = run(cfg, source(tmp_path, QA | SCENE), tmp_path / "out", backend=backend)
    assert stats["counts"] == {"accepted": 1}
    assert stats["rejection_reasons"] == {"invalid_condition_ids": 1}
    assert stats["by_kind"]["dense"]["condition_reviews"] == 2


def test_disclosed_source_never_reaches_training_file_even_if_caption_is_correct(cfg, tmp_path):
    cfg.pipeline.sft = False
    cfg.pipeline.candidates = 2
    leaked = {"text": "첨부된 기록대로 왼쪽에 빨간 원 두 개가 있다."}
    backend = Script(
        leaked, REVIEW | {"source_mention": "첨부된 기록대로"}, CAPTION, REVIEW, COVERAGE
    )
    output = tmp_path / "out"
    result = run(cfg, source(tmp_path, QA | SCENE), output, backend=backend)
    assert result["rejection_reasons"] == {"reference_leak": 1}
    assert result["counts"] == {"accepted": 1}
    assert json.loads((output / "pretrain.jsonl").read_text())["text"] == CAPTION["text"]
    assert [r.operation for r in backend.requests].count("judge_conditions") == 1


def test_compare_aligned_captions_across_modes(cfg, tmp_path):
    cfg.pipeline.sft = False
    path = source(tmp_path, QA | SCENE)
    ref, blind = tmp_path / "reference", tmp_path / "blind"
    run(cfg, path, ref, backend=Script(CAPTION, REVIEW, COVERAGE))
    cfg.pipeline.conditioning = "blind"
    plain = {k: v for k, v in REVIEW.items() if k not in {"standalone", "source_mention"}}
    backend = Script(CAPTION, plain)
    run(cfg, path, blind, backend=backend)
    assert all("SCENE_ONLY" not in r.prompt for r in backend.requests)
    for a, b in ((ref, blind), (blind, ref)):
        report = compare(a, b)
        assert report["by_kind"]["dense"]["paired"] == 1
        assert "judge_conditions" in report["changed_prompts"] and report["judge_changed"]


def test_reference_prompt_set_is_customizable_but_blind_judge_cannot_access_labels(tmp_path):
    directory = tmp_path / "templates"
    assert main(["prompts", "--conditioning", "reference", "--output", str(directory)]) == 0
    prompts = Prompts(directory, conditioning="reference")
    assert len(prompts.templates) == 5
    for name, key in [("judge_solution", "reference"), ("judge_caption", "conditions")]:
        path = directory / f"{name}.txt"
        path.write_text(prompts.templates[name] + " $" + key)
        with pytest.raises(ValueError, match="unknown placeholders"):
            Prompts(directory, conditioning="reference")
        path.write_text(prompts.templates[name])
    (directory / "solve.txt").write_text("$question")
    with pytest.raises(ValueError, match="missing placeholders"):
        Prompts(directory, conditioning="reference")


def test_resume_checks_reference_data_and_mode(cfg, tmp_path):
    backend = Script(SOLUTION, REVIEW, CAPTION, REVIEW, COVERAGE)
    out = tmp_path / "output"
    row = QA | SCENE
    path = source(tmp_path, row)
    run(cfg, path, out, backend=backend)
    run(cfg, path, out, backend=backend, resume=True)
    for delta in [{"hints": ["edited"]}, {"caption_conditions": [{"fact": "another"}]}]:
        with pytest.raises(ValueError, match="changed"):
            run(cfg, source(tmp_path, row | delta), out, backend=backend, resume=True)
    cfg.pipeline.conditioning = "blind"
    with pytest.raises(ValueError, match="changed"):
        run(cfg, source(tmp_path, row), out, backend=backend, resume=True)


def test_blind_qa_retry_keeps_the_reference_out_of_fresh_context(cfg, tmp_path):
    cfg.pipeline.blind_retry = True
    cfg.pipeline.candidates = 2
    cfg.pipeline.captions = []
    stale = SOLUTION | {"explanation": "STALE_TEXT"}
    backend = Script(stale, REVIEW | {"source_mention": "STALE_TEXT"}, SOLUTION, REVIEW)
    output = tmp_path / "out"
    result = run(cfg, source(tmp_path, QA | SCENE), output, backend=backend)
    assert result["counts"] == {"accepted": 1}
    first, _, fresh, judge = backend.requests
    assert "GOLD_ONLY" in first.prompt and "HINT_ONLY" in first.prompt
    assert fresh.images == first.images and QA["question"] in fresh.prompt
    for request in (fresh, judge):
        assert all(word not in request.prompt for word in ["STALE_TEXT", "_ONLY", "Reviewed"])
    attempts = json.loads((output / "audit.jsonl").read_text())["attempts"]
    assert [a["generation_mode"] for a in attempts] == ["reference", "blind"]
    assert "STALE_TEXT" not in (output / "sft.jsonl").read_text()
    cfg.pipeline.blind_retry = False
    with pytest.raises(ValueError, match="changed"):
        run(cfg, tmp_path / "example.jsonl", output, backend=backend, resume=True)


def test_blind_caption_retry_still_must_meet_annotations(cfg, tmp_path):
    cfg.pipeline.blind_retry = True
    cfg.pipeline.candidates = 2
    cfg.pipeline.sft = False
    bad = COVERAGE | {"checks": [CHECK, SECOND | {"covered": False}]}
    backend = Script(CAPTION, REVIEW, bad, CAPTION, REVIEW, bad)
    out = tmp_path / "out"
    result = run(cfg, source(tmp_path, QA | SCENE), out, backend=backend)
    assert result["rejection_reasons"] == {"condition_missing": 2}
    assert not (out / "pretrain.jsonl").read_bytes()
    assert ["SCENE_ONLY" in r.prompt for r in backend.requests] == [
        True,
        False,
        True,
        False,
        False,
        True,
    ]


def test_editable_retry_prompt_cannot_request_teacher_data(tmp_path):
    folder = tmp_path / "prompts"
    assert (
        main(["prompts", "--conditioning", "reference", "--blind-retry", "--output", str(folder)])
        == 0
    )
    assert len(list(folder.glob("*.txt"))) == 7
    (folder / "retry_solve.txt").write_text("$question $reference")
    with pytest.raises(ValueError, match="unknown placeholders"):
        Prompts(folder, conditioning="reference", blind_retry=True)
