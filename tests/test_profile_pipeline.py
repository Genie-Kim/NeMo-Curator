"""Exercise profile controls from the CLI and task planner to the training files."""

import json
from pathlib import Path

import pytest

from vlm_curator.cli import main
from vlm_curator.compare import compare
from vlm_curator.config import Config
from vlm_curator.leakage import worksheet
from vlm_curator.pipeline.runner import run, validate
from vlm_curator.profiles import Profile, check_text

ROOT = Path(__file__).parents[1]
CONFIG = ROOT / "configs/profiles-luna.toml"
SAMPLE = ROOT / "examples/profiles/samples.jsonl"
BODY = "GPU 열을 보면 두 모델이 보인다."
ANSWER = dict(
    answerable=True,
    evidence=[dict(image_index=1, fact="두 모델")],
    explanation=BODY + "\n2",
    answer="2",
)
CAPTION = "두 GPU 모델이 표에 나란히 표시되어 있다."
PASS = dict(visual=True, logic=True, coverage=True, reason="correct")
STANDALONE = PASS | dict(standalone=True, source_mention="")


class Script:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.requests = []

    def generate(self, request):
        self.requests.append(request)
        return next(self.responses)


@pytest.fixture
def setup(tmp_path):
    data = {
        "sample_id": "a",
        "images": ["https://example.org/gpus.png"],
        "question": "How many models?",
        "gold_answer": "2",
        "hints": ["PRIVATE_HINT"],
        "caption_conditions": [{"fact": "PRIVATE_FACT"}],
    }
    source = tmp_path / "data.jsonl"
    source.write_text(json.dumps(data))
    config = Config.load(ROOT / "configs/local.toml")
    config.pipeline.workers = 1
    config.pipeline.conditioning = "reference"
    config.pipeline.profiles = [
        Profile(
            name="ko-task",
            language="ko",
            sft_length={"min_chars": len(BODY), "max_chars": len(BODY)},
            caption_length="short",
            reasoning_effort="high",
            caption_effort="low",
            required_terms=["GPU"],
        )
    ]
    return config, source, tmp_path / "out"


@pytest.mark.parametrize("kind", ["sft", "dense"])
def test_profiled_reference_generation_and_clean_training_rows(setup, tmp_path, kind):
    config, source, output = setup
    coverage = {
        "checks": [
            dict(condition_id=1, covered=True, visible=True, position_matches=True, quote="GPU")
        ],
        "reason": "visible",
    }
    if kind == "sft":
        backend = Script(ANSWER, STANDALONE)
        name, other, size = "sft", "pretrain", len(BODY)
    else:
        config.pipeline.sft = False
        config.pipeline.captions = ["dense"]
        backend = Script({"text": CAPTION}, STANDALONE, coverage)
        name, other, size = "pretrain", "sft", len(CAPTION)
    stats = run(config, source, output, backend=backend)
    assert stats["counts"] == {"accepted": 1} and not stats["rejection_reasons"]
    measures = stats["by_profile"]["ko-task"][kind]
    assert measures["min_chars"] == measures["max_chars"] == size
    assert not (output / f"{other}.jsonl").read_bytes()
    row = json.loads((output / f"{name}.jsonl").read_text())
    assert row["profile"] == "ko-task" and row["language"] == "ko"
    assert "PRIVATE_" not in str(row) and "effort" not in str(row)
    teacher, judge, *checks = [r.prompt for r in backend.requests]
    assert "본문의 언어는 한국어" in teacher and "본문의 언어는 한국어" in judge
    assert "PRIVATE_" not in judge
    if kind == "sft":
        assert [r.reasoning_effort for r in backend.requests] == ["high", None]
        assert "질문과 같은 언어" not in teacher
        assert "PRIVATE_HINT" in teacher and "PRIVATE_FACT" not in teacher
        user, assistant = row["messages"]
        assert user["content"][-1]["text"].startswith("How many models?\n\n한국어")
        assert assistant["content"] == BODY + "\n2"
    else:
        assert [r.reasoning_effort for r in backend.requests] == ["low", None, None]
        assert "PRIVATE_FACT" in teacher and "PRIVATE_HINT" not in teacher
        (review,) = checks
        assert "PRIVATE_FACT" in review and "학습용 본문" not in review
        assert row["text"] == CAPTION
    assert worksheet(output, tmp_path / "worksheet") == {"texts_to_review": 1}
    assert run(config, source, output, resume=True, backend=Script()) == stats
    config.pipeline.profiles = [Profile(name="ko-task", language="en")]
    with pytest.raises(ValueError, match="recipe changed"):
        run(config, source, output, resume=True, backend=Script())


@pytest.mark.parametrize("conditioning", ["blind", "reference"])
def test_missing_term_rejects_once_without_regenerating(setup, conditioning):
    config, source, output = setup
    config.pipeline.conditioning = conditioning
    backend = Script(ANSWER | {"explanation": "처음 문장이다."})
    stats = run(config, source, output, backend=backend)
    assert stats["counts"] == {"rejected": 1}
    assert stats["rejection_reasons"] == {"missing_required_term": 1}
    assert not (output / "sft.jsonl").read_bytes()
    (request,) = backend.requests
    assert ("PRIVATE_HINT" in request.prompt) == (conditioning == "reference")
    assert "GPU" in request.prompt and request.reasoning_effort == "high"
    (record,) = json.loads((output / "audit.jsonl").read_text())["attempts"]
    assert "feedback" not in record
    assert run(config, source, output, backend=Script(), resume=True) == stats


@pytest.mark.parametrize(
    "text, reason", [(CAPTION, "language_mismatch"), ("One GPU.", "length_mismatch")]
)
def test_blind_caption_rejects_wrong_language_or_length_on_first_pass(setup, text, reason):
    config, source, output = setup
    config.pipeline.conditioning = "blind"
    config.pipeline.sft = False
    config.pipeline.captions = ["dense"]
    config.pipeline.profiles = [Profile(name="en-task", language="en", caption_length="short")]
    backend = Script({"text": text})
    stats = run(config, source, output, backend=backend)
    assert stats["counts"] == {"rejected": 1}
    assert stats["rejection_reasons"] == {reason: 1}
    assert not (output / "pretrain.jsonl").read_bytes()
    (request,) = backend.requests
    assert "학습용 영어 설명" in request.prompt and "PRIVATE_" not in request.prompt


def test_select_and_edit_profile_templates(tmp_path, capsys):
    args = ["validate", "--config", str(CONFIG), "--input", str(SAMPLE)]
    assert main(args + ["--profile", "en-long"]) == 0
    assert json.loads(capsys.readouterr().out)["jobs"] == {"sft": 1}
    assert main(args + ["--profile", "unknown"]) == 2
    assert "Unknown profile" in capsys.readouterr().err
    directory = tmp_path / "prompts"
    assert (
        main(["prompts", "--conditioning", "reference", "--profiles", "--output", str(directory)])
        == 0
    )
    config = Config.load(CONFIG)
    original = validate(config, SAMPLE)
    assert len(config.pipeline.profiles) == 4
    assert original["rows"] == 1 and original["jobs"] == {"sft": 1}
    config.pipeline.prompt_dir = directory
    assert validate(config, SAMPLE) == original
    path = directory / "profile.txt"
    path.write_text(path.read_text() + "\nCustom guidance.")
    assert validate(config, SAMPLE)["recipe_sha256"] != original["recipe_sha256"]
    path.write_text(path.read_text() + "\n$reference")
    with pytest.raises(ValueError, match="unknown placeholders"):
        validate(config, SAMPLE)


def test_answer_only_once_without_hidden_prose_constraints(setup):
    config, source, output = setup
    data = json.loads(source.read_text())
    source.write_text(json.dumps({**data, "answer_only": True}))
    config.pipeline.profiles.append(Profile(name="other", language="en"))
    backend = Script(ANSWER, STANDALONE)
    stats = run(config, source, output, backend=backend)
    assert stats["counts"] == {"accepted": 1} and "by_profile" not in stats
    assert "질문과 같은 언어" in backend.requests[0].prompt
    assert backend.requests[0].reasoning_effort is None
    row = json.loads((output / "sft.jsonl").read_text())
    assert "profile" not in row and row["messages"][1]["content"] == "2"
    assert row["messages"][0]["content"][-1]["text"] == data["question"]


def test_effort_experiment_keeps_judge_fixed(setup, tmp_path):
    config, source, output = setup
    run(config, source, output, backend=Script(ANSWER, STANDALONE))
    variant = tmp_path / "other"
    profile = config.pipeline.profiles[0]
    config.pipeline.profiles = [profile.model_copy(update={"reasoning_effort": "low"})]
    run(config, source, variant, backend=Script(ANSWER, STANDALONE))
    result = compare(output, variant)
    assert result["config_changed"] and not result["judge_changed"]
    assert result["by_kind"]["sft"]["paired"] == 1


def test_published_luna_targets_match_active_profiles():
    config = Config.load(CONFIG)
    profiles = {p.name: p for p in config.pipeline.profiles}
    results = json.loads((SAMPLE.parent / "results.json").read_text())
    accepted = {row["job_key"]: row for run in results["runs"].values() for row in run["accepted"]}
    assert len(accepted) == 8
    for filename in ("sft.jsonl", "pretrain.jsonl"):
        rows = [json.loads(line) for line in (SAMPLE.parent / filename).read_text().splitlines()]
        assert [row["profile"] for row in rows] == list(profiles)
        for row in rows:
            profile = profiles[row["profile"]]
            assert row["language"] == profile.language
            kind = row.get("kind", "sft")
            if kind == "sft":
                prompt, answer = row["messages"]
                assert prompt["content"][-1]["text"].endswith(profile.question_instruction())
                body, final = answer["content"].rsplit("\n", 1)
                assert final == "44"
            else:
                body = row["text"]
                assert "Elm" in body and "265 tokens/s" in body
                assert ("오른쪽" if profile.language == "ko" else "rightmost") in body
            assert check_text(body, profile, kind) is None
            assert accepted.pop(row["job_key"])["chars"] == len(body)
    assert not accepted
