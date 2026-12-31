import pytest
from pydantic import ValidationError

from vlm_curator.models import Sample
from vlm_curator.recipe import (
    Caption,
    Evidence,
    Prompts,
    Review,
    Solution,
    check_caption,
    check_solution,
)


def question(answer="5개", **options):
    return Sample(
        sample_id="case",
        images=["1.png", "2.png"],
        question="얼마나 늘었나?",
        gold_answer=answer,
        **options,
    )


def solution(**fields):
    defaults = {
        "answerable": True,
        "evidence": [
            Evidence(image_index=1, fact="12개"),
            Evidence(image_index=2, fact="17개"),
        ],
        "explanation": "17 − 12 = 5개 늘었다.",
        "answer": "5개",
    }
    return Solution(**(defaults | fields))


@pytest.mark.parametrize(
    "actual,expected,tolerance",
    [
        ("5.0 개", "5개", 0),
        ("1,002.000", "1002", 0),
        ("12.45%", "12.40 %", 0.05),
        ("−0.5 kg", "-.50kg", 0),
        ("2e-3 m", "0.002 m", 0),
        ("(Ａ)", "a.", 0),
        ("The   blue\n Car", "the blue car", 0),
    ],
)
def test_matching_answers(actual, expected, tolerance):
    assert check_solution(solution(answer=actual), question(expected), tolerance=tolerance) is None


@pytest.mark.parametrize(
    "actual,expected",
    [
        ("5.051개", "5개"),
        ("1,00개", "100개"),
        ("5 kg", "5 g"),
        ("5 mW", "5 MW"),
        ("5", "5개"),
        ("25%", "0.25"),
        ("1e99999999999999999999999999", "1"),
        ("A and B", "A"),
    ],
)
def test_non_equivalent_answers(actual, expected):
    result = check_solution(solution(answer=actual), question(expected), tolerance=0.05)
    assert result == "answer_mismatch"


def test_declared_alias_and_grounding():
    sample = question("5 units", answer_aliases=["5개"], requires_both=True)
    assert check_solution(solution(), sample, tolerance=0) is None
    same_image = [Evidence(image_index=1, fact="12개")] * 2
    partial = solution(evidence=same_image)
    assert check_solution(partial, sample, tolerance=0) == "missing_evidence"
    assert check_solution(partial, question(), tolerance=0) is None
    one = Sample(sample_id="one", images=["1.png"], question="몇 개인가?", answer="5개")
    assert check_solution(solution(), one, tolerance=0) == "invalid_image_index"


@pytest.mark.parametrize(
    "fields,reason",
    [
        ({"answerable": False}, "unanswerable"),
        ({"evidence": []}, "missing_evidence"),
        ({"evidence": [Evidence(image_index=1, fact=" ")]}, "missing_evidence"),
        ({"evidence": [Evidence(image_index=0, fact="a")]}, "invalid_image_index"),
        ({"answer": " "}, "empty_solution"),
        ({"explanation": "\n"}, "empty_solution"),
        ({"explanation": "<Think>abc</Think>"}, "hidden_reasoning"),
        ({"evidence": [Evidence(image_index=1, fact="</think>")]}, "hidden_reasoning"),
    ],
)
def test_invalid_candidates(fields, reason):
    assert check_solution(solution(**fields), question(), tolerance=0) == reason


def test_caption_and_strict_review():
    assert check_caption(Caption(text="정보가 적힌 표")) is None
    assert check_caption(Caption(text="  ")) == "empty_caption"
    assert check_caption(Caption(text="<analysis>abc")) == "hidden_reasoning"
    with pytest.raises(ValidationError):
        Review(visual="false", logic=True, coverage=True, reason="unclear")
    with pytest.raises(ValidationError):
        solution(extra="irrelevant")


def test_render_treats_input_as_literal_text():
    prompts = Prompts()
    question_text = "$attempt ${gold_answer} {{ question }}"
    rendered = prompts.render(
        "solve", image_count=2, requires_both=True, question=question_text, attempt=1
    )
    assert question_text in rendered


def test_custom_prompts_require_known_placeholders(tmp_path):
    for name, text in Prompts().templates.items():
        (tmp_path / f"{name}.txt").write_text(text, encoding="utf-8")
    path = tmp_path / "solve.txt"
    path.write_text("Solve ${question} for $$5", encoding="utf-8")
    assert Prompts(tmp_path).render("solve", question="Q") == "Solve Q for $5"
    for invalid in ["", "$attempt", "$question $gold_answer", "${question"]:
        path.write_text(invalid, encoding="utf-8")
        with pytest.raises(ValueError, match="solve.txt"):
            Prompts(tmp_path)
