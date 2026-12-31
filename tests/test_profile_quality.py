"""Validate the public profile settings and the local checks on generated prose."""

import pytest
from pydantic import ValidationError

from vlm_curator.profiles import CharRange, Profile, check_text


@pytest.mark.parametrize(
    "override",
    [
        {"name": "../brief"},
        {"name": "p" * 65},
        {"language": "fr"},
        {"languages": ["ko"]},
        {"reasoning_effort": "max"},
        {"caption_effort": "brief"},
        {"sft_length": "tiny"},
        {"caption_length": "dense"},
        {"required_terms": ["  "]},
        {"required_terms": ["x" * 101]},
    ],
)
def test_profile_rejects_invalid_options(override):
    with pytest.raises(ValidationError) as exc:
        Profile.model_validate({"name": "brief", "language": "ko", **override})
    assert exc.value.errors()[0]["loc"][0] in override


@pytest.mark.parametrize(
    "bounds",
    [
        {"min_chars": 0, "max_chars": 4},
        {"min_chars": 4, "max_chars": 3},
        {"min_chars": True, "max_chars": 4},
        {"min_chars": 1, "max_chars": "4"},
        {"min_chars": 1},
        {"min_chars": 1, "max_chars": 4, "target": 2},
    ],
)
def test_explicit_range_requires_two_ordered_positive_integers(bounds):
    with pytest.raises(ValidationError):
        Profile(name="bounded", language="en", caption_length=bounds)


def test_efforts_are_independent_of_length_and_task_type():
    profile = Profile(name="p", language="en", reasoning_effort="xhigh", caption_effort="low")
    assert profile.effort("sft") == "xhigh"
    assert profile.limits("sft") is None
    for kind in ("short", "dense", "comparative"):
        assert profile.effort(kind) == "low"
        assert profile.limits(kind) is None


@pytest.mark.parametrize(
    ("language", "text", "valid"),
    [
        ("ko", "GPU 사용량이 늘었다.", True),
        ("ko", "The trend is rising.", False),
        ("ko", 'The label reads "증가".', False),
        ("en", "The label reads “증가”.", True),
        ("en", "The label reads 증가.", False),
        ("en", "It's 한글 that's visible.", False),
        ("en", "막대가 길어진다.", False),
        ("en", "12 × 2 = 24", False),
    ],
)
def test_language_uses_prose_outside_quoted_labels(language, text, valid):
    profile = Profile(name="labels", language=language)
    assert check_text(text, profile, "dense") == (None if valid else "language_mismatch")


@pytest.mark.parametrize("term", ["gpu", "Gpu", "iGPU", "GPUs", "GPU0", "1GPU", "GPU_id", "x_GPU"])
def test_technical_terms_preserve_case_and_ascii_token_boundaries(term):
    profile = Profile(name="terms", language="ko", required_terms=["GPU"])
    assert check_text(f"{term}의 온도가 높다.", profile, "sft") == "missing_required_term"


def test_all_terms_are_literal_and_allow_hangul_particles():
    profile = Profile(name="terms", language="ko", required_terms=[" GPU ", "C++"])
    assert check_text("GPU는 C++로 제어한다.", profile, "sft") is None
    assert check_text("GPU는 C로 제어한다.", profile, "sft") == "missing_required_term"
    assert check_text("장치는 C++로 제어한다.", profile, "sft") == "missing_required_term"


@pytest.mark.parametrize(
    ("language", "preset", "low", "high"),
    [
        ("ko", "short", 20, 90),
        ("ko", "medium", 91, 180),
        ("ko", "long", 181, 360),
        ("en", "short", 35, 160),
        ("en", "medium", 161, 320),
        ("en", "long", 321, 640),
    ],
)
def test_preset_limits_are_inclusive(language, preset, low, high):
    profile = Profile(name="bands", language=language, sft_length=preset)
    assert profile.limits("sft") == CharRange(min_chars=low, max_chars=high)
    assert profile.effort("sft") is None
    char = "가" if language == "ko" else "a"
    for length in (low, high):
        assert check_text(char * length, profile, "sft") is None
    for length in (low - 1, high + 1):
        assert check_text(char * length, profile, "sft") == "length_mismatch"


def test_exact_length_counts_internal_spaces_and_punctuation_only_after_trimming():
    profile = Profile(
        name="exact",
        language="ko",
        sft_length="long",
        caption_length={"min_chars": 5, "max_chars": 5},
    )
    assert check_text("  빨간 원.\n", profile, "comparative") is None
    assert check_text("빨간 원", profile, "dense") == "length_mismatch"
    assert check_text("빨간 원형.", profile, "short") == "length_mismatch"
    assert check_text("빨간 원.", profile, "sft") == "length_mismatch"


def test_glossary_rejects_translations_only_when_present():
    p = Profile(name="gpu", language="ko", term_map={"메모리": "Memory"})
    assert check_text("오른쪽에 막대가 있다.", p, "dense") is None
    assert check_text("Memory가 가장 크다.", p, "dense") is None
    assert check_text("메모리가 가장 크다.", p, "dense") == "term_mismatch"
    note = p.retry_note("메모리가 가장 크다.", "dense")
    assert "Memory" in note and "가장" not in note
    with pytest.raises(ValueError, match="disallowed spelling"):
        Profile(name="conflict", language="ko", required_terms=["메모리"], term_map=p.term_map)
