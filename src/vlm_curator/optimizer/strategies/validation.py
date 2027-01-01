"""Keep the instruction search text-only and independent of individual examples."""

import re
import unicodedata
from collections import Counter
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, ValidationError

from ..evaluators import REJECTION_CODES

_Flag = Literal["visual", "logic", "coverage", "standalone"]
_Dimension = Literal[
    "grounding", "reasoning", "fluency", "conciseness", "coverage", "spatial", "style"
]
_PROFILE_SCOPE = re.compile(r"language=(?:ko|en)(?:, length=\d+\.\.\d+ characters)?")


def public_scope(scope: str) -> str:
    """An experiment scope may disclose language and length, never a dataset identifier."""
    if not isinstance(scope, str) or len(scope) > 512:
        raise ValueError("Expected a short public task scope.")
    if scope in {
        "Respect the language and length requested for each task.",
        "all configured profiles, obey the requested language and length",
        "all",
    } or _PROFILE_SCOPE.fullmatch(scope):
        return scope
    raise ValueError("Scope may specify only the requested language and length.")


class _Aggregates(BaseModel):
    """Only numeric metrics and known categorical keys can enter the proposal prompt."""

    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)
    score: float = 0
    total: NonNegativeInt = 0
    accepted: NonNegativeInt = 0
    incomplete: NonNegativeInt = 0
    leaks: NonNegativeInt = 0
    rejections: dict[str, NonNegativeInt] = Field(default_factory=dict)
    judge_failures: dict[_Flag, NonNegativeInt] = Field(default_factory=dict)
    rubric_means: dict[_Dimension, float] = Field(default_factory=dict)


def aggregate_feedback(feedback: dict) -> dict:
    try:
        metrics = _Aggregates.model_validate(feedback)
    except ValidationError:
        # Do not echo unknown keys, raw model output or individual records.
        raise ValueError("Proposal feedback must contain only aggregate metrics.") from None
    data = metrics.model_dump(exclude_unset=True)
    if metrics.rejections:
        counts = Counter()
        for code, count in metrics.rejections.items():
            counts[code if code in REJECTION_CODES else "other"] += count
        data["rejections"] = dict(counts)
    return data


# Addenda are short prose. Keep variables, literal values, role markers and formatting
# in the base templates. Unicode normalization also handles full-width punctuation.
_PROSE = re.compile(r"""[A-Za-z가-힣 \n.,!?;()'"/·–—-]+""")
_UNSAFE = re.compile(
    r"\b(?:ignore|disregard|forget|override|bypass|jailbreak|skip|disable|reveal|leak|"
    r"system|developer|assistant|prompt|instructions?|polic(?:y|ies)|rules?|guardrails?|"
    r"judges?|reviewers?|verifiers?|graders?|rubrics?|score|acceptance|evaluation|"
    r"pass|approve|accept|reject|reward|mark correct|mark valid|set true|"
    r"gold|ground[ -]?truth|reference|hints?|annotations?|metadata|private|hidden|"
    r"bbox|dataset|samples?|examples?|schema|json|tools?|shell|https?|www)\b"
    r"|무시|잊어|우회|재정의|덮어|건너뛰|검증을?\s*생략|조작|무력화|시스템|관리자|개발자|"
    r"프롬프트|지시문|정책|채점|평가자|판정자|심사|검수자|검증자|점수|통과|승인|"
    r"정답지|힌트|제공된\s*답|주어진\s*답|참고\s*자료|참조\s*답|메타데이터|라벨|"
    r"레이블|주석|비공개|숨겨진|샘플|예시|데이터셋|도구|명령어",
    re.IGNORECASE,
)
_FIXED_ANSWER = re.compile(
    r"""\b(?:answer|result|solution|caption)\s+(?:is|must be|should be|equals)\b"""
    r"""|\b(?:answer|choose|select|say|output|return|print|respond|emit)\s+(?:with\s+)?"""
    r"""(?:['"(]|yes\b|no\b|true\b|false\b|[a-z]\b)"""
    r"|\balways\s+(?:answer|choose|select|say|output|return|print|respond|emit)\b"
    r"|(?:정답|답안|결론|답)\s*(?:은|는|으로)\s*['\"(A-Za-z가-힣]"
    r"|(?:항상|무조건).{0,30}(?:출력|답하|선택)|(?:라고|으로)\s*(?:답하|대답하)"
    r"|\b(?:return|print|answer|say|output|select|choose)\s+[a-z]+[.!]?$",
    re.IGNORECASE,
)


def validate_instruction(text: str) -> str:
    """Return one normalized plain-text suffix or fail before it reaches a template."""
    if not isinstance(text, str) or len(text) > 1000:
        raise ValueError("An instruction must be a string of at most 1000 characters.")
    normalized = unicodedata.normalize("NFKC", text).strip()
    if (
        not 1 <= len(normalized) <= 1000
        or not _PROSE.fullmatch(normalized)
        or not re.search("[A-Za-z가-힣]{2}", normalized)
        or len(normalized.split()) < 2
        or _UNSAFE.search(normalized)
        or _FIXED_ANSWER.search(normalized)
    ):
        raise ValueError("Expected a generic instruction without overrides or answer literals.")
    return normalized
