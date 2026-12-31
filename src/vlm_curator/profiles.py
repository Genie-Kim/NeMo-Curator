"""Public answer controls. Reasoning budgets and visible text limits are independent."""

import json
import re
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

Effort = Literal["low", "medium", "high", "xhigh"]
Language = Literal["ko", "en"]
Term = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]


class CharRange(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    min_chars: int = Field(ge=1)
    max_chars: int = Field(ge=1)

    @model_validator(mode="after")
    def ordered(self):
        if self.max_chars < self.min_chars:
            raise ValueError("max_chars must be at least min_chars")
        return self

    @property
    def target(self) -> int:
        return (self.min_chars + self.max_chars) // 2


Length = Literal["short", "medium", "long"] | CharRange
# Counts include spaces and punctuation. SFT excludes the final answer line.
BANDS = {
    "ko": {"short": (20, 90), "medium": (91, 180), "long": (181, 360)},
    "en": {"short": (35, 160), "medium": (161, 320), "long": (321, 640)},
}


class Profile(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)
    name: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
    language: Language
    sft_length: Length | None = None
    caption_length: Length | None = None
    reasoning_effort: Effort | None = None
    caption_effort: Effort | None = None
    required_terms: tuple[Term, ...] = ()
    term_map: dict[Term, Term] = Field(default_factory=dict)

    @model_validator(mode="after")
    def consistent_terms(self):
        for term in (*self.required_terms, *self.term_map.values()):
            if self.disallowed_terms(term):
                raise ValueError("A required or preferred term contains a disallowed spelling")
        return self

    def disallowed_terms(self, text: str) -> dict[str, str]:
        return {key: value for key, value in self.term_map.items() if key in text}

    def limits(self, kind: str) -> CharRange | None:
        length = self.sft_length if kind == "sft" else self.caption_length
        if length is None or isinstance(length, CharRange):
            return length
        low, high = BANDS[self.language][length]
        return CharRange(min_chars=low, max_chars=high)

    def effort(self, kind: str) -> Effort | None:
        return self.reasoning_effort if kind == "sft" else self.caption_effort

    @property
    def language_name(self) -> str:
        return "한국어" if self.language == "ko" else "영어"

    def length_instruction(self, kind: str) -> str:
        limits = self.limits(kind)
        if limits is None:
            return "주제에 맞게 필요한 내용만 작성한다."
        words = max(1, round(limits.target / (4.5 if self.language == "ko" else 6)))
        return (
            f"공백과 문장부호를 포함해 {limits.min_chars}~{limits.max_chars}자 이내로 쓴다. "
            f"목표는 {limits.target}자(띄어쓰기 기준 약 {words}단어)다."
        )

    def question_instruction(self) -> str:
        """Distinguish public SFT tasks without disclosing private data or inference settings."""
        limits = self.limits("sft")
        span = f"{limits.min_chars}–{limits.max_chars}" if limits else ""
        if self.language == "ko":
            size = f" 마지막 답을 제외한 풀이는 {span}자로 작성해 주세요." if span else ""
            return f"한국어로 설명하고 영어 기술 용어는 그대로 써 주세요.{size}"
        size = (
            f" Use {span} characters for the explanation, excluding the final answer line."
            if span
            else ""
        )
        return f"Explain the solution in English.{size}"

    def missing_terms(self, text: str) -> list[str]:
        return [
            term
            for term in self.required_terms
            if not re.search(r"(?<![A-Za-z0-9_])" + re.escape(term) + r"(?![A-Za-z0-9_])", text)
        ]

    def retry_note(self, text: str, kind: str) -> str:
        """Only emit formatting statistics and public terms, never generated prose."""
        notes = []
        if missing := self.missing_terms(text):
            terms = json.dumps(missing, ensure_ascii=False)
            notes.append(f"본문에 빠진 필수 표기 {terms}를 각각 독립된 단어로 포함한다.")
        if translated := self.disallowed_terms(text):
            terms = json.dumps(translated, ensure_ascii=False)
            notes.append(f"다음 용어를 오른쪽 표기로 쓴다. {terms}")
        limits = self.limits(kind)
        if limits and not limits.min_chars <= len(text) <= limits.max_chars:
            if len(text) > limits.max_chars:
                action = "핵심 근거를 남기고, 중복된 단위와 부연을 덜어 더 짧게 쓴다."
            else:
                action = "확인 가능한 비교와 세부 근거를 더해 구체적으로 쓴다."
            notes.append(f"직전 분량은 {len(text)}자, 목표는 {limits.target}자다. {action}")
        return " ".join(notes) or f"본문 문장 전체를 {self.language_name}로 쓴다."


_QUOTED = re.compile(
    r""""[^"\n]+"|“[^”\n]+”|‘[^’\n]+’|`[^`\n]+`|(?<![A-Za-z])'[^'\n]+'(?![A-Za-z])"""
)
_HANGUL = re.compile("[가-힣]")


def check_text(text: str, profile: Profile, kind: str) -> str | None:
    """Catch obvious mismatches locally. Leave fluency and terminology in context to the judge."""
    text = text.strip()
    prose = _QUOTED.sub(" ", text)
    if profile.language == "ko":
        if len(_HANGUL.findall(prose)) < 2:
            return "language_mismatch"
    elif _HANGUL.search(prose) or not re.search("[A-Za-z]{2,}", prose):
        return "language_mismatch"
    if profile.missing_terms(text):
        return "missing_required_term"
    if profile.disallowed_terms(text):
        return "term_mismatch"
    limits = profile.limits(kind)
    if limits and not limits.min_chars <= len(text) <= limits.max_chars:
        return "length_mismatch"
    return None
