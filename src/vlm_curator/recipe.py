"""Editable VLM prompts, response schemas, and deterministic quality checks."""

from __future__ import annotations

import re
import unicodedata
from decimal import Decimal, DecimalException
from pathlib import Path
from string import Template

from pydantic import BaseModel, ConfigDict, Field

from .config import Conditioning
from .models import Sample


class _Response(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, str_strip_whitespace=True, hide_input_in_errors=True
    )


class Evidence(_Response):
    image_index: int
    fact: str


class Solution(_Response):
    answerable: bool
    evidence: list[Evidence]
    explanation: str
    answer: str


class Caption(_Response):
    text: str


class Review(_Response):
    visual: bool
    logic: bool
    coverage: bool
    reason: str


class StandaloneReview(Review):
    standalone: bool
    source_mention: str = Field(
        description="Quote any phrase disclosing supplied answers or annotations. Empty string if absent."
    )


class ConditionCheck(_Response):
    condition_id: int
    visible: bool
    covered: bool
    position_matches: bool
    quote: str


class ConditionReview(_Response):
    checks: list[ConditionCheck]
    reason: str


class Prompts:
    """Load and validate the whole prompt set before issuing any model requests."""

    # Allow teacher-only data only in the prompts that explicitly need it.
    _fields = {
        "solve": ({"question"}, {"requires_both", "image_count", "attempt"}),
        "judge_solution": ({"question", "candidate"}, {"requires_both", "image_count"}),
        "caption": ({"kind"}, {"image_count"}),
        "judge_caption": ({"kind", "candidate"}, {"image_count"}),
    }

    _reference_fields = {
        **_fields,
        "solve": ({"question", "reference"}, {"requires_both", "image_count", "attempt"}),
        "caption": ({"kind", "conditions"}, {"image_count", "attempt"}),
        "judge_conditions": ({"candidate", "conditions"}, {"kind", "image_count"}),
    }

    def __init__(
        self,
        directory: Path | None = None,
        *,
        conditioning: Conditioning = "blind",
        blind_retry: bool = False,
    ):
        reference = conditioning == "reference"
        fields = self._reference_fields if reference else self._fields
        if blind_retry:
            if not reference:
                raise ValueError("blind_retry requires reference conditioning")
            fields = {
                **fields,
                "retry_solve": self._fields["solve"],
                "retry_caption": ({"kind"}, {"image_count", "attempt"}),
            }
        directory = directory or Path(__file__).with_name("prompts") / (
            "reference" if reference else "v1"
        )
        self.templates: dict[str, str] = {}
        for operation, (required, optional) in fields.items():
            path = directory / f"{operation}.txt"
            text = path.read_text(encoding="utf-8").strip()
            template = Template(text)
            if not template.is_valid():
                raise ValueError(f"{path}: invalid placeholder. Escape literal $ with $$.")
            keys = set(template.get_identifiers())
            if unknown := keys - required - optional:
                raise ValueError(f"{path}: unknown placeholders {sorted(unknown)}")
            if missing := required - keys:
                raise ValueError(f"{path}: missing placeholders {sorted(missing)}")
            self.templates[operation] = text

    def render(self, operation: str, **values: object) -> str:
        # One substitution pass keeps dollar signs and braces inside input data literal.
        return Template(self.templates[operation]).substitute(values)


_HIDDEN = re.compile(r"<\s*/?\s*\|?(?:think|thinking|analysis|reasoning)\b", re.IGNORECASE)
_CHOICE = re.compile(r"\([A-Za-z]\)|[A-Za-z][.)]?")
_NUMBER = re.compile(
    r"(?P<number>[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?)"
    r"\s*(?P<unit>(?:[^\W\d_]|[%°‰])[\w%°‰/·^⁻-]*)?"
)


def _normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).replace("−", "-").split())


def _matches_answer(predicted: str, expected: str, tolerance: float) -> bool:
    """Compare scalar quantities without dropping units or inferring conversions."""
    left, right = _normalize(predicted), _normalize(expected)
    choice, reference = _CHOICE.fullmatch(left), _CHOICE.fullmatch(right)
    if choice and reference:
        return left.strip("().").upper() == right.strip("().").upper()

    a, b = _NUMBER.fullmatch(left), _NUMBER.fullmatch(right)
    if a and b:
        # SI prefixes are case-sensitive. MW and mW are different units.
        if a["unit"] != b["unit"]:
            return False
        try:
            value = Decimal(a["number"].replace(",", ""))
            target = Decimal(b["number"].replace(",", ""))
            if not tolerance:
                return value == target
            return abs(value - target) <= Decimal(str(tolerance))
        except DecimalException:
            # A malformed model-generated exponent should reject only this candidate.
            return False
    return left.casefold() == right.casefold()


def check_solution(candidate: Solution, sample: Sample, *, tolerance: float) -> str | None:
    """Return the first rejection reason. Only passing candidates go to the visual judge."""
    if not candidate.answerable:
        return "unanswerable"
    if not sample.gold_answer:
        return "missing_gold_answer"
    if not candidate.answer or not candidate.explanation:
        return "empty_solution"
    if _HIDDEN.search(candidate.explanation) or _HIDDEN.search(candidate.answer):
        return "hidden_reasoning"

    seen = set()
    for item in candidate.evidence:
        if not 1 <= item.image_index <= len(sample.images):
            return "invalid_image_index"
        if not item.fact:
            return "missing_evidence"
        if _HIDDEN.search(item.fact):
            return "hidden_reasoning"
        seen.add(item.image_index)
    if not seen or (sample.requires_both and seen != {1, 2}):
        return "missing_evidence"

    references = (sample.gold_answer, *sample.answer_aliases)
    if not any(_matches_answer(candidate.answer, ref, tolerance) for ref in references):
        return "answer_mismatch"
    return None


def check_caption(candidate: Caption) -> str | None:
    if not candidate.text:
        return "empty_caption"
    if _HIDDEN.search(candidate.text):
        return "hidden_reasoning"
    return None
