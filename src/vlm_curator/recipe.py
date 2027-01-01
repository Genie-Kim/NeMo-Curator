"""Editable VLM prompts, response schemas, and deterministic quality checks."""

from __future__ import annotations

import json
import re
import unicodedata
from decimal import Decimal, DecimalException
from pathlib import Path
from string import Template
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from .config import Conditioning, PipelineSettings
from .models import Sample
from .profiles import Profile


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

    @property
    def body(self) -> str:
        """Exclude a duplicated final answer from the public explanation length."""
        if self.explanation == self.answer:
            return ""
        return self.explanation.removesuffix("\n" + self.answer).rstrip()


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


_GUIDANCE = TypeAdapter(dict[Literal["solve", "caption"], dict[str, str]])


class TemplateError(ValueError):
    """Keep invalid input out of UI errors while retaining CLI diagnostics."""

    def __init__(self, operation: str, message: str, missing: set[str] | None = None):
        super().__init__(message)
        self.operation = operation
        self.missing = sorted(missing or ())


class Prompts:
    """Load and validate the whole prompt set before issuing any model requests."""

    _default_language = {"solve": "질문과 같은 언어", "retry_solve": "문제와 같은 언어"}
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

    @classmethod
    def from_settings(
        cls, settings: PipelineSettings, *, templates: dict[str, str] | None = None
    ) -> Prompts:
        return cls(
            settings.prompt_dir,
            conditioning=settings.conditioning,
            blind_retry=settings.blind_retry,
            profiled=bool(settings.profiles),
            templates=templates,
        )

    @classmethod
    def fields(cls, conditioning: Conditioning, blind_retry: bool) -> dict:
        """Editable placeholder contract, including the currently dormant profile."""
        reference = conditioning == "reference"
        fields = dict(cls._reference_fields if reference else cls._fields)
        if blind_retry:
            if not reference:
                raise ValueError("blind_retry requires reference conditioning")
            fields["retry_solve"] = cls._fields["solve"]
            fields["retry_caption"] = ({"kind"}, {"image_count", "attempt"})
        fields["profile"] = ({"field", "language", "terms", "length", "term_map"}, {"feedback"})
        for name in fields.keys() & {"solve", "retry_solve", "caption", "retry_caption"}:
            required, optional = fields[name]
            fields[name] = required, optional | {"response_language", "brief"}
        return fields

    def __init__(
        self,
        directory: Path | None = None,
        *,
        conditioning: Conditioning = "blind",
        blind_retry: bool = False,
        profiled: bool = False,
        templates: dict[str, str] | None = None,
    ):
        reference = conditioning == "reference"
        self.review_schema: type[Review] = StandaloneReview if reference else Review
        fields = self.fields(conditioning, blind_retry)
        root = Path(__file__).with_name("prompts")
        directory = directory or root / ("reference" if reference else "v1")
        # Preserve the original language variables for editing and future profiles.
        # Keep the effective templates separate for checkpoint compatibility.
        self.source_templates: dict[str, str] = {}
        self.templates: dict[str, str] = {}
        for operation, (required, optional) in fields.items():
            path = directory / f"{operation}.txt"
            if templates is None and operation == "profile" and not path.exists():
                path = root / "profile.txt"
            text = (
                templates[operation] if templates is not None else path.read_text(encoding="utf-8")
            )
            text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
            self.source_templates[operation] = text
            if operation == "profile" and not profiled and templates is None:
                continue
            if operation in {"solve", "retry_solve", "caption", "retry_caption"}:
                # Resolve legacy defaults before hashing so old checkpoints still match.
                text = text.replace("${brief}", "" if profiled else "짧은 ")
                if not profiled:
                    text = text.replace(
                        "${response_language}", self._default_language.get(operation, "한국어")
                    )
            template = Template(text)
            if not template.is_valid():
                raise TemplateError(
                    operation, f"{path}: invalid placeholder. Escape literal $ with $$."
                )
            keys = set(template.get_identifiers())
            if unknown := keys - required - optional:
                raise TemplateError(operation, f"{path}: unknown placeholders {sorted(unknown)}")
            if missing := required - keys:
                raise TemplateError(
                    operation, f"{path}: missing placeholders {sorted(missing)}", missing
                )
            if operation != "profile" or profiled:
                self.templates[operation] = text
        guidance = directory / "guidance.json"
        self.guidance = {}
        if templates is not None:
            if "guidance" in templates:
                self.set_guidance(_GUIDANCE.validate_json(templates["guidance"], strict=True))
        elif guidance.is_file():
            self.set_guidance(_GUIDANCE.validate_json(guidance.read_bytes(), strict=True))

    def set_guidance(self, guidance: dict) -> None:
        """Fingerprint task-specific additions alongside the immutable base templates."""
        self.guidance = _GUIDANCE.validate_python(guidance, strict=True)
        self.templates["guidance"] = json.dumps(self.guidance, ensure_ascii=False, sort_keys=True)
        self.source_templates["guidance"] = self.templates["guidance"]

    def check_scopes(self, profiles: list[Profile]) -> None:
        allowed = {"*", *(profile.name for profile in profiles)}
        if any(set(scopes) - allowed for scopes in self.guidance.values()):
            raise ValueError("Prompt snapshot references a missing profile")

    def save(self, directory: Path, *, source: bool = False) -> None:
        directory.mkdir(parents=True)
        for name, text in (self.source_templates if source else self.templates).items():
            filename = "guidance.json" if name == "guidance" else f"{name}.txt"
            (directory / filename).write_text(text + "\n", encoding="utf-8")

    def render_profile(self, profile: Profile, kind: str, feedback: str = "") -> str:
        """Use the same output requirements for every generation and review node."""
        return (
            Template(self.templates["profile"])
            .substitute(
                field="explanation" if kind == "sft" else "text",
                language=profile.language_name,
                terms=json.dumps(profile.required_terms, ensure_ascii=False),
                term_map=json.dumps(profile.term_map, ensure_ascii=False),
                length=profile.length_instruction(kind),
                feedback=feedback,
            )
            .rstrip()
        )

    def render(
        self,
        operation: str,
        *,
        profile: Profile | None = None,
        feedback: str = "",
        **values: object,
    ) -> str:
        # One substitution pass keeps dollar signs and braces inside input data literal.
        suffix = ""
        values["brief"] = "" if "profile" in self.templates else "짧은 "
        values["response_language"] = self._default_language.get(operation, "한국어")
        if profile and operation != "judge_conditions":
            kind = str(values.get("kind", "sft"))
            values["response_language"] = profile.language_name
            suffix = "\n\n" + self.render_profile(profile, kind, feedback)
        # Teacher-only additions are plain text. Never interpolate them or include them
        # in a judge request or an independent blind retry.
        instructions = self.guidance.get(operation, {})
        additions = [instructions.get("*")]
        if profile:
            additions.append(instructions.get(profile.name))
        base = Template(self.templates[operation]).substitute(values)
        return "\n\n".join([base, *(part for part in additions if part)]) + suffix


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


def matches_answer(predicted: str, sample: Sample, *, tolerance: float) -> bool:
    """Use the same gold answer and aliases for quality gates and rollout scoring."""
    if not sample.gold_answer:
        return False
    references = (sample.gold_answer, *sample.answer_aliases)
    return any(_matches_answer(predicted, ref, tolerance) for ref in references)


def check_solution(candidate: Solution, sample: Sample, *, tolerance: float) -> str | None:
    """Return the first deterministic rejection reason for the current candidate."""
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

    if not matches_answer(candidate.answer, sample, tolerance=tolerance):
        return "answer_mismatch"
    return None


def check_caption(candidate: Caption) -> str | None:
    if not candidate.text:
        return "empty_caption"
    if _HIDDEN.search(candidate.text):
        return "hidden_reasoning"
    return None
