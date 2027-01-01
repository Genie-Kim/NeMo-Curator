"""Public-only SFT repair signals. No labels, answer aliases or private hints."""

import re

from ..recipe import Solution, solution_format

_NUMERIC_ONLY = re.compile(
    r"(?:숫자|수치)(?:로)?만|(?:개수|합계|값|수량)만\s*숫자로|"
    r"\bonly (?:the |a |one |their )?(?:number|numeric value|count|digits?)\b|"
    r"\b(?:numbers?|digits?|numeric value) only\b",
    re.IGNORECASE,
)
_NEGATED = re.compile(
    r"(?:숫자|수치)(?:로)?만\s*(?:쓰지|적지|표기하지|아니라)|"
    r"\b(?:not|never|don['’]t)\b[^.!?]*\bonly\b",
    re.IGNORECASE,
)
# Whole-field match only. A list, range, equation or explanation is never truncated.
_NUMBER = r"[+\-−]?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)(?:[eE][+\-]?[0-9]+)?"
_BARE = re.compile(_NUMBER)
_QUANTITY = re.compile(
    rf"(?:[$€£¥₩]\s*(?P<money>{_NUMBER})|(?P<amount>{_NUMBER})\s*"
    r"(?:달러|원|유로|엔|개|명|건|대|장|회|분|초|시간|일|년|미터|센티미터|"
    r"제곱센티미터|킬로그램|그램|minutes?|seconds?|hours?|dollars?|USD|KRW|"
    r"km|mm|cm|m|cm²|m²|kg|g|s|min|h|%))"
)


def numeric_only(question: str) -> bool:
    """Recognize an explicit request for a bare number in the public question."""
    return bool(_NUMERIC_ONLY.search(question) and not _NEGATED.search(question))


def normalize_answer(question: str, answer: str) -> str:
    """Strip a recognized unit from one quantity, never guess or convert its value."""
    if numeric_only(question) and (match := _QUANTITY.fullmatch(answer)):
        return match["money"] or match["amount"]
    return answer


def repair_trigger(
    question: str, candidate: Solution, image_count: int, requires_both: bool
) -> str | None:
    """A wrong number alone can never trigger a second attempt."""
    if reason := solution_format(candidate, image_count, requires_both):
        return reason
    if numeric_only(question) and not _BARE.fullmatch(candidate.answer):
        return "numeric_format"
    return None
