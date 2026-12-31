"""Reference-only inputs and checks. Nothing here is added to the student's context."""

import json
import re
import unicodedata

from .models import Sample
from .recipe import Caption, ConditionReview, Solution


def solution_reference(sample: Sample) -> str:
    return sample.model_dump_json(include={"gold_answer", "hints"})


def caption_conditions(sample: Sample) -> str:
    rows = [
        {"condition_id": index, **condition.model_dump(exclude_none=True)}
        for index, condition in enumerate(sample.caption_conditions, 1)
    ]
    return json.dumps(rows, ensure_ascii=False)


# Catch explicit metadata. The blind reviewer checks subtler circular arguments,
# unsupported givens and unnatural wording, which cannot be detected by keywords.
_META = re.compile(
    r"(?a:\b(?:gold[_ ]answer|caption_conditions|condition_id|image_index|bbox|"
    r"bounding box(?:es)?|provided answer|given answer|reference answer|hints?)\b)|"
    r"힌트|바운딩\s*박스|후보\s*번호|(?:주어진|알려진|제시된|제공된|참고)\s*(?:정답|답|캡션|라벨)|"
    r"정답(?:에서|으로부터|을\s*(?:알고|가정|역산))|"
    r"<\s*/?\s*(?:reference|conditions|hints?)\s*>",
    re.IGNORECASE,
)
# Match attribution, not the answer token. A bare conclusion such as
# "따라서 정답은 3이다" is normal. Keep the reported speech in the same clause.
_ATTRIBUTION_KO = re.compile(
    r"(?:정답|(?<![가-힣])답)(?:[은는이가을를]|으로)?"
    r"[^!?。\n,]{0,60}?(?:라(?:고)?|라는\s*(?:점|사실|것)[을이]?|로)\s*"
    r"(?:했|하셨|하였|하니|말했|주어[진졌]|주셨|제시[된됐]|제공[된됐]|알려|들었|받았|되어\s*있)|"
    r"(?:정답|답안)(?:\s*\d+(?:\.\d+)?)?[이가은는]?\s*(?:이미\s*)?(?:주어졌|제공되었|알려져\s*있)|"
    r"(?:알려\s*준|알려\s*주신|제공받은|전달받은)\s*(?:정답|답|값|설명|주석|캡션)|"
    r"(?:주어진|제공된|제시된)\s*(?:설명|주석)에\s*따르|"
    r"(?:캡션|주석|어노테이션|정답지|답안지|라벨|레이블)"
    r"(?:에\s*따르|에서\s*제시|대로|[을를]\s*(?:보면|참고))"
)
_ATTRIBUTION_EN = re.compile(
    r"\b(?:answer (?:is |was |has been )?(?:given|provided|supplied|told)|"
    r"(?:given|provided|supplied|reference) (?:caption|annotation|label)s?|"
    r"according to (?:the )?(?:caption|annotation|answer key)|"
    r"(?:you (?:said|told me)|(?:we are|I am) told) (?:that )?(?:the )?answer)\b",
    re.IGNORECASE,
)
_SCALAR = r"(?:\d+(?:\.\d+)?|\.\d+)"
_COORDINATES = re.compile(rf"[\[(]\s*{_SCALAR}(?:\s*,\s*{_SCALAR}){{3}}\s*[\])]")


def leaks_reference(candidate: Solution | Caption) -> bool:
    if isinstance(candidate, Solution):
        text = "\n".join(
            [candidate.explanation, candidate.answer, *(e.fact for e in candidate.evidence)]
        )
    else:
        text = candidate.text
    text = unicodedata.normalize("NFKC", text)
    return bool(
        _META.search(text)
        or _ATTRIBUTION_KO.search(text)
        or _ATTRIBUTION_EN.search(text)
        or (isinstance(candidate, Caption) and _COORDINATES.search(text))
    )


def check_conditions(review: ConditionReview, caption: str, count: int) -> str | None:
    """Require exactly one visually supported, verbatim citation per input claim."""
    if not count or sorted(check.condition_id for check in review.checks) != list(
        range(1, count + 1)
    ):
        return "invalid_condition_ids"
    for check in review.checks:
        if not check.visible:
            return "condition_not_visible"
        if not check.position_matches:
            return "condition_position_mismatch"
        if not check.covered:
            return "condition_missing"
        if not check.quote or check.quote not in caption:
            return "invalid_condition_quote"
    return None
