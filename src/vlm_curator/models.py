"""Input manifest and immutable units of work."""

from typing import Annotated, Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, StringConstraints, model_validator

from .profiles import Profile
from .workflow.registry import Task

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Kind = Literal["sft", "short", "dense", "comparative"]


class CaptionCondition(BaseModel):
    """One required claim about an image, optionally scoped to a normalized XYXY region."""

    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)
    image_index: int = Field(default=1, ge=1, le=2)
    fact: Text
    bbox: list[float] | None = Field(default=None, min_length=4, max_length=4)

    @model_validator(mode="after")
    def validate_region(self):
        if self.bbox is not None:
            x1, y1, x2, y2 = self.bbox
            if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
                raise ValueError("bbox needs normalized [x1,y1,x2,y2] with positive area")
        return self


class Sample(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)
    sample_id: Text
    images: list[Text] = Field(min_length=1, max_length=2)
    question: Text | None = None
    gold_answer: Text | None = Field(
        default=None, validation_alias=AliasChoices("gold_answer", "answer")
    )
    answer_aliases: list[Text] = Field(default_factory=list)
    hints: list[Text] = Field(default_factory=list)
    caption_conditions: list[CaptionCondition] = Field(default_factory=list)
    requires_both: bool = False
    compare: bool | None = None
    answer_only: bool = False
    split: Text = "train"
    source_id: Text | None = None

    @model_validator(mode="after")
    def validate_task(self):
        if (self.requires_both or self.compare) and len(self.images) != 2:
            raise ValueError("requires_both or compare needs two images")
        if (self.question is None) != (self.gold_answer is None):
            raise ValueError("Provide question and gold_answer together")
        if self.question is None and (self.answer_only or self.answer_aliases):
            raise ValueError("Answer options require a question")
        if self.question is None and self.hints:
            raise ValueError("hints require a question and gold_answer")
        if any(item.image_index > len(self.images) for item in self.caption_conditions):
            raise ValueError("caption condition image_index exceeds the number of images")
        return self


class Job(BaseModel):
    kind: Kind
    sample: Sample
    image_ids: list[str]
    profile: Profile | None = None

    @property
    def task(self) -> Task:
        return "solve" if self.kind == "sft" else "caption"
