"""Dataset-wide options are part of the immutable recipe, independent of the VLM provider."""

from typing import Literal

from pydantic import ConfigDict, Field, model_validator

from ..model_settings import Settings

MAX_SIZE = 10_000_000


class Curation(Settings):
    model_config = ConfigDict(strict=True)

    engine: Literal["local", "nemo"] = "local"
    batch_size: int = Field(default=1024, ge=1, le=65536)
    min_input_chars: int = Field(default=0, ge=0, le=MAX_SIZE)
    max_input_chars: int | None = Field(default=None, ge=1, le=MAX_SIZE)
    min_output_chars: int = Field(default=0, ge=0, le=MAX_SIZE)
    max_output_chars: int | None = Field(default=None, ge=1, le=MAX_SIZE)
    dedup_input: Literal["exact", "whitespace"] = "exact"
    dedup_output: Literal["off", "context", "text"] = "off"
    shard_rows: int = Field(default=0, ge=0, le=MAX_SIZE)

    @model_validator(mode="after")
    def check_bounds(self):
        if self.max_input_chars is not None and self.max_input_chars < self.min_input_chars:
            raise ValueError("max_input_chars must be at least min_input_chars")
        if self.max_output_chars is not None and self.max_output_chars < self.min_output_chars:
            raise ValueError("max_output_chars must be at least min_output_chars")
        return self
