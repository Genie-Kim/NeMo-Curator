"""Batch text bridge. Comparison strings are never substituted into model or training text."""

from .settings import Curation


def require(settings: Curation | None) -> None:
    """Fail before inference if the selected SDK is missing, including caption-only jobs."""
    if settings and settings.engine == "nemo":
        from . import nemo

        nemo.require()


def normalize(text: str) -> str:
    return " ".join(text.split())


def process(settings: Curation, texts: list[str], *, output: bool) -> list[str | None]:
    """Return a comparison key or a rejection per input, preserving order and cardinality."""
    if len(texts) > settings.batch_size:
        raise ValueError("Curation batch exceeds the configured limit")
    if not texts:
        return []
    if output:
        minimum, maximum = settings.min_output_chars, settings.max_output_chars
        collapse = settings.dedup_output != "off"
    else:
        minimum, maximum = settings.min_input_chars, settings.max_input_chars
        collapse = settings.dedup_input == "whitespace"
    if settings.engine == "nemo":
        from . import nemo

        return nemo.process(texts, minimum, maximum, collapse)
    return [
        (normalize(text) if collapse else text)
        if len(text) >= minimum and (maximum is None or len(text) <= maximum)
        else None
        for text in texts
    ]
