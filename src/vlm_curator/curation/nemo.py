"""Linux CPU text stages, independent of the model serving backend."""

import sys

from . import engine

_INSTALL = "Install NeMo Curator 1.4.0 on Linux with 'uv sync --extra nemo'."


def _api():
    # Importing nemo_curator initializes Ray dependencies and fails on macOS.
    if sys.platform != "linux":
        raise ValueError(f"NeMo text curation requires Linux. {_INSTALL}")
    try:
        import pandas as pd
        from nemo_curator import __shortversion__
        from nemo_curator.stages.text.filters import Filter
        from nemo_curator.stages.text.modifiers import Modify
        from nemo_curator.tasks import DocumentBatch
    except (ImportError, OSError, ValueError) as exc:
        raise ValueError(f"NeMo text stages unavailable ({exc}). {_INSTALL}") from exc

    if __shortversion__ != "1.4.0":
        raise ValueError(f"Unsupported NeMo Curator version {__shortversion__}. {_INSTALL}")
    return pd, DocumentBatch, Filter, Modify


def require() -> None:
    """Fail before opening a dataset if the selected CPU stages are unavailable."""
    _api()


def process(
    texts: list[str], minimum: int, maximum: int | None, normalize: bool
) -> list[str | None]:
    """Return a comparison key or a rejection per input, in original order."""
    if minimum < 0 or (maximum is not None and maximum < minimum):
        raise ValueError("Text bounds must satisfy 0 <= minimum <= maximum.")
    pd, DocumentBatch, Filter, Modify = _api()
    if not texts:
        return []

    def in_range(text: str) -> bool:
        length = len(text)
        return length >= minimum and (maximum is None or length <= maximum)

    # Explicit slots survive dropped rows, reordered batches and repeated values.
    frame = pd.DataFrame({"slot": range(len(texts)), "text": texts})
    batch = DocumentBatch(dataset_name="vlm_text", data=frame)
    if normalize:
        # Keep the original text for length filtering, including line breaks.
        batch = Modify(modifier_fn=engine.normalize, output_fields="key").process(batch)
    kept = Filter(filter_fn=in_range, filter_field="text").process(batch)
    result: list[str | None] = [None] * len(texts)
    if kept is not None:
        rows = kept.to_pandas()
        for index, value in zip(rows["slot"], rows["key" if normalize else "text"], strict=True):
            result[index] = value
    return result
