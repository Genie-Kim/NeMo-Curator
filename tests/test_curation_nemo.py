"""Optional Linux SDK tests run with `uv run --extra nemo pytest -q tests/test_curation_nemo.py`."""

import sys
from importlib.util import find_spec

import pytest

from vlm_curator.curation import nemo


def test_non_linux_has_actionable_error(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    with pytest.raises(ValueError, match="Linux.*--extra nemo"):
        nemo.require()


def test_no_fallback_when_sdk_is_unavailable(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setitem(sys.modules, "nemo_curator", None)
    with pytest.raises(ValueError, match="NeMo.*--extra nemo"):
        nemo.process(["accepted elsewhere"], 0, None, False)


@pytest.mark.parametrize(("minimum", "maximum"), [(-1, None), (2, 1)])
def test_invalid_bounds(minimum, maximum):
    with pytest.raises(ValueError, match="minimum"):
        nemo.process(["ok"], minimum, maximum, False)


sdk = pytest.mark.skipif(
    sys.platform != "linux" or find_spec("nemo_curator") is None,
    reason="Requires Linux and the nemo extra",
)


@sdk
def test_native_filter_and_modify_preserve_source_slots_and_raw_length():
    nemo.require()
    texts = ["", "A", "하 나", "  ", "하 나", "a\tb\n", "  x  ", "🔎\u00a0답"]
    before = texts.copy()
    assert nemo.process(texts, 2, 4, True) == [
        None,
        None,
        "하 나",
        "",
        "하 나",
        "a b",
        None,
        "🔎 답",
    ]
    assert nemo.process(texts, 2, 4, False) == [
        None,
        None,
        "하 나",
        "  ",
        "하 나",
        "a\tb\n",
        None,
        "🔎\u00a0답",
    ]
    assert texts == before


@sdk
def test_native_filter_boundaries():
    assert nemo.process([], 0, None, True) == []
    assert nemo.process(["", "\t", "x"], 0, 0, False) == ["", None, None]
    assert nemo.process(["x", "y"], 2, None, True) == [None, None]
    assert nemo.process(["x", "     "], 2, None, True) == [None, ""]
    assert nemo.process(["  \n한\t   글  "], 2, None, False) == ["  \n한\t   글  "]


@sdk
def test_large_input_and_output_batches_match_local_engine():
    from vlm_curator.curation import engine
    from vlm_curator.curation.settings import Curation

    local = Curation(
        batch_size=65536,
        min_input_chars=3,
        max_output_chars=6,
        dedup_input="exact",
        dedup_output="context",
    )
    native = local.model_copy(update={"engine": "nemo"})
    texts = ["", "A ", "한\n 글", "  🔎\t답\u00a0", "답", "a  b", "A ", " \tx     "] * 8192
    for output in (False, True):
        expected = engine.process(local, texts, output=output)
        assert engine.process(native, texts, output=output) == expected
