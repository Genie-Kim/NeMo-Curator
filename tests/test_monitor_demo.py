"""Offline dashboard fixtures exercise real checkpoints and audit transcripts."""

import json
import runpy
from pathlib import Path

import httpx
import pytest

from vlm_curator.datasets import Dataset
from vlm_curator.pipeline.runner import run

DEMO = Path(__file__).parents[1] / "examples/monitor/demo.py"


def test_demo_preserves_unrelated_directories(tmp_path):
    prepare = runpy.run_path(str(DEMO))["prepare"]
    marker = tmp_path / "other-project"
    marker.write_text("keep")
    with pytest.raises(ValueError, match="empty demo root"):
        prepare(tmp_path, 8317)
    assert list(tmp_path.iterdir()) == [marker]


def test_demo_replays_public_data_and_resumes_stopped_or_failed_runs(tmp_path, monkeypatch):
    demo = runpy.run_path(str(DEMO))
    index = demo["replay_index"]()
    demo["prepare"](tmp_path, 8317)
    demo["seed"](tmp_path, index)

    def counts(name):
        summary = tmp_path / name / "runs/demo-01/summary.json"
        return json.loads(summary.read_text(encoding="utf-8"))["counts"]

    assert counts("멀티모달-QA") == {"accepted": 37, "rejected": 3}
    assert counts("이미지-캡션") == {"accepted": 23, "rejected": 1}
    assert counts("문서-OCR") == {"accepted": 9, "failed": 1}
    assert 0 < counts("수학23-SFT")["pending"] < 13
    assert not list((tmp_path / "두-이미지-비교/runs").iterdir())

    def send(self, request, **kwargs):
        assert str(request.url) == "http://127.0.0.1:8317/v1/chat/completions"
        assert "Authorization" not in request.headers
        status, data = demo["completion"](index, request.content)
        return httpx.Response(status, json=data)

    monkeypatch.setattr(httpx.Client, "send", send)
    for name in ("문서-OCR", "수학23-SFT"):
        ds = Dataset(tmp_path / name)
        run(ds.config(), ds.manifest("train"), ds.runs / "demo-01", resume=True)
    demo["prepare"](tmp_path, 8317)
    demo["seed"](tmp_path, index)
    assert counts("문서-OCR") == {"accepted": 10}
    assert counts("수학23-SFT") == {"accepted": 11, "rejected": 2}
    with pytest.raises(ValueError, match="original demo port"):
        demo["prepare"](tmp_path, 8318)
