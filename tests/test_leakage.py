"""Exercise independent review counts, including rejected attempts and missed flags."""

import json
from pathlib import Path

import pytest

from vlm_curator.cli import main
from vlm_curator.config import Config
from vlm_curator.leakage import measure, worksheet
from vlm_curator.pipeline.runner import run

ROOT = Path(__file__).parents[1]


def write(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    return path


@pytest.fixture
def audit(tmp_path):
    cfg = Config.load(ROOT / "configs/local.toml")
    cfg.pipeline.conditioning = "reference"
    cfg.pipeline.blind_retry = True
    cfg.pipeline.candidates = 2
    cfg.pipeline.workers = 1
    cfg.pipeline.captions = ["dense"]
    cfg.pipeline.sft = False
    source = write(
        tmp_path / "in.jsonl",
        [
            {
                "images": [f"https://example.org/{i}.png"],
                "sample_id": str(i),
                "caption_conditions": [{"fact": "PRIVATE"}],
            }
            for i in range(3)
        ],
    )
    passed = dict(
        visual=True, logic=True, coverage=True, standalone=True, reason="OK", source_mention=""
    )
    check = dict(condition_id=1, visible=True, covered=True, position_matches=True, quote="pic")
    ok = {"checks": [check], "reason": "OK"}

    class Stub:
        responses = iter(
            [
                {"text": "pic alpha"},
                passed | {"source_mention": "alpha"},
                {"text": "pic beta"},
                passed,
                ok,
                {"text": "pic gamma"},
                passed,
                ok,
                {"text": ""},
                {"text": "pic delta"},
                passed | {"logic": False},
            ]
        )

        def generate(self, request):
            return next(self.responses)

    directory = tmp_path / "run"
    run(cfg, source, directory, backend=Stub())
    sheet = tmp_path / "sheet.jsonl"
    assert worksheet(directory, sheet) == {"texts_to_review": 4}
    data = sheet.read_text()
    for word in (
        "accepted",
        "PRIVATE",
        "rejection",
        "generation_mode",
        "source_mention",
        "attempt",
    ):
        assert word not in data
    labels = [json.loads(line) for line in data.splitlines()]
    for row in labels:
        row["leak_quote"] = {"pic alpha": "alpha", "pic gamma": "gamma"}.get(row["text"], "")
    return directory, sheet, labels


def test_independent_review_finds_a_miss_and_does_not_count_empty_text(audit, capsys):
    directory, path, labels = audit
    write(path, labels[::-1])
    assert main(["leakage", str(directory), "--labels", str(path)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["all"] == result["dense"] == result["captions"]
    c = result["all"]
    assert c["jobs"] == 3 and c["empty"] == 1
    assert c["first"] == {"n": 2, "leaks": 2, "rate": 1}
    assert c["generated"] == {"n": 4, "leaks": 2, "rate": 0.5}
    assert c["accepted"] == {"n": 2, "leaks": 1, "rate": 0.5}
    assert c["filter_flags"] == c["confirmed_flags"] == 1
    assert c["recovered"] == c["first_pass"] == 1
    with pytest.raises(FileExistsError):
        worksheet(directory, path)


def test_reject_incomplete_labels_and_modified_text(audit):
    directory, path, labels = audit
    for change in (
        {"text": "changed"},
        {"leak_quote": None},
        {"leak_quote": "absent"},
        {"id": "?"},
    ):
        with pytest.raises(ValueError):
            measure(directory, write(path, [labels[0] | change, *labels[1:]]))
    for invalid in (labels[1:], labels + labels[:1]):
        with pytest.raises(ValueError):
            measure(directory, write(path, invalid))
    (directory / "pretrain.jsonl").write_text("")
    with pytest.raises(ValueError, match="disagree"):
        measure(directory, write(path, labels))
