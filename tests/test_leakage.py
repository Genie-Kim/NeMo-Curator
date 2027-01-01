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
            for i in range(5)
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
    assert c["jobs"] == 5 and c["empty"] == 1
    assert c["first"] == {"n": 4, "leaks": 2, "rate": 0.5}
    assert c["generated"] == {"n": 4, "leaks": 2, "rate": 0.5}
    assert c["accepted"] == {"n": 2, "leaks": 1, "rate": 0.5}
    assert c["filter_flags"] == c["confirmed_flags"] == 1
    assert c["recovered"] == 0 and c["first_pass"] == 2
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


def label_all(directory, path, quote=""):
    count = worksheet(directory, path)["texts_to_review"]
    labels = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(labels) == len({row["id"] for row in labels}) == count
    for row in labels:
        assert set(row) == {"id", "kind", "question", "text", "leak_quote"}
        assert "PRIVATE" not in str(row)
        row["leak_quote"] = quote if quote in row["text"] else ""
    return measure(directory, write(path, labels[::-1]))["all"]


def test_all_text_calls_in_two_ranges_have_independent_labels_and_one_final_winner(tmp_path):
    from test_workflow_runner import REVIEW, SOLUTION, Script, execute, workflow

    phrase = "정답을 2라고 했으므로"
    leaking = SOLUTION | {"explanation": phrase + " 두 개다."}
    steps = ["solve", "rewrite-1", "rewrite-2", "check-solve", "judge_solution"]
    criteria = dict(count=2, rubrics=[{"kind": "answer"}])
    ranges = [
        dict(input="solve", output="rewrite-1", **criteria),
        dict(input="rewrite-2", output="rewrite-2", **criteria),
    ]
    # Identical texts belong to distinct calls. Both winners are the first draw.
    backend = Script(leaking, SOLUTION, SOLUTION, SOLUTION, SOLUTION, leaking, REVIEW)
    directory, summary, (row,) = execute(tmp_path, workflow(steps), backend, rollouts=ranges)
    assert len(row["generations"]) == 6
    assert row["final_generation"] == 4
    assert len((directory / "sft.jsonl").read_text().splitlines()) == 1
    assert "generations" not in (directory / "sft.jsonl").read_text()
    assert summary["leakage_flags"]["generated"] == {"n": 6, "flags": 2, "rate": 2 / 6}
    assert summary["leakage_flags"]["accepted"]["flags"] == 0
    c = label_all(directory, tmp_path / "labels.jsonl", phrase)
    assert c["first"] == {"n": 1, "leaks": 1, "rate": 1}
    assert c["raw"] == {"n": 2, "leaks": 1, "rate": 0.5}
    assert c["post_rewrite"] == {"n": 4, "leaks": 1, "rate": 0.25}
    assert c["generated"] == c["rollout"] == {"n": 6, "leaks": 2, "rate": 2 / 6}
    assert c["accepted"] == {"n": 1, "leaks": 0, "rate": 0}
    assert c["recovery"] == {"n": 1, "recovered": 1, "rate": 1}
    assert c["rejection"] == {"n": 1, "rejected": 0, "rate": 0}
    assert c["by_node"]["rewrite-1"]["n"] == 2
    assert c["by_node"]["rewrite-2"]["leaks"] == 1
    assert c["by_range"]["solve..rewrite-1"]["n"] == 4
    assert c["by_range"]["rewrite-2..rewrite-2"]["n"] == 2

    for invalid in (5, 6, -1, True, None):
        write(directory / "audit.jsonl", [row | {"final_generation": invalid}])
        with pytest.raises(ValueError, match="disagree|final_generation"):
            worksheet(directory, tmp_path / "invalid.jsonl")


def test_first_draft_leak_then_rewrite_is_counted_even_without_rollouts(tmp_path):
    from test_workflow_runner import REVIEW, SOLUTION, Script, execute, workflow

    phrase = "정답을 2라고 했으므로"
    leaked = SOLUTION | {"explanation": phrase + " 두 개다."}
    steps = ["solve", "rewrite-1", "check-solve", "judge_solution"]
    directory, summary, _ = execute(tmp_path, workflow(steps), Script(leaked, SOLUTION, REVIEW))
    assert summary["leakage_flags"]["first"]["flags"] == 1
    c = label_all(directory, tmp_path / "labels.jsonl", phrase)
    assert c["raw"] == c["first"] == {"n": 1, "leaks": 1, "rate": 1}
    assert c["post_rewrite"] == c["accepted"] == {"n": 1, "leaks": 0, "rate": 0}
    assert c["rollout"] == {"n": 0, "leaks": 0, "rate": None}


def test_experiment_reviews_accepted_candidate_without_training_export(tmp_path):
    from test_workflow_runner import CAPTION, Script, execute, workflow

    directory, _, _ = execute(
        tmp_path, workflow(["caption"]), Script(CAPTION), quality_mode="experiment"
    )
    c = label_all(directory, tmp_path / "labels.jsonl")
    assert c["accepted"] == {"n": 1, "leaks": 0, "rate": 0}
    assert c["recovery"] == {"n": 0, "recovered": 0, "rate": None}
    write(directory / "pretrain.jsonl", [CAPTION])
    with pytest.raises(ValueError, match="unexpected training"):
        worksheet(directory, tmp_path / "invalid.jsonl")


def test_only_rejected_draws_contribute_to_generation_and_rejection_rates(tmp_path):
    from test_workflow_runner import SOLUTION, Script, execute, workflow

    phrase = "정답을 2라고 했으므로"
    leaking = SOLUTION | {"explanation": phrase + " 두 개다."}
    pairs = [dict(input="solve", output="solve", count=2, rubrics=[dict(kind="answer")])]
    directory, _, _ = execute(
        tmp_path,
        workflow(["solve", "check-solve", "judge_solution"]),
        Script(leaking, leaking),
        rollouts=pairs,
    )
    c = label_all(directory, tmp_path / "labels.jsonl", phrase)
    assert c["raw"] == c["rollout"] == {"n": 2, "leaks": 2, "rate": 1}
    assert c["accepted"]["n"] == 0
    assert c["recovery"] == {"n": 1, "recovered": 0, "rate": 0}
    assert c["rejection"] == {"n": 1, "rejected": 1, "rate": 1}
