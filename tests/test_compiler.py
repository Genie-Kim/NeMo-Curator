"""Executable CLI recipes, mandatory reviews and candidate eligibility."""

import json

import pytest
from test_workflow_runner import REVIEW, ROW, SOLUTION, Script, execute, workflow

from vlm_curator.cli import main
from vlm_curator.config import Config, PipelineSettings
from vlm_curator.datasets.workspace import create
from vlm_curator.workflow import steps_workflow
from vlm_curator.workflow.compiler import compile_plan

JUDGE = {"kind": "judge", "prompt": "Grade the clarity of the reasoning."}
SECTION = dict(input="solve", output="solve", count=2, rubrics=[JUDGE])


def test_cli_scaffold_and_plan_preserve_short_form(tmp_path, capsys):
    source = tmp_path / "quick.toml"
    source.write_text(
        """
[pipeline]
conditioning = "reference"
steps = ["solve", { op = "rewrite", prompt = "Improve clarity." }, "review"]
[[pipeline.rollouts]]
input = "rewrite-1"
output = "rewrite-1"
count = 3
rubrics = [{kind="judge", prompt="Grade clarity."}]
[teacher]
base_url = "https://invalid.example/v1"
model = "one"
[judge]
base_url = "https://invalid.example/v1"
model = "two"
"""
    )
    ds = create(tmp_path / "sft", config=source)
    toml = ds.root / "pipeline.toml"
    assert "steps =" in toml.read_text() and "workflow =" not in toml.read_text()
    assert Config.load(toml).pipeline.workflow == Config.load(source).pipeline.workflow
    ds.manifest("train").write_text(json.dumps(ROW) + "\n")
    assert main(["plan", str(ds.root)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["samples"] == 1
    assert report["max_calls_per_sample"] == report["max_calls"] == 8
    assert report["models"] == {
        "solve": "one",
        "rewrite-1": "one",
        "review-1": "two",
        "score_rollout": "two",
    }
    assert report["blocks"][1]["nodes"] == ["rewrite-1"]
    assert report["training_export"] and not report["missing_reviews"]
    assert not list(ds.runs.glob("*"))
    ds.manifest("train").write_text("unreadable")
    assert main(["plan", str(ds.root), "--recipe-only"]) == 0
    assert "samples" not in json.loads(capsys.readouterr().out)


@pytest.mark.parametrize("steps", [[], [None], ["solve", "loading"], ["other"], [{"op": 1}]])
def test_invalid_short_form(steps):
    with pytest.raises(ValueError):
        steps_workflow(steps)


@pytest.mark.parametrize(
    ("steps", "missing"),
    [
        (["solve"], ["judge_solution"]),
        (["solve", "judge_solution", "rewrite"], ["judge_solution"]),
        (["caption", "review"], ["judge_conditions"]),
        (["caption", "judge_conditions", "rewrite", "judge_caption"], ["judge_conditions"]),
        (
            ["caption", "judge_conditions", "judge_caption", "rewrite"],
            ["judge_caption", "judge_conditions"],
        ),
    ],
)
def test_production_checks_last_revision_before_model_calls(tmp_path, steps, missing):
    graph = steps_workflow(steps)
    backend = Script()
    with pytest.raises(ValueError, match="Production needs " + ", ".join(missing)):
        execute(tmp_path, graph, backend)
    assert not backend.requests


def test_custom_review_satisfies_production_but_optimizer_requires_numeric_judge():
    settings = PipelineSettings(workflow=steps_workflow(["solve", "rewrite", "review"]))
    compile_plan(settings).require_valid()
    assert compile_plan(settings, scored=True).missing_reviews == ("judge_solution",)


def test_experiment_can_debug_without_final_review_but_never_trains(tmp_path):
    out, stats, rows = execute(
        tmp_path, workflow(["solve"]), Script(SOLUTION), quality_mode="experiment"
    )
    assert stats["quality_mode"] == "experiment"
    assert rows[0]["status"] == "accepted"
    for name in ["sft.jsonl", "pretrain.jsonl"]:
        assert (out / name).read_bytes() == b""


@pytest.mark.parametrize(
    ("bad", "reason"),
    [
        (SOLUTION | {"explanation": "주어진 정답을 이용하면 2이다."}, "reference_leak"),
        (SOLUTION | {"answer": "3"}, "answer_mismatch"),
    ],
)
def test_skip_judge_for_invalid_draw_and_keep_its_provenance(tmp_path, bad, reason):
    backend = Script(bad, SOLUTION, {"score": 60}, REVIEW)
    out, stats, rows = execute(
        tmp_path, workflow(["solve", "judge_solution"]), backend, rollouts=[SECTION]
    )
    assert [r.operation for r in backend.requests] == [
        "solve",
        "solve",
        "score_rollout",
        "judge_solution",
    ]
    assert stats["counts"] == {"accepted": 1}
    result = rows[0]
    comparison = result["rollout_ranges"][0]
    assert comparison["rollouts"][0]["rejection"] == reason
    assert comparison["selected_rollout"] == 2 and result["final_generation"] == 1
    assert len(result["generations"]) == 2
    assert len((out / "sft.jsonl").read_text().splitlines()) == 1


def test_relaxing_prefilters_cannot_bypass_final_gate(tmp_path):
    bad = SOLUTION | {"answer": "3"}
    backend = Script(bad, {"score": 100}, SOLUTION, {"score": 70}, REVIEW)
    out, stats, rows = execute(
        tmp_path, workflow(["solve", "review-1"]), backend, rollouts=[SECTION | {"filters": []}]
    )
    assert rows[0]["rollout_ranges"][0]["selected_rollout"] == 1
    assert stats["rejection_reasons"] == {"answer_mismatch": 1}
    assert not (out / "sft.jsonl").read_bytes()


@pytest.mark.parametrize("filters", [["unknown"], ["format", "format"], ["leakage", 0]])
def test_filter_contract_rejects_unknown_or_duplicate_names(filters):
    with pytest.raises(ValueError):
        PipelineSettings(rollouts=[SECTION | {"filters": filters}])


def test_cli_guide_recipe_does_not_require_web_server(tmp_path):
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    example = (
        (root / "docs/cli.md")
        .read_text(encoding="utf-8")
        .split("```toml\n", 1)[1]
        .split("```", 1)[0]
    )
    recipe = tmp_path / "guide.toml"
    recipe.write_text(
        example
        + '[teacher]\nmodel="example"\nbase_url="http://localhost:8000/v1"\n'
        + '[judge]\nmodel="example"\nbase_url="http://localhost:8001/v1"\n'
    )
    ds = create(tmp_path / "documents", config=recipe)
    command = (
        'import sys; sys.modules["starlette"] = sys.modules["uvicorn"] = None; '
        "from vlm_curator.cli import main; sys.exit(main())"
    )
    result = subprocess.run(
        [sys.executable, "-B", "-c", command, "plan", str(ds.root), "--recipe-only"],
        text=True,
        capture_output=True,
        check=True,
    )
    plan = json.loads(result.stdout)
    assert plan["max_calls_per_sample"] == 6 and plan["training_export"]
