"""Complete development and holdout experiments through the regular pipeline."""

import json
from contextlib import nullcontext

import pytest

from vlm_curator.backend import BackendError
from vlm_curator.cli import main
from vlm_curator.datasets import create
from vlm_curator.optimizer.engine import Experiment, SearchSettings
from vlm_curator.optimizer.registry import Registry
from vlm_curator.optimizer.trials import Rubric
from vlm_curator.workflow import Workflow, default_workflow

IDEAS = [
    "Count only distinct visible shapes.",
    "Verify positions before counting shapes.",
    "Separate objects by their outlines.",
    "Compare outlines and positions before counting distinct shapes.",
]
SMALL = SearchSettings(population=1, generations=1, max_calls=9)


def read(path):
    return json.loads(path.read_text())


def test_workflow_optimizer_keeps_dataset_path_and_budgets_custom_calls(tmp_path):
    ds = workspace(tmp_path)
    reg = Registry(ds)
    config, prompts = reg.load()
    graph = default_workflow(config.pipeline).model_dump()
    graph["nodes"].append(dict(id="review-1", op="review", x=0, y=0, prompt="Count objects."))
    for edge in graph["edges"]:
        if edge["source"] == "solve":
            edge["target"] = "review-1"
    graph["edges"].append(dict(source="review-1", target="check-solve"))
    config.pipeline.workflow = Workflow.model_validate(graph)
    reg.publish("custom", prompts, {"source": "manual"}, config=config)
    exp = Experiment(ds, "solve", SMALL, version="custom")
    assert list(exp.config.pipeline.workflow.paths()) == ["solve"]
    assert exp.snapshot_config.pipeline.workflow == exp.config.pipeline.workflow
    plan = exp.execute(plan_only=True)
    assert plan["minimum_calls"] == 4 * 3 + 1
    assert plan["affordable_candidates"] == 0
    graph["nodes"] = [n for n in graph["nodes"] if n["id"] != "judge_solution"]
    graph["edges"] = [e for e in graph["edges"] if e["source"] != "judge_solution"]
    for edge in graph["edges"]:
        if edge["target"] == "judge_solution":
            edge["target"] = "exporting"
    config.pipeline.workflow = Workflow.model_validate(graph)
    reg.publish("no-score", prompts, {"source": "manual"}, config=config)
    with pytest.raises(ValueError, match="judge_solution"):
        Experiment(ds, "solve", SMALL, version="no-score")


def workspace(tmp_path, kind="sft"):
    ds = create(tmp_path / "도형", kind=kind)
    for split in ("train", "dev", "holdout"):
        row = dict(
            sample_id=split,
            images=[f"https://example.org/{split}.png"],
            question=f"Count the circles in {split}.",
            gold_answer="2",
            hints=["SECRET_HINT"],
            caption_conditions=[dict(fact="PRIVATE_CAPTION_CONDITION")],
        )
        ds.manifest(split).write_text(json.dumps(row) + "\n")
    return ds


class Script:
    def __init__(self, ideas=IDEAS, *, holdout=4, tied=False):
        self.requests = []
        self.ideas = iter(ideas)
        self.holdout = holdout
        self.tied = tied

    def generate(self, req):
        self.requests.append(req)
        if req.operation == "propose":
            assert not req.images
            assert all(
                s not in req.prompt
                for s in ("SECRET", "PRIVATE", "Count the circles", "holdout.png")
            )
            assert "judge_failures" in req.prompt
            return {"instruction": next(self.ideas)}
        if req.role == "teacher":
            better = any(s in req.prompt for s in IDEAS)
            text = "그림에 원 두 개가 보인다." if better else "원 두 개가 있다."
            if req.operation == "caption":
                return dict(text=text)
            return dict(
                answerable=True,
                evidence=[dict(image_index=1, fact="원 두 개")],
                explanation=text,
                answer="2",
            )
        assert all(s not in req.prompt for s in (*IDEAS, "SECRET_HINT"))
        if req.operation == "judge_conditions":
            return dict(
                checks=[
                    dict(
                        condition_id=1,
                        visible=True,
                        covered=True,
                        position_matches=True,
                        quote="원 두 개",
                    )
                ],
                reason="correct",
            )
        assert "PRIVATE_CAPTION_CONDITION" not in req.prompt
        result = dict(
            visual=True,
            logic=True,
            coverage=True,
            standalone=True,
            source_mention="",
            reason="SECRET_REASON",
        )
        if "rubric" in req.schema.model_fields:
            score = 2
            if "보인다" in req.prompt and not self.tied:
                score = self.holdout if "holdout.png" in req.images[0] else 4
            result["rubric"] = dict.fromkeys(Rubric.model_fields, score)
        return result


def test_two_generations_fixed_judge_registration_and_rollback(tmp_path):
    ds = workspace(tmp_path)
    settings = SearchSettings(generations=2, population=2, max_calls=18)
    exp = Experiment(ds, "solve", settings)
    plan = exp.execute(plan_only=True)
    assert not list(ds.experiments.iterdir())
    assert plan["full_search_max_calls"] == 18
    backend = Script()
    report = exp.execute("v1", backend=backend)
    assert report["calls_used"] == len(backend.requests) == 18
    assert report["version"] == "v1"
    assert report["baseline_dev"] == report["baseline_holdout"] == 0.5
    assert report["candidate_dev"] == report["candidate_holdout"] == 1
    directory = ds.experiments / "v1"
    assert read(directory / "calls.json")["by_operation"] == {
        "propose": 4,
        "solve": 7,
        "judge_solution": 7,
    }
    trials = [json.loads(line) for line in (directory / "history.jsonl").read_text().splitlines()]
    assert [t["strategy"] for t in trials[1:]] == [
        "reflection",
        "mutation",
        "reflection",
        "crossover",
    ]
    assert len(trials[-1]["parents"]) == 2
    assert not any("train.png" in str(req.images) for req in backend.requests)
    assert all("holdout.png" in str(req.images) for req in backend.requests[-4:])
    assert all("holdout.png" not in str(req.images) for req in backend.requests[:-4])
    assert read(directory / "dev/baseline/sft.jsonl")["split"] == "dev"
    assert read(directory / "holdout/finalist/sft.jsonl")["split"] == "holdout"
    reg = Registry(ds)
    assert reg.active == "base" and reg.list()["versions"] == ["base", "v1"]
    before = reg.load()[1].templates
    reg.activate("v1")
    winner = reg.load()[1]
    assert {k: v for k, v in winner.templates.items() if k != "guidance"} == before
    assert winner.guidance == {"solve": {"*": IDEAS[0]}}
    with pytest.raises(ValueError, match="already exists"):
        exp.execute("v1", backend=Script())
    reg.activate("base")
    assert reg.load()[1].templates == before
    (reg.versions / "v1" / "judge_solution.txt").write_text("Changed $question $candidate")
    with pytest.raises(ValueError, match="snapshot"):
        reg.activate("v1")
    assert reg.active == "base"


@pytest.mark.parametrize(
    "kind, target, other, cost",
    [("sft", "solve", "caption", 9), ("caption", "caption", "solve", 13)],
)
def test_profile_and_operation_isolation_across_versions(tmp_path, kind, target, other, cost):
    ds = workspace(tmp_path, kind=kind)
    with ds.config_path.open("a") as stream:
        stream.write(
            '\n[[pipeline.profiles]]\nname="brief"\nlanguage="ko"\n'
            '[[pipeline.profiles]]\nname="detailed"\nlanguage="ko"\n'
        )
    reg = Registry(ds)
    budget = SearchSettings(population=1, generations=1, max_calls=cost)
    with pytest.raises(ValueError, match="disabled"):
        Experiment(ds, other, budget)
    Experiment(ds, target, budget, profile="brief").execute("first", backend=Script())
    reg.activate("first")
    exp = Experiment(ds, target, budget, profile="detailed")
    report = exp.execute("second", backend=Script([IDEAS[1]]))
    assert report["calls_used"] == cost
    assert report["parent"] == "first" and reg.active == "first"
    config, prompts = reg.load("second")
    short, long = config.pipeline.profiles
    for op, profile, expected in [
        (target, short, IDEAS[0]),
        (target, long, IDEAS[1]),
        (other, short, None),
        (other, long, None),
    ]:
        rendered = prompts.render(
            op,
            profile=profile,
            image_count=1,
            attempt=1,
            reference="X",
            question="Q",
            conditions="C",
            requires_both=False,
            kind="sft" if op == "solve" else "dense",
        )
        assert [s for s in IDEAS if s in rendered] == ([expected] if expected else [])


@pytest.mark.parametrize(
    ("tied", "holdout", "outcome", "calls"),
    [
        (True, 4, "no_dev_gain", 5),
        (False, 2, "no_holdout_gain", 9),
        (False, 1, "no_holdout_gain", 9),
    ],
)
def test_no_version_for_tie_or_regression(tmp_path, tied, holdout, outcome, calls):
    ds = workspace(tmp_path)
    backend = Script(tied=tied, holdout=holdout)
    exp = Experiment(ds, "solve", SearchSettings(max_calls=9))
    report = exp.execute("v1", backend=backend)
    assert report["calls_used"] == calls and report["outcome"] == outcome
    assert Registry(ds).list() == {"active": "base", "versions": ["base"]}
    assert (ds.experiments / "v1/holdout").exists() is not tied


def test_preflight_and_failure_do_not_promote_partial_results(tmp_path):
    ds = workspace(tmp_path)
    backend = Script()
    with pytest.raises(ValueError, match="at least 9"):
        Experiment(ds, "solve", SearchSettings(max_calls=8)).execute("v1", backend=backend)
    with pytest.raises(ValueError, match="disabled"):
        Experiment(create(tmp_path / "caps", kind="caption"), "solve", SMALL)
    with pytest.raises(ValueError, match="Unknown profile"):
        Experiment(ds, "solve", SMALL, profile="bad")
    with pytest.raises(ValueError, match="single name"):
        Experiment(ds, "solve", SMALL).execute("../escape", backend=backend)
    assert not backend.requests

    class Failed:
        def generate(self, request):
            raise BackendError("offline")

    with pytest.raises(BackendError):
        Experiment(ds, "solve", SMALL).execute("failed", backend=Failed())
    assert read(ds.experiments / "failed/calls.json")["used"] == 1
    assert Registry(ds).list()["versions"] == ["base"]


def test_bad_proposals_skipped_no_holdout_feedback(tmp_path):
    ds = workspace(tmp_path)
    backend = Script(["$question", IDEAS[0], IDEAS[0]], tied=True)
    result = Experiment(ds, "solve", SearchSettings(population=3, generations=1)).execute(
        "a", backend=backend
    )
    assert result["calls_used"] == 7 and not result["version"]
    logs = (ds.experiments / "a/history.jsonl").read_text()
    assert "invalid_proposal" in logs and "duplicate" in logs and "$question" not in logs


def test_cli_dataset_lifecycle(tmp_path, capsys, monkeypatch):
    ds = workspace(tmp_path, kind="sft")
    path = str(ds.root)

    def cli(*args):
        assert main(list(args)) == 0
        return json.loads(capsys.readouterr().out)

    assert cli("dataset", "list", str(tmp_path))["datasets"][0]["kind"] == "sft"
    assert cli("dataset", "check", path)["rows"] == {"dev": 1, "train": 1, "holdout": 1}
    flags = ["optimize", path, "--target", "solve", "--max-calls", "9"]
    assert cli(*flags, "--plan")["affordable_candidates"] == 1
    monkeypatch.setattr(
        "vlm_curator.optimizer.engine.open_backend", lambda _: nullcontext(Script())
    )
    assert cli(*flags, "--name", "v1")["version"] == "v1"
    assert cli("dataset", "activate", path, "v1")["active"] == "v1"
    backend = Script()
    monkeypatch.setattr("vlm_curator.pipeline.runner.open_backend", lambda _: nullcontext(backend))
    cmd = ["dataset", "run", path, "--name", "prod"]
    assert cli(*cmd)["counts"] == {"accepted": 1}
    overview = cli("dataset", "status", path)
    assert overview["active"] == overview["runs"]["prod"]["version"] == "v1"
    assert overview["experiments"]["v1"]["outcome"] == "validated"
    assert IDEAS[0] in backend.requests[0].prompt
    assert all("train.png" in str(r.images) for r in backend.requests)
    assert cli(*cmd, "--resume")["counts"] == {"accepted": 1}
    assert len(backend.requests) == 2
    assert cli("dataset", "activate", path, "base")["active"] == "base"
    assert main([*cmd, "--resume"]) == 2
    assert "recipe changed" in capsys.readouterr().err
    dest = tmp_path / "other"
    cli("dataset", "init", str(dest), "--kind", "caption")
    assert cli("dataset", "versions", str(dest)) == {"active": "base", "versions": ["base"]}


def test_repeats_and_reserved_holdout_budget(tmp_path):
    ds = workspace(tmp_path)
    settings = SearchSettings(population=3, generations=2, repeats=2, max_calls=17)
    exp = Experiment(ds, "solve", settings)
    plan = exp.execute(plan_only=True)
    assert plan["minimum_calls"] == 17 and plan["affordable_candidates"] == 1
    report = exp.execute("repeated", backend=Script())
    assert report["calls_used"] == 17 and report["version"] == "repeated"
    root = ds.experiments / "repeated"
    assert read(root / "holdout/metrics.json")["finalist"]["repeat_scores"] == [1, 1]
    assert (root / "dev/baseline/repeat-002/summary.json").is_file()


def test_checked_workspace_handles_conflicting_labels_and_profiles(tmp_path):
    ds = workspace(tmp_path)
    train = ds.manifest("train")
    train.write_text(json.dumps({**read(train), "split": "holdout"}))
    with pytest.raises(ValueError, match="non-training"):
        ds.check_splits()
    train.write_text("")
    with ds.config_path.open("a") as stream:
        stream.write('\n[[pipeline.profiles]]\nname="brief"\nlanguage="ko"\n')
    Experiment(ds, "solve", SMALL, profile="brief").execute("v1", backend=Script())
    registry = Registry(ds)
    # Before format 2 the optimizer saved prompts alone. Such versions still
    # require the corresponding profile definitions in pipeline.toml.
    legacy = registry.versions / "prompt-only"
    registry.load("v1")[1].save(legacy, source=True)
    (legacy / "version.json").write_text(
        json.dumps({"prompt_sha256": registry.metadata("v1")["prompt_sha256"]})
    )
    ds.config_path.write_text(ds.config_path.read_text().replace('"brief"', '"compact"'))
    with pytest.raises(ValueError, match="missing profile"):
        registry.activate("prompt-only")
    registry.activate("v1")
    config, prompts = registry.load()
    assert [p.name for p in config.pipeline.profiles] == ["brief"]
    assert prompts.guidance == {"solve": {"brief": IDEAS[0]}}
    assert registry.load("base")[0].pipeline.profiles[0].name == "compact"


def test_stop_before_any_model_request_when_split_has_no_relevant_task(tmp_path):
    ds = workspace(tmp_path)
    dev = ds.manifest("dev")
    dev.write_text(json.dumps({**read(dev), "answer_only": True}))
    backend = Script()
    with pytest.raises(ValueError, match="dev: No jobs"):
        Experiment(ds, "solve", SMALL).execute("bad", backend=backend)
    assert not backend.requests
