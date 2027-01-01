"""Exercise the two-step pipeline optimizer with deterministic model replies."""

import json
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import pytest

from vlm_curator.cli import main
from vlm_curator.config import RolloutSettings
from vlm_curator.datasets import create
from vlm_curator.optimizer.pipeline_edits import rewire
from vlm_curator.optimizer.rsi import PipelineError, PipelineExperiment
from vlm_curator.optimizer.trials import Rubric
from vlm_curator.pipeline import runner
from vlm_curator.pipeline.manifest import digest
from vlm_curator.recipes.versions import Registry

CONFIG = Path(__file__).resolve().parents[1] / "configs/local.toml"
LESSON = "Move the correction earlier to reach missed images."


def write_rows(ds, split, count):
    with ds.manifest(split).open("w", encoding="utf-8") as stream:
        for i in range(count):
            key = f"PRIVATE_{split}_{i}"
            row = dict(
                sample_id=key,
                source_id=f"PRIVATE_SOURCE_{key}",
                split=split,
                images=[f"https://example.invalid/{split}/{i}.png"],
                question=f"PRIVATE_QUESTION_{key}: What color is the flower?",
                gold_answer="marigold",
                hints=["PRIVATE_HINT"],
            )
            print(json.dumps(row), file=stream)


@pytest.fixture
def dataset(tmp_path):
    ds = create(tmp_path / "flowers", config=CONFIG)
    for split, count in (("dev", 6), ("holdout", 3), ("train", 1)):
        write_rows(ds, split, count)
    return ds


class Script:
    def __init__(self, *, transfer=True, first="after_check", second="before_check"):
        self.transfer = transfer
        self.actions = iter([first, second])
        self.requests = []

    def generate(self, request):
        self.requests.append(request)
        op = request.operation
        if op.startswith("rsi_"):
            assert not request.images
            for sentinel in ("PRIVATE_", "example.invalid", "marigold", "violet"):
                assert sentinel not in request.prompt
            if op == "rsi_reflect":
                return dict(prefer="before_check", reason=LESSON)
            assert op == "rsi_propose"
            action = next(self.actions)
            instruction = "Compare the petal colors." if action == "guidance" else ""
            return dict(action=action, reason="Verify flower colors.", instruction=instruction)
        image = request.images[0]
        assert "/train/" not in image
        if op in ("judge_solution", "judge_caption"):
            return dict(
                visual=True,
                logic=True,
                coverage=True,
                standalone=True,
                reason="PRIVATE_JUDGE",
                source_mention="",
                rubric=dict.fromkeys(Rubric.model_fields, 4),
            )
        assert op in ("solve", "rewrite-1")
        # A third of drafts need a correction, which a late rewrite cannot reach.
        difficult = int(Path(image).stem) % 3 == 0
        wrong = difficult and (op == "solve" or ("/holdout/" in image and not self.transfer))
        color = "violet" if wrong else "marigold"
        return dict(
            answerable=True,
            evidence=[dict(image_index=1, fact=f"PRIVATE_EVIDENCE {color}")],
            explanation=f"PRIVATE_EXPLANATION {color} petals.",
            answer=color,
        )


def test_paired_trials_reflect_then_validate_without_activation(dataset):
    client = Script()
    reg = Registry(dataset)
    draft, prompts = reg.load()
    draft.pipeline.workers = 2
    exp = PipelineExperiment(dataset, recipe=(draft, prompts), max_calls=66)
    plan = exp.execute("better", plan_only=True, backend=client)
    assert (plan["learn"], plan["test"], plan["full_search_max_calls"]) == (6, 3, 66)
    assert not client.requests and not list(dataset.experiments.iterdir())

    result = exp.execute("better", backend=client)
    assert result["outcome"] == "validated" and result["version"] == "better"
    base, late, early = result["trials"]
    assert [trial["accepted"] for trial in (base, late, early)] == [4, 4, 6]
    assert [trial["calls"] for trial in (base, late, early)] == [10, 14, 18]
    assert late["action"] == "after_check" and late["unresolved"] == 2
    assert early["action"] == "before_check" and early["fixed"] == 2
    assert early["regressed"] == early["unresolved"] == 0
    assert result["rule"]["prefer"] == "before_check"
    assert late["failures_reaching_rewrite"] == 0 and early["failures_reaching_rewrite"] == 2
    assert result["rule"]["when"] == "target_blocked_before_rewrite"
    assert result["rule"]["reason"] == LESSON
    agent = [r for r in client.requests if r.operation.startswith("rsi_")]
    assert [r.operation for r in agent] == ["rsi_propose", "rsi_reflect", "rsi_propose"]
    assert result["rule"]["when"] in agent[-1].prompt
    assert LESSON in agent[-1].prompt
    assert all("/holdout/" not in str(r.images) for r in client.requests[:-14])
    assert all("/holdout/" in str(r.images) for r in client.requests[-14:])
    assert result["calls_used"] == len(client.requests) == 59
    assert result["test"]["fixed"] == 1 and result["test"]["total"] == 3

    assert reg.list() == {"active": "base", "versions": ["base", "better"]}
    winner, saved = reg.load("better")
    assert winner.pipeline.workers == 2
    assert winner.judge == draft.judge and saved.templates == prompts.templates
    path = winner.pipeline.workflow.paths()["solve"]
    assert [n.op for n in path] == ["solve", "rewrite", "check-solve", "judge_solution"]
    assert draft.pipeline.workflow is None and reg.load()[0].pipeline.workflow is None


@pytest.mark.parametrize(
    ("second", "outcome", "test_calls"),
    [("stop", "no_dev_gain", 0), ("before_check", "no_holdout_gain", 13)],
)
def test_no_promotion_on_tied_dev_or_test(dataset, second, outcome, test_calls):
    client = Script(transfer=False, second=second)
    result = PipelineExperiment(dataset).execute("tie", backend=client)
    assert result["outcome"] == outcome and not result["version"]
    assert sum("/holdout/" in str(r.images) for r in client.requests) == test_calls
    assert Registry(dataset).list() == {"active": "base", "versions": ["base"]}


@pytest.mark.parametrize("options", [{"learn": 7}, {"test": 4}, {"max_calls": 1}])
def test_preflight_rejects_shortfalls_before_any_calls(dataset, options):
    client = Script()
    with pytest.raises(PipelineError):
        PipelineExperiment(dataset, **options).execute("short", backend=client)
    assert not client.requests and not list(dataset.experiments.iterdir())


def test_sample_same_sources_for_every_candidate_and_seed(dataset):
    write_rows(dataset, "dev", 15)
    write_rows(dataset, "holdout", 9)

    def run(name):
        client = Script()
        PipelineExperiment(dataset, learn=12, test=7, seed=17).execute(name, backend=client)
        seen = Counter(r.images[0] for r in client.requests if r.operation == "solve")
        assert Counter(seen.values()) == {3: 12, 2: 7}
        return seen

    first = run("first")
    dev = dataset.manifest("dev")
    dev.write_text("\ufeff\n" + "\n".join(reversed(dev.read_text().splitlines())) + "\n")
    assert first == run("again")
    selected = json.loads((dataset.experiments / "again/samples.json").read_text())
    # Preserve the original seeded order even for a shuffled manifest with a BOM.
    ids = [f"PRIVATE_dev_{i}" for i in range(15)]
    assert selected["dev"] == sorted(ids, key=lambda key: digest([17, "dev", key]))[:12]


def test_only_distinct_eligible_sources_count_towards_learn(dataset):
    file = dataset.manifest("dev")
    rows = [json.loads(line) for line in file.read_text().splitlines()]
    rows[1]["source_id"] = rows[0]["source_id"]
    rows[2]["answer_only"] = True
    file.write_text("".join(json.dumps(row) + "\n" for row in rows))
    client = Script()
    with pytest.raises(PipelineError):
        PipelineExperiment(dataset, learn=5).execute("invalid", backend=client)
    assert not client.requests


def test_guidance_can_win_without_any_graph_change(dataset):
    class Advice(Script):
        def generate(self, request):
            response = super().generate(request)
            if request.operation == "solve" and "Compare the petal colors." in request.prompt:
                response["answer"] = "marigold"
            if request.operation == "rsi_reflect":
                response["prefer"] = "stop"
            return response

    backend = Advice(first="guidance")
    result = PipelineExperiment(dataset).execute("advice", backend=backend)
    assert result["version"] == "advice"
    assert result["decision"]["action"] == "guidance"
    assert not result["test"]["structure_changed"]
    assert [t["placement"] for t in result["trials"]] == ["off", "off"]
    assert not any(r.operation in {"retry-solve", "rewrite-1"} for r in backend.requests)
    first = next(r for r in backend.requests if r.operation == "rsi_propose")
    context = json.loads(first.prompt.splitlines()[-1])
    assert set(context["allowed"]) == {
        "guidance",
        "stop",
        "before_check",
        "after_check",
        "normalize",
        "retry",
    }
    assert set(context["options"]) == set(context["allowed"])
    assert "first probe tests a structural edit" not in first.prompt.lower()


@pytest.mark.parametrize("audit", [False, True])
def test_first_decision_may_keep_baseline_without_fabricating_a_trial(dataset, audit):
    backend = Script(first="stop")
    result = PipelineExperiment(dataset, audit_finalist=audit).execute("keep", backend=backend)
    assert result["outcome"] == "unchanged"
    assert result["candidate"] is result["version"] is None
    assert result["decision"]["action"] == "stop" and len(result["trials"]) == 1
    assert "test" not in result and "rule" not in result
    assert [r.operation for r in backend.requests if not r.images] == ["rsi_propose"]
    assert ("baseline_test" in result) == audit
    assert Registry(dataset).list()["versions"] == ["base"]


def test_agent_may_override_recommendation_and_still_choose_guidance(dataset):
    result = PipelineExperiment(dataset).execute("override", backend=Script(second="guidance"))
    assert result["rule"]["prefer"] == "before_check"
    assert result["trials"][-1]["action"] == "guidance"
    assert result["trials"][-1]["placement"] == "off"


def test_unavailable_remove_is_still_rejected(dataset):
    with pytest.raises(PipelineError):
        PipelineExperiment(dataset).execute("bad", backend=Script(first="remove"))


def test_track_regressions_and_fixes_separately(dataset):
    class Damaged(Script):
        def generate(self, request):
            response = super().generate(request)
            if request.operation == "rewrite-1" and request.images[0].endswith("/dev/1.png"):
                response["answer"] = "violet"
            return response

    report = PipelineExperiment(dataset).execute("mixed", backend=Damaged())
    _, late, early = report["trials"]
    assert report["rule"]["when"] == "regression"
    assert (late["fixed"], late["regressed"], late["unresolved"]) == (0, 1, 2)
    assert (early["fixed"], early["regressed"], early["unresolved"]) == (2, 1, 0)


def test_audit_cannot_rescue_a_candidate_with_no_dev_gain(dataset):
    class TestOnlyGain(Script):
        def generate(self, request):
            response = super().generate(request)
            if request.operation == "rsi_reflect":
                response["prefer"] = "stop"
            if request.operation == "rewrite-1" and "/dev/" in request.images[0]:
                if int(Path(request.images[0]).stem) % 3 == 0:
                    response["answer"] = "violet"
            return response

    result = PipelineExperiment(dataset, audit_finalist=True).execute(
        "audit", backend=TestOnlyGain(first="before_check")
    )
    assert result["outcome"] == "no_dev_gain" and result["audit_only"]
    assert result["candidate_holdout"] > result["baseline_holdout"]
    assert not result["version"] and Registry(dataset).list()["versions"] == ["base"]


def test_cross_split_source_leak_is_checked_before_subsampling(dataset):
    holdout = dataset.manifest("holdout")
    rows = [json.loads(line) for line in holdout.read_text().splitlines()]
    rows[0]["source_id"] = json.loads(dataset.manifest("train").read_text())["source_id"]
    holdout.write_text("".join(json.dumps(row) + "\n" for row in rows))
    client = Script()
    with pytest.raises(ValueError):
        PipelineExperiment(dataset, learn=1, test=1).execute("overlap", backend=client)
    assert not client.requests


def test_draft_rollouts_are_never_silently_dropped(dataset):
    config, prompts = Registry(dataset).load()
    config.pipeline.rollouts = [
        RolloutSettings(input="solve", output="solve", count=2, rubrics=[dict(kind="answer")])
    ]
    with pytest.raises(PipelineError):
        PipelineExperiment(dataset, recipe=(config, prompts)).execute("repeat", plan_only=True)


def test_reference_caption_keeps_condition_review_and_accounts_for_it(tmp_path):
    ds = create(tmp_path / "captions", kind="caption")
    for split, count in (("dev", 6), ("holdout", 3)):
        with ds.manifest(split).open("w") as stream:
            for i in range(count):
                row = dict(
                    sample_id=f"{split}-{i}",
                    images=[f"https://example.invalid/{split}/{i}.png"],
                    caption_conditions=[dict(fact="PRIVATE_COLOR 꽃잎은 노란색이다.")],
                )
                print(json.dumps(row), file=stream)

    class Captions(Script):
        def generate(self, request):
            op = request.operation
            assert ("PRIVATE_COLOR" in request.prompt) == (op in ("caption", "judge_conditions"))
            if op not in ("caption", "rewrite-1", "judge_conditions"):
                return super().generate(request)
            self.requests.append(request)
            if op == "judge_conditions":
                covered = "yellow" in request.prompt
                check = dict(
                    condition_id=1,
                    visible=True,
                    covered=covered,
                    position_matches=True,
                    quote="yellow" if covered else "",
                )
                return dict(checks=[check], reason="PRIVATE_CHECK")
            # Only the condition review catches a missing color in an otherwise valid draft.
            if op == "caption" and int(Path(request.images[0]).stem) % 3 == 0:
                return dict(text="A flower.")
            return dict(text="A yellow flower.")

    client = Captions()
    exp = PipelineExperiment(ds, max_calls=90)
    plan = exp.execute(plan_only=True, backend=client)
    assert plan["target"] == "caption" and plan["full_search_max_calls"] == 90
    result = exp.execute("colors", backend=client)
    assert result["calls_used"] == len(client.requests) == 90
    assert sum(r.operation == "judge_conditions" for r in client.requests) == 24
    assert [trial["accepted"] for trial in result["trials"]] == [4, 6, 6]
    assert result["test"]["fixed"] == 1 and result["version"] == "colors"
    winner, _ = Registry(ds).load("colors")
    path = winner.pipeline.workflow.paths()["caption"]
    assert [n.op for n in path] == [
        "caption",
        "check-caption",
        "rewrite",
        "judge_caption",
        "judge_conditions",
    ]


def test_cli_rsi_plan_only(dataset, capsys, monkeypatch):
    monkeypatch.setattr(
        "vlm_curator.optimizer.rsi.open_backend", lambda _: pytest.fail("inference")
    )
    args = ["rsi", str(dataset.root), "--learn", "4", "--test", "2", "--plan"]
    assert main(args) == 0
    plan = json.loads(capsys.readouterr().out)
    assert (plan["learn"], plan["test"], plan["full_search_max_calls"]) == (4, 2, 45)
    assert not list(dataset.experiments.iterdir())


def test_remove_and_reinsert_existing_node_preserves_draft(dataset):
    class Reinsert(Script):
        def generate(self, request):
            response = super().generate(request)
            if request.operation == "rewrite-1":
                assert "Verify the number of petals" in request.prompt
                # Make the original late rewrite harmful, so the removal becomes the parent.
                if not any(r.operation == "rsi_propose" for r in self.requests):
                    response["answer"] = "violet"
            return response

    cfg, prompts = Registry(dataset).load()
    cfg = rewire(cfg, "solve", "after_check")
    node = cfg.pipeline.workflow.paths()["solve"][2]
    node.prompt = "Verify the number of petals."
    trace = PipelineExperiment(dataset, recipe=(cfg, prompts)).execute(
        "reinsert", backend=Reinsert(first="remove")
    )
    assert [t["placement"] for t in trace["trials"]] == ["after_check", "off", "before_check"]
    assert [t["accepted"] for t in trace["trials"]] == [0, 4, 6]
    registry = Registry(dataset)
    saved, _ = registry.load("reinsert")
    assert saved.pipeline.workflow.paths()["solve"][1].prompt == node.prompt
    assert registry.metadata("reinsert")["calls_used"] == trace["calls_used"]


@pytest.mark.parametrize("action", ["normalize", "retry"])
def test_real_node_selection_with_public_defects_and_frozen_gates(dataset, action, monkeypatch):
    for split in ("dev", "holdout"):
        path = dataset.manifest(split)
        rows = [json.loads(r) for r in path.read_text().splitlines()]
        for row in rows:
            row.update(question="How many petals? Number only.", gold_answer="45")
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))

    class Count(Script):
        def generate(self, request):
            if request.operation == "retry-solve":
                self.requests.append(request)
                return dict(
                    answerable=True,
                    evidence=[dict(image_index=1, fact="petals")],
                    explanation="counted",
                    answer="45",
                )
            response = super().generate(request)
            if request.operation == "solve":
                response["answer"] = "$45" if int(Path(request.images[0]).stem) % 3 == 0 else "45"
            if request.operation == "rsi_reflect":
                response["prefer"] = "stop"
            return response

    backend = Count(first=action)
    # The initial path omits retry-solve, but an edit can insert it during the experiment.
    with dataset.config_path.open("a") as stream:
        stream.write(
            '\n[pipeline.node_models.retry-solve]\nmodel="repair-vlm"\ntemperature=0\nmax_tokens=300\n'
        )
    routed = []

    @contextmanager
    def provider(config):
        class Client:
            def generate(self, request):
                if request.operation == "retry-solve":
                    routed.append(config.teacher.model)
                return backend.generate(request)

        yield Client()

    monkeypatch.setattr(runner, "_provider", provider)
    result = PipelineExperiment(dataset).execute(action)
    base, new = result["trials"]
    assert base["public_defects"] == {"numeric_format": 2}
    assert (new["reached"], new["applied"], new["accepted"]) == (6, 2, 6)
    assert result["test"]["applied"] == 1 and result["version"] == action
    assert routed == (["repair-vlm"] * 3 if action == "retry" else [])
    reg = Registry(dataset)
    cfg, saved = reg.load(action)
    op = {"normalize": "normalize-answer", "retry": "retry-solve"}[action]
    assert [n.op for n in cfg.pipeline.workflow.paths()["solve"]] == [
        "solve",
        op,
        "check-solve",
        "judge_solution",
    ]
    assert reg.load()[1].templates == saved.templates
    plan = PipelineExperiment(dataset, version=action).execute(plan_only=True)
    assert plan["full_search_max_calls"] == (66 if action == "normalize" else 75)
    assert "remove" in plan["initial_actions"] and action not in plan["initial_actions"]


def test_untriggered_node_cannot_claim_sampling_gains(dataset):
    class Lucky(Script):
        def generate(self, request):
            response = super().generate(request)
            if request.operation == "rsi_reflect":
                response["prefer"] = "stop"
            if request.operation == "solve" and any(
                r.operation == "rsi_propose" for r in self.requests
            ):
                response["answer"] = "marigold"
            return response

    result = PipelineExperiment(dataset).execute("noise", backend=Lucky(first="normalize"))
    trial = result["trials"][-1]
    assert trial["accepted"] == 6 and trial["applied"] == 0 and trial["reached"] == 6
    assert result["outcome"] == "no_dev_gain" and result["version"] is None


def test_pruning_redundant_stage_requires_same_cases_and_lower_calls(dataset):
    cfg, prompts = Registry(dataset).load()
    cfg = rewire(cfg, "solve", "after_check")
    backend = Script(first="remove", second="stop")
    result = PipelineExperiment(dataset, recipe=(cfg, prompts)).execute("lean", backend=backend)
    assert result["version"] == "lean" and result["rule"]["when"] == "cost_gain"
    assert result["baseline_holdout"] == result["candidate_holdout"]
    assert result["baseline_test"]["calls"] > result["test"]["calls"]
    assert [t["placement"] for t in result["trials"]] == ["after_check", "off"]
