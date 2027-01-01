"""Best-of-N must select exactly one training row per existing scheduling unit."""

import json
from itertools import pairwise
from threading import Event

import pytest
from test_pipeline import PAIR, REVIEW, SOLUTION, manifest, records

from vlm_curator.backend import BackendError, EndpointError
from vlm_curator.compare import compare
from vlm_curator.config import Config, Endpoint, PipelineSettings, RolloutSettings
from vlm_curator.monitor.queries import events, job_detail
from vlm_curator.optimizer.trials import for_target
from vlm_curator.pipeline.runner import run
from vlm_curator.workflow import Workflow, default_workflow

JUDGE = {"kind": "judge", "prompt": "Grade the visual support.", "weight": 3}
ANSWER = {"kind": "answer"}


def config(count, *, rubrics=None, minimum=0):
    endpoint = Endpoint(model="local", base_url="http://localhost:8000")
    return Config(
        teacher=endpoint,
        judge=endpoint,
        pipeline=PipelineSettings(
            workers=1,
            rollouts=[
                RolloutSettings(
                    input="solve",
                    output="solve",
                    count=count,
                    min_score=minimum,
                    rubrics=rubrics or [ANSWER, JUDGE],
                )
            ],
        ),
    )


class Model:
    def __init__(self, scores=(), answers=()):
        self.scores = iter(scores)
        self.answers = iter(answers)
        self.calls = []
        self.generated = 0

    def generate(self, request):
        self.calls.append(request.operation)
        if request.operation == "score_rollout":
            score = next(self.scores)
            if isinstance(score, Exception):
                raise score
            return {"score": score}
        if request.role == "judge":
            return REVIEW
        self.generated += 1
        if request.operation == "caption":
            return {"text": f"The two charts differ. Example {self.generated}."}
        return SOLUTION | {
            "answer": next(self.answers, "5"),
            "explanation": f"Explanation {self.generated}.",
        }


def test_weighted_selection_exports_only_the_middle_winner(tmp_path):
    cfg = config(3)
    backend = Model([40, 96, 76])
    out = tmp_path / "out"
    manifest_path = manifest(tmp_path, PAIR)
    summary = run(cfg, manifest_path, out, backend=backend)
    assert backend.calls == ["solve", "score_rollout"] * 3 + ["judge_solution"]
    assert summary["counts"] == {"accepted": 1}
    assert summary["rollouts"] == dict(
        ranges=1, total=3, accepted=3, judge_calls=3, attempts=3, selected=1
    )
    (audit,) = records(out / "audit.jsonl")
    assert audit["rollout_ranges"][0]["selected_rollout"] == 2
    assert [r["score"] for r in audit["rollout_ranges"][0]["rollouts"]] == [55, 97, 82]
    assert "attempts" in audit and len(audit["attempts"]) == 1
    assert "Explanation 2." == audit["attempts"][0]["candidate"]["explanation"]
    (row,) = records(out / "sft.jsonl")
    assert row["messages"][-1]["content"] == "Explanation 2.\n5"
    assert not ({"scores", "rollouts", "attempts", "selected_rollout"} & row.keys())
    detail = job_detail(out, 1)
    assert detail["rollout_ranges"][0]["rollouts"] == audit["rollout_ranges"][0]["rollouts"]
    assert detail["training"]["messages"][-1] == row["messages"][-1]
    assert [e["attempt"] for e in events(out, None, 100, stage="rollout")["items"]] == [3, 2, 1]
    assert run(cfg, manifest_path, out, backend=Model(), resume=True) == summary
    assert not for_target(cfg, "solve", None).pipeline.rollouts
    assert cfg.pipeline.rollouts[0].count == 3


def test_code_only_excludes_wrong_answers_and_keeps_first_tie(tmp_path):
    cfg = config(3, rubrics=[ANSWER])
    backend = Model(answers=["7", "5", "5"])
    out = tmp_path / "out"
    run(cfg, manifest(tmp_path, PAIR), out, backend=backend)
    assert backend.calls == ["solve"] * 3 + ["judge_solution"]
    (audit,) = records(out / "audit.jsonl")
    first, second, third = audit["rollout_ranges"][0]["rollouts"]
    assert first["score"] is None and first["rejection"] == "answer_mismatch"
    assert first["scores"][0]["score"] == 0
    assert second["score"] == third["score"] == 100
    assert audit["rollout_ranges"][0]["selected_rollout"] == 2


def test_no_outer_retry_even_if_all_draws_fail_and_threshold_is_inclusive(tmp_path):
    cfg = config(2, minimum=85)
    backend = Model([80, 60])
    out = tmp_path / "out"
    run(cfg, manifest(tmp_path, PAIR), out, backend=backend)
    (audit,) = records(out / "audit.jsonl")
    assert audit["rollout_ranges"][0]["selected_rollout"] == 1
    first, second = audit["rollout_ranges"][0]["rollouts"]
    assert first["attempts"] == 1 and first["score"] == 85
    assert second["attempts"] == 1 and second["rejection"] == "below_threshold"
    assert [r["attempt"] for r in audit["attempts"]] == [1]
    wrong = Model(answers=["7", "7"])
    result = run(cfg, manifest(tmp_path, PAIR), tmp_path / "wrong", backend=wrong)
    assert result["counts"] == {"rejected": 1}
    assert wrong.calls == ["solve", "solve"]


def test_separate_datasets_have_independent_winners_on_the_same_input(tmp_path):
    cfg = config(2)
    path = manifest(tmp_path, PAIR)
    model = Model([60, 40, 70, 90])
    first = tmp_path / "sft"
    assert run(cfg, path, first, backend=model)["counts"] == {"accepted": 1}
    cfg.pipeline = PipelineSettings(
        sft=False,
        rollouts=[RolloutSettings(input="caption", output="caption", count=2, rubrics=[JUDGE])],
    )
    out = tmp_path / "caption"
    result = run(cfg, path, out, backend=model)
    assert result["counts"] == {"accepted": 1}
    a, b = [
        json.loads((folder / "audit.jsonl").read_text())["rollout_ranges"][0]
        for folder in (first, out)
    ]
    assert (a["selected_rollout"], b["selected_rollout"]) == (1, 2)
    assert [x["score"] for x in b["rollouts"]] == [70, 90]
    assert [x["index"] for x in b["rollouts"][0]["scores"]] == [1]
    (caption,) = records(out / "pretrain.jsonl")
    assert caption["text"].endswith("Example 4.")


@pytest.mark.parametrize(
    "scores,expected",
    [
        ([0, 95], "rejected"),
        ([110, 101], "failed"),
        ([BackendError("private-failure"), 100], "accepted"),
    ],
)
def test_no_unscored_fallback_or_partial_judge_response(tmp_path, scores, expected):
    cfg = config(2, minimum=100)
    out = tmp_path / "out"
    result = run(cfg, manifest(tmp_path, PAIR), out, backend=Model(scores))
    assert result["counts"] == {expected: 1}
    (audit,) = records(out / "audit.jsonl")
    assert "private-failure" not in str(audit)
    assert audit["rollout_ranges"][0]["selected_rollout"] == (2 if expected == "accepted" else None)
    assert len(records(out / "sft.jsonl")) == int(expected == "accepted")
    if expected == "rejected":
        assert result["rejection_reasons"] == {"below_threshold": 1}


def test_fatal_judge_error_discards_the_earlier_winner(tmp_path):
    cfg = config(3)
    out = tmp_path / "out"
    backend = Model([100, EndpointError("private-response")])
    with pytest.raises(BackendError, match="Rollout endpoint unavailable"):
        run(cfg, manifest(tmp_path, PAIR), out, backend=backend)
    assert backend.generated == 2 and not records(out / "sft.jsonl")
    (failed,) = records(out / "failed.jsonl")
    assert failed["rollout_ranges"][0]["selected_rollout"] is None
    assert "private-response" not in str(failed)


def test_stop_during_selection_resumes_the_whole_unfinished_job(tmp_path):
    cfg = config(3)
    stop = Event()

    class Interrupt(Model):
        def generate(self, request):
            answer = super().generate(request)
            if request.operation == "score_rollout" and self.generated == 2:
                stop.set()
            return answer

    out = tmp_path / "out"
    source = manifest(tmp_path, PAIR)
    summary = run(cfg, source, out, backend=Interrupt([100, 90]), stop=stop)
    assert summary["counts"] == {"pending": 1}
    assert not records(out / "sft.jsonl")
    next_model = Model([25, 50, 75])
    run(cfg, source, out, backend=next_model, resume=True)
    assert next_model.generated == 3
    assert job_detail(out, 1)["rollout_ranges"][0]["selected_rollout"] == 3


def test_one_rollout_retains_training_output_and_detects_rubric_change(tmp_path):
    cfg = config(1, rubrics=[ANSWER])
    old = cfg.model_copy(deep=True)
    old.pipeline.rollouts = []
    source = manifest(tmp_path, PAIR)
    run(old, source, tmp_path / "a", backend=Model())
    run(cfg, source, tmp_path / "b", backend=Model())
    assert (tmp_path / "a/sft.jsonl").read_bytes() == (tmp_path / "b/sft.jsonl").read_bytes()
    assert "rollout_ranges" not in records(tmp_path / "a/audit.jsonl")[0]
    assert compare(tmp_path / "a", tmp_path / "b")["judge_changed"]


def rewritten(cfg, order, segments):
    graph = default_workflow(cfg.pipeline).model_dump()
    for i, node in enumerate(order):
        if node.startswith("rewrite-"):
            graph["nodes"].append(
                dict(id=node, op="rewrite", x=i * 100, y=0, prompt="Edit carefully")
            )
    graph["edges"] = [
        dict(source=a, target=b) for a, b in pairwise(["loading", *order, "exporting"])
    ]
    cfg.pipeline.workflow = Workflow.model_validate(graph)
    cfg.pipeline.rollouts = segments
    return Config.model_validate(cfg.model_dump())


def test_two_ranges_fork_the_same_input_and_pass_only_the_selected_output(tmp_path):
    # Deliberately put the later range first in the settings.
    cfg = rewritten(
        config(2),
        ["solve", "rewrite-1", "check-solve", "rewrite-2", "judge_solution"],
        [
            RolloutSettings(input="rewrite-2", output="rewrite-2", count=2, rubrics=[JUDGE]),
            RolloutSettings(input="solve", output="rewrite-1", count=3, rubrics=[ANSWER, JUDGE]),
        ],
    )

    class Capture(Model):
        def __init__(self):
            super().__init__([35, 100, 75, 97, 90])
            self.prompts = []

        def generate(self, request):
            self.prompts.append(request.prompt)
            return super().generate(request)

    model = Capture()
    out = tmp_path / "out"
    report = run(cfg, manifest(tmp_path, PAIR), out, backend=model)
    assert model.calls == ["solve", "rewrite-1", "score_rollout"] * 3 + [
        "rewrite-2",
        "score_rollout",
    ] * 2 + ["judge_solution"]
    assert model.prompts[9] == model.prompts[11] and "Explanation 4." in model.prompts[9]
    assert "Explanation 7." in model.prompts[-1]
    assert report["rollouts"]["selected"] == 2
    assert report["rollouts"]["total"] == 5
    (audit,) = records(out / "audit.jsonl")
    a, b = audit["rollout_ranges"]
    assert a["selected_rollout"] == 2 and b["selected_rollout"] == 1
    assert [r["text"].splitlines()[0] for r in a["rollouts"]] == [
        f"Explanation {n}." for n in (2, 4, 6)
    ]
    assert b["rollouts"][0]["text"] == records(out / "sft.jsonl")[0]["messages"][-1]["content"]
    assert [n["id"] for n in audit["attempts"][0]["nodes"]] == [
        "solve",
        "rewrite-1",
        "check-solve",
        "rewrite-2",
        "judge_solution",
    ]
    assert len(events(out, None, 100, stage="check")["items"]) == 1


def test_range_scoring_targets_only_the_output_port_and_skips_missing_output(tmp_path):
    cfg = rewritten(
        config(2),
        ["solve", "check-solve", "rewrite-1", "judge_solution"],
        [RolloutSettings(input="solve", output="rewrite-1", count=2, rubrics=[JUDGE])],
    )
    backend = Model([92], answers=["4", "5", "5"])
    out = tmp_path / "out"
    run(cfg, manifest(tmp_path, PAIR), out, backend=backend)
    assert backend.calls == ["solve", "solve", "rewrite-1", "score_rollout", "judge_solution"]
    section = job_detail(out, 1)["rollout_ranges"][0]
    assert section["selected_rollout"] == 2
    assert section["rollouts"][0]["text"] == "" and section["rollouts"][0]["score"] is None
    assert section["rollouts"][0]["rejection"] == "answer_mismatch"
    assert section["rollouts"][1]["text"].startswith("Explanation 3.")


def test_judge_output_is_the_public_decision_and_prefix_runs_once(tmp_path):
    cfg = config(2)
    cfg.pipeline.rollouts = [
        RolloutSettings(input="judge_solution", output="judge_solution", count=2, rubrics=[JUDGE])
    ]
    backend = Model([20, 95])
    out = tmp_path / "out"
    run(cfg, manifest(tmp_path, PAIR), out, backend=backend)
    assert backend.calls == ["solve"] + ["judge_solution", "score_rollout"] * 2
    detail = job_detail(out, 1)
    section = detail["rollout_ranges"][0]
    assert section["selected_rollout"] == 2
    assert json.loads(section["rollouts"][1]["text"]) == dict(
        visual=True, logic=True, coverage=True
    )
    assert detail["training"]["messages"][-1]["content"].startswith("Explanation 1.")
