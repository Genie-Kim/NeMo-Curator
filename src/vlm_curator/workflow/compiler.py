"""Compile one linear recipe to ordered blocks shared across all samples."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from pydantic_core import PydanticCustomError

from ..rubrics.registry import RUBRICS
from .registry import DEFAULT_FILTERS, NODES
from .schema import WorkflowNode, resolve_workflow

if TYPE_CHECKING:
    from ..config import PipelineSettings, RolloutSettings


@dataclass(frozen=True)
class Block:
    nodes: tuple[WorkflowNode, ...]
    rollout: RolloutSettings | None = None

    @property
    def max_calls(self) -> int:
        calls = sum(NODES[n.op].role is not None for n in self.nodes)
        if self.rollout:
            judges = sum(RUBRICS[r.kind].calls_model for r in self.rollout.rubrics)
            return self.rollout.count * (calls + judges)
        return calls

    def describe(self) -> dict:
        row = {"nodes": [n.id for n in self.nodes], "max_calls": self.max_calls}
        if spec := self.rollout:
            row.update(
                input=spec.input,
                output=spec.output,
                count=spec.count,
                filters=DEFAULT_FILTERS if spec.filters is None else spec.filters,
                min_score=spec.min_score,
                rubrics=[r.kind for r in spec.rubrics],
            )
        return row


@dataclass(frozen=True)
class ExecutionPlan:
    task: str
    mode: str
    path: tuple[WorkflowNode, ...]
    blocks: tuple[Block, ...]
    required_reviews: tuple[str, ...]
    missing_reviews: tuple[str, ...]

    @property
    def max_calls(self) -> int:
        return sum(block.max_calls for block in self.blocks)

    def require_valid(self) -> None:
        if self.mode == "production" and self.missing_reviews:
            raise ValueError(
                f"Production needs {', '.join(self.missing_reviews)} after the last generation "
                "or rewrite. For audit-only runs set quality_mode='experiment'."
            )

    def describe(self) -> dict:
        return {
            "task": self.task,
            "quality_mode": self.mode,
            "training_export": self.mode == "production" and not self.missing_reviews,
            "required_reviews": self.required_reviews,
            "missing_reviews": self.missing_reviews,
            "max_calls_per_sample": self.max_calls,
            "blocks": [b.describe() for b in self.blocks],
        }


def compile_plan(settings: PipelineSettings, *, scored: bool = False) -> ExecutionPlan:
    """Graph validation is independent of the run policy, so drafts stay debuggable."""
    ((task, path),) = resolve_workflow(settings).paths().items()
    ports = {node.id: i for i, node in enumerate(path)}
    segments = []
    for spec in settings.rollouts:
        start, end = ports.get(spec.input), ports.get(spec.output)
        if start is None or end is None or start > end:
            raise PydanticCustomError(
                "rollout_path", "Rollout endpoints must be ordered nodes on one active path"
            )
        segments.append((start, end, spec))

    blocks = []
    cursor = 0
    for start, end, spec in sorted(segments, key=lambda item: item[0]):
        if cursor > start:
            raise PydanticCustomError("rollout_overlap", "Rollout ranges may not share any node")
        spec.check_output(task, path[end].op)
        if start > cursor:
            blocks.append(Block(tuple(path[cursor:start])))
        blocks.append(Block(tuple(path[start : end + 1]), spec))
        cursor = end + 1
    if cursor < len(path):
        blocks.append(Block(tuple(path[cursor:])))

    # Reviews apply to a specific revision. A rewrite invalidates every older verdict.
    required = ["judge_solution" if task == "solve" else "judge_caption"]
    if task == "caption" and settings.conditioning == "reference":
        required.append("judge_conditions")
    reviewed = set()
    for node in path:
        contract = NODES[node.op]
        if contract.role == "teacher":
            reviewed.clear()
        if contract.kind == "review" and (not scored or not contract.repeated):
            reviewed.add(required[0])
        if contract.kind == "conditions":
            reviewed.add("judge_conditions")
    return ExecutionPlan(
        task,
        settings.quality_mode,
        tuple(path),
        tuple(blocks),
        tuple(required),
        tuple(key for key in required if key not in reviewed),
    )
