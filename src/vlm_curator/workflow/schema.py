"""A dataset owns one linear generation path with explicit rollout sections."""

import re
from itertools import pairwise
from typing import TYPE_CHECKING, Annotated

from pydantic import Field, model_validator

from ..model_settings import CodexModel, OpenAIModel, Settings

if TYPE_CHECKING:
    from ..config import PipelineSettings

from .registry import GENERATORS, MAX_NODES, NODES

Operation = str
Coordinate = Annotated[float, Field(ge=-100_000, le=100_000)]
_ANCHORS = {"loading", "exporting"}
# Keep initial spacing consistent with the editor's automatic layout.
_COLUMN_WIDTH = 230


class WorkflowNode(Settings):
    id: str = Field(max_length=32)
    op: Operation
    x: Coordinate
    y: Coordinate
    prompt: str | None = Field(default=None, min_length=1, max_length=16_000)
    model: OpenAIModel | CodexModel | None = None

    @model_validator(mode="after")
    def check_identity(self):
        if self.op not in NODES:
            raise ValueError("Unknown workflow operation")
        if NODES[self.op].repeated:
            if not re.fullmatch(rf"{self.op}-[1-9][0-9]{{0,8}}", self.id) or not self.prompt:
                raise ValueError("Custom nodes require a numbered ID and an instruction")
        elif self.id != self.op or self.model is not None or self.prompt is not None:
            raise ValueError("Built-in nodes use their operation ID and recipe settings")
        return self


class WorkflowEdge(Settings):
    source: str = Field(max_length=32)
    target: str = Field(max_length=32)


class RecordedWorkflow(Settings):
    """Read-only graph for audit and comparison, including historical multi-path runs."""

    nodes: list[WorkflowNode] = Field(min_length=3, max_length=MAX_NODES)
    edges: list[WorkflowEdge] = Field(min_length=2, max_length=32)

    @model_validator(mode="after")
    def check_connections(self):
        self.paths()
        return self

    def paths(self) -> dict[str, list[WorkflowNode]]:
        """Follow links independently of array order or layout."""
        nodes = {node.id: node for node in self.nodes}
        if len(nodes) != len(self.nodes) or not _ANCHORS <= nodes.keys():
            raise ValueError("Workflow requires unique nodes including loading and exporting")
        starts: list[str] = []
        following: dict[str, str] = {}
        for edge in self.edges:
            if edge.source not in nodes or edge.target not in nodes:
                raise ValueError("Connection references a missing node")
            if edge.source == "exporting" or edge.target == "loading":
                raise ValueError("Invalid connection to input or output")
            if edge.source == "loading":
                if edge.target not in GENERATORS:
                    raise ValueError("Each workflow path must start with a generator")
                starts.append(edge.target)
            elif edge.source in following:
                raise ValueError("A node cannot have multiple outgoing connections")
            else:
                following[edge.source] = edge.target

        visited = set(_ANCHORS)
        paths: dict[str, list[WorkflowNode]] = {}
        for start in starts:
            current = start
            path: list[WorkflowNode] = []
            while current != "exporting":
                if current in visited:
                    raise ValueError("Workflow contains a cycle, duplicate or shared node")
                spec = NODES[nodes[current].op]
                if path and (spec.kind == "generate" or start not in spec.tasks):
                    raise ValueError("Node is not compatible with this generation task")
                visited.add(current)
                path.append(nodes[current])
                if current not in following:
                    raise ValueError("Each workflow path must reach exporting")
                current = following[current]
            paths[start] = path
        if not paths or visited != nodes.keys():
            raise ValueError("All nodes must belong to a complete generation path")
        return paths


class Workflow(RecordedWorkflow):
    """Only a single path is executable or editable."""

    @model_validator(mode="after")
    def check_connections(self):
        if len(self.paths()) != 1:
            raise ValueError("A workflow requires exactly one generation path")
        return self

    def only(self, target: str) -> "Workflow":
        """Require the requested task when importing a workflow or running an experiment."""
        path = self.paths().get(target)
        if not path:
            raise ValueError(f"Workflow has no {target} path")
        return self


def _layout(sft: bool, caption: bool, reference: bool) -> dict:
    branches: list[list[Operation]] = []
    if sft:
        branches.append(["solve", "check-solve", "judge_solution"])
    if caption:
        branches.append(["caption", "check-caption", "judge_caption"])
        if reference:
            branches[-1].append("judge_conditions")
    nodes = [WorkflowNode(id="loading", op="loading", x=0, y=0)]
    edges = []
    for i, branch in enumerate(branches):
        y = 0 if len(branches) == 1 else (-110 if i == 0 else 110)
        nodes.extend(
            WorkflowNode(id=op, op=op, x=_COLUMN_WIDTH * column, y=y)
            for column, op in enumerate(branch, 1)
        )
        edges.extend(
            WorkflowEdge(source=a, target=b) for a, b in pairwise(["loading", *branch, "exporting"])
        )
    x = _COLUMN_WIDTH * (1 + max(map(len, branches), default=0))
    nodes.append(WorkflowNode(id="exporting", op="exporting", x=x, y=0))
    return {"nodes": nodes, "edges": edges}


def recorded_workflow(pipeline: dict) -> RecordedWorkflow:
    """Past snapshots may use task and retry settings no longer valid for execution."""
    graph = pipeline.get("workflow") or _layout(
        pipeline["sft"], bool(pipeline["captions"]), pipeline.get("conditioning") == "reference"
    )
    return RecordedWorkflow.model_validate(graph)


def default_workflow(settings: "PipelineSettings") -> Workflow:
    return Workflow.model_validate(
        _layout(settings.sft, bool(settings.captions), settings.conditioning == "reference")
    )


def resolve_workflow(settings: "PipelineSettings") -> Workflow:
    return settings.workflow or default_workflow(settings)


def steps_workflow(steps: list) -> Workflow:
    """Expand the concise TOML form. Layout is optional in the CLI path."""
    if not isinstance(steps, list) or not steps or len(steps) > MAX_NODES - 2:
        raise ValueError("steps must be a nonempty list of up to 30 operations")
    nodes = [WorkflowNode(id="loading", op="loading", x=0, y=0)]
    for i, item in enumerate(steps, 1):
        values = {"op": item} if isinstance(item, str) else item
        if not isinstance(values, dict) or not isinstance(values.get("op"), str):
            raise ValueError("Each step must be an operation or a table with op")
        op = values["op"]
        if op not in NODES or op in _ANCHORS:
            raise ValueError("Unknown step or explicit loading/exporting in steps")
        defaults = dict(id=op, x=i * _COLUMN_WIDTH, y=0)
        if NODES[op].repeated:
            ids = {n.id for n in nodes}
            defaults["id"] = next(
                f"{op}-{n}" for n in range(1, MAX_NODES) if f"{op}-{n}" not in ids
            )
            defaults["prompt"] = NODES[op].instruction
        nodes.append(WorkflowNode.model_validate(defaults | values))
    nodes.append(WorkflowNode(id="exporting", op="exporting", x=len(nodes) * _COLUMN_WIDTH, y=0))
    return Workflow(
        nodes=nodes, edges=[WorkflowEdge(source=a.id, target=b.id) for a, b in pairwise(nodes)]
    )
