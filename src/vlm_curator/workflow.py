"""A workflow routes each independently scheduled SFT or caption job along one path."""

import re
from typing import TYPE_CHECKING, Annotated, Literal

from pydantic import Field, model_validator

from .model_settings import CodexModel, OpenAIModel, Settings

if TYPE_CHECKING:
    from .config import PipelineSettings

Operation = Literal[
    "loading",
    "exporting",
    "solve",
    "caption",
    "check-solve",
    "check-caption",
    "judge_solution",
    "judge_caption",
    "judge_conditions",
    "rewrite",
    "review",
]
Coordinate = Annotated[float, Field(ge=-100_000, le=100_000)]
_STEPS = {
    "solve": {"check-solve", "judge_solution", "rewrite", "review"},
    "caption": {"check-caption", "judge_caption", "judge_conditions", "rewrite", "review"},
}
_ANCHORS = {"loading", "exporting"}
# Keep initial spacing consistent with the editor's automatic layout.
_COLUMN_WIDTH = 230
_ROW_OFFSET = 110


class WorkflowNode(Settings):
    id: str = Field(max_length=32)
    op: Operation
    x: Coordinate
    y: Coordinate
    prompt: str | None = Field(default=None, min_length=1, max_length=16_000)
    model: OpenAIModel | CodexModel | None = None

    @model_validator(mode="after")
    def check_identity(self):
        if self.op in {"rewrite", "review"}:
            if not re.fullmatch(rf"{self.op}-[1-9][0-9]{{0,8}}", self.id) or not self.prompt:
                raise ValueError("Custom nodes require a numbered ID and an instruction")
        elif self.id != self.op or self.model is not None or self.prompt is not None:
            raise ValueError("Built-in nodes use their operation ID and recipe settings")
        return self


class WorkflowEdge(Settings):
    source: str = Field(max_length=32)
    target: str = Field(max_length=32)


class Workflow(Settings):
    nodes: list[WorkflowNode] = Field(min_length=3, max_length=32)
    edges: list[WorkflowEdge] = Field(min_length=2, max_length=32)

    @model_validator(mode="after")
    def check_connections(self):
        self.paths()
        return self

    def paths(self) -> dict[str, list[WorkflowNode]]:
        """Follow links, independent of array order or layout. Only anchors may be shared."""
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
                if edge.target not in _STEPS:
                    raise ValueError("Each workflow path must start with a generator")
                starts.append(edge.target)
            elif edge.source in following:
                raise ValueError("Only loading can have multiple outgoing connections")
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
                if path and nodes[current].op not in _STEPS[start]:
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

    def only(self, target: str) -> "Workflow":
        """Project a mixed workflow onto one task for scoped datasets and optimizer trials."""
        path = self.paths().get(target)
        if not path:
            raise ValueError(f"Workflow has no {target} path")
        keep = _ANCHORS | {node.id for node in path}
        return Workflow(
            nodes=[n for n in self.nodes if n.id in keep],
            edges=[e for e in self.edges if e.source in keep and e.target in keep],
        )


def default_workflow(settings: "PipelineSettings") -> Workflow:
    """Mirror the original processing order for datasets without a saved workflow."""
    branches: list[list[Operation]] = []
    if settings.sft:
        branches.append(["solve", "check-solve", "judge_solution"])
    if settings.captions:
        branches.append(["caption", "check-caption", "judge_caption"])
        if settings.conditioning == "reference":
            branches[-1].append("judge_conditions")
    nodes = [WorkflowNode(id="loading", op="loading", x=0, y=0)]
    edges = []
    for i, branch in enumerate(branches):
        y = 0 if len(branches) == 1 else (-_ROW_OFFSET if i == 0 else _ROW_OFFSET)
        previous = "loading"
        for column, op in enumerate(branch, start=1):
            nodes.append(WorkflowNode(id=op, op=op, x=_COLUMN_WIDTH * column, y=y))
            edges.append(WorkflowEdge(source=previous, target=op))
            previous = op
        edges.append(WorkflowEdge(source=previous, target="exporting"))
    x = _COLUMN_WIDTH * (1 + max(map(len, branches)))
    nodes.append(WorkflowNode(id="exporting", op="exporting", x=x, y=0))
    return Workflow(nodes=nodes, edges=edges)


def resolve_workflow(settings: "PipelineSettings") -> Workflow:
    return settings.workflow or default_workflow(settings)
