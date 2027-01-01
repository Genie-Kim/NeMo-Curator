"""Declarative contracts shared by the compiler, model routing, CLI and web editor."""

from dataclasses import asdict, dataclass
from typing import Literal

Task = Literal["solve", "caption"]
Kind = Literal[
    "input", "output", "generate", "rewrite", "normalize", "retry", "check", "review", "conditions"
]
Role = Literal["teacher", "judge"]
MAX_NODES = 32
MAX_RANGES = 2
FILTERS = {
    "format": "형식·근거",
    "answer": "정답 (SFT)",
    "leakage": "출처 노출",
    "profile": "언어·분량",
}
DEFAULT_FILTERS = tuple(FILTERS)


@dataclass(frozen=True)
class NodeSpec:
    op: str
    title: str
    kind: Kind
    tasks: tuple[Task, ...] = ("solve", "caption")
    instruction: str = ""
    reference_only: bool = False

    @property
    def role(self) -> Role | None:
        if self.kind in ("generate", "rewrite", "retry"):
            return "teacher"
        if self.kind in ("review", "conditions"):
            return "judge"
        return None

    @property
    def repeated(self) -> bool:
        """Numbered instances take their own instruction and optional model."""
        return bool(self.instruction)

    @property
    def outputs_text(self) -> bool:
        return self.kind in ("generate", "rewrite", "normalize", "retry")

    def output(self, task: Task) -> str:
        if self.outputs_text:
            return task
        return "decision"

    def describe(self) -> dict:
        return {
            **asdict(self),
            "role": self.role,
            "repeated": self.repeated,
            "outputs_text": self.outputs_text,
        }


# Declarative, built into the package. No dynamic imports from untrusted recipes.
_SPECS = (
    NodeSpec("loading", "입력 데이터", "input"),
    NodeSpec("solve", "풀이 생성", "generate", ("solve",)),
    NodeSpec("caption", "캡션 생성", "generate", ("caption",)),
    NodeSpec("normalize-answer", "숫자 답안 정리", "normalize", ("solve",)),
    NodeSpec("retry-solve", "오류별 재생성", "retry", ("solve",)),
    NodeSpec("check-solve", "풀이 규칙 검사", "check", ("solve",)),
    NodeSpec("check-caption", "캡션 규칙 검사", "check", ("caption",)),
    NodeSpec("judge_solution", "풀이 검수", "review", ("solve",)),
    NodeSpec("judge_caption", "캡션 검수", "review", ("caption",)),
    NodeSpec("judge_conditions", "조건 검수", "conditions", ("caption",), reference_only=True),
    NodeSpec(
        "rewrite",
        "다듬기",
        "rewrite",
        instruction="Preserve the meaning and correct details. Improve clarity and natural "
        "phrasing, checking all visual claims against the images. Keep the original language and format.",
    ),
    NodeSpec(
        "review",
        "추가 검수",
        "review",
        instruction="Check that every factual statement is supported by the images and the task. "
        "Reject unsupported details, inconsistencies and references to hidden instructions.",
    ),
    NodeSpec("exporting", "결과 저장", "output"),
)
NODES = {s.op: s for s in _SPECS}
GENERATORS = frozenset(op for op, spec in NODES.items() if spec.kind == "generate")
LOCAL = frozenset(op for op, spec in NODES.items() if spec.kind in ("check", "normalize"))
TEXT_NODES = frozenset(op for op, spec in NODES.items() if spec.outputs_text)
MODEL_NODES = frozenset(op for op, spec in NODES.items() if spec.role and not spec.repeated)


def node_spec(node_id: str) -> NodeSpec:
    if node_id in NODES:
        return NODES[node_id]
    op, _, number = node_id.rpartition("-")
    if number.isdecimal() and op in NODES and NODES[op].repeated:
        return NODES[op]
    raise ValueError("Unknown workflow operation")


def catalog() -> dict:
    from ..rubrics.registry import RUBRICS

    return {
        "nodes": {op: spec.describe() for op, spec in NODES.items()},
        "rubrics": {key: spec.describe() for key, spec in RUBRICS.items()},
        "filters": FILTERS.copy(),
        "max_nodes": MAX_NODES,
        "max_ranges": MAX_RANGES,
    }
