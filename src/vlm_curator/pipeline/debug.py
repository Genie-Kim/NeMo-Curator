"""Select a single preview's execution range and collect its server-side traces."""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from time import perf_counter
from typing import Literal

from pydantic import ValidationError

from ..backend import BackendError, EndpointError, capture_usage
from ..models import Job
from ..recipe import Caption, Solution
from ..workflow import WorkflowNode

Mode = Literal["all", "node", "from", "to"]


@dataclass
class StepTrace:
    """Internal only. Rendered prompts can include the teacher's private references."""

    id: str
    attempt: int
    candidate: dict | None = field(default=None, repr=False)
    prompt: str | None = field(default=None, repr=False)
    feedback: str = field(default="", repr=False)
    elapsed_ms: float = 0
    output: dict | None = field(default=None, repr=False)
    rejection: str | None = None
    error: str | None = None
    usage: dict | None = None


@dataclass
class DebugPlan:
    """A node or suffix starts from an input resolved by the monitor's cache."""

    mode: Mode = "all"
    node: str = ""
    candidate: dict | None = field(default=None, repr=False)
    attempt: int = 1
    feedback: str = field(default="", repr=False)
    events: list[StepTrace] = field(default_factory=list, init=False, repr=False)
    calls: int = field(default=0, init=False)

    @property
    def partial(self) -> bool:
        """Only a path ending at the export gate can produce an accepted candidate."""
        return self.mode in ("node", "to")

    def select(
        self, path: list[WorkflowNode], job: Job
    ) -> tuple[list[WorkflowNode], Solution | Caption | None]:
        if self.mode not in ("all", "node", "from", "to") or self.attempt < 1:
            raise ValueError("Invalid execution mode or attempt")
        index = 0 if self.mode == "all" and not self.node else [n.id for n in path].index(self.node)
        if self.mode in ("all", "to"):
            if self.candidate is not None or self.attempt != 1 or self.feedback:
                raise ValueError("A run starting at the generator needs a fresh first attempt")
            return (path if self.mode == "all" else path[: index + 1]), None

        if (index > 0) != (self.candidate is not None):
            raise ValueError("The cached input does not match the selected node")
        candidate = None
        if self.candidate is not None:
            schema = Solution if job.kind == "sft" else Caption
            candidate = schema.model_validate(self.candidate)
        return (path[index:] if self.mode == "from" else [path[index]]), candidate

    @contextmanager
    def trace(
        self, node: WorkflowNode, record: dict, feedback: str, prompt: str | None = None
    ) -> Iterator[StepTrace]:
        # Outputs replace record["candidate"]; keep the pre-step value for pinning.
        event = StepTrace(node.id, record["attempt"], record.get("candidate"), prompt, feedback)
        self.events.append(event)
        if prompt is not None:
            self.calls += 1
        start = perf_counter()
        with capture_usage() as usage:
            try:
                yield event
            except BackendError as exc:
                event.error = (
                    "endpoint_error" if isinstance(exc, EndpointError) else "backend_error"
                )
                raise
            except ValidationError:
                event.error = "invalid_model_response"
                raise
            finally:
                event.elapsed_ms = (perf_counter() - start) * 1000
                event.usage = usage or None
