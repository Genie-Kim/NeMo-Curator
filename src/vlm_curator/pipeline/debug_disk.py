"""One private JSON cache slot for repeated, local CLI invocations."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ..models import Job
from ..recipe import Caption, Solution
from ..workflow.registry import MAX_NODES, node_spec
from .debug import StepTrace
from .debug_cache import RecipePath, Trace
from .export import public_decision


class _Step(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", hide_input_in_errors=True)

    id: str
    signature: str
    model: str | None
    output: dict
    rejection: str | None


class _Entry(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", hide_input_in_errors=True)

    version: Literal[1] = 1
    key: str
    attempt: int = Field(ge=1)
    steps: list[_Step] = Field(min_length=1, max_length=MAX_NODES)


def read(path: Path, key: str, job: Job) -> Trace | None:
    """Treat a damaged entry as a cold cache. Never use private data from a stale job."""
    if not path.is_file():
        return None
    try:
        entry = _Entry.model_validate_json(path.read_bytes())
        if entry.key != key:
            return None
        signatures = {s.id: s.signature for s in entry.steps}
        models = {s.id: s.model for s in entry.steps if s.model}
        if len(signatures) != len(entry.steps):
            return None
        recorded = RecipePath([], signatures, models)
        schema = Solution if job.kind == "sft" else Caption
        previous = None
        steps = []
        for row in entry.steps:
            if node_spec(row.id).role == "teacher":
                output = schema.model_validate(row.output).model_dump()
            else:
                output = public_decision(row.output)
            event = StepTrace(
                row.id, entry.attempt, previous, output=output, rejection=row.rejection
            )
            step = recorded.step(job, event, recorded=True)
            steps.append(step)
            previous = step.candidate
        return Trace(key, "cli", entry.attempt, "", tuple(steps))
    except (KeyError, ValueError, TypeError):
        return None


def write(path: Path, trace: Trace, job: Job) -> None:
    """Retain generated candidates once, including evidence required by downstream nodes.

    Exclude rendered prompts, source records, reviewer comments and hidden references.
    The dataset's cache lock is held by the caller throughout read, execute and replace.
    """
    entry = _Entry(
        key=trace.key,
        attempt=trace.attempt,
        steps=[
            _Step(
                id=s.id,
                signature=s.signature,
                model=s.view.get("model"),
                output=s.candidate if node_spec(s.id).role == "teacher" else s.view["output"],
                rejection=s.view.get("rejection"),
            )
            for s in trace.steps
        ],
    )
    content = entry.model_dump_json()
    for ref in job.sample.images:
        if "://" in ref:
            content = content.replace(json.dumps(ref, ensure_ascii=False)[1:-1], "[image]")
    with TemporaryDirectory(dir=path.parent) as temp:
        staged = Path(temp) / "latest.json"
        staged.touch(mode=0o600)
        staged.write_text(content, encoding="utf-8")
        staged.replace(path)
