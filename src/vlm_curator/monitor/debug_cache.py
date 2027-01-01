"""Server-owned node traces and frozen inputs. Never accept candidate JSON from the UI."""

import json
from dataclasses import dataclass, replace
from hashlib import blake2b
from secrets import token_bytes
from threading import Lock
from uuid import uuid4

from pydantic import ValidationError

from ..conditioning import caption_conditions, solution_reference
from ..config import PipelineSettings
from ..models import Job
from ..pipeline.debug import StepTrace
from ..pipeline.export import public_decision
from ..pipeline.manifest import digest
from ..recipe import Caption, Solution
from ..workflow import WorkflowNode, resolve_workflow
from .controller import ConflictError

_CHECKPOINT_KEY = token_bytes(32)
LOCAL = {"check-solve", "check-caption"}
GENERATORS = {"solve", "caption", "rewrite"}


def job_key(run: str | None, job_id: int, job: Job) -> str:
    # Includes ordered image hashes and private inputs. Keep this digest server-side.
    return digest([run, job_id, job.model_dump(mode="json", exclude={"profile"})])


def visible_candidate(candidate: dict | None, job: Job) -> dict | None:
    if candidate is None:
        return None
    visible = {}
    for key in ("text", "answer", "explanation"):
        if key in candidate:
            value = candidate[key]
            for ref in job.sample.images:
                if "://" in ref:
                    value = value.replace(ref, "[image]")
            visible[key] = value
    return visible


def _prompt(event: StepTrace, job: Job) -> str:
    """Mask entire private substitutions, including JSON-escaped strings and evidence."""
    prompt = event.prompt or ""
    if event.candidate:
        schema = Solution if job.kind == "sft" else Caption
        full = schema.model_validate(event.candidate).model_dump_json()
        public = json.dumps(visible_candidate(event.candidate, job), ensure_ascii=False)
        prompt = prompt.replace(full, public)
    for private in (solution_reference(job.sample), caption_conditions(job.sample)):
        if private != "[]":
            prompt = prompt.replace(private, "[비공개 참조]")
    for ref in job.sample.images:
        if "://" in ref:
            prompt = prompt.replace(ref, "[image]")
    return prompt


def _public_output(output: dict | None, job: Job) -> dict | None:
    if output is None:
        return None
    if "text" in output or "explanation" in output:
        return visible_candidate(output, job)
    return public_decision(output)


@dataclass(frozen=True)
class Step:
    id: str
    signature: str
    source: dict | None
    candidate: dict | None
    view: dict


@dataclass(frozen=True)
class Trace:
    key: str
    id: str
    attempt: int
    feedback: str
    steps: tuple[Step, ...]


@dataclass(frozen=True)
class RecipePath:
    nodes: list[WorkflowNode]
    signatures: dict[str, str]
    models: dict[str, str]

    @classmethod
    def for_job(cls, job: Job, config: dict, templates: dict):
        settings = PipelineSettings.model_validate(config["pipeline"])
        branch = "solve" if job.kind == "sft" else "caption"
        nodes = resolve_workflow(settings).paths()[branch]
        models = {}
        signatures = {}
        for node in nodes:
            role = "teacher" if node.op in GENERATORS else "judge"
            override = node.model or settings.node_models.get(node.id)
            model = override.model_dump() if override else config[role]
            # Layout, worker count, other branches, credentials, and later nodes
            # must not invalidate the input of the node being edited.
            fields = {
                "id": node.id,
                "kind": job.kind,
                "conditioning": settings.conditioning,
                "profile": job.profile.model_dump(mode="json") if job.profile else None,
            }
            if node.op in LOCAL:
                fields["tolerance"] = settings.tolerance if node.op == "check-solve" else 0
            else:
                models[node.id] = model["model"]
                fields.update(
                    backend=settings.backend,
                    model={
                        k: model[k]
                        for k in ("model", "effort", "temperature", "max_tokens")
                        if k in model
                    },
                    prompt=node.prompt or templates[node.id],
                    profile_template=templates.get("profile") if job.profile else None,
                )
                if node.op in {"solve", "caption"}:
                    fields.update(
                        retry=templates.get("retry_" + node.id),
                        guidance=json.loads(templates.get("guidance", "{}")).get(node.id),
                    )
            for spec in settings.rollouts:
                if spec.output == node.id:
                    fields["selection"] = spec.model_dump(mode="json")
                    if any(r.kind == "answer" for r in spec.rubrics):
                        fields["selector_tolerance"] = settings.tolerance
                    if any(r.kind == "judge" for r in spec.rubrics):
                        fields["selector_model"] = {
                            k: v
                            for k, v in config["judge"].items()
                            if k in {"model", "effort", "temperature", "max_tokens"}
                        }
            signatures[node.id] = digest(fields)
        return cls(nodes, signatures, models)

    def step(self, job: Job, event: StepTrace, *, recorded: bool = False) -> Step:
        view = {
            "id": event.id,
            "attempt": event.attempt,
            "input": visible_candidate(event.candidate, job),
            "output": _public_output(event.output, job),
        }
        if event.id in self.models:
            view["model"] = self.models[event.id]
        if event.prompt is not None:
            view["prompt"] = _prompt(event, job)
        if not recorded:
            view["elapsed_ms"] = round(event.elapsed_ms, 2)
        if event.usage:
            view["usage"] = event.usage
        if event.rejection:
            view["rejection"] = event.rejection
        if event.error:
            view["error"] = "모델 응답을 확인할 수 없습니다."
        candidate = event.candidate
        if event.output and ("text" in event.output or "explanation" in event.output):
            candidate = event.output
        return Step(event.id, self.signatures[event.id], event.candidate, candidate, view)

    def collect(
        self, job: Job, key: str, events: list[StepTrace], prefix: tuple[Step, ...] = ()
    ) -> tuple[list[dict], Trace | None]:
        """Show every executed step, but retain only the last attempt as reusable input."""
        if not events:
            return [], None
        steps = [self.step(job, event) for event in events]
        last = events[-1]
        final = tuple(s for s in steps if s.view["attempt"] == last.attempt)
        return [s.view for s in steps], Trace(
            key, uuid4().hex, last.attempt, last.feedback, prefix + final
        )


def checkpoint(key: str, job: Job, result: dict, meta: dict) -> Trace | None:
    """Read the last attempt in both current and legacy checkpoints without replay."""
    attempts = result.get("attempts", [])
    if not attempts:
        return None
    try:
        path = RecipePath.for_job(job, meta["config"], meta["templates"])
    except ValidationError:
        # Legacy graphs are viewable. Their inputs cannot seed a new executable graph.
        return None
    attempt = attempts[-1]
    feedback = attempts[-2].get("feedback", "") if len(attempts) > 1 else ""
    number = attempt["attempt"]
    candidate = None
    steps = []
    rows = {item["id"]: item for item in attempt.get("nodes", [])}
    for node in path.nodes:
        row = rows.get(node.id) if "nodes" in attempt else attempt
        if not row:
            break
        if node.op in LOCAL:
            if candidate is None:
                break
            # Old runs did not store a separate local step. A rejection with
            # no downstream review was at this gate (unless the attempt failed).
            failed = attempt.get("rejected_by") == node.id or (
                not rows and "rejection" in attempt and not attempt.get("review")
            )
            output = {"passed": not failed}
        else:
            field = (
                "candidate"
                if node.op in GENERATORS
                else "condition_review"
                if node.op == "judge_conditions"
                else "review"
            )
            output = row.get(field)
            if not output:
                break
        event = StepTrace(node.id, number, candidate, output=output)
        step = path.step(job, event, recorded=True)
        candidate = step.candidate
        steps.append(step)
    if steps:
        if attempt.get("rejection") and attempt.get("rejected_by") != "exporting":
            steps[-1].view["rejection"] = attempt["rejection"]
        # A replaced run must not silently resolve a previously selected ID.
        payload = digest([key, meta["recipe_sha256"], number, attempt]).encode()
        token = "checkpoint-" + blake2b(payload, key=_CHECKPOINT_KEY, digest_size=16).hexdigest()
        return Trace(key, token, number, feedback, tuple(steps))
    return None


@dataclass(frozen=True)
class NodeInput:
    node: str
    prefix: tuple[Step, ...] = ()
    before: dict | None = None
    candidate: dict | None = None
    attempt: int = 1
    feedback: str = ""
    issue: str = ""

    @classmethod
    def resolve(cls, path: RecipePath, node: str, trace: Trace | None):
        expected = list(path.signatures)
        index = expected.index(node)
        if not trace:
            return cls(
                node,
                issue=""
                if not index
                else "입력 캐시가 없습니다. 먼저 이 노드까지 실행하거나 실행 기록을 선택하세요.",
            )
        match = next((s for s in trace.steps if s.id == node), None)
        # A new node can start immediately after a complete cached prefix.
        # Do not substitute an earlier candidate if an intervening node is missing.
        previous = trace.steps[: trace.steps.index(match) if match else index]
        connected = [s.id for s in previous] == expected[:index]
        compatible = connected and all(
            s.signature == path.signatures[s.id]
            and not s.view.get("rejection")
            and not s.view.get("error")
            for s in previous
        )
        candidate = match.source if match else None
        if not match and connected and previous and not previous[-1].view.get("rejection"):
            candidate = previous[-1].candidate
        issue = ""
        if index and not candidate:
            issue = "앞 단계 출력이 없습니다. 먼저 이 노드까지 실행하세요."
        elif index and not compatible:
            issue = "앞 단계 또는 연결이 달라졌습니다. 이전 입력을 고정하거나 이 노드까지 다시 실행하세요."
        return cls(
            node,
            previous,
            match.view if match else None,
            candidate,
            trace.attempt,
            trace.feedback,
            issue,
        )


@dataclass(frozen=True)
class Pin:
    token: str
    key: str
    profile: str
    value: NodeInput


class TraceCache:
    """Single reusable sample per dataset. A pin references that same trace."""

    def __init__(self):
        self._lock = Lock()
        self._last: Trace | None = None
        self._pin: Pin | None = None

    def latest(self, key: str) -> Trace | None:
        with self._lock:
            return self._last if self._last and self._last.key == key else None

    def save(self, trace: Trace | None, token: str | None = None):
        if trace is None:
            return
        with self._lock:
            if token is None:
                self._last, self._pin = trace, None
                return
            # During pinned runs never replace the comparison baseline. When
            # pinning a new node, its first successful output becomes the baseline.
            pin = self._pin
            if pin and pin.token == token and pin.value.before is None:
                first = next((s for s in trace.steps if s.id == pin.value.node), None)
                if first:
                    self._last = trace
                    self._pin = replace(pin, value=replace(pin.value, before=first.view))

    def pin(self, key: str, profile: str, value: NodeInput, trace: Trace | None) -> Pin:
        item = Pin(uuid4().hex, key, profile, replace(value, issue=""))
        with self._lock:
            self._last, self._pin = trace, item
        return item

    def pinned(self, token: str, key: str, profile: str, node: str) -> NodeInput:
        with self._lock:
            item = self._pin
        if (
            not item
            or item.token != token
            or item.key != key
            or item.profile != profile
            or item.value.node != node
        ):
            raise ConflictError(
                "고정한 입력이 만료되었거나 샘플, 노드 또는 프로필이 변경됐습니다. 고정을 해제하고 다시 선택하세요."
            )
        return item.value
