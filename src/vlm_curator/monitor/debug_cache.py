"""Keep only a single server-owned trace and its optional comparison pin."""

from dataclasses import dataclass, replace
from threading import Lock
from uuid import uuid4

from ..pipeline.debug_cache import NodeInput, Trace
from .controller import ConflictError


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
