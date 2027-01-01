"""Count public candidate texts by generation phase and pipeline outcome."""

from collections import defaultdict
from dataclasses import dataclass, field

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..workflow.registry import GENERATORS, node_spec


class Generation(BaseModel):
    """The part of a generation trace needed to assess disclosure rates."""

    model_config = ConfigDict(strict=True, hide_input_in_errors=True, frozen=True)
    node_id: str = Field(min_length=1)
    range_id: str | None
    draw_index: int | None = Field(ge=1)
    text: str
    leak_flag: bool

    @model_validator(mode="after")
    def paired_draw(self):
        if node_spec(self.node_id).role != "teacher":
            raise ValueError("Generation trace must refer to a text-producing node")
        if (self.range_id is None) != (self.draw_index is None):
            raise ValueError("A rollout generation needs both range_id and draw_index")
        return self


def trace(data: dict) -> tuple[list[Generation], int | None]:
    """Keep chronological order. The selected generation can precede losing draws."""
    rows = data["generations"]
    if not isinstance(rows, list) or not rows:
        raise ValueError("Missing generation trace in audit log")
    generations = [Generation.model_validate(item) for item in rows]
    final = data.get("final_generation")
    if final is not None and (type(final) is not int or not 0 <= final < len(rows)):
        raise ValueError("Invalid final_generation in audit log")
    if data["status"] == "accepted" and final is None:
        raise ValueError("Accepted job is missing final_generation")
    return generations, final


@dataclass
class _Rate:
    n: int = 0
    count: int = 0

    def add(self, hit: bool) -> None:
        self.n += 1
        self.count += hit

    def report(self, name: str) -> dict:
        return {name: self.count, "n": self.n, "rate": self.count / self.n if self.n else None}


@dataclass
class DisclosureStats:
    """Aggregate one job at a time without retaining any text between jobs."""

    rejection: _Rate = field(default_factory=_Rate)
    recovery: _Rate = field(default_factory=_Rate)
    phases: dict[str, _Rate] = field(default_factory=lambda: defaultdict(_Rate))
    nodes: dict[str, _Rate] = field(default_factory=lambda: defaultdict(_Rate))
    ranges: dict[str, _Rate] = field(default_factory=lambda: defaultdict(_Rate))
    empty: int = 0
    first_pass: int = 0
    recovered: int = 0
    filter_flags: int = 0
    confirmed_flags: int = 0
    traced: int = 0

    @property
    def jobs(self) -> int:
        return self.rejection.n

    def add_auto(self, data: dict) -> None:
        """Summarize recorded local signals without assigning independent labels."""
        if data["status"] in {"accepted", "rejected"} and "generations" in data:
            generations, final = trace(data)
            self.add(
                generations,
                [g.leak_flag for g in generations],
                final if data["status"] == "accepted" else None,
            )

    def add(
        self,
        generations: list[Generation],
        labels: list[bool],
        accepted: int | None,
        *,
        legacy: bool = False,
    ) -> None:
        """A draw with several writing nodes contributes one text per node call."""
        self.rejection.add(accepted is None)
        self.traced += not legacy
        if generations[0].text.strip() and labels[0]:
            self.recovery.add(accepted is not None and not labels[accepted])
        for index, (item, leaked) in enumerate(zip(generations, labels, strict=True)):
            if not item.text.strip():
                self.empty += 1
                continue
            self.phases["generated"].add(leaked)
            if index == 0:
                self.phases["first"].add(leaked)
            elif legacy:
                self.phases["retry"].add(leaked)
            if not legacy:
                phase = "raw" if item.node_id in GENERATORS else "post_rewrite"
                self.phases[phase].add(leaked)
                self.nodes[item.node_id].add(leaked)
                if item.range_id is not None:
                    self.phases["rollout"].add(leaked)
                    self.ranges[item.range_id].add(leaked)
            if index == accepted:
                self.phases["accepted"].add(leaked)
                self.first_pass += index == 0
                self.recovered += index > 0 if legacy else labels[0] and not leaked
            self.filter_flags += item.leak_flag
            self.confirmed_flags += item.leak_flag and leaked

    def automatic(self) -> dict:
        return self._summary("flags")

    def independent(self) -> dict:
        return self._summary("leaks")

    def _summary(self, key: str) -> dict:
        names = ["first", "generated", "accepted"]
        result = {"jobs": self.jobs, "empty": self.empty}
        if key == "leaks":
            result.update(
                filter_flags=self.filter_flags,
                confirmed_flags=self.confirmed_flags,
                first_pass=self.first_pass,
                recovered=self.recovered,
            )
        if self.jobs > self.traced:
            # Preserve the published pilot's attempt-only report and terminology.
            names.append("retry")
        if self.traced:
            names.extend(["raw", "rollout", "post_rewrite"])
            result.update(
                traced_jobs=self.traced,
                recovery=self.recovery.report("recovered"),
                rejection=self.rejection.report("rejected"),
            )
            if key == "leaks":
                result.update(
                    by_node={name: rate.report(key) for name, rate in self.nodes.items()},
                    by_range={name: rate.report(key) for name, rate in self.ranges.items()},
                )
        result.update({name: self.phases[name].report(key) for name in names})
        return result
