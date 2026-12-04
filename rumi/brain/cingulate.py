"""Anterior cingulate cortex: detecting conflict and errors.

The anterior cingulate fires when responses conflict or something seems
wrong, and it signals that more control is needed. In rumi it holds the
Critic (which looks for flaws) and the Monitor (metacognition, meaning how
sure rumi is and whether to keep thinking). The monitor also learns from
feedback whether its confidence is too high or too low.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from .. import prompts
from ..backends import Backend, extract_json
from ..core import Context, Proposal, Specialist, build_prompt, clean, clip


class Critic(Specialist):
    name = "critic"
    region = "anterior cingulate"

    def propose(self, ctx: Context, backend: Backend) -> list[Proposal]:
        if ctx.workspace.best_answer() is None:
            return []
        data = extract_json(backend.complete(build_prompt(ctx), system=prompts.CRITIC)) or {}
        flaw = data.get("flaw")
        sev = clip(data.get("severity"), default=0.0)
        if not flaw or sev <= 0.05:
            ctx.stream.log(self.region, "conflict check", "no conflict detected")
            return []
        return [Proposal(self.name, self.region, "critique", clean(flaw), 0.4 + 0.6 * sev, meta={"severity": sev})]


@dataclass
class Monitor:
    threshold: float = 0.75
    max_cycles: int = 4
    min_gain: float = 0.02
    check_fast: bool = True
    bias: float = 0.0
    history: list[tuple[float, float]] = field(default_factory=list)

    def adjust(self, confidence: float) -> float:
        return max(0.0, min(1.0, confidence - self.bias))

    def decide(self, cycle: int, confidence: float, prev: float | None, worst: float, budget: int | None = None) -> tuple[bool, str]:
        budget = self.max_cycles if budget is None else budget
        if confidence >= self.threshold and worst < 0.5:
            return False, "confident"
        if cycle >= budget:
            return False, "out of thinking budget"
        if prev is not None and cycle > 1 and confidence - prev < self.min_gain and worst < 0.5:
            return False, "no longer improving"
        return True, "unsure" if worst < 0.5 else "found a problem"

    def calibrate(self, stated: float, outcome: float) -> None:
        self.history.append((stated, outcome))
        self.history = self.history[-200:]
        n = len(self.history)
        self.bias = sum(st - o for st, o in self.history) / n * min(1.0, n / 10)

    def brier(self) -> float | None:
        if not self.history:
            return None
        return sum((st - o) ** 2 for st, o in self.history) / len(self.history)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["history"] = [list(h) for h in self.history]
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Monitor":
        d = dict(d)
        d["history"] = [tuple(h) for h in d.get("history", [])]
        return cls(**d)
