"""Spreading activation.

Thinking of one concept quietly activates related ones, and activation
spreads further and fades over time. This is why a word can prime a related
word you were never aware of thinking about. Activated concepts bias recall
and feed mind wandering.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..brain.temporal import ConceptGraph
from ..stream import Stream
from ..vectors import embed


@dataclass
class Activation:
    levels: dict[str, float] = field(default_factory=dict)
    decay: float = 0.6
    spread_frac: float = 0.5
    floor: float = 0.02

    def stimulate(self, text: str, amount: float, s: Stream, source: str) -> None:
        terms = list(embed(text))
        for t in terms:
            self.levels[t] = min(1.0, self.levels.get(t, 0.0) + amount)
        if terms:
            s.log("spreading activation", "stimulate", f"from {source}: {', '.join(terms[:12])}")

    def spread(self, graph: ConceptGraph, s: Stream, steps: int = 1) -> None:
        before = set(self.levels)
        for _ in range(steps):
            new: dict[str, float] = {}
            for node, a in self.levels.items():
                new[node] = new.get(node, 0.0) + a * (1 - self.spread_frac)
                for nb, w in graph.neighbors(node).items():
                    new[nb] = new.get(nb, 0.0) + a * self.spread_frac * w
            self.levels = {k: min(1.0, v * self.decay) for k, v in new.items() if v * self.decay >= self.floor}
        fresh = [t for t in self.levels if t not in before]
        top = ", ".join(f"{t} {v:.2f}" for t, v in self.top(10))
        s.log("spreading activation", "spread", f"active: {top or '(nothing)'}")
        if fresh:
            terms = sorted(fresh, key=lambda t: -self.levels[t])[:10]
            s.log("spreading activation", "primed", f"newly primed without being mentioned: {', '.join(terms)}", terms=terms)

    def top(self, n: int, exclude: set[str] | None = None) -> list[tuple[str, float]]:
        exclude = exclude or set()
        items = [(t, v) for t, v in self.levels.items() if t not in exclude]
        items.sort(key=lambda x: x[1], reverse=True)
        return items[:n]

    def to_dict(self) -> dict:
        return {"levels": self.levels, "decay": self.decay, "spread_frac": self.spread_frac, "floor": self.floor}

    @classmethod
    def from_dict(cls, d: dict) -> "Activation":
        return cls(d.get("levels", {}), d.get("decay", 0.6), d.get("spread_frac", 0.5), d.get("floor", 0.02))
