"""Metacognition: knowing how sure you are and when to stop thinking.

The monitor decides whether the fast answer is good enough or whether to keep
deliberating. It also learns from feedback whether its confidence runs too
high or too low and corrects for that bias (calibration).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class Monitor:
    threshold: float = 0.75
    max_cycles: int = 4
    min_gain: float = 0.02
    check_fast: bool = True  # give confident fast answers one quick critic pass
    bias: float = 0.0
    history: list[tuple[float, float]] = field(default_factory=list)  # (stated confidence, outcome)

    def adjust(self, confidence: float) -> float:
        return max(0.0, min(1.0, confidence - self.bias))

    def decide(self, cycle: int, confidence: float, prev_confidence: float | None, worst_critique: float) -> tuple[bool, str]:
        """Return (keep_thinking, reason)."""
        if confidence >= self.threshold and worst_critique < 0.5:
            return False, "confident"
        if cycle >= self.max_cycles:
            return False, "out of thinking budget"
        if prev_confidence is not None and cycle > 1 and confidence - prev_confidence < self.min_gain and worst_critique < 0.5:
            return False, "no longer improving"
        return True, "unsure" if worst_critique < 0.5 else "found a problem"

    def calibrate(self, stated: float, outcome: float) -> None:
        self.history.append((stated, outcome))
        self.history = self.history[-200:]
        n = len(self.history)
        self.bias = sum(s - o for s, o in self.history) / n * min(1.0, n / 10)

    def brier(self) -> float | None:
        if not self.history:
            return None
        return sum((s - o) ** 2 for s, o in self.history) / len(self.history)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["history"] = [list(h) for h in self.history]
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Monitor":
        d = dict(d)
        d["history"] = [tuple(h) for h in d.get("history", [])]
        return cls(**d)
