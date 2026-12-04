"""Hypothalamus: keeps the body in balance.

It tracks needs like rest and drives the stress response by signalling the
pituitary. In rumi it tracks sleep pressure (which rises with every thought
and is cleared by sleep) and stress (which rises with threat and with bad
feedback, and triggers cortisol through the pituitary).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from ..stream import Stream
from .chemistry import Chemistry
from .pituitary import Pituitary


@dataclass
class Hypothalamus:
    sleep_pressure: float = 0.0
    stress: float = 0.0
    region: str = "hypothalamus"

    @property
    def energy(self) -> float:
        return max(0.0, 1.0 - self.sleep_pressure)

    def spend(self, calls: int, s: Stream) -> None:
        cost = 0.02 + 0.04 * calls
        self.sleep_pressure = min(1.5, self.sleep_pressure + cost)
        s.log(self.region, "energy", f"spent {cost:.2f} on {calls} model calls, sleep pressure now {self.sleep_pressure:.2f}")

    def sense_stress(self, amount: float, pituitary: Pituitary, chem: Chemistry, s: Stream, why: str) -> None:
        old = self.stress
        self.stress = max(0.0, min(1.0, 0.7 * self.stress + amount))
        s.log(self.region, "stress", f"stress {old:.2f} → {self.stress:.2f} ({why})")
        if amount > 0.05:
            pituitary.secrete_acth(amount, chem, s, why)

    def tick(self, s: Stream) -> None:
        self.stress *= 0.8
        s.log(self.region, "homeostasis", f"energy {self.energy:.2f}, sleep pressure {self.sleep_pressure:.2f}, stress {self.stress:.2f}")

    def needs_sleep(self) -> bool:
        return self.sleep_pressure >= 1.0

    def rest(self, s: Stream) -> None:
        self.sleep_pressure = 0.0
        self.stress *= 0.3
        s.log(self.region, "rested", "sleep pressure cleared")

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("region")
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Hypothalamus":
        return cls(**d)
