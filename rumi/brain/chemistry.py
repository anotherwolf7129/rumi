"""Neuromodulators: chemicals that change the state of the whole brain at once.

Unlike signals between two neurons, these are broadcast widely and shift how
every region behaves. rumi tracks four of them. Each drifts back toward its
baseline over time.

dopamine       from the VTA. Reward prediction error, drive to explore.
noradrenaline  from the locus coeruleus. Alertness and how sharply attention
               focuses.
cortisol       from the adrenal glands, triggered by the pituitary. Stress.
               High levels impair the prefrontal cortex (smaller working
               memory, less deliberation).
acetylcholine  from the basal forebrain. Signals uncertainty and makes new
               input count for more than memory.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..stream import Stream

BASELINE = {"dopamine": 0.5, "noradrenaline": 0.3, "cortisol": 0.2, "acetylcholine": 0.5}


@dataclass
class Chemistry:
    levels: dict[str, float] = field(default_factory=lambda: dict(BASELINE))
    recovery: float = 0.3

    def __getitem__(self, name: str) -> float:
        return self.levels[name]

    def release(self, name: str, amount: float, s: Stream, region: str, why: str) -> None:
        old = self.levels[name]
        new = max(0.0, min(1.0, old + amount))
        self.levels[name] = new
        if abs(new - old) >= 0.005:
            s.log(region, f"release {name}", f"{name} {old:.2f} → {new:.2f} ({why})", chemical=name, before=old, after=new)

    def drift(self, s: Stream) -> None:
        for k, base in BASELINE.items():
            self.levels[k] += (base - self.levels[k]) * self.recovery
        s.log("bloodstream", "levels", self.describe(), **self.levels)

    def describe(self) -> str:
        return ", ".join(f"{k} {v:.2f}" for k, v in self.levels.items())

    def to_dict(self) -> dict:
        return {"levels": dict(self.levels), "recovery": self.recovery}

    @classmethod
    def from_dict(cls, d: dict) -> "Chemistry":
        levels = dict(BASELINE)
        levels.update(d.get("levels", {}))
        return cls(levels=levels, recovery=d.get("recovery", 0.3))
