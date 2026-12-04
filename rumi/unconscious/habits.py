"""Habits.

Responses that keep working become automatic and stop needing deliberate
thought. Habit learning depends on the basal ganglia (the dorsal striatum).
When an input closely matches a strong habit, rumi answers automatically
and skips the workspace entirely, much as you answer "fine, thanks" without
thinking.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from ..stream import Stream
from ..vectors import similarity


@dataclass
class Habit:
    cue: str
    response: str
    strength: float
    uses: int = 0


@dataclass
class Habits:
    habits: list[Habit] = field(default_factory=list)
    min_similarity: float = 0.8
    min_strength: float = 0.7
    rate: float = 0.3

    def match(self, text: str, s: Stream) -> Habit | None:
        if not self.habits:
            s.log("basal ganglia (habits)", "habit check", "no habits formed yet")
            return None
        best = max(self.habits, key=lambda h: similarity(h.cue, text))
        sim = similarity(best.cue, text)
        s.log("basal ganglia (habits)", "habit check", f"closest habit '{best.cue[:60]}' similarity {sim:.2f}, strength {best.strength:.2f}")
        if sim >= self.min_similarity and best.strength >= self.min_strength:
            best.uses += 1
            return best
        return None

    def reinforce(self, cue: str, response: str, outcome: float, s: Stream) -> None:
        for h in self.habits:
            if similarity(h.cue, cue) >= 0.9 and similarity(h.response, response) >= 0.9:
                old = h.strength
                h.strength += self.rate * (outcome - h.strength)
                s.log("basal ganglia (habits)", "reinforce", f"'{cue[:60]}' strength {old:.2f} → {h.strength:.2f}")
                return
        if outcome >= 0.5:
            self.habits.append(Habit(cue, response, self.rate * outcome))
            s.log("basal ganglia (habits)", "new habit trace", f"'{cue[:60]}' strength {self.rate * outcome:.2f}")

    def to_dict(self) -> dict:
        return {"habits": [asdict(h) for h in self.habits], "min_similarity": self.min_similarity, "min_strength": self.min_strength, "rate": self.rate}

    @classmethod
    def from_dict(cls, d: dict) -> "Habits":
        return cls([Habit(**h) for h in d.get("habits", [])], d.get("min_similarity", 0.8), d.get("min_strength", 0.7), d.get("rate", 0.3))
