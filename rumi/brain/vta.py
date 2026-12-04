"""Ventral tegmental area: the dopamine system, reward and curiosity.

Dopamine neurons signal reward prediction error, the gap between what
happened and what was expected. Curiosity appears to follow learning
progress, so rumi is drawn to what it is getting better at predicting.
The Curiosity specialist turns that drive into questions. Placing question
generation here is a loose analogy (it also needs prefrontal cortex).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from .. import prompts
from ..backends import Backend, extract_json
from ..core import Context, Proposal, Specialist, build_prompt, clean, clip
from ..stream import Stream
from .chemistry import Chemistry


@dataclass
class VTA:
    surprise: float = 0.0
    fast_error: float = 0.5
    slow_error: float = 0.5
    curiosity: float = 0.5
    last_rpe: float = 0.0

    def observe_surprise(self, s_val: float, chem: Chemistry, s: Stream) -> None:
        self.surprise = s_val
        self.fast_error = 0.5 * self.fast_error + 0.5 * s_val
        self.slow_error = 0.9 * self.slow_error + 0.1 * s_val
        progress = self.slow_error - self.fast_error
        old = self.curiosity
        self.curiosity = max(0.05, min(1.0, 0.5 + progress + 0.3 * s_val))
        s.log("VTA", "curiosity drive", f"{old:.2f} → {self.curiosity:.2f} (learning progress {progress:+.2f})")
        chem.release("dopamine", 0.15 * (s_val - 0.5), s, "VTA", "novelty")

    def reward(self, outcome: float, expected: float, chem: Chemistry, s: Stream) -> float:
        self.last_rpe = outcome - expected
        s.log("VTA", "reward prediction error", f"got {outcome:.2f}, expected {expected:.2f}, error {self.last_rpe:+.2f}")
        chem.release("dopamine", 0.5 * self.last_rpe, s, "VTA", "reward prediction error")
        return self.last_rpe

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "VTA":
        return cls(**d)


class Curiosity(Specialist):
    name = "curiosity"
    region = "VTA"

    def propose(self, ctx: Context, backend: Backend) -> list[Proposal]:
        data = extract_json(backend.complete(build_prompt(ctx), system=prompts.CURIOSITY)) or {}
        q = data.get("question")
        if not q:
            ctx.stream.log(self.region, "curiosity", "nothing I need to ask")
            return []
        value = clip(data.get("value"), default=0.0)
        drive = 0.6 + 0.4 * ctx.vta.curiosity * (0.5 + ctx.chem["dopamine"])
        return [Proposal(self.name, self.region, "question", clean(q), min(1.0, value * drive), confidence=value)]
