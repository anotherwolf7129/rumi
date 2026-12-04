"""World model: predict what happens next, then measure surprise.

After each reply rumi predicts what the other person will say. When the next
message arrives, surprise is how far it was from that prediction. Surprise
raises the salience of the memory and feeds the curiosity drive, so the
unexpected is remembered better, as it is in people.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from . import prompts
from .backends import Backend
from .vectors import similarity


@dataclass
class WorldModel:
    prediction: str | None = None
    enabled: bool = True

    def observe(self, actual: str) -> float:
        """Return surprise in [0, 1] for the actual input. 0.5 when there was no prediction."""
        if not self.prediction:
            return 0.5
        s = 1.0 - min(1.0, similarity(self.prediction, actual) * 1.5)
        self.prediction = None
        return max(0.0, s)

    def predict(self, transcript: str, backend: Backend) -> str | None:
        if not self.enabled:
            return None
        text = backend.complete(f"Conversation so far:\n{transcript}", system=prompts.PREDICT, max_tokens=120).strip()
        self.prediction = text or None
        return self.prediction

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "WorldModel":
        return cls(**d)
