"""Cerebellum: prediction.

The cerebellum builds forward models that predict what will happen next,
best known for movement and timing, and increasingly linked to prediction in
thought and language too. rumi's world model lives here. It predicts what
the other person will say next and measures surprise when they speak.
Placing a conversational world model only here is a simplification
(prediction happens across the whole cortex).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from .. import prompts
from ..backends import Backend
from ..stream import Stream
from ..vectors import similarity


@dataclass
class Cerebellum:
    prediction: str | None = None
    enabled: bool = True

    def observe(self, actual: str, s: Stream) -> float:
        if not self.prediction:
            s.log("cerebellum", "surprise", "no prediction was made, assuming medium surprise (0.50)")
            return 0.5
        surprise = max(0.0, 1.0 - min(1.0, similarity(self.prediction, actual) * 1.5))
        s.log("cerebellum", "surprise", f"{surprise:.2f} (I predicted: {self.prediction})")
        self.prediction = None
        return surprise

    def predict(self, transcript: str, backend: Backend, s: Stream) -> str | None:
        if not self.enabled:
            s.log("cerebellum", "predict", "prediction turned off")
            return None
        text = backend.complete(f"Conversation so far:\n{transcript}", system=prompts.PREDICT, max_tokens=120).strip()
        self.prediction = text or None
        s.log("cerebellum", "predict next input", text or "(nothing)", text=text)
        return self.prediction

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Cerebellum":
        return cls(**d)
