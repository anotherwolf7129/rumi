"""Basal forebrain: the main source of acetylcholine for the cortex.

Acetylcholine rises with expected uncertainty. When it is high, the brain
leans on fresh input and leans less on what memory predicts.
"""

from __future__ import annotations

from ..stream import Stream
from .chemistry import Chemistry


class BasalForebrain:
    region = "basal forebrain"

    def signal_uncertainty(self, confidence: float, chem: Chemistry, s: Stream) -> None:
        chem.release("acetylcholine", (0.5 - confidence) * 0.4, s, self.region, f"confidence {confidence:.2f}")
