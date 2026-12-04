"""Locus coeruleus: the brainstem source of noradrenaline.

Surprise and emotional arousal make it fire, which raises alertness and
changes the "gain" of cortical processing. Higher gain makes attention
sharper, so strong signals win more decisively over weak ones.
"""

from __future__ import annotations

from ..stream import Stream
from .chemistry import Chemistry


class LocusCoeruleus:
    region = "locus coeruleus"

    def respond(self, surprise: float, arousal: float, chem: Chemistry, s: Stream) -> None:
        amount = 0.35 * surprise + 0.3 * arousal - 0.12
        chem.release("noradrenaline", amount, s, self.region, f"surprise {surprise:.2f}, arousal {arousal:.2f}")

    def gain(self, chem: Chemistry, s: Stream) -> float:
        g = 0.6 + 1.2 * chem["noradrenaline"]
        s.log(self.region, "attention gain", f"gain {g:.2f} ({'focused' if g > 1.1 else 'diffuse' if g < 0.9 else 'normal'})")
        return g
