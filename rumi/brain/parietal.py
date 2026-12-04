"""Parietal cortex: attention.

Parietal cortex helps decide what gets attended to. Here it reweights every
proposal by how relevant it is to the current input, sharpened or blurred by
the noradrenaline gain from the locus coeruleus. High acetylcholine makes
memories count for less than fresh thinking about the input.
"""

from __future__ import annotations

from ..core import Context, Proposal
from ..vectors import similarity


class Parietal:
    region = "parietal cortex"

    def attend(self, proposals: list[Proposal], ctx: Context, gain: float) -> list[Proposal]:
        ach = ctx.chem["acetylcholine"]
        for p in proposals:
            before = p.salience
            rel = min(1.0, similarity(p.content, ctx.input) * 2)
            x = before * (0.75 + 0.5 * rel)
            if p.kind in ("recall", "wandering"):
                x *= 1.2 - 0.4 * ach
            x = max(0.0, min(1.0, x)) ** gain  # gain above 1 sharpens, below 1 flattens
            p.salience = max(0.0, min(1.0, x))
            ctx.stream.log(
                self.region,
                "attention",
                f"{p.kind} from {p.source}: {before:.2f} → {p.salience:.2f} (relevance {rel:.2f}) | {p.short(70)}",
                before=before,
                after=p.salience,
                relevance=rel,
            )
        return proposals
