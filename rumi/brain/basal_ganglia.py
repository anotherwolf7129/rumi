"""Basal ganglia: the gate into working memory.

The basal ganglia select which competing signals get through, letting
some into prefrontal working memory and holding the rest back. Here every
proposal competes for a place in the workspace. Winners are broadcast and
become conscious. Losers are suppressed and never reach awareness, but they
are still recorded in the thought stream.
"""

from __future__ import annotations

from ..core import Proposal
from ..stream import Stream
from .prefrontal import Workspace


def _info(p: Proposal) -> dict:
    return {"source": p.source, "text": p.content, "proposal_kind": p.kind, "salience": p.salience,
            "confidence": p.confidence, "severity": p.meta.get("severity", 0.0)}


class BasalGanglia:
    region = "basal ganglia"

    def __init__(self, threshold: float = 0.2, decay: float = 0.8):
        self.threshold = threshold
        self.decay = decay

    def gate(self, ws: Workspace, proposals: list[Proposal], s: Stream) -> list[Proposal]:
        held = {id(p) for p in ws.contents}
        for p in ws.contents:
            p.salience *= self.decay
        pool = ws.contents + list(proposals)
        pool.sort(key=lambda p: p.salience, reverse=True)
        admitted: list[Proposal] = []
        for p in pool:
            if len(admitted) < ws.capacity and p.salience >= self.threshold:
                admitted.append(p)
        kept = {id(p) for p in admitted}
        for p in pool:
            if id(p) in kept:
                if id(p) not in held:
                    s.conscious(self.region, f"admit {p.kind}", f"[{p.salience:.2f}] from {p.source}: {p.content}", **_info(p))
            elif id(p) in held:
                s.log(self.region, f"faded {p.kind}", f"[{p.salience:.2f}] from {p.source}, dropped out of awareness: {p.short(160)}", **_info(p))
            else:
                why = "below threshold" if p.salience < self.threshold else "workspace full"
                s.log(self.region, f"suppress {p.kind}", f"[{p.salience:.2f}] from {p.source}, never reached awareness ({why}): {p.content}", why=why, **_info(p))
        ws.contents = admitted
        ws.snapshot()
        s.conscious("global workspace", "broadcast", ws.render())
        return admitted
