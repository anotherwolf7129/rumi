"""Default mode network: mind wandering.

When attention is not fully taken by a task, a network of regions becomes
active and the mind drifts to memories, associations and daydreams. Most
of these thoughts are irrelevant and lose the competition for awareness,
but they are part of thinking, and sometimes one is useful.

rumi's wandering follows whatever spreading activation has primed, plus a
random old memory. If daydreaming is on, it also asks the model for a free
association (one extra call per turn).
"""

from __future__ import annotations

import random
import re

from .. import prompts
from ..backends import Backend
from ..core import Context, Proposal, Specialist
from ..vectors import embed


_GATE_PREFIX = re.compile(r"^\[\d\.\d+\] from [a-z]+: ")
_RESURFACE_KINDS = ("admit answer", "admit critique", "admit question", "admit insight", "predict next input", "insight found")


def _resurfaceable(t) -> bool:
    return t.category == "thought" and t.kind.startswith(_RESURFACE_KINDS) and t.content.strip() not in ("", "(nothing)")


class MindWandering(Specialist):
    name = "wandering"
    region = "default mode network"

    def __init__(self, daydream: bool = False):
        self.daydream = daydream

    def propose(self, ctx: Context, backend: Backend) -> list[Proposal]:
        out: list[Proposal] = []
        input_terms = set(embed(ctx.input))
        now = {max(ctx.exclude_ids)} if ctx.exclude_ids else set()  # only skip the input itself
        for term, level in ctx.activation.top(10, exclude=input_terms)[:3]:
            hits = ctx.episodic.recall(term, k=1, exclude=now)
            link = f" … reminds me of: {hits[0][0].text[:120]}" if hits else ""
            out.append(Proposal(self.name, self.region, "wandering", f"(drifting to '{term}'){link}", 0.05 + 0.3 * level))
        older = [e for e in ctx.episodic.episodes if e.id not in now]
        if len(older) >= 3:
            e = random.Random(ctx.episodic.clock * 7919).choice(older)
            out.append(Proposal(self.name, self.region, "wandering", f"(random memory) {e.text[:140]}", 0.08))
        # Only things rumi actually thought can float back up: answers, doubts,
        # questions, insights, predictions. Not chemistry, raw output, or records
        # of earlier daydreams (a daydream about a daydream is just noise).
        traces = [t for t in ctx.traces.traces if _resurfaceable(t)] if ctx.traces is not None else []
        if traces:
            rng = random.Random(ctx.episodic.clock * 104729 + len(traces))
            t = rng.choice(traces)
            text = _GATE_PREFIX.sub("", t.content)
            out.append(Proposal(self.name, self.region, "wandering", f"(an old thought from turn {t.turn}) {text[:140]}", 0.04 + 0.1 * t.strength))
        if self.daydream:
            text = backend.complete(f"Current input:\n{ctx.input}", system=prompts.DAYDREAM, max_tokens=120).strip()
            if text:
                out.append(Proposal(self.name, self.region, "wandering", f"(daydream) {text}", 0.15))
        if not out:
            ctx.stream.log(self.region, "wandering", "mind is quiet")
        return out
