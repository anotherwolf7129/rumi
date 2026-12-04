"""Hippocampus: fast episodic memory, recall, and replay during sleep.

The hippocampus records specific events at once. Recall is cued by the
current thought and reconstructs the past rather than replaying it exactly.
During sleep it replays important and surprising episodes so the cortex can
slowly absorb them as general knowledge (complementary learning systems).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

from .. import prompts
from ..backends import Backend, extract_json
from ..core import Context, Proposal, Specialist, clip
from ..stream import Stream
from ..vectors import cosine, embed
from .temporal import ConceptGraph, SemanticMemory


@dataclass
class Episode:
    id: int
    t: int
    kind: str  # "user", "rumi" or "thought"
    text: str
    salience: float = 0.5
    surprise: float = 0.0
    consolidated: bool = False


@dataclass
class EpisodicMemory:
    capacity: int = 2000
    half_life: float = 50.0
    episodes: list[Episode] = field(default_factory=list)
    clock: int = 0

    def encode(self, kind: str, text: str, s: Stream | None = None, salience: float = 0.5, surprise: float = 0.0) -> Episode:
        self.clock += 1
        ep = Episode(self.clock, self.clock, kind, text, clip(salience), clip(surprise))
        self.episodes.append(ep)
        if s is not None:
            s.log("hippocampus", "encode episode", f"#{ep.id} ({kind}, salience {ep.salience:.2f}) {text[:160]}")
        return ep

    def _score(self, ep: Episode, qv: dict) -> float:
        sim = cosine(qv, embed(ep.text))
        if sim <= 0:
            return 0.0
        recency = math.exp(-(self.clock - ep.t) / self.half_life)
        return 0.6 * sim + 0.25 * recency + 0.15 * ep.salience

    def recall(self, query: str, k: int = 5, exclude: set[int] | None = None) -> list[tuple[Episode, float]]:
        qv = embed(query)
        exclude = exclude or set()
        scored = [(ep, self._score(ep, qv)) for ep in self.episodes if ep.id not in exclude]
        scored = [x for x in scored if x[1] > 0]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:k]

    def unconsolidated(self) -> list[Episode]:
        return [e for e in self.episodes if not e.consolidated]

    def mark_consolidated(self, ids: set[int]) -> None:
        for e in self.episodes:
            if e.id in ids:
                e.consolidated = True

    def forget(self) -> list[Episode]:
        over = len(self.episodes) - self.capacity
        if over <= 0:
            return []
        candidates = sorted((e for e in self.episodes if e.consolidated), key=lambda e: e.salience)[:over]
        drop = {e.id for e in candidates}
        self.episodes = [e for e in self.episodes if e.id not in drop]
        return candidates

    def to_dict(self) -> dict:
        return {"capacity": self.capacity, "half_life": self.half_life, "clock": self.clock, "episodes": [asdict(e) for e in self.episodes]}

    @classmethod
    def from_dict(cls, d: dict) -> "EpisodicMemory":
        return cls(d.get("capacity", 2000), d.get("half_life", 50.0), [Episode(**e) for e in d.get("episodes", [])], d.get("clock", 0))


class Recall(Specialist):
    """Cue-driven recall from both memory systems, biased by primed concepts."""

    name = "recall"
    region = "hippocampus"

    def __init__(self, k: int = 3):
        self.k = k

    def propose(self, ctx: Context, backend: Backend) -> list[Proposal]:
        cue = ctx.input
        best = ctx.workspace.best_answer()
        if best:
            cue += " " + best.content
        primed = [t for t, _ in ctx.activation.top(4)]
        if primed:
            cue += " " + " ".join(primed)
        ctx.stream.log(self.region, "recall cue", cue[:200], primed=primed)
        shown = {tuple(p.meta.get("ref", ())) for p in ctx.workspace.contents}
        out: list[Proposal] = []
        for b, score in ctx.semantic.recall(cue, k=self.k):
            if ("belief", b.id) in shown:
                continue
            out.append(Proposal(self.name, "temporal cortex", "recall", f"I believe: {b.text}", 0.3 + 0.6 * score, meta={"ref": ["belief", b.id]}))
        for ep, score in ctx.episodic.recall(cue, k=self.k, exclude=ctx.exclude_ids):
            if ("episode", ep.id) in shown:
                continue
            who = {"user": "They said", "rumi": "I said", "thought": "I thought"}.get(ep.kind, "Earlier")
            out.append(Proposal(self.name, self.region, "recall", f"{who}: {ep.text}", 0.2 + 0.6 * score, meta={"ref": ["episode", ep.id]}))
        if not out:
            ctx.stream.log(self.region, "recall", "nothing came to mind")
        return out


@dataclass
class SleepReport:
    replayed: int = 0
    beliefs: list[str] = field(default_factory=list)
    forgotten: int = 0


def replay(episodic: EpisodicMemory, semantic: SemanticMemory, graph: ConceptGraph, backend: Backend, s: Stream, batch: int = 40) -> SleepReport:
    report = SleepReport()
    pending = episodic.unconsolidated()
    if not pending:
        s.log("hippocampus", "replay", "nothing new to replay")
        return report
    pending.sort(key=lambda e: e.salience + e.surprise, reverse=True)
    for start in range(0, len(pending), batch):
        chunk = pending[start : start + batch]
        for e in chunk:
            s.log("hippocampus", "replay episode", f"#{e.id} (priority {e.salience + e.surprise:.2f}) {e.text[:160]}")
        lines = "\n".join(f"[{e.id}] ({e.kind}, salience {e.salience:.2f}) {e.text}" for e in chunk)
        data = extract_json(backend.complete(f"Episodes:\n{lines}", system=prompts.CONSOLIDATE, max_tokens=2048))
        valid = {e.id for e in chunk}
        if isinstance(data, dict):
            data = data.get("beliefs", [])
        if isinstance(data, list):
            for item in data:
                if not isinstance(item, dict) or not item.get("belief"):
                    continue
                srcs = [int(x) for x in item.get("sources", []) if str(x).isdigit() and int(x) in valid]
                b = semantic.upsert(str(item["belief"]), clip(item.get("confidence")), srcs, t=episodic.clock, s=s)
                graph.add_text(b.text, weight=0.5)
                report.beliefs.append(b.text)
        episodic.mark_consolidated(valid)
        report.replayed += len(chunk)
    for e in episodic.forget():
        s.log("hippocampus", "forget", f"#{e.id} faded (salience {e.salience:.2f}) {e.text[:120]}")
        report.forgotten += 1
    return report
