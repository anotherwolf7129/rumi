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


# ---------------------------------------------------------------------------
# Thought traces: every line of the thought stream, kept as memory.
#
# The brain leaves a trace of far more than it ever recalls. During sleep,
# connections strengthened during the day are scaled back overall, so weak
# traces disappear while strong ones survive (the synaptic homeostasis
# hypothesis). rumi keeps every thought from every turn, conscious and
# unconscious, and sleep scales all of them down and removes the faint ones.
# Unconscious traces start weak and fade within a couple of nights. Conscious
# ones start stronger and last longer. Traces from turns that mattered (a
# surprise, strong feedback) are partly protected.
# ---------------------------------------------------------------------------


@dataclass
class Trace:
    turn: int
    seq: int
    phase: str
    layer: str
    region: str
    kind: str
    content: str
    strength: float
    category: str = "thought"


def _initial_strength(layer: str, kind: str) -> float:
    if layer == "conscious":
        return 0.4
    if kind.startswith("raw "):
        return 0.2  # what a specialist actually produced
    if kind.startswith(("suppress", "faded")):
        return 0.1  # thoughts that lost the competition
    return 0.08  # background bookkeeping, chemistry, attention weights


@dataclass
class TraceMemory:
    traces: list[Trace] = field(default_factory=list)
    importance: dict[str, float] = field(default_factory=dict)  # turn -> how much that turn mattered
    capacity: int = 20000
    floor: float = 0.05
    conscious_keep: float = 0.75
    unconscious_keep: float = 0.5

    def store(self, events, turn: int, importance: float = 0.0) -> int:
        for e in events:
            self.traces.append(
                Trace(turn, e.seq, e.phase, e.layer, e.region, e.kind, e.content[:2000], _initial_strength(e.layer, e.kind), getattr(e, "category", "thought"))
            )
        key = str(turn)
        self.importance[key] = max(self.importance.get(key, 0.0), clip(importance))
        if len(self.traces) > self.capacity:
            self.traces.sort(key=lambda t: t.strength)
            self.traces = sorted(self.traces[len(self.traces) - self.capacity :], key=lambda t: (t.turn, t.seq))
        return len(events)

    def mark(self, turn: int, importance: float) -> None:
        key = str(turn)
        self.importance[key] = min(1.0, self.importance.get(key, 0.0) + clip(importance))

    def prune(self, s: Stream) -> dict:
        """Sleep: scale every trace down, drop repeats and anything too faint."""
        before = len(self.traces)
        if not before:
            s.log("hippocampus", "prune traces", "no thought traces yet")
            return {"before": 0, "after": 0, "removed": 0}
        # 1. repeats: identical thoughts within one turn collapse into the strongest copy
        best: dict[tuple, Trace] = {}
        for t in self.traces:
            k = (t.turn, t.region, t.kind, t.content)
            if k not in best or t.strength > best[k].strength:
                best[k] = t
        repeats = before - len(best)
        survivors = sorted(best.values(), key=lambda t: (t.turn, t.seq))
        # 2. downscaling, softened for turns that mattered
        kept: list[Trace] = []
        faded: dict[str, int] = {}
        examples: list[Trace] = []
        for t in survivors:
            base = self.conscious_keep if t.layer == "conscious" else self.unconscious_keep
            imp = self.importance.get(str(t.turn), 0.0)
            t.strength *= base + (1 - base) * imp * 0.6
            if t.strength >= self.floor:
                kept.append(t)
            else:
                faded[t.region] = faded.get(t.region, 0) + 1
                if len(examples) < 5:
                    examples.append(t)
        self.traces = kept
        live = {str(t.turn) for t in kept}
        self.importance = {k: v for k, v in self.importance.items() if k in live}
        removed = before - len(kept)
        by_region = ", ".join(f"{r} {n}" for r, n in sorted(faded.items(), key=lambda x: -x[1])[:8])
        s.log(
            "hippocampus",
            "prune traces",
            f"{before} traces → {len(kept)} ({repeats} repeats merged, {removed - repeats} faded below {self.floor})"
            + (f"\nfaded most from: {by_region}" if by_region else ""),
        )
        for t in examples:
            s.log("hippocampus", "trace faded", f"turn {t.turn}, {t.region} {t.kind}: {t.content[:120]}")
        return {"before": before, "after": len(kept), "removed": removed, "repeats": repeats}

    def search(self, query: str, k: int = 10, layer: str | None = None) -> list[tuple[Trace, float]]:
        qv = embed(query)
        scored = []
        for t in self.traces:
            if layer and t.layer != layer:
                continue
            sim = cosine(qv, embed(t.content))
            if sim > 0:
                scored.append((t, sim * (0.5 + t.strength)))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:k]

    def counts(self) -> dict:
        c = sum(1 for t in self.traces if t.layer == "conscious")
        return {"total": len(self.traces), "conscious": c, "unconscious": len(self.traces) - c, "turns": len({t.turn for t in self.traces})}

    def to_dict(self) -> dict:
        return {
            "traces": [asdict(t) for t in self.traces],
            "importance": self.importance,
            "capacity": self.capacity,
            "floor": self.floor,
            "conscious_keep": self.conscious_keep,
            "unconscious_keep": self.unconscious_keep,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "TraceMemory":
        return cls(
            [Trace(**t) for t in d.get("traces", [])],
            d.get("importance", {}),
            d.get("capacity", 20000),
            d.get("floor", 0.05),
            d.get("conscious_keep", 0.75),
            d.get("unconscious_keep", 0.5),
        )
