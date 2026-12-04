"""Two memory systems, after complementary learning systems theory.

EpisodicMemory plays the hippocampus. It records specific events at once,
tagged with how salient and surprising they were.

SemanticMemory plays the neocortex. It holds general beliefs that are only
written during sleep (see sleep.py), when episodes are replayed and distilled.
Recall in both is reconstructive. It is cued by similarity to what is being
thought about now, weighted by recency and salience.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

from .vectors import embed, cosine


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

    def add(self, kind: str, text: str, salience: float = 0.5, surprise: float = 0.0) -> Episode:
        self.clock += 1
        ep = Episode(
            id=self.clock,
            t=self.clock,
            kind=kind,
            text=text,
            salience=_clip(salience),
            surprise=_clip(surprise),
        )
        self.episodes.append(ep)
        return ep

    def _score(self, ep: Episode, qv: dict) -> float:
        sim = cosine(qv, embed(ep.text))
        recency = math.exp(-(self.clock - ep.t) / self.half_life)
        return 0.6 * sim + 0.25 * recency + 0.15 * ep.salience if sim > 0 else 0.0

    def recall(self, query: str, k: int = 5, exclude: set[int] | None = None) -> list[tuple[Episode, float]]:
        qv = embed(query)
        exclude = exclude or set()
        scored = [(ep, self._score(ep, qv)) for ep in self.episodes if ep.id not in exclude]
        scored = [s for s in scored if s[1] > 0]
        scored.sort(key=lambda s: s[1], reverse=True)
        return scored[:k]

    def recent(self, n: int = 6) -> list[Episode]:
        return self.episodes[-n:]

    def unconsolidated(self) -> list[Episode]:
        return [e for e in self.episodes if not e.consolidated]

    def mark_consolidated(self, ids: set[int]) -> None:
        for e in self.episodes:
            if e.id in ids:
                e.consolidated = True

    def forget(self) -> int:
        """Drop the least salient consolidated episodes once over capacity."""
        over = len(self.episodes) - self.capacity
        if over <= 0:
            return 0
        candidates = sorted((e for e in self.episodes if e.consolidated), key=lambda e: e.salience)
        drop = {e.id for e in candidates[:over]}
        self.episodes = [e for e in self.episodes if e.id not in drop]
        return len(drop)

    def to_dict(self) -> dict:
        return {
            "capacity": self.capacity,
            "half_life": self.half_life,
            "clock": self.clock,
            "episodes": [asdict(e) for e in self.episodes],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "EpisodicMemory":
        return cls(
            capacity=d.get("capacity", 2000),
            half_life=d.get("half_life", 50.0),
            clock=d.get("clock", 0),
            episodes=[Episode(**e) for e in d.get("episodes", [])],
        )


@dataclass
class Belief:
    id: int
    text: str
    confidence: float
    support: int = 1
    sources: list[int] = field(default_factory=list)
    updated: int = 0


@dataclass
class SemanticMemory:
    merge_threshold: float = 0.75
    beliefs: list[Belief] = field(default_factory=list)
    next_id: int = 1

    def upsert(self, text: str, confidence: float, sources: list[int] | None = None, t: int = 0) -> Belief:
        sources = sources or []
        v = embed(text)
        best, best_sim = None, 0.0
        for b in self.beliefs:
            s = cosine(v, embed(b.text))
            if s > best_sim:
                best, best_sim = b, s
        if best is not None and best_sim >= self.merge_threshold:
            # Repeated evidence strengthens a belief, the way spaced repetition does.
            best.confidence = _clip(best.confidence + (1 - best.confidence) * confidence * 0.5, hi=0.99)
            best.support += 1
            best.sources = sorted(set(best.sources) | set(sources))
            best.updated = t
            if len(text) > len(best.text):
                best.text = text
            return best
        b = Belief(id=self.next_id, text=text, confidence=_clip(confidence, hi=0.99), sources=list(sources), updated=t)
        self.next_id += 1
        self.beliefs.append(b)
        return b

    def weaken(self, belief_id: int, amount: float) -> None:
        for b in self.beliefs:
            if b.id == belief_id:
                b.confidence = _clip(b.confidence - amount)
        self.beliefs = [b for b in self.beliefs if b.confidence > 0.05]

    def recall(self, query: str, k: int = 5) -> list[tuple[Belief, float]]:
        qv = embed(query)
        scored = [(b, cosine(qv, embed(b.text)) * (0.5 + 0.5 * b.confidence)) for b in self.beliefs]
        scored = [s for s in scored if s[1] > 0]
        scored.sort(key=lambda s: s[1], reverse=True)
        return scored[:k]

    def to_dict(self) -> dict:
        return {"merge_threshold": self.merge_threshold, "next_id": self.next_id, "beliefs": [asdict(b) for b in self.beliefs]}

    @classmethod
    def from_dict(cls, d: dict) -> "SemanticMemory":
        return cls(
            merge_threshold=d.get("merge_threshold", 0.75),
            next_id=d.get("next_id", 1),
            beliefs=[Belief(**b) for b in d.get("beliefs", [])],
        )


def _clip(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, float(x)))
