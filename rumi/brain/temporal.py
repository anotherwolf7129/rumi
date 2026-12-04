"""Temporal cortex: concepts, meaning and fast pattern completion.

The temporal lobes hold semantic knowledge, built slowly from many episodes.
rumi keeps two structures here. SemanticMemory holds beliefs distilled
during sleep. ConceptGraph links words that occur together, which is the
network that spreading activation runs over.

Intuition lives here too. Fast intuitive answers are a kind of pattern
completion from stored knowledge. This placement is a loose analogy (fast
intuition draws on much of the cortex).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from .. import prompts
from ..backends import Backend, extract_json
from ..core import Context, Proposal, Specialist, build_prompt, clean, clip
from ..stream import Stream
from ..vectors import cosine, embed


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

    def upsert(self, text: str, confidence: float, sources: list[int] | None = None, t: int = 0, s: Stream | None = None) -> Belief:
        sources = sources or []
        v = embed(text)
        best, best_sim = None, 0.0
        for b in self.beliefs:
            sim = cosine(v, embed(b.text))
            if sim > best_sim:
                best, best_sim = b, sim
        if best is not None and best_sim >= self.merge_threshold:
            old = best.confidence
            best.confidence = clip(best.confidence + (1 - best.confidence) * confidence * 0.5, hi=0.99)
            best.support += 1
            best.sources = sorted(set(best.sources) | set(sources))
            best.updated = t
            if len(text) > len(best.text):
                best.text = text
            if s:
                s.log("temporal cortex", "strengthen belief", f"{best.text} (confidence {old:.2f} → {best.confidence:.2f}, support {best.support})", text=best.text)
            return best
        b = Belief(self.next_id, text, clip(confidence, hi=0.99), sources=list(sources), updated=t)
        self.next_id += 1
        self.beliefs.append(b)
        if s:
            s.log("temporal cortex", "new belief", f"{b.text} (confidence {b.confidence:.2f})", text=b.text)
        return b

    def weaken(self, belief_id: int, amount: float) -> None:
        for b in self.beliefs:
            if b.id == belief_id:
                b.confidence = clip(b.confidence - amount)
        self.beliefs = [b for b in self.beliefs if b.confidence > 0.05]

    def recall(self, query: str, k: int = 5) -> list[tuple[Belief, float]]:
        qv = embed(query)
        scored = [(b, cosine(qv, embed(b.text)) * (0.5 + 0.5 * b.confidence)) for b in self.beliefs]
        scored = [x for x in scored if x[1] > 0]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:k]

    def to_dict(self) -> dict:
        return {"merge_threshold": self.merge_threshold, "next_id": self.next_id, "beliefs": [asdict(b) for b in self.beliefs]}

    @classmethod
    def from_dict(cls, d: dict) -> "SemanticMemory":
        return cls(d.get("merge_threshold", 0.75), [Belief(**b) for b in d.get("beliefs", [])], d.get("next_id", 1))


@dataclass
class ConceptGraph:
    """Words linked by how often they appear together."""

    edges: dict[str, dict[str, float]] = field(default_factory=dict)
    max_terms: int = 12

    def add_text(self, text: str, weight: float = 1.0) -> None:
        terms = list(embed(text).keys())[: self.max_terms]
        for t in terms:
            self.edges.setdefault(t, {})
        for i, a in enumerate(terms):
            for b in terms[i + 1 :]:
                self.edges[a][b] = self.edges[a].get(b, 0.0) + weight
                self.edges[b][a] = self.edges[b].get(a, 0.0) + weight

    def neighbors(self, term: str) -> dict[str, float]:
        nb = self.edges.get(term, {})
        total = sum(nb.values())
        return {k: v / total for k, v in nb.items()} if total else {}

    def to_dict(self) -> dict:
        return {"edges": self.edges, "max_terms": self.max_terms}

    @classmethod
    def from_dict(cls, d: dict) -> "ConceptGraph":
        return cls(d.get("edges", {}), d.get("max_terms", 12))


class Intuition(Specialist):
    """Fast thinking: one shot, no deliberation."""

    name = "intuition"
    region = "temporal cortex"

    def propose(self, ctx: Context, backend: Backend) -> list[Proposal]:
        data = extract_json(backend.complete(build_prompt(ctx), system=prompts.INTUITION)) or {}
        answer = clean(data.get("answer"))
        if not answer:
            ctx.stream.log(self.region, "intuition", "no gut answer")
            return []
        c = clip(data.get("confidence"))
        return [Proposal(self.name, self.region, "answer", answer, 0.5 + 0.5 * c, confidence=c)]
