"""Specialist processes that propose content for the global workspace.

Each specialist sees the same broadcast (the workspace) and offers proposals.
Some need the language model, and one (Recall) is pure memory lookup.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from . import prompts
from .backends import Backend, extract_json
from .drives import Drives
from .memory import EpisodicMemory, SemanticMemory
from .workspace import Proposal, Workspace


@dataclass
class Context:
    input: str
    workspace: Workspace
    episodic: EpisodicMemory
    semantic: SemanticMemory
    drives: Drives
    transcript: str = ""
    exclude_ids: set[int] = field(default_factory=set)


def _prompt(ctx: Context, *, include_workspace: bool = True) -> str:
    parts = []
    if ctx.transcript:
        parts.append(f"Recent conversation:\n{ctx.transcript}")
    if include_workspace:
        parts.append(f"Working memory:\n{ctx.workspace.render()}")
    parts.append(f"Current input:\n{ctx.input}")
    return "\n\n".join(parts)


def _num(x, default: float = 0.5) -> float:
    try:
        return max(0.0, min(1.0, float(x)))
    except (TypeError, ValueError):
        return default


class Specialist:
    name = "specialist"

    def propose(self, ctx: Context, backend: Backend) -> list[Proposal]:
        raise NotImplementedError


class Recall(Specialist):
    """Memory cued by whatever is currently being thought about."""

    name = "recall"

    def __init__(self, k: int = 3):
        self.k = k

    def propose(self, ctx: Context, backend: Backend) -> list[Proposal]:
        cue = ctx.input
        best = ctx.workspace.best_answer()
        if best:
            cue += " " + best.content
        out: list[Proposal] = []
        shown = {p.meta.get("ref") for p in ctx.workspace.contents}
        for b, score in ctx.semantic.recall(cue, k=self.k):
            if ("belief", b.id) in shown:
                continue
            out.append(Proposal(self.name, "recall", f"I believe: {b.text}", salience=0.3 + 0.6 * score, meta={"ref": ("belief", b.id)}))
        for ep, score in ctx.episodic.recall(cue, k=self.k, exclude=ctx.exclude_ids):
            if ("episode", ep.id) in shown:
                continue
            who = {"user": "They said", "rumi": "I said", "thought": "I thought"}.get(ep.kind, "Earlier")
            out.append(Proposal(self.name, "recall", f"{who}: {ep.text}", salience=0.2 + 0.6 * score, meta={"ref": ("episode", ep.id)}))
        return out


class Intuition(Specialist):
    """Fast thinking. One shot, no deliberation."""

    name = "intuition"

    def propose(self, ctx: Context, backend: Backend) -> list[Proposal]:
        data = extract_json(backend.complete(_prompt(ctx), system=prompts.INTUITION)) or {}
        answer = str(data.get("answer") or "").strip()
        if not answer:
            return []
        c = _num(data.get("confidence"))
        return [Proposal(self.name, "answer", answer, salience=0.5 + 0.5 * c, confidence=c)]


class Critic(Specialist):
    name = "critic"

    def propose(self, ctx: Context, backend: Backend) -> list[Proposal]:
        if ctx.workspace.best_answer() is None:
            return []
        data = extract_json(backend.complete(_prompt(ctx), system=prompts.CRITIC)) or {}
        flaw = data.get("flaw")
        sev = _num(data.get("severity"), 0.0)
        if not flaw or sev <= 0.05:
            return []
        return [Proposal(self.name, "critique", str(flaw), salience=0.4 + 0.6 * sev, meta={"severity": sev})]


class Reviser(Specialist):
    """Slow thinking. Integrates the broadcast into a better answer."""

    name = "reviser"

    def propose(self, ctx: Context, backend: Backend) -> list[Proposal]:
        data = extract_json(backend.complete(_prompt(ctx), system=prompts.REVISER, max_tokens=2048)) or {}
        answer = str(data.get("answer") or "").strip()
        if not answer:
            return []
        c = _num(data.get("confidence"))
        return [Proposal(self.name, "answer", answer, salience=0.55 + 0.45 * c, confidence=c)]


class Curiosity(Specialist):
    name = "curiosity"

    def propose(self, ctx: Context, backend: Backend) -> list[Proposal]:
        data = extract_json(backend.complete(_prompt(ctx), system=prompts.CURIOSITY)) or {}
        q = data.get("question")
        if not q:
            return []
        value = _num(data.get("value"), 0.0)
        # Curiosity is stronger when the drive is high.
        sal = value * (0.6 + 0.4 * ctx.drives.curiosity)
        return [Proposal(self.name, "question", str(q), salience=sal, confidence=value)]
