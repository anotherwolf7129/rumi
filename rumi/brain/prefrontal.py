"""Prefrontal cortex: working memory, goals and deliberate reasoning.

Working memory holds only a few items (about four). Together with parietal
cortex, the prefrontal cortex forms the network most linked to the global
workspace, where information becomes conscious and available everywhere.
Slow, deliberate reasoning (the Reviser) works on what is held there.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from .. import prompts
from ..backends import Backend, extract_json
from ..core import Context, Proposal, Specialist, build_prompt, clip


@dataclass
class Workspace:
    capacity: int = 4
    base_capacity: int = 4
    contents: list[Proposal] = field(default_factory=list)
    broadcasts: list[list[Proposal]] = field(default_factory=list)

    def clear(self) -> None:
        self.contents = []
        self.broadcasts = []

    def snapshot(self) -> None:
        self.broadcasts.append([replace(p, meta=dict(p.meta)) for p in self.contents])

    def of_kind(self, kind: str) -> list[Proposal]:
        return [p for p in self.contents if p.kind == kind]

    def best_answer(self) -> Proposal | None:
        answers = self.of_kind("answer")
        return max(answers, key=lambda p: (p.confidence, p.salience)) if answers else None

    def render(self) -> str:
        if not self.contents:
            return "(empty)"
        return "\n".join(
            f"- [{p.kind} from {p.source}, salience {p.salience:.2f}"
            + (f", confidence {p.confidence:.2f}" if p.kind == "answer" else "")
            + f"] {p.content}"
            for p in self.contents
        )


class Reviser(Specialist):
    """Slow thinking: integrate everything in working memory into a better answer."""

    name = "reviser"
    region = "prefrontal cortex"

    def propose(self, ctx: Context, backend: Backend) -> list[Proposal]:
        data = extract_json(backend.complete(build_prompt(ctx), system=prompts.REVISER, max_tokens=2048)) or {}
        answer = str(data.get("answer") or "").strip()
        if not answer:
            return []
        c = clip(data.get("confidence"))
        return [Proposal(self.name, self.region, "answer", answer, 0.55 + 0.45 * c, confidence=c)]
