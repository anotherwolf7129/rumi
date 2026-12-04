"""The global workspace.

Many specialist processes run in parallel and send proposals. Only a few fit
on the stage at once (capacity defaults to 4, close to human working memory).
Proposals compete on salience. The winners are "broadcast", meaning every
specialist sees them in the next cycle. Whatever is not refreshed fades.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace


@dataclass
class Proposal:
    source: str
    kind: str  # answer, recall, critique, question, prediction
    content: str
    salience: float
    confidence: float = 0.5
    meta: dict = field(default_factory=dict)

    def short(self, n: int = 90) -> str:
        c = self.content.replace("\n", " ")
        return c if len(c) <= n else c[: n - 1] + "…"


@dataclass
class Workspace:
    capacity: int = 4
    decay: float = 0.8
    contents: list[Proposal] = field(default_factory=list)
    broadcasts: list[list[Proposal]] = field(default_factory=list)

    def clear(self) -> None:
        self.contents = []
        self.broadcasts = []

    def compete(self, proposals: list[Proposal]) -> list[Proposal]:
        for p in self.contents:
            p.salience *= self.decay
        pool = self.contents + list(proposals)
        pool.sort(key=lambda p: p.salience, reverse=True)
        self.contents = pool[: self.capacity]
        self.broadcasts.append([replace(p, meta=dict(p.meta)) for p in self.contents])
        return self.contents

    def of_kind(self, kind: str) -> list[Proposal]:
        return [p for p in self.contents if p.kind == kind]

    def best_answer(self) -> Proposal | None:
        answers = self.of_kind("answer")
        if not answers:
            return None
        return max(answers, key=lambda p: (p.confidence, p.salience))

    def render(self) -> str:
        if not self.contents:
            return "(empty)"
        return "\n".join(
            f"- [{p.kind} from {p.source}, salience {p.salience:.2f}"
            + (f", confidence {p.confidence:.2f}" if p.kind == "answer" else "")
            + f"] {p.content}"
            for p in self.contents
        )
