"""Incubation.

When people set a problem aside, they often solve it later without trying.
When rumi answers with low confidence, the question goes into incubation.
Between turns rumi keeps working on it in the background, and if it finds a
clearly better answer, that insight pops into awareness on the next turn.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from .. import prompts
from ..backends import Backend, extract_json
from ..brain.temporal import SemanticMemory
from ..core import clean, clip
from ..stream import Stream


@dataclass
class Problem:
    id: int
    question: str
    answer: str
    confidence: float
    attempts: int = 0


@dataclass
class Incubator:
    problems: list[Problem] = field(default_factory=list)
    insights: list[dict] = field(default_factory=list)
    next_id: int = 1
    max_attempts: int = 3
    max_problems: int = 5

    def add(self, question: str, answer: str, confidence: float, s: Stream) -> None:
        self.problems.append(Problem(self.next_id, question, answer, confidence))
        self.next_id += 1
        self.problems = self.problems[-self.max_problems :]
        s.log("incubation", "set aside", f"not sure enough ({confidence:.2f}), will keep thinking about: {question[:140]}", question=question, confidence=confidence)

    def incubate(self, backend: Backend, semantic: SemanticMemory, s: Stream) -> None:
        if not self.problems:
            s.log("incubation", "idle", "nothing incubating")
            return
        p = min(self.problems, key=lambda x: x.attempts)
        p.attempts += 1
        beliefs = "\n".join(f"- {b.text}" for b, _ in semantic.recall(p.question, k=5)) or "(none)"
        prompt = f"Question set aside earlier:\n{p.question}\n\nAnswer given then (confidence {p.confidence:.2f}):\n{p.answer}\n\nRelevant beliefs:\n{beliefs}"
        data = extract_json(backend.complete(prompt, system=prompts.INCUBATE)) or {}
        insight = data.get("insight")
        conf = clip(data.get("confidence"), default=0.0)
        if insight and conf > p.confidence + 0.1:
            self.insights.append({"question": p.question, "insight": clean(insight), "confidence": conf})
            self.problems.remove(p)
            s.log("incubation", "insight found", f"{insight} (confidence {conf:.2f}, was {p.confidence:.2f})", text=clean(insight), question=p.question)
        elif p.attempts >= self.max_attempts:
            self.problems.remove(p)
            s.log("incubation", "gave up", f"no better idea after {p.attempts} tries: {p.question[:120]}", question=p.question)
        else:
            s.log("incubation", "still working", f"attempt {p.attempts}, nothing better yet: {p.question[:120]}", question=p.question)

    def take_insights(self) -> list[dict]:
        out, self.insights = self.insights, []
        return out

    def to_dict(self) -> dict:
        return {
            "problems": [asdict(p) for p in self.problems],
            "insights": self.insights,
            "next_id": self.next_id,
            "max_attempts": self.max_attempts,
            "max_problems": self.max_problems,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Incubator":
        return cls(
            [Problem(**p) for p in d.get("problems", [])],
            d.get("insights", []),
            d.get("next_id", 1),
            d.get("max_attempts", 3),
            d.get("max_problems", 5),
        )
