"""Shared building blocks: proposals, the context every region sees, helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .backends import Backend
    from .brain.chemistry import Chemistry
    from .brain.hippocampus import EpisodicMemory
    from .brain.prefrontal import Workspace
    from .brain.temporal import SemanticMemory
    from .brain.vta import VTA
    from .stream import Stream
    from .unconscious.spreading import Activation


@dataclass
class Proposal:
    source: str
    region: str
    kind: str  # answer, recall, critique, question, wandering, insight
    content: str
    salience: float
    confidence: float = 0.5
    meta: dict = field(default_factory=dict)

    def short(self, n: int = 100) -> str:
        c = self.content.replace("\n", " ")
        return c if len(c) <= n else c[: n - 1] + "…"


@dataclass
class Context:
    input: str
    workspace: "Workspace"
    episodic: "EpisodicMemory"
    semantic: "SemanticMemory"
    chem: "Chemistry"
    vta: "VTA"
    activation: "Activation"
    stream: "Stream"
    transcript: str = ""
    exclude_ids: set[int] = field(default_factory=set)
    seen: set[str] = field(default_factory=set)  # thoughts already had this turn
    traces: Any = None  # TraceMemory: every earlier thought, conscious and unconscious


class Specialist:
    name = "specialist"
    region = "cortex"

    def propose(self, ctx: Context, backend: "Backend") -> list[Proposal]:
        raise NotImplementedError


def build_prompt(ctx: Context, *, include_workspace: bool = True) -> str:
    parts = []
    if ctx.transcript:
        parts.append(f"Recent conversation:\n{ctx.transcript}")
    if include_workspace:
        parts.append(f"Working memory:\n{ctx.workspace.render()}")
    parts.append(f"Current input:\n{ctx.input}")
    return "\n\n".join(parts)


def clean(text: Any) -> str:
    """Tidy model text. Some models write a literal backslash-n instead of a line break."""
    s = str(text or "").strip()
    return s.replace("\\r\\n", "\n").replace("\\n", "\n").replace("\\t", "    ")


def clip(x: Any, lo: float = 0.0, hi: float = 1.0, default: float = 0.5) -> float:
    try:
        return max(lo, min(hi, float(x)))
    except (TypeError, ValueError):
        return default
