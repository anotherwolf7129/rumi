"""The thought stream: a complete record of everything rumi thinks.

Every region writes to the stream, including thoughts that were suppressed
and never reached awareness, background associations, chemical changes and
the raw output of every model call. Each entry is marked as conscious (it
reached the global workspace or is a deliberate decision) or unconscious.
The final answer is kept separately in the Response.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

# Every entry is one of three categories, so you can watch just the thinking.
#   thought    what rumi thinks, conscious or unconscious: ideas that came up,
#              won or lost the competition for awareness, doubts, predictions,
#              insights, decisions
#   body       chemistry, hormones, energy, stress, emotional arousal, surprise
#   mechanics  plumbing: raw model output, attention weights, memory storage
CATEGORIES = ("thought", "body", "mechanics")
VIEWS = ("thoughts", "full", "body")

BODY_REGIONS = {"bloodstream", "hypothalamus", "pituitary", "locus coeruleus", "basal forebrain", "adrenal glands", "amygdala"}
BODY_KINDS = {"surprise", "curiosity drive", "reward prediction error", "thinking budget", "calibration", "stress effect"}
MECHANICS_KINDS = {
    "attention", "broadcast", "recall cue", "spread", "stimulate", "reset", "encode episode", "store traces",
    "protect traces", "habit check", "relay to cortex", "replay episode", "replay", "prune traces", "trace faded",
    "forget", "sleep summary", "predict", "new habit trace", "reinforce",
}


def categorize(region: str, kind: str) -> str:
    if kind.startswith("release ") or region in BODY_REGIONS or kind in BODY_KINDS:
        return "body"
    if kind.startswith("raw ") or " proposes " in kind or kind in MECHANICS_KINDS:
        return "mechanics"
    return "thought"


@dataclass
class Thought:
    seq: int
    phase: str
    region: str
    layer: str  # "conscious" or "unconscious"
    kind: str
    content: str
    data: dict = field(default_factory=dict)
    category: str = "thought"


class Stream:
    def __init__(self) -> None:
        self.events: list[Thought] = []
        self.phase = "perception"

    def set_phase(self, phase: str) -> None:
        self.phase = phase

    def log(self, region: str, kind: str, content: str, *, layer: str = "unconscious", **data: Any) -> Thought:
        t = Thought(len(self.events) + 1, self.phase, region, layer, kind, str(content), _jsonable(data), categorize(region, kind))
        self.events.append(t)
        return t

    def conscious(self, region: str, kind: str, content: str, **data: Any) -> Thought:
        return self.log(region, kind, content, layer="conscious", **data)

    def count(self, layer: str | None = None) -> int:
        return sum(1 for e in self.events if layer is None or e.layer == layer)

    def to_list(self) -> list[dict]:
        return [asdict(e) for e in self.events]

    def render(self, *, view: str = "full", show_prompts: bool = False, width: int = 22, color: bool = False) -> str:
        return render_events(self.events, view=view, show_prompts=show_prompts, width=width, color=color)


def select(events: list[Thought], view: str) -> list[Thought]:
    if view == "thoughts":
        return [e for e in events if e.category == "thought"]
    if view == "body":
        return [e for e in events if e.category == "body"]
    return list(events)


def render_events(events: list[Thought], *, view: str = "full", show_prompts: bool = False, width: int = 22, color: bool = False) -> str:
    """view: "thoughts" (an inner dialogue), "full" (every event, technical) or "body"."""
    if view == "thoughts":
        from .inner_voice import render

        return render(events, color=color)
    lines: list[str] = []
    phase = None
    for e in select(events, view):
        if e.phase != phase:
            phase = e.phase
            lines.append(f"\n=== {phase} ===")
        mark = "◆" if e.layer == "conscious" else "·"
        head = f"{e.seq:>4} {mark} {e.region:<{width}} {e.kind}"
        body = e.content.strip()
        if view == "thoughts":
            body = " ".join(body.split())
            if len(body) > 220:
                body = body[:219] + "…"
        if "\n" in body or len(head) + len(body) > 140:
            lines.append(head)
            lines.extend("         " + ln for ln in body.splitlines())
        else:
            lines.append(f"{head}: {body}")
        if show_prompts and e.data.get("prompt"):
            lines.append("         [prompt]")
            lines.extend("         | " + ln for ln in str(e.data["prompt"]).splitlines())
    return "\n".join(lines).lstrip("\n")


def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [_jsonable(v) for v in x]
    if isinstance(x, float):
        return round(x, 4)
    if isinstance(x, (str, int, bool)) or x is None:
        return x
    return str(x)
