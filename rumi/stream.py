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


@dataclass
class Thought:
    seq: int
    phase: str
    region: str
    layer: str  # "conscious" or "unconscious"
    kind: str
    content: str
    data: dict = field(default_factory=dict)


class Stream:
    def __init__(self) -> None:
        self.events: list[Thought] = []
        self.phase = "perception"

    def set_phase(self, phase: str) -> None:
        self.phase = phase

    def log(self, region: str, kind: str, content: str, *, layer: str = "unconscious", **data: Any) -> Thought:
        t = Thought(len(self.events) + 1, self.phase, region, layer, kind, str(content), _jsonable(data))
        self.events.append(t)
        return t

    def conscious(self, region: str, kind: str, content: str, **data: Any) -> Thought:
        return self.log(region, kind, content, layer="conscious", **data)

    def count(self, layer: str | None = None) -> int:
        return sum(1 for e in self.events if layer is None or e.layer == layer)

    def to_list(self) -> list[dict]:
        return [asdict(e) for e in self.events]

    def render(self, *, show_prompts: bool = False, width: int = 22) -> str:
        return render_events(self.events, show_prompts=show_prompts, width=width)


def render_events(events: list[Thought], *, show_prompts: bool = False, width: int = 22) -> str:
    lines: list[str] = []
    phase = None
    for e in events:
        if e.phase != phase:
            phase = e.phase
            lines.append(f"\n=== {phase} ===")
        mark = "◆" if e.layer == "conscious" else "·"
        head = f"{e.seq:>4} {mark} {e.region:<{width}} {e.kind}"
        body = e.content.strip()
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
