"""Render the thought stream as an inner dialogue.

Each thought is spoken by an inner voice in plain language: Intuition gives
its gut answer, the Critic objects, Memory recalls, Daydream drifts, the
Self-check decides whether to keep thinking. ◆ marks thoughts that reached
awareness. · marks thoughts that stayed unconscious, and in a terminal they
are shown dimmed. Body and mechanics events are not shown here (see /body
and /full).
"""

from __future__ import annotations

import re
import textwrap

from .stream import Thought

VOICES = {
    "intuition": "Intuition",
    "reviser": "Reasoning",
    "critic": "Critic",
    "curiosity": "Curiosity",
    "recall": "Memory",
    "wandering": "Daydream",
    "incubation": "Back of mind",
}

PHASES = {
    "between turns": "in the background, before you spoke",
    "perception": "hearing you",
    "habit": "habit",
    "fast": "first thoughts",
    "slow": "thinking it over",
    "action": "deciding",
    "after": "afterwards",
    "sleep": "asleep",
    "idle": "idle",
    "feedback": "after your feedback",
}

_DRIFT = re.compile(r"^\(drifting to '([^']+)'\)(?: … reminds me of: (.*))?$", re.S)
_OLD = re.compile(r"^\(an old thought from turn (\d+)\) (.*)$", re.S)
_RANDOM = re.compile(r"^\(random memory\) (.*)$", re.S)
_DAYDREAM = re.compile(r"^\(daydream\) (.*)$", re.S)
_RECALL = re.compile(r"^(They said|I said|I thought|I believe|Earlier): (.*)$", re.S)

REPEATABLE_ONCE = {"Nothing comes to mind.", "Nothing I need to ask.", "No gut feeling about this one."}

NAME_W = 13
WRAP = 96
MAX_TEXT = 320


def _pct(x) -> str:
    try:
        return f"{round(float(x) * 100)}%"
    except (TypeError, ValueError):
        return "?"


def _short(s: str, n: int = MAX_TEXT) -> str:
    s = " ".join(str(s).split())
    return s if len(s) <= n else s[: n - 1] + "…"


def _lower_first(s: str) -> str:
    return s[:1].lower() + s[1:] if s and not s[:2].isupper() else s


def _say(proposal_kind: str, text: str, data: dict) -> tuple[str, str]:
    """What a proposal sounds like as a thought, plus a short note."""
    if proposal_kind == "answer":
        return f'"{_short(text)}"', f"sure: {_pct(data.get('confidence'))}"
    if proposal_kind == "critique":
        return f"Wait, {_lower_first(_short(text))}", f"serious: {_pct(data.get('severity'))}"
    if proposal_kind == "question":
        q = _short(text)
        return (q if q.endswith("?") else q + "?"), "wants to ask you"
    if proposal_kind == "insight":
        return f"Oh! {_short(text)}", ""
    if proposal_kind == "recall":
        m = _RECALL.match(text)
        if m:
            who, what = m.groups()
            lead = {"They said": "You told me", "I said": "I said", "I thought": "I thought", "I believe": "I believe", "Earlier": "Earlier"}[who]
            return f'{lead}: "{_short(what, 200)}"', ""
        return _short(text), ""
    if proposal_kind == "wandering":
        m = _DRIFT.match(text)
        if m:
            term, memory = m.groups()
            return (f'…{term}… that reminds me of "{_short(memory, 160)}"' if memory else f"…{term}…"), ""
        m = _OLD.match(text)
        if m:
            return f'Something I thought earlier: "{_short(m.group(2), 160)}"', ""
        m = _RANDOM.match(text)
        if m:
            return f'Out of nowhere: "{_short(m.group(1), 160)}"', ""
        m = _DAYDREAM.match(text)
        if m:
            return _short(m.group(1)), ""
        return _short(text), ""
    return _short(text), ""


def _metacognition(d: dict) -> str:
    c = _pct(d.get("confidence"))
    decision, reason = d.get("decision"), d.get("reason", "")
    if decision == "answer":
        return f"I'm {c} sure. That's enough, I'll answer."
    if decision == "think":
        if reason == "found a problem":
            return f"I'm {c} sure, but something's wrong. Let me think it over."
        return f"Only {c} sure. Let me think it over."
    if decision == "revised":
        return f"That's better. {_pct(d.get('previous'))} → {c} sure."
    if decision == "stop":
        if reason == "confident":
            return f"{c} sure now. That will do."
        if reason == "no longer improving":
            return f"It isn't getting any better ({c}). I'll go with what I have."
        if reason == "out of thinking budget":
            return f"I've thought about this long enough ({c} sure)."
    return f"{c} sure."


def lines_for(e: Thought) -> list[tuple[str, str, str, str]]:
    """Return [(voice, layer, text, note)] for one event, or [] to skip it."""
    d, k, L = e.data, e.kind, e.layer
    if k.startswith(("admit ", "suppress ", "faded ")):
        pk = d.get("proposal_kind", k.split(" ", 1)[1])
        voice = VOICES.get(d.get("source", ""), str(d.get("source", e.region)).title())
        text, note = _say(pk, d.get("text", e.content), d)
        if k.startswith("suppress"):
            note = "no room" if d.get("why") == "workspace full" else "pushed aside"
        elif k.startswith("faded"):
            note = "slipping out of mind"
        return [(voice, L, text, note)]
    if k == "metacognition":
        return [("Self-check", L, _metacognition(d), "")]
    if k == "conflict check":
        return [("Critic", L, "Looks fine to me.", "")]
    if k == "curiosity":
        return [("Curiosity", L, "Nothing I need to ask.", "")]
    if k == "recall":
        return [("Memory", L, "Nothing comes to mind.", "")]
    if k == "intuition":
        return [("Intuition", L, "No gut feeling about this one.", "")]
    if k in ("wandering", "idle", "insight surfaces", "feedback"):
        return []  # quiet mind, nothing incubating, duplicates of other lines
    if k == "deliberation":
        return [("", "rule", f"round {d.get('cycle', '?')}", "")]
    if k.startswith("decide to say"):
        kind = d.get("answer_kind", "answer")
        text = {"question": "I'll ask a question instead of answering.", "habit": "Saying it out of habit."}.get(kind, "I'll say that.")
        return [("Decision", L, text, "")]
    if k == "predict next input":
        t = d.get("text") or ""
        return [("Expectation", L, f'You\'ll probably say something like: "{_short(t, 200)}"', "")] if t else []
    if k == "primed":
        terms = d.get("terms") or []
        if not terms:
            return []
        return [("Associations", L, f"{', '.join(terms[:6])} {'is' if len(terms) == 1 else 'are'} on my mind now.", "")]
    if k == "set aside":
        return [("Back of mind", L, "I'm not sure about this one. I'll keep turning it over.", "")]
    if k == "still working":
        return [("Back of mind", L, f'Still mulling over "{_short(d.get("question", ""), 100)}"… nothing yet.', "")]
    if k == "insight found":
        return [("Back of mind", L, f'Got it! About "{_short(d.get("question", ""), 80)}": {_short(d.get("text", ""))}', "")]
    if k == "gave up":
        return [("Back of mind", L, f'Letting go of "{_short(d.get("question", ""), 100)}". No better idea came.', "")]
    if k == "automatic response":
        return [("Habit", L, f'I know this one: "{_short(d.get("text", ""))}"', "")]
    if k == "new belief":
        return [("Memory", L, f"I've come to believe: {_short(d.get('text', e.content))}", "")]
    if k == "strengthen belief":
        return [("Memory", L, f"More sure now that {_lower_first(_short(d.get('text', e.content)))}", "")]
    return [(e.region.title(), L, _short(e.content), "")]


def render(events: list[Thought], color: bool = False) -> str:
    DIM, BOLD, RESET = ("\033[2m", "\033[1m", "\033[0m") if color else ("", "", "")
    out: list[str] = []
    phase = None
    said: set[tuple[str, str]] = set()  # the same small remark twice in a turn adds nothing
    indent = " " * (4 + NAME_W + 1)
    for e in events:
        if e.category != "thought":
            continue
        rows = lines_for(e)
        if not rows:
            continue
        if e.phase != phase:
            phase = e.phase
            out.append(f"\n{BOLD}── {PHASES.get(phase, phase)} ──{RESET}")
        for voice, layer, text, note in rows:
            if layer == "rule":
                out.append(f"{DIM}   · · · {text} · · ·{RESET}")
                continue
            if text in REPEATABLE_ONCE:
                if (voice, text) in said:
                    continue
                said.add((voice, text))
            mark = "◆" if layer == "conscious" else "·"
            tail = f"  ({note})" if note else ""
            room = WRAP - len(indent)
            if voice == "Daydream" and layer != "conscious":
                # passing daydreams get one line each
                if len(text) + len(tail) > room:
                    text = text[: max(10, room - len(tail) - 1)] + "…"
                body = [text + tail]
            else:
                body = textwrap.wrap(text + tail, room) or [""]
            head = f"  {mark} {voice:<{NAME_W}} "
            if layer == "conscious":
                out.append(f"{BOLD}{head}{RESET}{body[0]}")
            else:
                out.append(f"{DIM}{head}{body[0]}{RESET}")
            for more in body[1:]:
                out.append(f"{'' if layer == 'conscious' else DIM}{indent}{more}{'' if layer == 'conscious' else RESET}")
    return "\n".join(out).lstrip("\n")
