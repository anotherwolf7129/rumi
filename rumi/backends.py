"""Backends are the fast, automatic "specialist" processes.

Right now a backend is a large language model. The rest of rumi only talks to
it through `Backend.complete`, so a backend can later be replaced by models
that rumi trains itself (see the roadmap in docs/ARCHITECTURE.md).
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Callable, Protocol


class Backend(Protocol):
    def complete(self, prompt: str, *, system: str = "", max_tokens: int = 1024) -> str:
        ...


class AnthropicBackend:
    """Calls a Claude model through the Anthropic API."""

    def __init__(self, model: str | None = None, api_key: str | None = None):
        try:
            import anthropic
        except ImportError as e:  # pragma: no cover
            raise ImportError("Install the API client with: pip install 'rumi[anthropic]'") from e
        self._client = anthropic.Anthropic(api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"))
        self.model = model or os.environ.get("RUMI_MODEL", "claude-sonnet-5-5")

    def complete(self, prompt: str, *, system: str = "", max_tokens: int = 1024) -> str:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system:
            kwargs["system"] = system
        msg = self._client.messages.create(**kwargs)
        return "".join(getattr(b, "text", "") for b in msg.content)


class ScriptedBackend:
    """A backend driven by a Python function. Used for tests and offline runs.

    The handler receives (role, prompt, system), where role is the tag that
    every rumi system prompt starts with, such as "intuition" or "critic".
    """

    def __init__(self, handler: Callable[[str, str, str], str]):
        self.handler = handler
        self.calls: list[tuple[str, str]] = []

    def complete(self, prompt: str, *, system: str = "", max_tokens: int = 1024) -> str:
        role = role_of(system)
        self.calls.append((role, prompt))
        return self.handler(role, prompt, system)


ROLE_REGION = {
    "intuition": "temporal cortex",
    "critic": "anterior cingulate",
    "reviser": "prefrontal cortex",
    "curiosity": "VTA",
    "predict": "cerebellum",
    "consolidate": "hippocampus",
    "incubate": "incubation",
    "daydream": "default mode network",
}


class LoggedBackend:
    """Wraps a backend so every call and its raw output go into the thought stream."""

    def __init__(self, inner: Backend):
        self.inner = inner
        self.stream = None
        self.calls = 0

    def complete(self, prompt: str, *, system: str = "", max_tokens: int = 1024) -> str:
        role = role_of(system)
        out = self.inner.complete(prompt, system=system, max_tokens=max_tokens)
        self.calls += 1
        if self.stream is not None:
            self.stream.log(ROLE_REGION.get(role, role), f"raw {role} output", out, role=role, prompt=prompt)
        return out


_ROLE_RE =re.compile(r"^\[role:([a-z_]+)\]")


def role_of(system: str) -> str:
    m = _ROLE_RE.match(system.strip())
    return m.group(1) if m else "unknown"


def extract_json(text: str) -> Any:
    """Pull the first JSON object or array out of a model reply."""
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        text = fence.group(1).strip()
    pairs = [(text.find(o), o, c) for o, c in (("{", "}"), ("[", "]"))]
    for start, opener, closer in sorted(p for p in pairs if p[0] != -1):
        depth = 0
        in_str = False
        esc = False
        for i in range(start, len(text)):
            c = text[i]
            if in_str:
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == '"':
                    in_str = False
                continue
            if c == '"':
                in_str = True
            elif c == opener:
                depth += 1
            elif c == closer:
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start : i + 1])
                    except json.JSONDecodeError:
                        break
    return None
