"""Backends are the fast, automatic "specialist" processes.

Right now a backend is a large language model. The rest of rumi only talks to
it through `Backend.complete`, so a backend can later be replaced by models
that rumi trains itself (see the roadmap in docs/ARCHITECTURE.md).
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from typing import Any, Callable, Protocol


class Backend(Protocol):
    def complete(self, prompt: str, *, system: str = "", max_tokens: int = 1024) -> str:
        ...


# Roles whose replies must be JSON. Local servers can be asked to enforce that.
JSON_ROLES = {"intuition", "critic", "reviser", "curiosity", "incubate", "consolidate"}
_THINK = re.compile(r"<think>.*?</think>", re.S)


def _post_json(url: str, payload: dict, headers: dict | None = None, timeout: float = 300) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", **(headers or {})},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        body = e.read().decode(errors="replace")[:500]
        raise RuntimeError(f"{url} returned HTTP {e.code}: {body}") from e
    except urllib.error.URLError as e:
        raise RuntimeError(
            f"Could not reach {url} ({e.reason}). Is the model server running? For Ollama, open the Ollama app or run `ollama serve`."
        ) from e


class OllamaBackend:
    """Runs an open model locally through Ollama (https://ollama.com). Free, no API key."""

    def __init__(self, model: str | None = None, host: str | None = None):
        self.model = model or os.environ.get("RUMI_MODEL", "qwen2.5:7b")
        self.host = (host or os.environ.get("OLLAMA_HOST", "http://localhost:11434")).rstrip("/")
        if not self.host.startswith("http"):
            self.host = "http://" + self.host
        # Learned on the fly for models that think before answering.
        self.think_off = False  # send think=false on every call
        self.min_tokens = 0  # model does not accept think=false, so give it more room instead

    def complete(self, prompt: str, *, system: str = "", max_tokens: int = 1024) -> str:
        url = f"{self.host}/api/chat"
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"num_predict": max(max_tokens, self.min_tokens)},
        }
        if role_of(system) in JSON_ROLES:
            payload["format"] = "json"
        if self.think_off:
            payload["think"] = False
        try:
            text = self._text(_post_json(url, payload))
        except RuntimeError as e:
            if "HTTP 404" in str(e) and "not found" in str(e):
                raise RuntimeError(self._missing_model_help()) from e
            raise
        if text:
            return text
        # Reasoning models can spend the whole token budget thinking and say
        # nothing. Try again without thinking and with more room.
        retry = dict(payload, think=False, options={"num_predict": max(max_tokens * 4, 1024)})
        try:
            text = self._text(_post_json(url, retry))
            if text:
                self.think_off = True
        except RuntimeError as e:
            if "think" not in str(e).lower():
                raise
            retry.pop("think")
            text = self._text(_post_json(url, retry))
            if text:
                self.min_tokens = retry["options"]["num_predict"]
        return text

    def installed_models(self) -> list[str]:
        try:
            with urllib.request.urlopen(f"{self.host}/api/tags", timeout=10) as r:
                return [m.get("name", "") for m in json.loads(r.read().decode()).get("models", [])]
        except Exception:
            return []

    def _missing_model_help(self) -> str:
        have = self.installed_models()
        if have:
            return (
                f"the model '{self.model}' is not downloaded. Models you have: {', '.join(have)}. "
                f"Quit with /quit and start again with: rumi --model {have[0]}"
            )
        return f"the model '{self.model}' is not downloaded and you have no models yet. Run: ollama pull {self.model}"

    @staticmethod
    def _text(data: dict) -> str:
        return _THINK.sub("", (data.get("message") or {}).get("content") or "").strip()


class OpenAICompatibleBackend:
    """Any server that speaks the OpenAI chat format: LM Studio, llama.cpp, vLLM, Ollama's /v1, and others."""

    def __init__(self, model: str | None = None, base_url: str | None = None, api_key: str | None = None):
        self.model = model or os.environ.get("RUMI_MODEL", "local-model")
        self.base_url = (base_url or os.environ.get("RUMI_BASE_URL", "http://localhost:1234/v1")).rstrip("/")
        self.api_key = api_key or os.environ.get("RUMI_API_KEY", "")

    def complete(self, prompt: str, *, system: str = "", max_tokens: int = 1024) -> str:
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        data = _post_json(
            f"{self.base_url}/chat/completions",
            {"model": self.model, "messages": messages, "max_tokens": max_tokens},
            headers,
        )
        choices = data.get("choices") or [{}]
        return _THINK.sub("", (choices[0].get("message") or {}).get("content") or "").strip()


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
