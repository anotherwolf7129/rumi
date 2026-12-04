"""Thalamus: the relay station between the senses and the cortex.

Nearly all sensory input passes through the thalamus, which routes it and
gates how strongly it reaches the cortex. rumi's thalamus classifies the
input so other regions know what kind of thing arrived.
"""

from __future__ import annotations

import re

from ..stream import Stream

_WH = re.compile(r"^(what|why|how|when|where|who|which|is|are|can|could|should|would|do|does|did|will)\b", re.I)
_GREET = re.compile(r"^(hi|hello|hey|yo|good (morning|evening|night)|안녕)", re.I)
_CMD = re.compile(r"^(make|write|build|tell|give|show|list|explain|find|create|help)\b", re.I)


class Thalamus:
    region = "thalamus"

    def relay(self, text: str, s: Stream) -> dict:
        t = text.strip()
        if _GREET.match(t):
            kind = "greeting"
        elif t.endswith("?") or t.endswith("까") or _WH.match(t):
            kind = "question"
        elif _CMD.match(t):
            kind = "request"
        else:
            kind = "statement"
        info = {"input_kind": kind, "chars": len(t), "words": len(t.split())}
        s.log(self.region, "relay to cortex", f"incoming {kind}, {info['words']} words", **info)
        return info
