"""Amygdala: fast, rough emotional appraisal.

The amygdala tags incoming information as emotionally important before slow
analysis happens. Emotional events are remembered better, and threats raise
alertness and trigger the stress response through the hypothalamus.

rumi's amygdala is deliberately crude and quick (word lists, punctuation),
like the "low road" from the thalamus to the amygdala.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..stream import Stream

POSITIVE = set(
    "love great good thanks thank awesome happy glad nice amazing perfect excellent fun beautiful "
    "excited wonderful 좋아 감사 고마워 최고 행복".split()
)
NEGATIVE = set(
    "hate bad wrong terrible awful sad angry annoyed upset worse worst hurt broken fail failed stupid "
    "useless disappointed 싫어 별로 짜증 화나 슬퍼".split()
)
THREAT = set(
    "danger dangerous urgent emergency help attack threat die dying kill afraid scared panic deadline "
    "crisis 위험 긴급 도와줘".split()
)
_WORD = re.compile(r"[a-z가-힣']+")


@dataclass
class Appraisal:
    valence: float
    arousal: float
    threat: float


class Amygdala:
    region = "amygdala"

    def appraise(self, text: str, s: Stream) -> Appraisal:
        words = _WORD.findall(text.lower())
        pos = sum(w in POSITIVE for w in words)
        neg = sum(w in NEGATIVE for w in words)
        thr = sum(w in THREAT for w in words)
        bangs = text.count("!")
        caps = sum(1 for w in text.split() if len(w) > 2 and w.isupper())
        n = max(1, len(words))
        valence = max(-1.0, min(1.0, (pos - neg) / max(1, pos + neg) if pos + neg else 0.0))
        arousal = min(1.0, (pos + neg + 2 * thr) / n * 3 + 0.15 * bangs + 0.2 * caps)
        threat = min(1.0, thr * 0.4 + (0.1 if bangs >= 2 else 0.0))
        a = Appraisal(valence, arousal, threat)
        s.log(
            self.region,
            "appraise",
            f"valence {valence:+.2f}, arousal {arousal:.2f}, threat {threat:.2f}"
            + (f" (positive {pos}, negative {neg}, threat words {thr})" if pos + neg + thr else " (emotionally neutral)"),
            valence=valence,
            arousal=arousal,
            threat=threat,
        )
        return a
