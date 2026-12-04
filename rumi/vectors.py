"""Tiny dependency-free text similarity.

This is deliberately simple (bag of words with cosine similarity). It is good
enough for memory retrieval at this stage and can be replaced with learned
embeddings later without touching the memory code.
"""

from __future__ import annotations

import math
import re
from collections import Counter

_STOP = set(
    "a an the and or but if then so of to in on at by for with from as is are was were be been "
    "being it its this that these those i you he she we they me my your our their do does did "
    "not no yes can could would should will just about what which who whom how why when where".split()
)
_WORD = re.compile(r"[a-z0-9가-힣]+")

Vector = dict[str, float]


def embed(text: str) -> Vector:
    words = [w for w in _WORD.findall(text.lower()) if w not in _STOP]
    if not words:
        return {}
    counts = Counter(words)
    norm = math.sqrt(sum(v * v for v in counts.values()))
    return {w: v / norm for w, v in counts.items()}


def cosine(a: Vector, b: Vector) -> float:
    if not a or not b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    return sum(v * b.get(k, 0.0) for k, v in a.items())


def similarity(x: str, y: str) -> float:
    return cosine(embed(x), embed(y))
