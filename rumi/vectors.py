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
    "being one it its this that these those i you he she we they me my your our their do does did "
    "not no yes can could would should will just about what which who whom how why when where".split()
)
_WORD = re.compile(r"[a-z0-9가-힣]+")

Vector = dict[str, float]


def _stem(w: str) -> str:
    """Very rough stemming so 'dreams', 'dreaming' and 'dreamed' meet at 'dream'."""
    if len(w) > 5 and w.endswith("ing"):
        return w[:-3]
    if len(w) > 4 and w.endswith("ed"):
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def embed(text: str) -> Vector:
    # drop stopwords and stray single letters, like the "s" left from "what's"
    words = [_stem(w) for w in _WORD.findall(text.lower()) if w not in _STOP and (len(w) > 1 or not w.isascii())]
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
    a, b = embed(x), embed(y)
    if not a and not b:
        # phrases made only of common words, like "how are you"
        norm = lambda t: " ".join(_WORD.findall(t.lower()))
        return 1.0 if norm(x) and norm(x) == norm(y) else 0.0
    return cosine(a, b)
