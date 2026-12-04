"""Pituitary gland: the hormone gland under the hypothalamus.

The pituitary does no thinking itself. It turns signals from the
hypothalamus into hormones that act on the whole body. Under stress it
releases ACTH, which makes the adrenal glands release cortisol (the HPA
axis). In rumi that cortisol then narrows working memory and shortens
deliberation, as stress does to the prefrontal cortex.
"""

from __future__ import annotations

from ..stream import Stream
from .chemistry import Chemistry


class Pituitary:
    region = "pituitary"

    def secrete_acth(self, amount: float, chem: Chemistry, s: Stream, why: str) -> None:
        s.log(self.region, "secrete ACTH", f"signal to adrenal glands, strength {amount:.2f}")
        chem.release("cortisol", 0.8 * amount, s, "adrenal glands", f"via ACTH, {why}")
