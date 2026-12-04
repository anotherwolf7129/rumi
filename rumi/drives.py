"""Drives: the value signals that steer attention and learning.

Surprise is prediction error from the world model. Curiosity follows
learning progress, meaning how fast surprise is falling, so rumi is drawn to
things it is getting better at predicting rather than to pure noise.
Reward prediction error works like the dopamine signal. It is the gap between
the feedback rumi got and the confidence it expected to deserve.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class Drives:
    surprise: float = 0.0
    fast_error: float = 0.5
    slow_error: float = 0.5
    curiosity: float = 0.5
    last_rpe: float = 0.0

    def observe_surprise(self, s: float) -> None:
        self.surprise = s
        self.fast_error = 0.5 * self.fast_error + 0.5 * s
        self.slow_error = 0.9 * self.slow_error + 0.1 * s
        progress = self.slow_error - self.fast_error  # positive when errors are falling
        self.curiosity = max(0.05, min(1.0, 0.5 + progress + 0.3 * s))

    def reward(self, value: float, expected: float) -> float:
        self.last_rpe = value - expected
        return self.last_rpe

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Drives":
        return cls(**d)
