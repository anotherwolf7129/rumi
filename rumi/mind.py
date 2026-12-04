"""The Mind runs one thinking cycle per input.

1. Perceive. Compare the input with the world model's prediction (surprise).
2. Encode the input as an episode, more salient if it was surprising.
3. Fast pass. Recall and Intuition compete for the workspace.
4. The monitor checks confidence. If it is high enough and one quick critic
   pass finds nothing serious, answer now.
5. Otherwise deliberate. Critic, Curiosity and Recall respond to the
   broadcast, the Reviser integrates them, and the monitor checks again,
   until rumi is confident, stops improving, or runs out of budget.
6. Act, remember the reply, and predict what comes next.
7. Every so often, sleep and consolidate.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .backends import Backend
from .drives import Drives
from .memory import EpisodicMemory, SemanticMemory
from .monitor import Monitor
from .sleep import SleepReport, sleep
from .specialists import Context, Critic, Curiosity, Intuition, Recall, Reviser
from .workspace import Proposal, Workspace
from .world_model import WorldModel


@dataclass
class Response:
    text: str
    kind: str  # "answer" or "question"
    confidence: float
    cycles: int
    stop_reason: str
    surprise: float
    trace: list[list[dict]] = field(default_factory=list)

    def explain(self) -> str:
        lines = [
            f"surprise {self.surprise:.2f} | deliberation cycles {self.cycles} | stopped: {self.stop_reason} | confidence {self.confidence:.2f}"
        ]
        for i, b in enumerate(self.trace):
            lines.append(f"broadcast {i}:")
            for p in b:
                lines.append(f"  {p['kind']:<9} {p['source']:<9} {p['salience']:.2f}  {p['content']}")
        return "\n".join(lines)


def best_exists(ws: Workspace) -> bool:
    return ws.best_answer() is not None


def _worst(proposals: list[Proposal]) -> float:
    return max((p.meta.get("severity", 0.0) for p in proposals if p.kind == "critique"), default=0.0)


class Mind:
    def __init__(
        self,
        backend: Backend,
        *,
        episodic: EpisodicMemory | None = None,
        semantic: SemanticMemory | None = None,
        drives: Drives | None = None,
        monitor: Monitor | None = None,
        world: WorldModel | None = None,
        workspace_capacity: int = 4,
        sleep_every: int = 20,
    ):
        self.backend = backend
        self.episodic = episodic or EpisodicMemory()
        self.semantic = semantic or SemanticMemory()
        self.drives = drives or Drives()
        self.monitor = monitor or Monitor()
        self.world = world or WorldModel()
        self.workspace = Workspace(capacity=workspace_capacity)
        self.sleep_every = sleep_every
        self.turns = 0
        self.recall = Recall()
        self.intuition = Intuition()
        self.critic = Critic()
        self.curiosity = Curiosity()
        self.reviser = Reviser()
        self._last_raw_conf: float | None = None
        self._last_reply_id: int | None = None

    # ---- thinking -------------------------------------------------------

    def step(self, text: str) -> Response:
        surprise = self.world.observe(text)
        self.drives.observe_surprise(surprise)
        prior = self._dialogue(6)
        ep = self.episodic.add("user", text, salience=0.4 + 0.6 * surprise, surprise=surprise)

        self.workspace.clear()
        ctx = Context(
            input=text,
            workspace=self.workspace,
            episodic=self.episodic,
            semantic=self.semantic,
            drives=self.drives,
            transcript=self._render(prior),
            exclude_ids={e.id for e in prior} | {ep.id},
        )

        # Fast pass
        self.workspace.compete(self.recall.propose(ctx, self.backend) + self.intuition.propose(ctx, self.backend))
        raw, conf = self._confidence()
        prev = None
        cycle = 0
        worst = 0.0
        keep, reason = self.monitor.decide(cycle, conf, prev, worst)

        # A quick look at a confident gut answer, the way slow thinking lazily
        # monitors fast thinking. Only a serious problem wakes up deliberation.
        checked = False
        if not keep and best_exists(self.workspace) and self.monitor.check_fast:
            new = self.critic.propose(ctx, self.backend)
            self.workspace.compete(new)
            worst = _worst(new)
            checked = True
            keep, reason = self.monitor.decide(cycle, conf, prev, worst)

        # Slow pass
        while keep:
            cycle += 1
            skip_critic = checked and cycle == 1
            new = (
                ([] if skip_critic else self.critic.propose(ctx, self.backend))
                + self.curiosity.propose(ctx, self.backend)
                + self.recall.propose(ctx, self.backend)
            )
            self.workspace.compete(new)
            if not skip_critic:
                worst = _worst(new)
            keep, reason = self.monitor.decide(cycle, conf, prev, worst)
            if not keep:
                break
            self.workspace.compete(self.reviser.propose(ctx, self.backend))
            prev = conf
            raw, conf = self._confidence()

        # Act
        best = self.workspace.best_answer()
        questions = self.workspace.of_kind("question")
        q = max(questions, key=lambda p: p.salience) if questions else None
        if q and (best is None or (conf < self.monitor.threshold and q.salience >= 0.5)):
            out, kind = q.content, "question"
        elif best:
            out, kind = best.content, "answer"
        else:
            out, kind = "I don't know yet.", "answer"

        if worst >= 0.5:
            crit = max(self.workspace.of_kind("critique") or [Proposal("", "", "", 0)], key=lambda p: p.meta.get("severity", 0))
            if crit.content:
                self.episodic.add("thought", f"Doubt about my answer: {crit.content}", salience=0.3 + 0.5 * worst)
        reply = self.episodic.add("rumi", out, salience=0.4)
        self._last_reply_id = reply.id
        self._last_raw_conf = raw

        self.world.predict(self._render(self._dialogue(6)), self.backend)
        self.turns += 1
        if self.sleep_every and self.turns % self.sleep_every == 0:
            self.sleep()

        return Response(
            text=out,
            kind=kind,
            confidence=conf,
            cycles=cycle,
            stop_reason=reason,
            surprise=surprise,
            trace=[
                [{"kind": p.kind, "source": p.source, "salience": round(p.salience, 3), "content": p.short()} for p in b]
                for b in self.workspace.broadcasts
            ],
        )

    def feedback(self, outcome: float) -> float:
        """Tell rumi how its last reply went (1 good, 0 bad). Returns the reward prediction error."""
        if self._last_raw_conf is None:
            return 0.0
        outcome = max(0.0, min(1.0, outcome))
        self.monitor.calibrate(self._last_raw_conf, outcome)
        rpe = self.drives.reward(outcome, self.monitor.adjust(self._last_raw_conf))
        for e in self.episodic.episodes:
            if e.id == self._last_reply_id:
                e.salience = min(1.0, e.salience + 0.5 * abs(rpe))
                verdict = "worked" if outcome >= 0.5 else "was wrong or unhelpful"
                self.episodic.add("thought", f"My reply \"{e.text[:200]}\" {verdict}.", salience=0.5 + 0.5 * abs(rpe))
        return rpe

    def sleep(self) -> SleepReport:
        return sleep(self.episodic, self.semantic, self.backend)

    # ---- helpers --------------------------------------------------------

    def _confidence(self) -> tuple[float, float]:
        best = self.workspace.best_answer()
        if best is None:
            return 0.0, 0.0
        return best.confidence, self.monitor.adjust(best.confidence)

    def _dialogue(self, n: int):
        return [e for e in self.episodic.episodes if e.kind in ("user", "rumi")][-n:]

    @staticmethod
    def _render(eps) -> str:
        return "\n".join(f"{'Them' if e.kind == 'user' else 'Me'}: {e.text}" for e in eps)

    # ---- persistence ----------------------------------------------------

    def state(self) -> dict:
        return {
            "version": 1,
            "turns": self.turns,
            "episodic": self.episodic.to_dict(),
            "semantic": self.semantic.to_dict(),
            "drives": self.drives.to_dict(),
            "monitor": self.monitor.to_dict(),
            "world": self.world.to_dict(),
        }

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.state(), ensure_ascii=False, indent=1))

    @classmethod
    def load(cls, path: str | Path, backend: Backend, **kwargs) -> "Mind":
        p = Path(path)
        if not p.exists():
            return cls(backend, **kwargs)
        d = json.loads(p.read_text())
        m = cls(
            backend,
            episodic=EpisodicMemory.from_dict(d["episodic"]),
            semantic=SemanticMemory.from_dict(d["semantic"]),
            drives=Drives.from_dict(d["drives"]),
            monitor=Monitor.from_dict(d["monitor"]),
            world=WorldModel.from_dict(d["world"]),
            **kwargs,
        )
        m.turns = d.get("turns", 0)
        return m
