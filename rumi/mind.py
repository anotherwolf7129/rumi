"""The Mind wires the brain regions together and runs one turn of thinking.

Phases of a turn, all recorded in the thought stream:

between turns  chemicals drift back, homeostasis, activation keeps spreading,
               incubation works on unsolved problems, sleep if tired
perception     thalamus relays, cerebellum measures surprise, amygdala
               appraises, locus coeruleus and HPA axis respond, the
               hippocampus encodes, activation spreads from the input
habit          basal ganglia check for an automatic response
fast           recall, intuition, mind wandering and insights compete for
               the workspace; one quick conflict check
slow           critic, curiosity and recall respond to the broadcast, the
               prefrontal reviser integrates, the monitor decides when to stop
action         choose what to say
after          remember the reply, predict what comes next, spend energy

The answer is returned separately from the stream.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .backends import Backend, LoggedBackend
from .brain.amygdala import Amygdala
from .brain.basal_forebrain import BasalForebrain
from .brain.basal_ganglia import BasalGanglia
from .brain.cerebellum import Cerebellum
from .brain.chemistry import Chemistry
from .brain.cingulate import Critic, Monitor
from .brain.default_mode import MindWandering
from .brain.hippocampus import EpisodicMemory, Recall, SleepReport, TraceMemory, replay
from .brain.hypothalamus import Hypothalamus
from .brain.locus_coeruleus import LocusCoeruleus
from .brain.parietal import Parietal
from .brain.pituitary import Pituitary
from .brain.prefrontal import Reviser, Workspace
from .brain.temporal import ConceptGraph, Intuition, SemanticMemory
from .brain.thalamus import Thalamus
from .brain.vta import VTA, Curiosity
from .core import Context, Proposal, Specialist
from .stream import Stream, Thought, render_events
from .unconscious.habits import Habits
from .unconscious.incubation import Incubator
from .unconscious.spreading import Activation
from .vectors import similarity


@dataclass
class Response:
    answer: str
    kind: str  # "answer", "question" or "habit"
    confidence: float
    cycles: int
    stop_reason: str
    surprise: float
    thoughts: list[Thought] = field(default_factory=list)
    insights: list[dict] = field(default_factory=list)

    @property
    def text(self) -> str:
        return self.answer

    def thought_stream(self, view: str = "thoughts", show_prompts: bool = False, color: bool = False) -> str:
        """view: "thoughts" (default, an inner dialogue), "full" (every event, technical) or "body"."""
        return render_events(self.thoughts, view=view, show_prompts=show_prompts, color=color)

    def summary(self) -> str:
        th = [t for t in self.thoughts if t.category == "thought"]
        c = sum(1 for t in th if t.layer == "conscious")
        hidden = len(self.thoughts) - len(th)
        rounds = "answered on first thought" if self.cycles == 0 and self.kind != "habit" else (
            "answered out of habit" if self.kind == "habit" else f"thought it over {self.cycles} time{'s' if self.cycles != 1 else ''}")
        return (
            f"{len(th)} thoughts: {c} reached awareness, {len(th) - c} stayed unconscious · {rounds} · "
            f"{round(self.confidence * 100)}% sure · {hidden} body and mechanics events hidden (/body, /full)"
        )


class Mind:
    def __init__(self, backend: Backend, *, daydream: bool = False, **state):
        self.backend = LoggedBackend(backend)
        # memory and slow-changing state
        self.episodic: EpisodicMemory = state.get("episodic") or EpisodicMemory()
        self.semantic: SemanticMemory = state.get("semantic") or SemanticMemory()
        self.graph: ConceptGraph = state.get("graph") or ConceptGraph()
        self.activation: Activation = state.get("activation") or Activation()
        self.chem: Chemistry = state.get("chem") or Chemistry()
        self.vta: VTA = state.get("vta") or VTA()
        self.monitor: Monitor = state.get("monitor") or Monitor()
        self.cerebellum: Cerebellum = state.get("cerebellum") or Cerebellum()
        self.hypothalamus: Hypothalamus = state.get("hypothalamus") or Hypothalamus()
        self.habits: Habits = state.get("habits") or Habits()
        self.incubator: Incubator = state.get("incubator") or Incubator()
        self.traces: TraceMemory = state.get("traces") or TraceMemory()
        self.turns: int = state.get("turns", 0)
        # regions without lasting state
        self.workspace = Workspace()
        self.thalamus = Thalamus()
        self.amygdala = Amygdala()
        self.pituitary = Pituitary()
        self.lc = LocusCoeruleus()
        self.basal_forebrain = BasalForebrain()
        self.parietal = Parietal()
        self.bg = BasalGanglia()
        self.recall = Recall()
        self.intuition = Intuition()
        self.wandering = MindWandering(daydream=daydream)
        self.critic = Critic()
        self.curiosity = Curiosity()
        self.reviser = Reviser()
        self._last: dict | None = None

    # ------------------------------------------------------------------ turn

    def step(self, text: str) -> Response:
        s = Stream()
        self.backend.stream = s
        self.backend.calls = 0

        s.set_phase("between turns")
        self._background(s)

        s.set_phase("perception")
        self.thalamus.relay(text, s)
        surprise = self.cerebellum.observe(text, s)
        app = self.amygdala.appraise(text, s)
        self.lc.respond(surprise, app.arousal, self.chem, s)
        stress = 0.6 * app.threat + 0.2 * max(0.0, -app.valence)
        if stress > 0:
            self.hypothalamus.sense_stress(stress, self.pituitary, self.chem, s, "emotional appraisal")
        self.vta.observe_surprise(surprise, self.chem, s)
        prior = self._dialogue(6)
        ep = self.episodic.encode("user", text, s, salience=0.3 + 0.4 * surprise + 0.3 * app.arousal, surprise=surprise)
        self.graph.add_text(text)
        self.activation.stimulate(text, 0.8, s, "input")
        self.activation.spread(self.graph, s, steps=1)

        self.workspace.clear()
        ctx = Context(
            input=text,
            workspace=self.workspace,
            episodic=self.episodic,
            semantic=self.semantic,
            chem=self.chem,
            vta=self.vta,
            activation=self.activation,
            stream=s,
            transcript=self._render(prior),
            exclude_ids={e.id for e in prior} | {ep.id},
            traces=self.traces,
        )
        insights = self.incubator.take_insights()

        s.set_phase("habit")
        habit = self.habits.match(text, s)
        if habit:
            s.conscious("basal ganglia (habits)", "automatic response", f"habit fires, skipping deliberation: {habit.response[:160]}", text=habit.response)
            return self._finish(s, ctx, text, habit.response, "habit", habit.strength, habit.strength, 0, "habit", surprise, insights)

        s.set_phase("fast")
        cort = self.chem["cortisol"]
        self.workspace.capacity = self.workspace.base_capacity - (1 if cort > 0.7 else 0)
        if self.workspace.capacity < self.workspace.base_capacity:
            s.log("prefrontal cortex", "stress effect", f"high cortisol ({cort:.2f}) narrows working memory to {self.workspace.capacity} slots")
        gain = self.lc.gain(self.chem, s)
        fast = self._gather([self.recall, self.intuition, self.wandering], ctx)
        for ins in insights:
            rel = similarity(ins["question"] + " " + ins["insight"], text)
            fast.append(Proposal("incubation", "incubation", "insight", f"Insight about earlier question '{ins['question'][:80]}': {ins['insight']}", 0.45 + 0.5 * rel))
            s.log("incubation", "insight surfaces", ins["insight"], text=ins["insight"], question=ins["question"])
        self._compete(fast, ctx, gain)
        raw, conf = self._confidence()
        self.basal_forebrain.signal_uncertainty(conf, self.chem, s)

        budget = self.monitor.max_cycles - (1 if cort > 0.6 else 0) - (1 if self.hypothalamus.energy < 0.3 else 0)
        budget = max(1, budget)
        if budget < self.monitor.max_cycles:
            s.log("anterior cingulate", "thinking budget", f"reduced to {budget} cycles (cortisol {cort:.2f}, energy {self.hypothalamus.energy:.2f})")
        cycle, prev, worst = 0, None, 0.0
        keep, reason = self.monitor.decide(cycle, conf, prev, worst, budget)
        checked = False
        if not keep and self.workspace.best_answer() and self.monitor.check_fast:
            new = self._gather([self.critic], ctx)
            self._compete(new, ctx, gain)
            worst, checked = _worst(new), True
            keep, reason = self.monitor.decide(cycle, conf, prev, worst, budget)
        s.conscious("anterior cingulate", "metacognition", f"confidence {conf:.2f} → {'keep thinking' if keep else 'answer now'} ({reason})",
                    confidence=conf, decision="think" if keep else "answer", reason=reason)

        s.set_phase("slow")
        while keep:
            cycle += 1
            s.log("prefrontal cortex", "deliberation", f"cycle {cycle} of at most {budget}", cycle=cycle, budget=budget)
            skip = checked and cycle == 1
            new = self._gather(([] if skip else [self.critic]) + [self.curiosity, self.recall, self.wandering], ctx)
            self._compete(new, ctx, gain)
            if not skip:
                worst = _worst(new)
            keep, reason = self.monitor.decide(cycle, conf, prev, worst, budget)
            if not keep:
                s.conscious("anterior cingulate", "metacognition", f"confidence {conf:.2f} → stop ({reason})",
                            confidence=conf, decision="stop", reason=reason)
                break
            self._compete(self._gather([self.reviser], ctx), ctx, gain)
            prev = conf
            raw, conf = self._confidence()
            self.basal_forebrain.signal_uncertainty(conf, self.chem, s)
            s.conscious("anterior cingulate", "metacognition", f"confidence {prev:.2f} → {conf:.2f}",
                        confidence=conf, previous=prev, decision="revised")

        s.set_phase("action")
        best = self.workspace.best_answer()
        questions = self.workspace.of_kind("question")
        q = max(questions, key=lambda p: p.salience) if questions else None
        if q and (best is None or (conf < self.monitor.threshold and q.salience >= 0.5)):
            answer, kind = q.content, "question"
        elif best:
            answer, kind = best.content, "answer"
        else:
            answer, kind = "I don't know yet.", "answer"
        if worst >= 0.5:
            crit = max(self.workspace.of_kind("critique"), key=lambda p: p.meta.get("severity", 0), default=None)
            if crit:
                self.episodic.encode("thought", f"Doubt about my answer: {crit.content}", s, salience=0.3 + 0.5 * worst)
        if kind == "answer" and conf < self.monitor.threshold:
            self.incubator.add(text, answer, conf, s)
        return self._finish(s, ctx, text, answer, kind, raw, conf, cycle, reason, surprise, insights)

    def _finish(self, s, ctx, text, answer, kind, raw, conf, cycles, reason, surprise, insights) -> Response:
        s.conscious("prefrontal cortex", f"decide to say ({kind})", answer, text=answer, answer_kind=kind)
        s.set_phase("after")
        reply = self.episodic.encode("rumi", answer, s, salience=0.4)
        self.graph.add_text(answer, weight=0.5)
        self.activation.stimulate(answer, 0.3, s, "own reply")
        self.cerebellum.predict(self._render(self._dialogue(6)), self.backend, s)
        self.hypothalamus.spend(self.backend.calls, s)
        self.turns += 1
        self._last = {"input": text, "answer": answer, "raw": raw, "reply_id": reply.id, "turn": self.turns}
        s.log("hippocampus", "store traces", f"keeping all {len(s.events) + 1} thoughts from this turn as memory traces (turn {self.turns})")
        self.traces.store(s.events, self.turns, importance=0.5 * surprise + 0.3 * (1 - conf))
        self.backend.stream = None
        return Response(answer, kind, conf, cycles, reason, surprise, list(s.events), insights)

    # ------------------------------------------------------------ background

    def _background(self, s: Stream) -> None:
        self.chem.drift(s)
        self.hypothalamus.tick(s)
        self.activation.spread(self.graph, s, steps=1)
        self.incubator.incubate(self.backend, self.semantic, s)
        if self.hypothalamus.needs_sleep():
            s.log("hypothalamus", "sleep pressure", "too tired, falling asleep before answering")
            self._sleep(s)

    def idle(self) -> Stream:
        """Let time pass with no input: background processes only."""
        s = Stream()
        s.set_phase("idle")
        self.backend.stream = s
        self._background(s)
        self.backend.stream = None
        self.traces.store(s.events, self.turns)
        return s

    def sleep(self) -> tuple[SleepReport, Stream]:
        s = Stream()
        s.set_phase("sleep")
        self.backend.stream = s
        r = self._sleep(s)
        self.backend.stream = None
        self.traces.store(s.events, self.turns)  # tonight's sleep is itself remembered, until the next one
        return r, s

    def _sleep(self, s: Stream) -> SleepReport:
        r = replay(self.episodic, self.semantic, self.graph, self.backend, s)
        self.traces.prune(s)
        self.hypothalamus.rest(s)
        self.activation.levels = {}
        s.log("spreading activation", "reset", "activation cleared during sleep")
        s.log("hippocampus", "sleep summary", f"replayed {r.replayed}, {len(r.beliefs)} beliefs written, {r.forgotten} forgotten")
        return r

    # -------------------------------------------------------------- feedback

    def feedback(self, outcome: float) -> tuple[float, Stream]:
        """Tell rumi how its last reply went (1 good, 0 bad)."""
        s = Stream()
        s.set_phase("feedback")
        if not self._last:
            s.log("VTA", "feedback", "nothing to give feedback on")
            return 0.0, s
        outcome = max(0.0, min(1.0, outcome))
        raw = self._last["raw"]
        self.monitor.calibrate(raw, outcome)
        s.log("anterior cingulate", "calibration", f"stated {raw:.2f}, outcome {outcome:.2f}, confidence bias now {self.monitor.bias:+.2f}")
        rpe = self.vta.reward(outcome, self.monitor.adjust(raw), self.chem, s)
        if outcome < 0.5:
            self.hypothalamus.sense_stress(0.3 * (1 - outcome), self.pituitary, self.chem, s, "negative feedback")
        self.habits.reinforce(self._last["input"], self._last["answer"], outcome, s)
        for e in self.episodic.episodes:
            if e.id == self._last["reply_id"]:
                e.salience = min(1.0, e.salience + 0.5 * abs(rpe))
        verdict = "worked" if outcome >= 0.5 else "was wrong or unhelpful"
        self.episodic.encode("thought", f"My reply \"{self._last['answer'][:200]}\" {verdict}.", s, salience=0.5 + 0.5 * abs(rpe))
        self.traces.mark(self._last["turn"], abs(rpe))
        s.log("hippocampus", "protect traces", f"turn {self._last['turn']} mattered (error {rpe:+.2f}), its traces will fade more slowly")
        self.traces.store(s.events, self._last["turn"])
        return rpe, s

    # --------------------------------------------------------------- helpers

    def _gather(self, specialists: list[Specialist], ctx: Context) -> list[Proposal]:
        out: list[Proposal] = []
        for sp in specialists:
            for p in sp.propose(ctx, self.backend):
                if p.kind in ("wandering", "recall", "question") and p.content in ctx.seen:
                    # The same thought again adds nothing new, but a question that keeps
                    # coming back stays fresh in working memory instead of appearing twice.
                    for held in self.workspace.contents:
                        if held.content == p.content:
                            held.salience = max(held.salience, p.salience)
                    continue
                ctx.seen.add(p.content)
                ctx.stream.log(p.region, f"{p.source} proposes {p.kind}", f"[{p.salience:.2f}] {p.content}")
                out.append(p)
        return out

    def _compete(self, proposals: list[Proposal], ctx: Context, gain: float) -> None:
        self.parietal.attend(proposals, ctx, gain)
        self.bg.gate(self.workspace, proposals, ctx.stream)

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

    # ----------------------------------------------------------- persistence

    _PARTS = {
        "episodic": EpisodicMemory,
        "semantic": SemanticMemory,
        "graph": ConceptGraph,
        "activation": Activation,
        "chem": Chemistry,
        "vta": VTA,
        "monitor": Monitor,
        "cerebellum": Cerebellum,
        "hypothalamus": Hypothalamus,
        "habits": Habits,
        "incubator": Incubator,
        "traces": TraceMemory,
    }

    def state(self) -> dict:
        d = {"version": 2, "turns": self.turns}
        for name in self._PARTS:
            d[name] = getattr(self, name).to_dict()
        return d

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.state(), ensure_ascii=False))

    @classmethod
    def load(cls, path: str | Path, backend: Backend, **kwargs) -> "Mind":
        p = Path(path)
        if not p.exists():
            return cls(backend, **kwargs)
        d = json.loads(p.read_text())
        if d.get("version") != 2:
            raise ValueError(f"{path} was saved by an older rumi; move it aside to start fresh")
        state = {name: klass.from_dict(d[name]) for name, klass in cls._PARTS.items() if name in d}
        return cls(backend, turns=d.get("turns", 0), **state, **kwargs)


def _worst(proposals: list[Proposal]) -> float:
    return max((p.meta.get("severity", 0.0) for p in proposals if p.kind == "critique"), default=0.0)
