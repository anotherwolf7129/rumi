# How rumi thinks

rumi is built on what cognitive science and neuroscience have learned about
human thinking. No one has a complete theory of the mind yet, so rumi takes
the parts with the strongest evidence and gives each one a module. This
document explains each part, the evidence behind it, and where it lives in
the code.

## The thinking cycle

Every input goes through the same loop (see `rumi/mind.py`).

```
input
  │
  ├─ world model: how surprising was this?  ──► drives (curiosity)
  ├─ episodic memory: store it, more salient if surprising
  │
  ├─ FAST PASS   Recall + Intuition ──► workspace (capacity 4)
  │              Critic takes one quick look
  │              monitor: confident and no serious flaw? ──► answer
  │
  ├─ SLOW PASS   Critic + Curiosity + Recall ──► workspace
  │   (repeat)   Reviser integrates the broadcast ──► workspace
  │              monitor: confident, stalled, or out of budget? ──► answer
  │
  ├─ act: best answer, or a clarifying question
  ├─ remember the reply, predict what comes next
  └─ every N turns: sleep (replay and consolidate)
```

## The parts

### 1. Prediction and surprise (`world_model.py`, `drives.py`)

The brain constantly predicts its input and learns from the error. Thinking
can be seen as running that model with the input turned off.

After each reply rumi predicts what the other person will say next. When the
real message arrives, the gap between the two is surprise. Surprising inputs
are stored with higher salience and raise curiosity.

Sources. Rao and Ballard (1999), "Predictive coding in the visual cortex,"
*Nature Neuroscience* 2(1). Friston (2010), "The free-energy principle: a
unified brain theory?" *Nature Reviews Neuroscience* 11(2). Clark (2013),
"Whatever next? Predictive brains, situated agents, and the future of
cognitive science," *Behavioral and Brain Sciences* 36(3).

### 2. Fast and slow thinking (`specialists.py`)

Most human thinking is fast and automatic. Slow, effortful reasoning is
switched on when the fast answer feels uncertain or something seems off.

`Intuition` gives one shot answers with a stated confidence. `Critic` and
`Reviser` make up the slow path. The slow path only runs when the monitor
asks for it, so easy questions stay cheap.

Sources. Kahneman (2011), *Thinking, Fast and Slow*. Evans and Stanovich
(2013), "Dual-process theories of higher cognition," *Perspectives on
Psychological Science* 8(3).

### 3. The global workspace (`workspace.py`)

Many specialised processes work in parallel without awareness. A few of
their results win a competition and get broadcast to all the others. Working
memory holds only about four chunks at once.

rumi's `Workspace` holds four proposals. Every specialist proposes content
with a salience score. The top four are kept and broadcast, and older
contents fade each cycle unless they are refreshed.

Sources. Baars (1988), *A Cognitive Theory of Consciousness*. Dehaene and
Changeux (2011), "Experimental and theoretical approaches to conscious
processing," *Neuron* 70(2). Cowan (2001), "The magical number 4 in
short-term memory," *Behavioral and Brain Sciences* 24(1).

### 4. Two memory systems and sleep (`memory.py`, `sleep.py`)

The hippocampus records specific episodes quickly. The neocortex learns
general structure slowly. During sleep and rest, episodes are replayed so the
cortex can absorb them without overwriting what it already knows. Important
and surprising experiences are replayed first. Memory is reconstructed from
cues each time, not played back like a recording.

`EpisodicMemory` stores every event at once. `SemanticMemory` only changes
during `sleep`, when episodes are replayed in priority order and distilled
into beliefs. Beliefs that keep getting support grow more confident. Recall
in both is cued by similarity to the current thought.

Sources. McClelland, McNaughton and O'Reilly (1995), "Why there are
complementary learning systems in the hippocampus and neocortex,"
*Psychological Review* 102(3). Mattar and Daw (2018), "Prioritized memory
access explains planning and hippocampal replay," *Nature Neuroscience*
21(11). Bartlett (1932), *Remembering*.

### 5. Value, reward and curiosity (`drives.py`)

Dopamine neurons signal reward prediction error, the gap between what
happened and what was expected. Curiosity in people and animals seems to
track learning progress, so attention goes to things that are becoming
predictable rather than to pure noise.

When you give rumi feedback (`/good`, `/bad`) it computes a reward
prediction error against its own confidence. Large errors make that memory
more salient so it is replayed sooner during sleep. Curiosity rises when
surprise is falling, and it strengthens the urge to ask questions.

Sources. Schultz, Dayan and Montague (1997), "A neural substrate of
prediction and reward," *Science* 275(5306). Oudeyer and Kaplan (2007),
"What is intrinsic motivation? A typology of computational approaches,"
*Frontiers in Neurorobotics* 1. Damasio (1994), *Descartes' Error*.

### 6. Metacognition (`monitor.py`)

People track how sure they are and decide when to keep thinking or stop.
That sense of confidence can be well or badly calibrated.

The `Monitor` stops deliberation when rumi is confident and no serious flaw
is found, when confidence stops improving, or when the thinking budget runs
out. It also learns from feedback whether rumi tends to be overconfident and
subtracts that bias in the future. `/stats` shows the Brier score.

Sources. Flavell (1979), "Metacognition and cognitive monitoring,"
*American Psychologist* 34(10).

### 7. Maps, simulation and analogy (planned)

People plan by mentally walking through maps of places and of abstract
spaces, and they understand new situations by mapping them onto familiar
ones. rumi does not have these yet. They are the next steps on the roadmap.

Sources. Tolman (1948), "Cognitive maps in rats and men," *Psychological
Review* 55(4). Behrens et al. (2018), "What is a cognitive map? Organizing
knowledge for flexible behavior," *Neuron* 100(2). Gentner (1983),
"Structure-mapping: a theoretical framework for analogy," *Cognitive Science*
7(2). Lake, Ullman, Tenenbaum and Gershman (2017), "Building machines that
learn and think like people," *Behavioral and Brain Sciences* 40.

## What is borrowed and what is rumi's own

Right now every specialist that needs language uses a large language model
through the `Backend` interface. The architecture around it (workspace,
memory systems, sleep, drives, monitor, world model) is rumi's own. The
point of the `Backend` interface is that each specialist can later be
replaced by something rumi learns itself.

## Roadmap

1. **Now.** Architecture around a language model, with memory that persists
   and consolidates, deliberation that is controlled by confidence, and
   calibration from feedback.
2. **Learned embeddings.** Replace the bag of words similarity in
   `vectors.py` with real embeddings so recall works by meaning.
3. **Simulation.** Let the Reviser imagine consequences before answering,
   using the world model to roll a plan forward and score it.
4. **Cognitive maps.** Organise semantic memory as a graph of concepts and
   relations, and add an `Analogy` specialist that maps new problems onto
   known structures.
5. **Learning in its own world.** Add a small simulated environment where
   rumi acts, predicts and gets rewards, and train small models for the
   world model and value signals instead of borrowing them.
6. **Swap the specialists.** Replace language model specialists one at a
   time with models trained in step 5, and compare.
