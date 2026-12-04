# How rumi thinks

rumi is organised like a brain. Each module in `rumi/brain/` is named for a
region and models what that region does, and `rumi/unconscious/` holds the
processes that run outside awareness. Every step of every turn is written to
a thought stream, so you can watch the whole process, conscious and
unconscious, relevant and irrelevant. The answer is kept separately.

A caution that runs through this document. Real brain regions are not neat
modules. Most functions come from networks of regions working together, and
most regions do several jobs. Each section below says how solid its mapping
is. **Solid** means the region is well established as central to that
function. **Partial** means the region is one important part of a wider
network. **Loose** means the placement is mainly for organisation.

## A turn, phase by phase

```
between turns  bloodstream      chemicals drift back toward baseline
               hypothalamus     homeostasis; sleep if sleep pressure is high
               spreading act.   activation keeps flowing through the concept graph
               incubation       works on a question it was unsure about
perception     thalamus         relays and classifies the input
               cerebellum       surprise = how far the input was from its prediction
               amygdala         quick emotional appraisal
               locus coeruleus  noradrenaline from surprise and arousal
               hypothalamus     stress → pituitary → ACTH → cortisol
               VTA              curiosity and novelty dopamine
               hippocampus      encodes the input as an episode
               spreading act.   input stimulates concepts, activation spreads
habit          basal ganglia    a strong habit answers automatically and skips the rest
fast           hippocampus      recall cued by input and primed concepts
               temporal cortex  intuitive answer
               default mode     mind wandering
               incubation       insights from earlier questions
               parietal         attention reweights every proposal
               basal ganglia    gate: winners enter the workspace, losers are suppressed
               cingulate        one quick conflict check, then metacognition
slow (repeat)  cingulate        critic looks for flaws
               VTA              curiosity may want to ask a question
               hippocampus, DMN more recall and wandering
               prefrontal       reviser integrates the broadcast
               cingulate        monitor: confident, stalled, or out of budget?
action         prefrontal       decide what to say
after          hippocampus      encode the reply
               cerebellum       predict the next input
               hypothalamus     spend energy, raising sleep pressure
```

## The thought stream

`rumi/stream.py`. Every region logs to the stream. Each entry has a
sequence number, phase, region, layer and content.

- **◆ conscious** entries are things that entered the global workspace or
  were deliberate decisions (admissions, broadcasts, metacognition, the
  decision to speak).
- **· unconscious** entries are everything else, including thoughts the
  basal ganglia suppressed before they reached awareness, thoughts that
  faded out of working memory, primed concepts, chemical changes, and the
  raw output of every model call (with its prompt stored too).

Every entry also has a category. **Thought** entries are the thinking
itself: ideas that came up and won or lost the competition for awareness,
doubts, questions, predictions, insights and decisions. **Body** entries are
chemistry, hormones, energy, stress, emotional arousal and surprise.
**Mechanics** entries are plumbing such as raw model output, attention
weights and memory storage. The CLI shows only thoughts by default. `/body`
shows the body, `/full` shows everything, and all three are always stored
and appended to `rumi_thoughts.jsonl`. In code, `Response.thoughts` holds the entries and
`Response.answer` holds the answer.

## What the thought stream is, and isn't

**It is a true record of what rumi computed.** Nothing in the stream is
written after the fact to explain the answer. Every line is an event that
happened in the order shown, and the events are causal. When the Critic
objects, that objection really is placed in working memory, the Reasoning
step really does read it, and its revision really is what you get. When a
daydream is "pushed aside", it really was scored, lost the competition for
the workspace, and had no influence on the answer. The stream is the
system's actual control flow, not a story about it.

**It is not a view inside the language model.** Intuition, Critic,
Reasoning, Curiosity, Expectation and Back of mind are each one call to a
language model with a role-specific prompt. What you see is what that call
returned. How the model arrived at it, across billions of internal
operations, is not visible here, the same way you can report a thought but
not the neurons that produced it.

**The parts rumi does itself are simple.** Memory recall, spreading
activation, daydream drift, attention, gating, chemistry, habits and sleep
are rumi's own code, and they are small, transparent rules (word overlap,
weighted scores, decay). Daydreams, for example, are produced by following
primed words to stored memories, not by imagination.

**The labels are analogies.** "Conscious" in rumi means one thing exactly.
The thought entered the four-slot workspace and was broadcast to the other
processes. That is how global workspace theory defines access
consciousness, but it says nothing about whether rumi experiences anything.
The same goes for "unconscious", "dopamine" or "stress". They are named for
the human processes they are modeled on and behave in similar ways, and they
are numbers in a program.

**Confidence is self-reported.** The percentages come from the model rating
its own answer, and models are often overconfident. That is why the
Self-check learns a correction from your `/good` and `/bad` feedback.

So the honest summary is that the thought stream shows the *real thinking
of rumi's architecture*, with each step's content written by a language
model. It is neither a simulation invented to look like thinking, nor a
window into a mind.

## Thought traces (`hippocampus.py`, `TraceMemory`)

Every line of the stream, conscious and unconscious, is also kept in rumi's
memory as a trace. Traces start at different strengths:

| Trace | Starting strength |
|---|---|
| conscious (admitted, broadcast, decisions) | 0.40 |
| raw output of a model call | 0.20 |
| suppressed or faded thoughts | 0.10 |
| other background lines | 0.08 |

During sleep, identical thoughts from one turn merge into one, and every
trace is weakened, conscious ones to 75% and unconscious ones to 50%. A turn
that mattered (surprising input, low confidence, strong feedback) is
partly protected, so its traces fade more slowly. Anything below 0.05 is
removed. In practice the weakest unconscious traces are gone after one
night, while conscious traces from an important turn can last a couple of
weeks of nights. Each night's own sleep log is stored too and is pruned the
next night. Mind wandering sometimes brings an old trace back up, and
`/traces` searches them.

This follows the synaptic homeostasis hypothesis. Waking strengthens many
connections, and sleep scales them all back down, which removes weak ones
and keeps the strongest. Tononi and Cirelli (2014), "Sleep and the price of
plasticity: from synaptic and cellular homeostasis to memory consolidation
and integration," *Neuron* 81(1).

## Regions

### Thalamus (`thalamus.py`), partial

Nearly all sensory input passes through the thalamus to the cortex, and it
helps control how strongly signals get through. rumi's thalamus classifies
input (question, request, greeting, statement).
Source. Sherman and Guillery (2002), "The role of the thalamus in the flow of
information to the cortex," *Philosophical Transactions of the Royal Society
B* 357(1428).

### Amygdala (`amygdala.py`), solid for emotional salience

The amygdala gives a fast, rough emotional appraisal before slower analysis,
and emotional arousal makes memories stronger. rumi uses word lists and
punctuation on purpose, to be fast and crude. The appraisal raises
noradrenaline, makes the episode more salient and can trigger stress.
Sources. LeDoux (1996), *The Emotional Brain*. McGaugh (2004), "The amygdala
modulates the consolidation of memories of emotionally arousing
experiences," *Annual Review of Neuroscience* 27.

### Hypothalamus and pituitary (`hypothalamus.py`, `pituitary.py`), solid for the stress axis

The hypothalamus keeps the body in balance. Under stress it signals the
pituitary, which releases ACTH, which makes the adrenal glands release
cortisol (the HPA axis). The pituitary does no thinking itself. In rumi the
hypothalamus tracks sleep pressure and stress, and the pituitary turns
stress into cortisol.
Source. Ulrich-Lai and Herman (2009), "Neural regulation of endocrine and
autonomic stress responses," *Nature Reviews Neuroscience* 10(6).

### Chemistry (`chemistry.py`)

Four neuromodulators act on the whole system and drift back to baseline.

| Chemical | Source | Raised by | Effect in rumi |
|---|---|---|---|
| dopamine | VTA | novelty, better than expected feedback | stronger curiosity |
| noradrenaline | locus coeruleus | surprise, arousal | sharper attention (higher gain) |
| cortisol | adrenal glands via pituitary | threat, bad feedback | above 0.6 cuts a deliberation cycle, above 0.7 cuts a working memory slot |
| acetylcholine | basal forebrain | uncertainty | memories count for less than fresh thinking |

Sources. Schultz, Dayan and Montague (1997), "A neural substrate of
prediction and reward," *Science* 275(5306). Aston-Jones and Cohen (2005),
"An integrative theory of locus coeruleus-norepinephrine function,"
*Annual Review of Neuroscience* 28. Arnsten (2009), "Stress signalling
pathways that impair prefrontal cortex structure and function," *Nature
Reviews Neuroscience* 10(6). Yu and Dayan (2005), "Uncertainty,
neuromodulation, and attention," *Neuron* 46(4).

### Cerebellum (`cerebellum.py`), partial

The cerebellum builds forward models that predict what happens next. This
is best known for movement, and there is growing evidence for it in thought
too. rumi's conversational world model lives here, though prediction
happens across the whole cortex.
Sources. Wolpert, Miall and Kawato (1998), "Internal models in the
cerebellum," *Trends in Cognitive Sciences* 2(9). Ito (2008), "Control of
mental activities by internal models in the cerebellum," *Nature Reviews
Neuroscience* 9(4). Clark (2013), "Whatever next?" *Behavioral and Brain
Sciences* 36(3).

### Hippocampus (`hippocampus.py`), solid

The hippocampus records specific episodes quickly and replays them in sleep
so the cortex can absorb them slowly. It also holds the thought traces
described above. Important and surprising episodes are
replayed first. Recall is cued and reconstructive.
Sources. McClelland, McNaughton and O'Reilly (1995), "Why there are
complementary learning systems in the hippocampus and neocortex,"
*Psychological Review* 102(3). Mattar and Daw (2018), "Prioritized memory
access explains planning and hippocampal replay," *Nature Neuroscience*
21(11).

### Temporal cortex (`temporal.py`), partial for semantics, loose for intuition

The temporal lobes are central to semantic knowledge. rumi stores beliefs
from sleep and a graph of co-occurring concepts here. Fast intuition sits
here as pattern completion from stored knowledge, though in reality it
draws on much of the cortex.
Source. Lambon Ralph, Jefferies, Patterson and Rogers (2017), "The neural
and computational bases of semantic cognition," *Nature Reviews
Neuroscience* 18(1).

### Parietal cortex (`parietal.py`), partial

Frontal and parietal regions together steer attention. rumi's parietal
cortex reweights every proposal by relevance to the input, sharpened by
noradrenaline gain.
Source. Corbetta and Shulman (2002), "Control of goal-directed and
stimulus-driven attention in the brain," *Nature Reviews Neuroscience* 3(3).

### Basal ganglia (`basal_ganglia.py`, `unconscious/habits.py`), solid

The basal ganglia gate which signals get into prefrontal working memory, and
they are central to forming habits. rumi's gate decides what becomes
conscious and records everything it suppresses. Habits that are reinforced
by good feedback eventually answer automatically.
Sources. Frank, Loughry and O'Reilly (2001), "Interactions between frontal
cortex and basal ganglia in working memory," *Cognitive, Affective, and
Behavioral Neuroscience* 1(2). Yin and Knowlton (2006), "The role of the
basal ganglia in habit formation," *Nature Reviews Neuroscience* 7(6).

### Prefrontal cortex (`prefrontal.py`), solid

The prefrontal cortex holds goals and a small working memory, and it drives
deliberate control. With parietal cortex it forms the network most linked
to the global workspace. rumi's workspace holds about four items, and the
Reviser does slow reasoning on them.
Sources. Miller and Cohen (2001), "An integrative theory of prefrontal
cortex function," *Annual Review of Neuroscience* 24. Dehaene and Changeux
(2011), "Experimental and theoretical approaches to conscious processing,"
*Neuron* 70(2). Cowan (2001), "The magical number 4 in short-term memory,"
*Behavioral and Brain Sciences* 24(1).

### Anterior cingulate (`cingulate.py`), partial

The anterior cingulate responds to conflict and errors and signals that more
control is needed. rumi's Critic looks for flaws, and the Monitor decides
whether to keep thinking and learns its own calibration.
Sources. Botvinick, Braver, Barch, Carter and Cohen (2001), "Conflict
monitoring and cognitive control," *Psychological Review* 108(3). Flavell
(1979), "Metacognition and cognitive monitoring," *American Psychologist*
34(10).

### VTA (`vta.py`), solid for reward error, loose for questions

Dopamine neurons signal reward prediction error. Curiosity seems to track
learning progress. Turning curiosity into a question is placed here for
organisation, though it needs prefrontal cortex too.
Sources. Schultz, Dayan and Montague (1997), above. Oudeyer and Kaplan
(2007), "What is intrinsic motivation? A typology of computational
approaches," *Frontiers in Neurorobotics* 1.

### Locus coeruleus and basal forebrain (`locus_coeruleus.py`, `basal_forebrain.py`), solid

These small nuclei release noradrenaline and acetylcholine across the
cortex. Sources are in the chemistry table above.

### Default mode network (`default_mode.py`), partial

When attention relaxes, a network of regions becomes active and the mind
drifts. rumi's wandering follows primed concepts and random memories. These
thoughts are usually suppressed, but they are still recorded. With
`--daydream` the model also produces a free association each turn.
Sources. Raichle et al. (2001), "A default mode of brain function,"
*PNAS* 98(2). Christoff et al. (2009), "Experience sampling during fMRI
reveals default network and executive system contributions to mind
wandering," *PNAS* 106(21).

## The unconscious layer (`rumi/unconscious/`)

Most of rumi already runs unconsciously, because only workspace contents are
conscious. These modules add processing that continues without attention.

**Spreading activation** (`spreading.py`). Activating a concept partly
activates its neighbours, and that activation spreads and fades. This
primes recall and feeds mind wandering. Collins and Loftus (1975), "A
spreading-activation theory of semantic processing," *Psychological
Review* 82(6).

**Incubation** (`incubation.py`). Questions answered with low confidence
keep being worked on between turns. A clearly better answer returns as an
insight. Sio and Ormerod (2009), "Does incubation enhance problem solving?
A meta-analytic review," *Psychological Bulletin* 135(1).

**Habits** (`habits.py`). See basal ganglia above.

**Suppressed thoughts** are recorded by the basal ganglia gate. They
show processing that shaped nothing consciously, the way people respond to
things they never consciously perceived. Weiskrantz (1986), *Blindsight*.

## What is borrowed and what is rumi's own

Specialists that need language (intuition, critic, reviser, curiosity,
prediction, consolidation, incubation, daydreaming) call a language model
through the `Backend` interface. By default that is a free open model run
locally with Ollama. Any OpenAI-compatible server or the Anthropic API also
works. The rest is rumi's own code: the stream,
chemistry, appraisal, attention, gating, memory systems, spreading
activation, habits, homeostasis and metacognition. Each language specialist
can later be replaced by a model rumi learns itself.

## Model calls per turn

| Situation | Model calls |
|---|---|
| habit fires | 1 (prediction) |
| confident answer | 3 (intuition, quick check, prediction) |
| each deliberation cycle | up to 3 more (critic, curiosity, reviser) |
| incubating a problem | +1 between turns |
| `--daydream` | +1 |
| sleep | 1 per 40 episodes |

## Roadmap

1. **Now.** Brain-region architecture around a language model, with a full
   thought stream.
2. **Learned embeddings** in place of word overlap, so similarity works by
   meaning.
3. **Simulation.** The prefrontal cortex uses the cerebellum's world model
   to imagine the results of an answer before giving it.
4. **Cognitive maps.** Hippocampal maps of concepts and relations, plus an
   analogy process. Behrens et al. (2018), "What is a cognitive map?"
   *Neuron* 100(2). Gentner (1983), "Structure-mapping," *Cognitive Science*
   7(2).
5. **A world of its own.** A small environment where rumi acts, predicts
   and is rewarded, used to train small models for the cerebellum, VTA and
   amygdala.
6. **Swap the specialists** one at a time for trained models and compare.
