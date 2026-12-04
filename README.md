# rumi

An AI organised like a human brain, with every thought visible.

rumi has a thalamus that relays input and an amygdala that reacts to it. A
cerebellum predicts what comes next and notices surprise. Noradrenaline,
dopamine, cortisol and acetylcholine change how the whole system behaves.
Proposals from memory, intuition and mind wandering compete for a small
working memory, where the basal ganglia let a few through to awareness and
suppress the rest. When unsure, the prefrontal cortex deliberates while the
anterior cingulate watches for errors. Underneath all of it, activation
spreads through concepts, unsolved problems incubate, and habits form.

Every one of those steps is written to a **thought stream**, conscious (◆)
and unconscious (·), including thoughts that never reached awareness. The
answer is kept separate.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for each region, the
research behind it, and how solid each mapping is.

## Quick start

```bash
pip install -e '.[anthropic]'
export ANTHROPIC_API_KEY=...
rumi
```

Each turn prints the full thought stream, a summary line, then the answer:

```
=== perception ===
   5 · thalamus               relay to cortex: incoming question, 4 words
   6 · cerebellum             surprise: 1.00 (I predicted: They will ask about nightmares.)
   7 · amygdala               appraise: valence +0.00, arousal 0.00, threat 0.00 (emotionally neutral)
   8 · locus coeruleus        release noradrenaline: noradrenaline 0.34 → 0.57 (surprise 1.00, arousal 0.00)
  ...
=== fast ===
  20 · default mode network   wandering proposes wandering: [0.12] (drifting to 'dog') … reminds me of: My dog loves swimming in the river
  27 ◆ basal ganglia          admit answer: [0.95] Dreams help consolidate memory.
  31 · basal ganglia          suppress wandering: [0.03] never reached awareness (below threshold): (drifting to 'dog') …
  33 ◆ anterior cingulate     metacognition: confidence 0.55 → keep thinking (unsure)
  ...
81 thoughts (10 conscious, 71 unconscious) | surprise 1.00 | deliberation cycles 2 | stopped: confident | confidence 0.80

────────────────────────────────────────────────────────────
rumi> One leading view links dreaming to memory replay, but it is still debated.
────────────────────────────────────────────────────────────
```

| Command | What it does |
|---|---|
| `/stream` | hide or show the thought stream (it is always logged) |
| `/prompts` | also show the full prompt behind every model call |
| `/good`, `/bad` | feedback: dopamine, calibration, stress, habits |
| `/idle` | let time pass, background processes only |
| `/sleep` | replay and consolidate now (also happens on its own when tired) |
| `/beliefs` | what rumi has come to believe |
| `/recall TEXT` | memories cued by TEXT |
| `/stats` | chemistry, energy, stress, habits, incubation, primed concepts |
| `/quit` | save and exit |

Options: `--quiet`, `--prompts`, `--daydream` (the default mode network
also free-associates, one extra call per turn), `--no-predict`, `--model`,
`--state rumi_state.json`, `--log rumi_thoughts.jsonl`.

## Use it in code

```python
from rumi import Mind, AnthropicBackend

mind = Mind(AnthropicBackend())
r = mind.step("Why do we dream?")
print(r.answer)             # the answer alone
print(r.thought_stream())   # every thought, conscious and unconscious
for t in r.thoughts:        # structured: seq, phase, region, layer, kind, content, data
    ...
rpe, stream = mind.feedback(1.0)
report, stream = mind.sleep()
mind.save("rumi_state.json")
```

## Layout

```
rumi/
  mind.py              wires the regions together, runs a turn
  stream.py            the thought stream
  brain/
    thalamus.py        input relay
    amygdala.py        emotional appraisal
    hypothalamus.py    homeostasis, sleep pressure, stress
    pituitary.py       ACTH → cortisol
    chemistry.py       dopamine, noradrenaline, cortisol, acetylcholine
    locus_coeruleus.py noradrenaline, attention gain
    basal_forebrain.py acetylcholine, uncertainty
    cerebellum.py      prediction and surprise
    hippocampus.py     episodic memory, recall, sleep replay
    temporal.py        beliefs, concept graph, intuition
    parietal.py        attention
    basal_ganglia.py   gate into working memory
    prefrontal.py      working memory, deliberate reasoning
    cingulate.py       conflict detection, metacognition
    vta.py             dopamine, reward error, curiosity
    default_mode.py    mind wandering
  unconscious/
    spreading.py       spreading activation and priming
    incubation.py      background problem solving, insights
    habits.py          automatic responses
  backends.py          language model interface (swappable)
tests/                 offline tests with a scripted backend
```

## Tests

```bash
pip install -e '.[dev]'
pytest
```
