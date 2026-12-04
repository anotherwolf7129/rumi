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
research behind it, how solid each mapping is, and
[what these thoughts are and aren't](docs/ARCHITECTURE.md#what-the-thought-stream-is-and-isnt).

## Setup (Mac, about 10 minutes)

rumi runs on a free model on your own computer. No account, no API key, no
cost, and nothing leaves your Mac.

### 1. Open Terminal

Press **⌘ Space**, type **Terminal**, press **Return**. Every command below
goes into this window, at the prompt that ends in `%`.

> If your prompt starts with `>>>`, you are inside an Ollama chat, not the
> Terminal prompt. Type `/bye` to get out.

### 2. Install Ollama

Download it from **[ollama.com/download](https://ollama.com/download)**, open
the app once, and leave it running. You don't need to download a model
yourself. The setup script does that if you have none.

### 3. Download and set up rumi

Paste these two lines into Terminal:

```bash
git clone https://github.com/anotherwolf7129/rumi.git ~/rumi
~/rumi/setup.sh
```

The script checks Python and Ollama, lets you pick a model (or downloads
one), installs rumi, and runs its self-tests. If git asks to install the
command line developer tools, click **Install**, wait, and run the lines
again. If you already have a `~/rumi` folder, skip the first line and run
`cd ~/rumi && git pull && ./setup.sh` instead.

### 4. Start rumi

```bash
~/rumi/start.sh
```

Type a message and press Return. Type `/quit` to save and leave.

### Every time after that

Open Terminal and run `~/rumi/start.sh`. Or set up a shortcut once:

```bash
echo "alias rumi='$HOME/rumi/start.sh'" >> ~/.zshrc && source ~/.zshrc
```

From then on, typing `rumi` in any Terminal window starts it.

### If something goes wrong

| You see | What it means | Fix |
|---|---|---|
| `>>>` at the start of the line | You're inside an Ollama chat | Type `/bye`, then run the command again |
| `zsh: command not found: rumi` | The shortcut isn't set up | Use `~/rumi/start.sh`, or set up the shortcut above |
| `the model '...' is not downloaded` | rumi is asking for a model you don't have | Run `ollama list` and put one of those names in `~/rumi/.rumi-model` |
| `Could not reach http://localhost:11434` | Ollama isn't running | Open the Ollama app |
| `Python 3.10 or newer is needed` | Your Mac's built-in Python is too old | `brew install python@3.12`, then run `~/rumi/setup.sh` again |
| The first reply takes a minute or more | The model is loading into memory | Wait. Later replies are faster |

### Updating

```bash
cd ~/rumi && git pull && ./setup.sh
```

### Which model?

| Your Mac's memory | Good model | Download it with |
|---|---|---|
| 8 GB | qwen2.5:3b | `ollama pull qwen2.5:3b` |
| 16 GB | qwen2.5:7b | `ollama pull qwen2.5:7b` |
| 32 GB or more | qwen2.5:14b or gemma4:12b | `ollama pull qwen2.5:14b` |

To switch models, put the name in `~/rumi/.rumi-model`, or run
`~/rumi/start.sh --model NAME` once. Bigger models think better. The brain
stays the same whichever model you use.

## Using rumi

Before each answer, rumi shows its **inner voices**: Intuition's gut answer,
the Critic's objections, Memory, Daydream, Curiosity, Reasoning and the
Self-check that decides when to stop. ◆ means the thought reached
awareness. · means it stayed unconscious (dimmed in the terminal).

```
── first thoughts ──
  · Memory        Nothing comes to mind.
  ◆ Intuition     "The integration of information across the brain's networks."  (sure: 70%)
  · Daydream      …hello… that reminds me of "hello there"  (pushed aside)
  · Daydream      Out of nowhere: "my dog Bori loves the river"  (pushed aside)
  ◆ Self-check    Only 70% sure. Let me think it over.

── thinking it over ──
   · · · round 1 · · ·
  ◆ Critic        Wait, it presents one theory (IIT) as if it were settled fact  (serious: 60%)
  ◆ Curiosity     Are you more interested in the scientific or the philosophical side?  (wants
                  to ask you)
  ◆ Reasoning     "Nobody knows yet. The leading scientific theories are global workspace theory
                  and integrated information theory."  (sure: 85%)
  ◆ Self-check    That's better. 70% → 85% sure.
   · · · round 2 · · ·
  · Critic        Looks fine to me.
  ◆ Self-check    85% sure now. That will do.

── deciding ──
  ◆ Decision      I'll say that.

── afterwards ──
  · Expectation   You'll probably say something like: "Which theory has the most evidence?"

16 thoughts: 8 reached awareness, 8 stayed unconscious · thought it over 2 times · 85% sure · 52 body and mechanics events hidden (/body, /full)

────────────────────────────────────────────────────────────
rumi> Nobody knows yet. The leading scientific theories are global workspace theory and
integrated information theory.
────────────────────────────────────────────────────────────
```

The body and the mechanics are hidden but always stored and logged. Ask
for them when you want them:

| Command | Shows |
|---|---|
| `/body` (or `/metabolism`) | chemistry, energy, stress and curiosity now, and what changed in them during the last turn |
| `/full` | the last turn's complete technical record: every event with its brain region, salience scores, raw model output, attention weights, memory storage |
| `/stream full` | show everything every turn; `/stream thoughts` goes back to the default, `/stream off` shows only answers |

Every one of those lines is also stored in rumi's memory as a **thought
trace**. When rumi sleeps, every trace is weakened and the faint ones are
removed. Unconscious traces fade within a night or two, conscious ones last
longer, and traces from turns that mattered (a surprise, strong feedback)
fade slowest. Old traces sometimes float back up during mind wandering.

| Command | What it does |
|---|---|
| `/body`, `/full`, `/stream MODE` | see the table above |
| `/prompts` | in `/full`, also show the prompt behind every model call |
| `/good`, `/bad` | feedback: dopamine, calibration, stress, habits, protects that turn's traces |
| `/idle` | let time pass, background processes only |
| `/sleep` | replay, consolidate and prune traces now (also happens on its own when tired) |
| `/beliefs` | what rumi has come to believe |
| `/recall TEXT` | memories cued by TEXT |
| `/traces TEXT` | search every stored thought; on its own, the latest ones |
| `/stats` | chemistry, energy, stress, habits, incubation, trace counts |
| `/quit` | save and exit |

### Things to try

1. **Fast thinking:** "What's the capital of France?" It answers on gut feeling with no `=== slow ===` section.
2. **Slow thinking:** "Is it ever right to break a promise?" The critic and reviser go back and forth.
3. **Stress:** "URGENT!! everything is broken, help!" Then `/stats` to see the cortisol.
4. **Memory:** tell it a few facts about yourself, `/sleep`, `/beliefs`, then ask what it knows about you.
5. **Habits:** send `how are you` and `/good` about five times until the habit fires.
6. **Traces:** after a few turns, `/traces`, then `/sleep`, then `/traces` again to see what faded.

### Other ways to run it

- **LM Studio, llama.cpp or any OpenAI-compatible server:**
  `~/rumi/start.sh --backend openai --host http://localhost:1234/v1 --model NAME`
- **Claude API:** `~/rumi/.venv/bin/pip install -e '.[anthropic]'`, set
  `ANTHROPIC_API_KEY`, then `~/rumi/start.sh --backend anthropic`

Other options: `--view full`, `--quiet`, `--prompts`, `--daydream` (the default mode network
also free-associates, one extra call per turn), `--no-predict`,
`--state rumi_state.json`, `--log rumi_thoughts.jsonl`.

## Use it in code

```python
from rumi import Mind, OllamaBackend

mind = Mind(OllamaBackend(model="qwen2.5:7b"))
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
    hippocampus.py     episodic memory, recall, sleep replay, thought traces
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
  backends.py          model interface: Ollama, OpenAI-compatible, Anthropic
tests/                 offline tests with a scripted backend
setup.sh               one-time setup
start.sh               start rumi from anywhere
```

## Tests

```bash
~/rumi/.venv/bin/pytest ~/rumi/tests
```

The tests use a scripted stand-in for the model, so they run in a second and need nothing else.
