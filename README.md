# rumi

An AI built the way human thinking seems to work.

rumi doesn't answer in one pass. It predicts what's coming and notices when
it's surprised. It gives a fast gut answer and checks it. When unsure, it
slows down and deliberates through a small working memory where ideas
compete. It remembers episodes, and during "sleep" it turns them into lasting
beliefs. It also learns from feedback whether its confidence can be trusted.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for how each part maps onto
human cognition, with the research behind it.

## Quick start

```bash
pip install -e '.[anthropic]'
export ANTHROPIC_API_KEY=...
rumi --trace
```

In the chat:

| Command | What it does |
|---|---|
| `/trace` | show the workspace broadcasts behind each reply |
| `/good`, `/bad` | feedback on the last reply (trains calibration) |
| `/sleep` | consolidate recent episodes into beliefs now |
| `/beliefs` | what rumi has come to believe |
| `/recall TEXT` | memories cued by TEXT |
| `/stats` | curiosity, surprise, confidence bias |
| `/quit` | save and exit |

Memory is saved to `rumi_state.json` (change it with `--state`). Use
`--model` or `RUMI_MODEL` to pick a Claude model, and `--no-predict` to
skip world model predictions and save API calls.

## Use it in code

```python
from rumi import Mind, AnthropicBackend

mind = Mind(AnthropicBackend())
r = mind.step("Why do we dream?")
print(r.text)
print(r.explain())   # surprise, deliberation cycles, what was in the workspace
mind.feedback(1.0)   # it was a good answer
mind.sleep()         # consolidate
mind.save("rumi_state.json")
```

## Layout

```
rumi/
  mind.py         the thinking cycle
  workspace.py    global workspace (capacity 4)
  specialists.py  Recall, Intuition, Critic, Reviser, Curiosity
  memory.py       episodic (hippocampus) and semantic (cortex) memory
  sleep.py        prioritized replay and consolidation
  world_model.py  prediction and surprise
  drives.py       curiosity and reward prediction error
  monitor.py      metacognition and calibration
  backends.py     language model interface (swappable)
  vectors.py      simple text similarity
tests/            offline tests with a scripted backend
```

## Tests

```bash
pip install -e '.[dev]'
pytest
```

The tests use a scripted backend, so they need no API key.
