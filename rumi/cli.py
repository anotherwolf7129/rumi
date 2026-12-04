"""Talk to rumi in the terminal.

By default only rumi's thoughts are shown, conscious (◆) and unconscious
(·), with the answer printed separately underneath. The body (chemistry,
hormones, energy, stress) and the mechanics (raw model output, attention,
memory storage) are hidden but always stored and logged.

Commands:
  /body         the body: chemistry, energy, stress now, and what changed last turn (also /metabolism)
  /full         the last turn's complete stream, every event
  /stream MODE  what to show each turn: thoughts (default), full, or off
  /prompts      in /full, also show the prompt behind each model call
  /good /bad    feedback on the last reply
  /idle         let time pass (background processes only)
  /sleep        sleep now: replay and consolidate
  /beliefs      what rumi has come to believe
  /recall TEXT  memories cued by TEXT
  /traces TEXT  search every stored thought (conscious and unconscious); no TEXT shows the latest
  /stats        chemistry, body state, habits, incubation
  /quit         save and exit
"""

from __future__ import annotations

import argparse
import os
import json
import sys
from pathlib import Path

from .mind import Mind
from .stream import Stream


def _log(path: Path, kind: str, payload: dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"type": kind, **payload}, ensure_ascii=False) + "\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="rumi", description="A cognitive architecture modeled on the human brain.")
    ap.add_argument("--state", default="rumi_state.json", help="where rumi keeps its memory")
    ap.add_argument("--log", default="rumi_thoughts.jsonl", help="where every thought is logged")
    ap.add_argument("--backend", choices=["ollama", "openai", "anthropic"], default=os.environ.get("RUMI_BACKEND", "ollama"),
                    help="ollama (local, default), openai (any OpenAI-compatible server such as LM Studio), anthropic")
    ap.add_argument("--model", default=None, help="model name (default: $RUMI_MODEL, or qwen2.5:7b for Ollama)")
    ap.add_argument("--host", default=None, help="server address (Ollama default http://localhost:11434, openai default http://localhost:1234/v1)")
    ap.add_argument("--quiet", action="store_true", help="hide the thought stream (it is still logged)")
    ap.add_argument("--view", choices=["thoughts", "full"], default="thoughts", help="what to show each turn (default: thoughts)")
    ap.add_argument("--prompts", action="store_true", help="show the full prompt behind each model call")
    ap.add_argument("--daydream", action="store_true", help="let the default mode network daydream (one extra call per turn)")
    ap.add_argument("--no-predict", action="store_true", help="turn off the cerebellum's predictions (one fewer call per turn)")
    args = ap.parse_args(argv)

    from .backends import AnthropicBackend, OllamaBackend, OpenAICompatibleBackend

    if args.backend == "ollama":
        backend = OllamaBackend(model=args.model, host=args.host)
        where = f"Ollama model {backend.model} at {backend.host}"
    elif args.backend == "openai":
        backend = OpenAICompatibleBackend(model=args.model, base_url=args.host)
        where = f"model {backend.model} at {backend.base_url}"
    else:
        backend = AnthropicBackend(model=args.model)
        where = f"Anthropic model {backend.model}"

    mind = Mind.load(args.state, backend, daydream=args.daydream)
    mind.cerebellum.enabled = not args.no_predict
    log = Path(args.log)
    view = None if args.quiet else args.view
    prompts = args.prompts
    color = sys.stdout.isatty() and not os.environ.get("NO_COLOR")
    last_events: list = []
    print(f"rumi is awake, thinking with {where}.")
    print("Its inner voices are shown before each answer. ◆ reached awareness, · stayed unconscious. /help for commands.")

    def dump(stream: Stream, label: str) -> None:
        _log(log, label, {"thoughts": stream.to_list()})
        if view:
            print(stream.render(view=view, show_prompts=prompts, color=color) or "(no thoughts, only body and mechanics events; see /full)")

    def show_body() -> None:
        h = mind.hypothalamus
        print("  body now")
        print(f"    chemistry: {mind.chem.describe()}")
        print(f"    energy {h.energy:.2f}, sleep pressure {h.sleep_pressure:.2f}, stress {h.stress:.2f}")
        print(f"    curiosity drive {mind.vta.curiosity:.2f}, last reward error {mind.vta.last_rpe:+.2f}, confidence bias {mind.monitor.bias:+.2f}")
        if last_events:
            from .stream import render_events
            text = render_events(last_events, view="body")
            print("\n  what changed last turn\n  " + (text.replace("\n", "\n  ") if text else "(nothing)"))

    while True:
        try:
            line = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line.startswith("/"):
            cmd, _, rest = line.partition(" ")
            if cmd == "/quit":
                break
            elif cmd == "/stream":
                mode = rest.strip() or ("off" if view else "thoughts")
                if mode not in ("thoughts", "full", "off"):
                    print("use /stream thoughts, /stream full or /stream off")
                else:
                    view = None if mode == "off" else mode
                    print(f"each turn will show: {mode}")
            elif cmd in ("/body", "/metabolism"):
                show_body()
            elif cmd == "/full":
                from .stream import render_events
                print(render_events(last_events, view="full", show_prompts=prompts) if last_events else "no turn yet")
            elif cmd == "/prompts":
                prompts = not prompts
                print(f"prompts {'shown' if prompts else 'hidden'}")
            elif cmd in ("/good", "/bad"):
                rpe, s = mind.feedback(1.0 if cmd == "/good" else 0.0)
                dump(s, "feedback")
                print(f"noted (reward prediction error {rpe:+.2f})")
            elif cmd == "/idle":
                dump(mind.idle(), "idle")
            elif cmd == "/sleep":
                r, s = mind.sleep()
                dump(s, "sleep")
                print(f"slept: replayed {r.replayed}, forgot {r.forgotten}")
                for b in r.beliefs:
                    print(f"  + {b}")
            elif cmd == "/beliefs":
                for b in sorted(mind.semantic.beliefs, key=lambda b: -b.confidence):
                    print(f"  {b.confidence:.2f}  {b.text}")
                if not mind.semantic.beliefs:
                    print("  (none yet, try /sleep)")
            elif cmd == "/recall":
                for b, sc in mind.semantic.recall(rest):
                    print(f"  belief  {sc:.2f}  {b.text}")
                for e, sc in mind.episodic.recall(rest):
                    print(f"  {e.kind:<7} {sc:.2f}  {e.text}")
            elif cmd == "/traces":
                c = mind.traces.counts()
                print(f"  {c['total']} thought traces from {c['turns']} turns ({c['conscious']} conscious, {c['unconscious']} unconscious)")
                hits = [(tr, tr.strength) for tr in mind.traces.traces[-15:]] if not rest else mind.traces.search(rest, k=15)
                for tr, sc in hits:
                    mark = "◆" if tr.layer == "conscious" else "·"
                    print(f"  turn {tr.turn:<3} {mark} strength {tr.strength:.2f}  {tr.region} {tr.kind}: {tr.content[:110]}")
            elif cmd == "/stats":
                h = mind.hypothalamus
                print(f"  chemistry: {mind.chem.describe()}")
                print(f"  body: energy {h.energy:.2f}, sleep pressure {h.sleep_pressure:.2f}, stress {h.stress:.2f}")
                print(f"  curiosity {mind.vta.curiosity:.2f} | last RPE {mind.vta.last_rpe:+.2f}")
                br = mind.monitor.brier()
                print(f"  confidence bias {mind.monitor.bias:+.2f} | Brier {'n/a' if br is None else f'{br:.3f}'}")
                print(f"  episodes {len(mind.episodic.episodes)} | beliefs {len(mind.semantic.beliefs)} | concepts {len(mind.graph.edges)}")
                print(f"  habits {len(mind.habits.habits)} | incubating {len(mind.incubator.problems)}")
                tc = mind.traces.counts()
                print(f"  thought traces {tc['total']} ({tc['conscious']} conscious, {tc['unconscious']} unconscious)")
                top = ", ".join(f"{t} {v:.2f}" for t, v in mind.activation.top(8))
                print(f"  primed: {top or '(nothing)'}")
            else:
                print(__doc__)
            mind.save(args.state)
            continue

        try:
            r = mind.step(line)
        except RuntimeError as e:
            print(f"\n(could not think: {e})")
            continue
        _log(log, "turn", {"input": line, "answer": r.answer, "kind": r.kind, "confidence": r.confidence,
                           "thoughts": [t.__dict__ for t in r.thoughts]})
        last_events = r.thoughts
        if view:
            print(r.thought_stream(view=view, show_prompts=prompts, color=color))
            print("\n" + r.summary())
        for ins in r.insights:
            print(f"\n(insight about an earlier question) {ins['insight']}")
        print("\n" + "─" * 60)
        print(f"rumi> {r.answer}")
        print("─" * 60)
        mind.save(args.state)

    mind.save(args.state)
    print(f"saved to {args.state}, thoughts logged to {args.log}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
