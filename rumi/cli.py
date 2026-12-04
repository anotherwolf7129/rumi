"""Talk to rumi in the terminal.

Commands:
  /trace        toggle showing the workspace broadcasts for each reply
  /good /bad    give feedback on the last reply
  /sleep        consolidate memories now
  /beliefs      list what rumi has come to believe
  /recall TEXT  show memories cued by TEXT
  /stats        drives and calibration
  /quit         save and exit
"""

from __future__ import annotations

import argparse
import sys

from .mind import Mind


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="rumi", description="A cognitive architecture modeled on how humans think.")
    ap.add_argument("--state", default="rumi_state.json", help="where rumi keeps its memory")
    ap.add_argument("--model", default=None, help="Claude model id (default: $RUMI_MODEL or claude-sonnet-5-5)")
    ap.add_argument("--trace", action="store_true", help="show the workspace for each reply")
    ap.add_argument("--no-predict", action="store_true", help="turn off the world model's predictions (fewer API calls)")
    args = ap.parse_args(argv)

    from .backends import AnthropicBackend

    mind = Mind.load(args.state, AnthropicBackend(model=args.model))
    mind.world.enabled = not args.no_predict
    trace = args.trace
    print("rumi is awake. Type /quit to save and exit, /trace to watch it think.")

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
            elif cmd == "/trace":
                trace = not trace
                print(f"trace {'on' if trace else 'off'}")
            elif cmd in ("/good", "/bad"):
                rpe = mind.feedback(1.0 if cmd == "/good" else 0.0)
                print(f"noted (reward prediction error {rpe:+.2f})")
            elif cmd == "/sleep":
                r = mind.sleep()
                print(f"replayed {r.replayed} episodes, forgot {r.forgotten}")
                for b in r.beliefs:
                    print(f"  + {b}")
            elif cmd == "/beliefs":
                for b in sorted(mind.semantic.beliefs, key=lambda b: -b.confidence):
                    print(f"  {b.confidence:.2f}  {b.text}")
                if not mind.semantic.beliefs:
                    print("  (none yet, try /sleep)")
            elif cmd == "/recall":
                for b, s in mind.semantic.recall(rest):
                    print(f"  belief  {s:.2f}  {b.text}")
                for e, s in mind.episodic.recall(rest):
                    print(f"  {e.kind:<7} {s:.2f}  {e.text}")
            elif cmd == "/stats":
                d = mind.drives
                print(f"  curiosity {d.curiosity:.2f} | last surprise {d.surprise:.2f} | last RPE {d.last_rpe:+.2f}")
                br = mind.monitor.brier()
                print(f"  confidence bias {mind.monitor.bias:+.2f} | Brier {'n/a' if br is None else f'{br:.3f}'}")
                print(f"  episodes {len(mind.episodic.episodes)} | beliefs {len(mind.semantic.beliefs)}")
            else:
                print(__doc__)
            continue

        r = mind.step(line)
        if trace:
            print(r.explain())
        print(f"\nrumi> {r.text}")
        mind.save(args.state)

    mind.save(args.state)
    print(f"saved to {args.state}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
