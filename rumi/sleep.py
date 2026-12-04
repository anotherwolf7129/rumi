"""Sleep: offline replay that turns episodes into lasting beliefs.

Episodes are replayed in order of priority (salience plus surprise), the way
the hippocampus preferentially replays important experiences. The backend
distills general beliefs from them, which are written into semantic memory.
Replayed episodes are marked consolidated and can later be forgotten.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from . import prompts
from .backends import Backend, extract_json
from .memory import EpisodicMemory, SemanticMemory


@dataclass
class SleepReport:
    replayed: int = 0
    beliefs: list[str] = field(default_factory=list)
    forgotten: int = 0


def sleep(episodic: EpisodicMemory, semantic: SemanticMemory, backend: Backend, batch: int = 40) -> SleepReport:
    report = SleepReport()
    pending = episodic.unconsolidated()
    if not pending:
        return report
    pending.sort(key=lambda e: e.salience + e.surprise, reverse=True)
    for start in range(0, len(pending), batch):
        chunk = pending[start : start + batch]
        lines = "\n".join(f"[{e.id}] ({e.kind}, salience {e.salience:.2f}) {e.text}" for e in chunk)
        data = extract_json(backend.complete(f"Episodes:\n{lines}", system=prompts.CONSOLIDATE, max_tokens=2048))
        valid_ids = {e.id for e in chunk}
        if isinstance(data, list):
            for item in data:
                if not isinstance(item, dict) or not item.get("belief"):
                    continue
                try:
                    conf = float(item.get("confidence", 0.5))
                except (TypeError, ValueError):
                    conf = 0.5
                srcs = [int(s) for s in item.get("sources", []) if str(s).isdigit() and int(s) in valid_ids]
                b = semantic.upsert(str(item["belief"]), conf, srcs, t=episodic.clock)
                report.beliefs.append(b.text)
        episodic.mark_consolidated(valid_ids)
        report.replayed += len(chunk)
    report.forgotten = episodic.forget()
    return report
