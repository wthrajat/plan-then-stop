"""Write PROGRESS.md: replies per arm, judge calls, ledger cost and a rough ETA.

    python progress.py [--mock]
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime

import common as cm

TARGET_PER_ARM = 290 * cm.SAMPLES_PER_CASE + cm.EMAIL_SAMPLES


def _parse(stamp: str) -> float | None:
    try:
        return datetime.strptime(stamp[:19], "%Y-%m-%dT%H:%M:%S").timestamp()
    except (ValueError, TypeError):
        return None


def counts(mock: bool) -> tuple[dict[str, int], list[float]]:
    replies, times = {}, []
    for arm in cm.ALL_ARMS:
        rows = cm.read_jsonl(cm.raw_path(arm, mock))
        replies[arm] = len(rows)
        times += [t for t in (_parse(r.get("written_at", "")) for r in rows) if t]
    return replies, times


def eta_line(replies: dict[str, int], times: list[float]) -> str:
    done = sum(replies.values())
    total = TARGET_PER_ARM * len(cm.ALL_ARMS)
    if len(times) < 2 or done == 0:
        return "ETA: not enough data yet"
    rate = done / max(max(times) - min(times), 1)  # replies per second, whole run so far
    hours = (total - done) / rate / 3600
    return f"sampling rate {rate * 3600:,.0f} replies/h over the run; ETA {hours:.1f} h"


def write(mock: bool, note: str = "") -> str:
    replies, times = counts(mock)
    judged = cm.read_jsonl(cm.judge_path(mock))
    unparsed = sum(1 for row in judged if row.get("judge_category") is None)
    ledger = json.loads(cm.LEDGER_PATH.read_text()) if cm.LEDGER_PATH.exists() else []
    usd = sum(entry["usd"] for entry in ledger)
    lines = [
        "# Progress, v2 main eval (R1)", "",
        f"Updated {time.strftime('%Y-%m-%d %H:%M:%S')}. {note}", "",
        f"| arm | replies | target |", "|---|---|---|",
        *(f"| {arm} | {n} | {TARGET_PER_ARM} |" for arm, n in replies.items()),
        "", f"- Replies total: {sum(replies.values()):,} of {TARGET_PER_ARM * len(cm.ALL_ARMS):,}",
        f"- Judge calls done: {len(judged):,} ({unparsed} unparseable -> label_v2 fallback)",
        f"- Ledger: {len(ledger)} entries, ${usd:.2f}",
        f"- {eta_line(replies, times)}",
        "- SAMPLING_DONE marker: " + ("yes" if (cm.out_dir(mock) / "SAMPLING_DONE").exists() else "no"),
    ]  # fmt: skip
    text = "\n".join(lines) + "\n"
    (cm.HERE / ("mock" if mock else "") / "PROGRESS.md").write_text(text)
    return text


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mock", action="store_true")
    print(write(parser.parse_args().mock))
