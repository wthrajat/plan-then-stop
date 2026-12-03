"""Print blinded items for reading, one block per item.

    ../../../.venv/bin/python -I show.py gold_items.jsonl 0 25     # items 0..24
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path


def squash(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def render(item: dict, request_chars: int = 400) -> str:
    context = item["context"]
    previous = context.get("previous_message") or {}
    calls = [f"{c['name']}({json.dumps(c['arguments'], ensure_ascii=False)[:160]})" for c in item["calls"]]
    lines = [
        f"=== {item['id']}  shape={item['shape']}  tools={context['tools'][:8]}"
        f"{'+' if len(context['tools']) > 8 else ''} clar={context['clarifiers']} turns={context['user_turns']}",
        f"PREV[{previous.get('role')}]: {squash(previous.get('content', ''))[:200]}",
        f"LAST[{context['last_message_role']}]: {squash(context['last_message'])[:request_chars]}",
        f"THINK: {squash(item['thinking'])}",
        f"TEXT({len(item['visible'])}): {squash(item['visible'])}",
    ]
    if calls:
        lines.append(f"CALLS: {' | '.join(calls)}")
    return "\n".join(lines)


def main() -> None:
    path, start, stop = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line]
    for item in rows[start:stop]:
        print(render(item))


if __name__ == "__main__":
    main()
