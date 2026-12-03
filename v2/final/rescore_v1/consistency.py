"""Do this run's judge labels match agent D's earlier judge labels on the same v1 replies?

    ../../../../.venv/bin/python -I consistency.py     # prints agreement; offline

Agent D judged some v1 replies (dev, gold, holdout) with the same frozen prompt and settings.
The judge was 20/20 deterministic on repeat, so the categories should agree here too.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
JUDGE_DIR = HERE.parent.parent / "judge"
SETS = (("dev_key.json", "judge_dev.jsonl"), ("key.json", "judge_gold.jsonl"),
        ("holdout_key.json", "judge_holdout.jsonl"))  # fmt: skip
ARMS = {("v1_primary", "base"): "base", ("v1_primary", "adapter"): "dpo_s0",
        ("v1_extended", "base"): "ext_base", ("v1_extended", "adapter"): "ext_dpo_s0"}  # fmt: skip


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line] if path.exists() else []


def earlier_labels() -> dict[str, str]:
    """This folder's item id -> agent D's judge category."""
    out = {}
    for key_file, judge_file in SETS:
        key = json.loads((JUDGE_DIR / key_file).read_text())
        for row in read_jsonl(JUDGE_DIR / judge_file):
            meta = key.get(row["id"])
            arm = meta and ARMS.get((meta["source"], meta["arm"]))
            if arm and row["judge_category"]:
                out[f"{arm}|{meta['key']}"] = row["judge_category"]
    return out


def main() -> None:
    earlier = earlier_labels()
    now = {}
    for path in sorted((HERE / "judged").glob("*.jsonl")):
        now.update({row["id"]: row["judge_category"] for row in read_jsonl(path)})
    shared = sorted(set(earlier) & set(now))
    differ = [(i, earlier[i], now[i]) for i in shared if earlier[i] != now[i]]
    print(f"{len(shared)} replies judged in both runs; {len(shared) - len(differ)} agree")
    print(Counter(f"{a} -> {b}" for _i, a, b in differ))
    for item in differ[:20]:
        print(item)


if __name__ == "__main__":
    main()
