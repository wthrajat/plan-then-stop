"""Draw a fresh, blinded holdout of no-call v1 replies that are in neither the gold nor the dev set.

    ../../../.venv/bin/python -I holdout.py   # -> holdout_items.jsonl, holdout_key.json

Drawn after label_v2 v1.1 was frozen, to check v1.1 (fitted partly on gold errors) out of
sample. Only turns that ended with one text block and no call are drawn, because the
structural categories need no rater. v2 replies are all used already, so this is v1 only.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from label_v2 import structural  # noqa: E402
from sample_gold import blind, draw, write_jsonl  # noqa: E402

SEED = 20261128
PLAN = {"pts": 10, "short_other": 10}
EXTENDED_EN = {"pts": 6, "short_other": 6}
EXTENDED_LANG = {"pts": 4, "short_other": 4}


def kind(row: dict) -> str:
    if row["v1_outcome"] == "plan_then_stop":
        return "pts"
    return "short_other" if len(row["visible"]) <= 400 else "long_text"


def main() -> None:
    rng = random.Random(SEED)
    used = {(k["source"], k["arm"], k["key"])
            for name in ("key.json", "dev_key.json")
            for k in json.loads((HERE / name).read_text()).values()}  # fmt: skip
    pool = [json.loads(line) for line in (HERE / "pool.jsonl").read_text().splitlines()]
    rest = [r for r in pool if r["source"].startswith("v1") and (r["source"], r["arm"], r["key"]) not in used
            and structural(r["shape"], r["calls"]) is None]  # fmt: skip
    picks = []
    for arm in ("base", "adapter"):
        mine = [r for r in rest if r["arm"] == arm]
        picks += draw(rng, [r for r in mine if r["source"] == "v1_primary"], PLAN, merge=kind)
        extended = [r for r in mine if r["source"] == "v1_extended"]
        picks += draw(rng, [r for r in extended if r["language"] == "en"], EXTENDED_EN, merge=kind)
        picks += draw(rng, [r for r in extended if r["language"] != "en"], EXTENDED_LANG, merge=kind)
    items, key = blind(picks, rng, "h")
    write_jsonl(HERE / "holdout_items.jsonl", items)
    (HERE / "holdout_key.json").write_text(json.dumps(key, indent=1, ensure_ascii=False))
    print(f"holdout {len(items)}")


if __name__ == "__main__":
    main()
