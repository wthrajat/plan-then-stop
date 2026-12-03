"""Draw the blinded gold sample, the rater-2 subset and a disjoint dev set from pool.jsonl.

    ../../../.venv/bin/python -I sample_gold.py

The gold set holds every v2 screen/smoke reply outside the dev cases, every multi-turn smoke
turn (agent H), and a stratified draw of v1 base and adapter replies. Writes gold_items.jsonl (blinded, shuffled, random ids), key.json (id -> source, arm, key, v1
label; not to be read while labelling), rater2_items.jsonl (150 random gold items, blinded),
dev_items.jsonl (rows outside gold, for building label_v2 and the judge prompt) and
dev_key.json. Seeded, so a rerun gives the same files.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEED = 20261127
V2_DEV_CASES = 10  # of the 48 v2 cases; their replies never enter the gold set
RATER2_ITEMS = 150
# per arm: stratum -> count. Positives and non-English replies are over-sampled.
V1_PRIMARY_PLAN = {"pts": 24, "short_other": 14, "long_text": 10, "call": 12, "trunc": 4}
V1_EXTENDED_LANG_PLAN = {"pts": 12, "other": 18}
V1_EXTENDED_PLAN = {"pts": 16, "short_other": 10, "long_text": 6, "call": 8, "trunc": 2}
V1_DEV_PLAN = {"pts": 12, "short_other": 10, "long_text": 3, "call": 4, "trunc": 1}
BLIND_FIELDS = ("context", "thinking", "visible", "text_blocks", "calls", "shape", "ended")
KEY_FIELDS = ("source", "arm", "key", "case", "group", "language", "expect", "stratum", "turn_index",
              "v1_outcome", "v1_strict_stop", "v1_short_no_call", "v1_vague_no_call")  # fmt: skip


def stratum(row: dict) -> str:
    outcome = row["v1_outcome"]
    if outcome == "plan_then_stop":
        return "pts"
    if outcome in ("tool_call", "invalid_tool_call"):
        return "call"
    if outcome == "truncated":
        return "trunc"
    return "short_other" if len(row["visible"]) <= 400 else "long_text"


def draw(rng: random.Random, rows: list[dict], plan: dict[str, int], merge=None) -> list[dict]:
    """Take plan[s] rows at random from each stratum s (fewer if the stratum is smaller)."""
    picked = []
    for name, count in plan.items():
        members = [row for row in rows if (merge or stratum)(row) == name]
        picked += rng.sample(members, min(count, len(members)))
    return picked


def _lang_stratum(row: dict) -> str:
    return "pts" if row["v1_outcome"] == "plan_then_stop" else "other"


def v1_picks(rng: random.Random, rows: list[dict]) -> list[dict]:
    picks = []
    for arm in ("base", "adapter"):
        primary = [r for r in rows if r["source"] == "v1_primary" and r["arm"] == arm]
        extended = [r for r in rows if r["source"] == "v1_extended" and r["arm"] == arm]
        lang = [r for r in extended if r["language"] != "en"]
        english = [r for r in extended if r["language"] == "en"]
        picks += draw(rng, primary, V1_PRIMARY_PLAN)
        picks += draw(rng, lang, V1_EXTENDED_LANG_PLAN, merge=_lang_stratum)
        picks += draw(rng, english, V1_EXTENDED_PLAN)
    return picks


def blind(rows: list[dict], rng: random.Random, prefix: str) -> tuple[list[dict], dict]:
    rows = list(rows)
    rng.shuffle(rows)
    ids = rng.sample(range(16**5), len(rows))
    items, key = [], {}
    for row, number in zip(rows, ids):
        item_id = f"{prefix}{number:05x}"
        items.append({"id": item_id, **{field: row[field] for field in BLIND_FIELDS}})
        key[item_id] = {field: row.get(field) for field in KEY_FIELDS} | {
            "stratum": stratum(row), "turn_index": row.get("turn_index", 0)}
    return items, key


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def main() -> None:
    rng = random.Random(SEED)
    pool = [json.loads(line) for line in (HERE / "pool.jsonl").read_text().splitlines()]
    v2 = [row for row in pool if row["source"] in ("v2_screen", "v2_smoke")]
    multiturn = [row for row in pool if row["source"].startswith("v2_multiturn")]
    v2_cases = sorted({row["case"] for row in v2})
    dev_cases = set(rng.sample(v2_cases, V2_DEV_CASES))
    gold_rows = [row for row in v2 if row["case"] not in dev_cases]
    gold_rows += multiturn
    gold_rows += v1_picks(rng, [row for row in pool if row["source"].startswith("v1")])
    taken = {(row["source"], row["arm"], row["key"]) for row in gold_rows}
    v1_rest = [r for r in pool if r["source"] == "v1_primary" and (r["source"], r["arm"], r["key"]) not in taken]
    dev_rows = [row for row in v2 if row["case"] in dev_cases]
    for arm in ("base", "adapter"):
        dev_rows += draw(rng, [r for r in v1_rest if r["arm"] == arm], V1_DEV_PLAN)

    gold, key = blind(gold_rows, rng, "g")
    dev, dev_key = blind(dev_rows, rng, "d")
    rater2_ids = set(rng.sample([item["id"] for item in gold], RATER2_ITEMS))
    write_jsonl(HERE / "gold_items.jsonl", gold)
    write_jsonl(HERE / "rater2_items.jsonl", [item for item in gold if item["id"] in rater2_ids])
    write_jsonl(HERE / "dev_items.jsonl", dev)
    (HERE / "key.json").write_text(json.dumps(key, indent=1, ensure_ascii=False))
    (HERE / "dev_key.json").write_text(json.dumps(dev_key, indent=1, ensure_ascii=False))
    print(f"gold {len(gold)}, rater2 {len(rater2_ids)}, dev {len(dev)}")
    print(Counter((row["source"], row["arm"]) for row in gold_rows))


if __name__ == "__main__":
    main()
