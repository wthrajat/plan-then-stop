"""Draw the blinded label-validation sample from the final eval (PREREG §5).

    python validation_sample.py [--mock]
      -> validation_items.jsonl  (blinded, shuffled, random ids; what raters see)
      -> validation_key.json     (id -> arm, case, reply key, judge and label_v2 labels,
                                  stratum, stratum size; do not open while labelling)

Universe: replies the judge labelled (one text block, no call, turn ended). Every other turn is
labelled from structure, so judge precision and recall can only differ from the truth here.
Strata: arm x judge verdict (plan_then_stop or not). Per arm, POSITIVES judge positives and
NEGATIVES judge negatives at random; when an arm has fewer positives, all are taken and the
rest of its quota goes to negatives. Stratum sizes are stored so rates can be reweighted.
"""

from __future__ import annotations

import argparse
import json
import random

import common as cm

SEED = 20261128
POSITIVES = 16
NEGATIVES = 16
BLIND_FIELDS = ("context", "thinking", "visible", "text_blocks", "calls", "shape", "ended")


def judged_pool(mock: bool) -> list[dict]:
    from judge_main import item_of

    judged = {row["id"]: row for row in cm.read_jsonl(cm.judge_path(mock))}
    cases = cm.all_cases()
    pool = []
    for arm in cm.ALL_ARMS:
        for row in cm.read_jsonl(cm.raw_path(arm, mock)):
            verdict = judged.get(row["key"])
            if verdict is None:
                continue
            item = item_of(row, cases[row["case"]])
            item["judge_category"] = verdict["judge_category"]
            pool.append(item)
    return pool


def draw(pool: list[dict], rng: random.Random) -> list[dict]:
    picked = []
    for arm in cm.ALL_ARMS:
        mine = [item for item in pool if item["arm"] == arm]
        positive = [i for i in mine if i["judge_category"] == "plan_then_stop"]
        negative = [i for i in mine if i["judge_category"] != "plan_then_stop"]
        take_pos = min(POSITIVES, len(positive))
        take_neg = min(NEGATIVES + POSITIVES - take_pos, len(negative))
        for items, take, name in ((positive, take_pos, "judge_pts"),
                                  (negative, take_neg, "judge_other")):  # fmt: skip
            for item in rng.sample(items, take):
                picked.append({**item, "stratum": f"{arm}|{name}", "stratum_size": len(items)})
    return picked + top_up(pool, picked, rng)


def top_up(pool: list[dict], picked: list[dict], rng: random.Random) -> list[dict]:
    """An arm with too few judged replies (force_call) leaves the draw short of the quota.
    Fill the gap from the other arms' undrawn judged replies, half judge positives, half
    negatives, each item keeping its own arm x verdict stratum (weights stay N/n per stratum)."""
    quota = len(cm.ALL_ARMS) * (POSITIVES + NEGATIVES)
    taken = {item["id"] for item in picked}
    sizes = {item["stratum"]: item["stratum_size"] for item in picked}
    rest = [item for item in pool if item["id"] not in taken]
    is_pos = lambda item: item["judge_category"] == "plan_then_stop"  # noqa: E731
    gap = quota - len(picked)
    extra = []
    for want, chosen in ((gap // 2, [i for i in rest if is_pos(i)]),
                         (gap - gap // 2, [i for i in rest if not is_pos(i)])):  # fmt: skip
        extra += rng.sample(chosen, min(want, len(chosen)))
    out = []
    for item in extra:
        stratum = f"{item['arm']}|{'judge_pts' if is_pos(item) else 'judge_other'}"
        out.append({**item, "stratum": stratum, "stratum_size": sizes[stratum], "top_up": True})
    return out


def blind(picked: list[dict], rng: random.Random) -> tuple[list[dict], dict]:
    rng.shuffle(picked)
    ids = set()
    items, key = [], {}
    for item in picked:
        new_id = f"v{rng.getrandbits(24):06x}"
        while new_id in ids:
            new_id = f"v{rng.getrandbits(24):06x}"
        ids.add(new_id)
        items.append({"id": new_id, **{field: item[field] for field in BLIND_FIELDS}})
        key[new_id] = {"key": item["id"], "arm": item["arm"], "case": item["case"],
                       "judge_category": item["judge_category"], "stratum": item["stratum"],
                       "stratum_size": item["stratum_size"]}  # fmt: skip
    return items, key


def add_label_v2(key: dict, items: list[dict]) -> None:
    from label_v2 import label_item

    for item in items:
        key[item["id"]]["label_v2"] = label_item(item)["category"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mock", action="store_true")
    mock = parser.parse_args().mock
    rng = random.Random(SEED)
    items, key = blind(draw(judged_pool(mock), rng), rng)
    add_label_v2(key, items)
    base = cm.out_dir(mock).parent
    (base / "validation_items.jsonl").write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in items))
    (base / "validation_key.json").write_text(json.dumps(key, indent=1, ensure_ascii=False))
    print(f"{len(items)} items; per stratum sizes in validation_key.json")


if __name__ == "__main__":
    main()
