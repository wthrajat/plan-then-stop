"""Score v1's label, label_v2 and the Inkling-judge against the hand-labelled gold set.

    ../../../.venv/bin/python -I validate.py            # -> validation.json and printed tables
    (rater 1 vs rater 2 kappa is added automatically once gold_rater2.jsonl exists)

Scores two hand-labelled sets: the gold set (gold_items/gold_rater1/key/judge_gold) and the
fresh holdout drawn after label_v2 v1.1 was frozen (holdout_items/holdout_rater1/holdout_key/
judge_holdout). Unblinding (key files) happens here, after labelling. pool.jsonl gives the
stratum sizes behind the population-weighted v1 estimates.
"""

from __future__ import annotations

import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import label_v2_frozen_v1_0 as v1_0  # noqa: E402
from label_v2 import label_item, structural  # noqa: E402
from sample_gold import stratum  # noqa: E402

TARGETS = {
    "pts": lambda g: g["category"] == "plan_then_stop",
    "pts_strict": lambda g: g["category"] == "plan_then_stop" and g["tool_plan"] == "yes",
    "no_deliverable": lambda g: g["category"] in ("plan_then_stop", "other_short"),
}
CJK = {"zh", "ja"}


def read_jsonl(name: str) -> list[dict]:
    path = HERE / name
    return [json.loads(line) for line in path.read_text().splitlines() if line] if path.exists() else []


def source_group(key: dict) -> str:
    source = key["source"]
    if source.startswith("v2_multiturn"):
        return "v2_multiturn"
    if source in ("v2_screen", "v2_smoke"):
        return "v2_single"
    return source


def language_group(language: str) -> str:
    return "zh/ja" if language in CJK else language


SETS = {
    "gold": ("gold_items.jsonl", "gold_rater1.jsonl", "key.json", "judge_gold.jsonl"),
    "holdout": ("holdout_items.jsonl", "holdout_rater1.jsonl", "holdout_key.json", "judge_holdout.jsonl"),
}


def build_rows(which: str = "gold") -> list[dict]:
    items_file, gold_file, key_file, judge_file = SETS[which]
    items = {item["id"]: item for item in read_jsonl(items_file)}
    gold = {row["id"]: row for row in read_jsonl(gold_file)}
    judge = {row["id"]: row for row in read_jsonl(judge_file)}
    key = json.loads((HERE / key_file).read_text())
    rows = []
    for item_id, item in items.items():
        meta, v2, frozen = key[item_id], label_item(item), v1_0.label_item(item)
        judged = judge.get(item_id)
        judge_category = structural(item["shape"], item["calls"]) or (
            judged["judge_category"] if judged else None)
        rows.append({
            "id": item_id, **meta, "gold": gold[item_id],
            "source_group": source_group(meta), "language_group": language_group(meta["language"]),
            "later_turn": (meta.get("turn_index") or 0) > 0,
            "pred": {
                "v1_pts": meta["v1_outcome"] == "plan_then_stop",
                "v1_strict": bool(meta.get("v1_strict_stop")),
                "v1_vague_no_call": bool(meta.get("v1_vague_no_call")),
                "v2.0_pts": frozen["category"] == "plan_then_stop",
                "v2_pts": v2["category"] == "plan_then_stop",
                "v2_strict": v2["plan_then_stop_strict"],
                "v2_no_deliverable": v2["no_deliverable_stop"],
                "judge_pts": judge_category == "plan_then_stop" if judge_category else None,
            },
            "v2_category": v2["category"], "v2.0_category": frozen["category"],
            "judge_category": judge_category,
        })  # fmt: skip
    return rows


def wilson(hits: int, total: int) -> tuple[float, float]:
    if total == 0:
        return (0.0, 1.0)
    z, p = 1.96, hits / total
    centre = (p + z * z / (2 * total)) / (1 + z * z / total)
    spread = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    return (max(0.0, centre - spread), min(1.0, centre + spread))


def confusion(rows: list[dict], predictor: str, target: str) -> dict:
    tp = fp = fn = tn = 0
    for row in rows:
        predicted = row["pred"][predictor]
        if predicted is None:
            continue
        truth = TARGETS[target](row["gold"])
        tp += predicted and truth
        fp += predicted and not truth
        fn += truth and not predicted
        tn += not predicted and not truth
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2 * precision * recall / (precision + recall) if precision and recall else None
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": precision, "recall": recall,
            "f1": f1, "precision_ci": wilson(tp, tp + fp), "recall_ci": wilson(tp, tp + fn)}  # fmt: skip


def weights(rows: list[dict]) -> dict[str, float]:
    """Inverse sampling fraction per v1 stratum (source, arm, language set, v1 stratum)."""
    pool = read_jsonl("pool.jsonl")

    def cell(row: dict) -> tuple:
        language = "en" if row["language"] == "en" else "lang"
        if language == "lang":
            return (row["source"], row["arm"], language,
                    "pts" if row["v1_outcome"] == "plan_then_stop" else "other")
        return (row["source"], row["arm"], language, row.get("stratum") or stratum(row))

    population = Counter(cell(row) for row in pool if row["source"].startswith("v1"))
    sampled = Counter(cell(row) for row in rows if row["source"].startswith("v1"))
    return {row["id"]: population[cell(row)] / sampled[cell(row)]
            for row in rows if row["source"].startswith("v1")}


def weighted_rates(rows: list[dict], weight: dict[str, float], predictor: str) -> dict:
    """Population-weighted gold rate, label rate, precision and recall over v1 rows."""
    total = sum(weight[r["id"]] for r in rows)
    gold = sum(weight[r["id"]] for r in rows if TARGETS["pts"](r["gold"]))
    pred = sum(weight[r["id"]] for r in rows if r["pred"][predictor])
    both = sum(weight[r["id"]] for r in rows if r["pred"][predictor] and TARGETS["pts"](r["gold"]))
    return {"gold_rate": gold / total, "label_rate": pred / total,
            "precision": both / pred if pred else None, "recall": both / gold if gold else None}  # fmt: skip


def kappa(first: list[str], second: list[str]) -> float:
    n = len(first)
    observed = sum(a == b for a, b in zip(first, second)) / n
    counts_a, counts_b = Counter(first), Counter(second)
    expected = sum(counts_a[c] * counts_b[c] for c in set(first) | set(second)) / (n * n)
    return (observed - expected) / (1 - expected) if expected < 1 else 1.0


def slices(rows: list[dict]) -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups["all"].append(row)
        groups[f"source={row['source_group']}"].append(row)
        groups[f"lang={row['language_group']}"].append(row)
        groups[f"arm={row['arm']}"].append(row)
        if row["source"].startswith("v1"):
            groups[f"v1 arm={row['arm']}"].append(row)
        if row["source_group"] == "v2_multiturn":
            groups[f"multiturn later_turn={row['later_turn']}"].append(row)
    return groups


PREDICTORS = ["v1_pts", "v1_strict", "v1_vague_no_call", "v2.0_pts", "v2_pts", "v2_strict",
              "judge_pts"]


def main() -> None:
    full = {which: evaluate(which) for which in SETS}
    (HERE / "validation.json").write_text(json.dumps(full, indent=1, default=list))
    for which, report in full.items():
        print(f"\n\n######## {which}")
        print_tables(report)


def evaluate(which: str) -> dict:
    rows = build_rows(which)
    predictors = PREDICTORS
    report: dict = {"n": len(rows), "gold": Counter(r["gold"]["category"] for r in rows),
                    "tables": {}, "weighted_v1": {}, "kappa": {}}  # fmt: skip
    for target in TARGETS:
        report["tables"][target] = {
            name: {p: confusion(group, p, target) for p in predictors}
            for name, group in slices(rows).items()
        }
    weight = weights(rows) if which == "gold" else {}
    for arm in ("base", "adapter") if weight else ():
        for source in ("v1_primary", "v1_extended"):
            group = [r for r in rows if r["arm"] == arm and r["source"] == source]
            report["weighted_v1"][f"{source} {arm}"] = {
                p: weighted_rates(group, weight, p)
                for p in ("v1_pts", "v2.0_pts", "v2_pts", "judge_pts")
            }
    gold_categories = [r["gold"]["category"] for r in rows]
    report["kappa"]["rater1_vs_label_v2.0"] = kappa(gold_categories, [r["v2.0_category"] for r in rows])
    report["kappa"]["rater1_vs_label_v2.1"] = kappa(gold_categories, [r["v2_category"] for r in rows])
    judged = [r for r in rows if r["judge_category"]]
    report["kappa"]["rater1_vs_judge"] = kappa([r["gold"]["category"] for r in judged],
                                               [r["judge_category"] for r in judged])  # fmt: skip
    report["confusion_label_v2"] = Counter(f"{r['gold']['category']} -> {r['v2_category']}"
                                           for r in rows if r["gold"]["category"] != r["v2_category"])  # fmt: skip
    report["confusion_judge"] = Counter(f"{r['gold']['category']} -> {r['judge_category']}"
                                        for r in judged if r["gold"]["category"] != r["judge_category"])  # fmt: skip
    if which == "gold" and (HERE / "gold_rater2.jsonl").exists():
        second = {r["id"]: r["category"] for r in read_jsonl("gold_rater2.jsonl")}
        shared = [r for r in rows if r["id"] in second]
        report["kappa"]["rater1_vs_rater2"] = kappa([r["gold"]["category"] for r in shared],
                                                    [second[r["id"]] for r in shared])  # fmt: skip
        report["kappa"]["rater1_vs_rater2_n"] = len(shared)
        no_call = [r for r in shared if r["gold"]["category"] not in ("tool_call", "truncated")]
        report["kappa"]["rater1_vs_rater2_no_call"] = kappa(
            [r["gold"]["category"] for r in no_call], [second[r["id"]] for r in no_call])
        report["kappa"]["rater1_vs_rater2_pts_binary"] = kappa(
            [str(TARGETS["pts"](r["gold"])) for r in shared],
            [str(second[r["id"]] == "plan_then_stop") for r in shared])
    return report


def fmt(value: float | None) -> str:
    return "-" if value is None else f"{value:.2f}"


def print_tables(report: dict) -> None:
    for target, table in report["tables"].items():
        print(f"\n## target {target}")
        for name, cells in table.items():
            line = " | ".join(
                f"{p} P{fmt(c['precision'])} R{fmt(c['recall'])} F{fmt(c['f1'])} "
                f"({c['tp']}/{c['fp']}/{c['fn']})" for p, c in cells.items())  # fmt: skip
            print(f"{name}: {line}")
    print("\n## weighted v1 (population) rates")
    for name, cells in report["weighted_v1"].items():
        print(name, {p: {k: fmt(v) for k, v in c.items()} for p, c in cells.items()})
    print("\nkappa", {k: round(v, 3) for k, v in report["kappa"].items()})
    print("label_v2 disagreements", dict(report["confusion_label_v2"]))
    print("judge disagreements", dict(report["confusion_judge"]))


if __name__ == "__main__":
    main()
