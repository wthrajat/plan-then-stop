"""v1's headline numbers under three labels: the Inkling-judge, label_v2 v1.1, and v1's label.

    ../../../../.venv/bin/python -I report.py          # -> tables.md, results.json
    ../../../../.venv/bin/python -I report.py --mock   # mock judge labels; writes nothing

Offline. Judge labels: structure first, then judged/<arm>.jsonl; an unparseable judge reply
falls back to label_v2 v1.1 (PREREG §5). A row whose group still has unjudged turns is marked
pending instead of being computed on part of the data. Rows v1 marks corrupt are dropped, as
v1 does, so every label shares one denominator.

Statistics follow PREREG §6 and v2/stats: single-prompt rows get Wilson intervals, Newcombe for
the change and Fisher's p; pooled rows get a two-level clustered bootstrap (prompts, then
replies; 10,000 draws, seed 0) and Wilcoxon on per-prompt differences.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STATS = HERE.parent.parent / "stats"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent / "judge"))
sys.path.insert(0, str(STATS))

import clustered as cs  # noqa: E402
from label_v2 import structural  # noqa: E402
from tables import compare  # noqa: E402

from build_items import EXTENDED_ARMS, ITEMS, PRIMARY_ARMS, read_jsonl  # noqa: E402
from evaluate import GROUPS  # noqa: E402
from extended import EXTENDED_GROUPS  # noqa: E402

DRAWS, SEED = 10_000, 0
LABELS = ("judge", "v2", "v1")
SEEDS = ("dpo_s0", "dpo_s1", "dpo_s2")
ADAPTERS = ("dpo_s0", "dpo_s1", "dpo_s2", "dpo_s0_step25", "dpo_pub")
TOOL_GROUPS = ("hf21 seven messages", "hf21 single message", "hf21 with reminder",
               "held-out chat", "held-out coding", "unseen tools", "held-out with tools")  # fmt: skip
PTS_ONLY_GROUPS = ("direct questions", "no tools control")
SEED_GROUPS = ("hf21 seven messages", "held-out chat", "held-out with tools")
METRICS = ("pts", "no_deliverable_stop", "full_answer", "text_clarify")
TABLES, RESULTS = HERE / "tables.md", HERE / "results.json"


# --- labels -------------------------------------------------------------------------------


def judge_category(item: dict, judged: dict | None) -> str | None:
    """Structure, then the judge, then label_v2 v1.1 if the judge's reply had no answer."""
    decided = structural(item["shape"], item["calls"])
    if decided:
        return decided
    if judged is None:
        return None  # not judged yet
    return judged["judge_category"] or item["v2_category"]


def metric_values(category: str | None, item: dict, label: str) -> dict[str, int | None]:
    if label == "v1":
        return {"pts": int(item["v1_outcome"] == "plan_then_stop"),
                "no_deliverable_stop": int(bool(item["v1_vague_no_call"])),
                "full_answer": int(bool(item["v1_full_answer"])),
                "text_clarify": None}  # fmt: skip
    if category is None:
        return dict.fromkeys(METRICS)
    return {"pts": int(category == "plan_then_stop"),
            "no_deliverable_stop": int(category in ("plan_then_stop", "other_short")),
            "full_answer": int(category == "full_answer"),
            "text_clarify": int(category == "text_clarify")}  # fmt: skip


def load_arm(arm: str, mock: bool) -> list[dict]:
    path = (HERE / "judged_mock" if mock else HERE / "judged") / f"{arm}.jsonl"
    judged = {row["id"]: row for row in read_jsonl(path)} if path.exists() else {}
    rows = []
    for item in read_jsonl(ITEMS / f"{arm}.jsonl"):
        if item["v1_outcome"] == "corrupt":
            continue
        category = judge_category(item, judged.get(item["id"]))
        fallback = category is not None and item["id"] in judged and not judged[item["id"]]["judge_category"]
        rows.append({
            "case": item["case"], "family": item["family"], "fallback": fallback,
            "judge": metric_values(category, item, "judge"),
            "v2": metric_values(item["v2_category"], item, "v2"),
            "v1": metric_values(None, item, "v1"),
        })  # fmt: skip
    return rows


# --- per-prompt lists ---------------------------------------------------------------------


def prompt_lists(rows: list[dict], cases: list[str], label: str, metric: str) -> list[list[int]] | None:
    """One 0/1 list per prompt, or None if any reply in the group is still unlabelled."""
    lists = {case: [] for case in cases}
    for row in rows:
        if row["case"] in lists:
            value = row[label][metric]
            if value is None:
                return None
            lists[row["case"]].append(value)
    return [lists[case] for case in cases]


def group_cases(arms: dict[str, list[dict]], families: tuple[str, ...]) -> list[str]:
    return sorted({r["case"] for rows in arms.values() for r in rows if r["family"] in families})


def rate_interval(lists: list[list[int]]) -> tuple[float, float]:
    """Wilson for one prompt; clustered bootstrap (prompts, then replies) for several."""
    arm = cs.Arm.from_lists(lists)
    if len(lists) == 1:
        return cs.wilson_interval(int(arm.hits.sum()), int(arm.replies.sum()))
    rng = np.random.default_rng(SEED)
    drawn = cs._draw_prompts(len(lists), DRAWS, rng)
    return cs.percentile_interval(cs._resampled_rates(arm, drawn, rng))


# --- comparisons --------------------------------------------------------------------------


def comparison(base: list[list[int]], tuned: list[list[int]]) -> dict:
    row = compare(base, tuned, DRAWS, SEED)
    keep = ("prompts", "base", "tuned", "change", "fisher_p", "newcombe",
            "clustered_interval", "wilcoxon_p")  # fmt: skip
    out = {key: row[key] for key in keep if key in row}
    out["base_interval"] = rate_interval(base)
    out["tuned_interval"] = rate_interval(tuned)
    out["change_interval"] = row.get("newcombe") or row.get("clustered_interval")
    out["p"] = row["fisher_p"] if len(base) == 1 else row["wilcoxon_p"]
    return out


def group_metrics(group: str) -> tuple[str, ...]:
    return ("pts",) if group in PTS_ONLY_GROUPS else METRICS


def primary_comparisons(arms: dict[str, list[dict]]) -> list[dict]:
    results = []
    for group in (*TOOL_GROUPS, *PTS_ONLY_GROUPS):
        cases = group_cases(arms, GROUPS[group])
        for metric in group_metrics(group):
            for adapter in ADAPTERS:
                for label in LABELS:
                    if label == "v1" and metric == "text_clarify":
                        continue  # v1 has no such category
                    base = prompt_lists(arms["base"], cases, label, metric)
                    tuned = prompt_lists(arms[adapter], cases, label, metric)
                    row = {"group": group, "metric": metric, "adapter": adapter, "label": label}
                    if base is None or tuned is None:
                        results.append({**row, "pending": True})
                    elif sum(map(len, base)):
                        results.append({**row, **comparison(base, tuned)})
    return results


def seed_summary(arms: dict[str, list[dict]]) -> list[dict]:
    """3-seed mean and range of the adapter rate, and the joint bootstrap of the mean change."""
    results = []
    for group in SEED_GROUPS:
        cases = group_cases(arms, GROUPS[group])
        for label in LABELS:
            lists = [prompt_lists(arms[a], cases, label, "pts") for a in ("base", *SEEDS)]
            if any(x is None for x in lists):
                results.append({"group": group, "label": label, "pending": True})
                continue
            base, *adapters = [cs.Arm.from_lists(x) for x in lists]
            rates = [a.rate for a in adapters]
            samples = cs.seeds_bootstrap(base, adapters, DRAWS, SEED)
            results.append({
                "group": group, "label": label, "base": base.rate,
                "seed_rates": dict(zip(SEEDS, rates)), "mean": float(np.mean(rates)),
                "range": (min(rates), max(rates)),
                "mean_change": float(np.mean(rates)) - base.rate,
                "mean_change_interval": cs.percentile_interval(samples),
                "relative_drop": 1 - float(np.mean(rates)) / base.rate if base.rate else None,
            })  # fmt: skip
    return results


def extended_comparisons(arms: dict[str, list[dict]]) -> list[dict]:
    results = []
    for group, (families, _metrics) in EXTENDED_GROUPS.items():
        cases = group_cases(arms, families)
        if not cases:
            continue
        for label in LABELS:
            base = prompt_lists(arms["ext_base"], cases, label, "pts")
            tuned = prompt_lists(arms["ext_dpo_s0"], cases, label, "pts")
            row = {"group": group, "metric": "pts", "adapter": "ext_dpo_s0", "label": label}
            if base is None or tuned is None:
                results.append({**row, "pending": True})
            else:
                results.append({**row, **comparison(base, tuned)})
    return results


def coverage(arms: dict[str, list[dict]]) -> dict:
    out = {}
    for arm, rows in arms.items():
        pending = sum(r["judge"]["pts"] is None for r in rows)
        out[arm] = {"replies": len(rows), "pending": pending,
                    "fallback": sum(r["fallback"] for r in rows)}  # fmt: skip
    return out


# --- output -------------------------------------------------------------------------------


def pct(value: float) -> str:
    return f"{100 * value:.1f}%"


def cell(counts, interval) -> str:
    hits, total = counts
    return f"{hits}/{total} ({pct(hits / total)}, {pct(interval[0])}-{pct(interval[1])})"


def change_cell(row: dict) -> str:
    low, high = row["change_interval"]
    return f"{100 * row['change']:+.1f} ({100 * low:+.1f} to {100 * high:+.1f})"


def comparison_lines(rows: list[dict], title: str) -> list[str]:
    lines = [f"## {title}", "", "| group | metric | adapter | label | base | adapter | change, points (95% CI) | p |",
             "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for r in rows:
        head = f"| {r['group']} | {r['metric']} | {r['adapter']} | {r['label']} |"
        if r.get("pending"):
            lines.append(f"{head} pending | | | |")
            continue
        lines.append(f"{head} {cell(r['base'], r['base_interval'])} | "
                     f"{cell(r['tuned'], r['tuned_interval'])} | {change_cell(r)} | {r['p']:.2g} |")  # fmt: skip
    return [*lines, ""]


def seed_lines(rows: list[dict]) -> list[str]:
    lines = ["## 3-seed summary (pts; seeds 0-2 at step 5)", "",
             "| group | label | base | seed 0 | seed 1 | seed 2 | mean | range | mean change (95% CI) | relative drop |",
             "|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for r in rows:
        if r.get("pending"):
            lines.append(f"| {r['group']} | {r['label']} | pending | | | | | | | |")
            continue
        seeds = " | ".join(pct(r["seed_rates"][s]) for s in SEEDS)
        low, high = r["mean_change_interval"]
        drop = pct(r["relative_drop"]) if r["relative_drop"] is not None else "n/a"
        lines.append(f"| {r['group']} | {r['label']} | {pct(r['base'])} | {seeds} | {pct(r['mean'])} | "
                     f"{pct(r['range'][0])} to {pct(r['range'][1])} | {100 * r['mean_change']:+.1f} "
                     f"({100 * low:+.1f} to {100 * high:+.1f}) | {drop} |")  # fmt: skip
    return [*lines, ""]


def render(results: dict) -> str:
    lines = ["# v1 re-scored: tables (generated by report.py)", "",
             "Coverage: " + json.dumps(results["coverage"]), ""]  # fmt: skip
    lines += comparison_lines(results["primary"], "Primary eval, every adapter against base")
    lines += seed_lines(results["seeds"])
    if results["extended"]:
        lines += comparison_lines(results["extended"], "Extended eval, seed 0 step 5 against base (pts)")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mock", action="store_true")
    args = parser.parse_args()
    primary = {arm: load_arm(arm, args.mock) for arm in PRIMARY_ARMS}
    extended = {}
    if all((ITEMS / f"{arm}.jsonl").exists() for arm in EXTENDED_ARMS):
        extended = {arm: load_arm(arm, args.mock) for arm in EXTENDED_ARMS}
    results = {
        "coverage": coverage({**primary, **extended}),
        "primary": primary_comparisons(primary),
        "seeds": seed_summary(primary),
        "extended": extended_comparisons(extended) if extended else [],
    }
    text = render(results)
    if args.mock:
        print(text[:3000])
        return
    TABLES.write_text(text + "\n")
    RESULTS.write_text(json.dumps(results, indent=1, default=float))
    print(f"wrote {TABLES.name}, {RESULTS.name}")


if __name__ == "__main__":
    main()
