"""Clustered comparisons of v1 arms, as markdown tables and a JSON of every number."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import clustered as cs
from cluster import REPLICATES, _import_v1, group_cases, group_specs, prompt_lists

ADAPTER_LABELS = {
    "seed0": "seed 0, step 5 (selected)",
    "seed1": "seed 1, step 5",
    "seed2": "seed 2, step 5",
    "pub": "published (seed 0 recipe, step 5)",
    "seed0-step25": "seed 0, step 25",
}
SEED_METRICS = ("plan_then_stop", "strict_stop", "tool_call", "full_answer", "short_no_call",
                "over_call", "unfinished", "invalid_tool_call", "correct", "extra_blocks")
PER_PROMPT_VIEWS = (
    ("held-out chat", "plan_then_stop"),
    ("direct questions", "over_call"),
)


def _v1_tools():
    _import_v1()
    from report import difference_interval
    from reuse import fisher_exact

    return difference_interval, fisher_exact


def _counts(lists: list[list[int]]) -> tuple[int, int]:
    return sum(map(sum, lists)), sum(map(len, lists))


def compare(base: list[list[int]], tuned: list[list[int]], draws: int, seed: int) -> dict:
    """Every statistic for one group, one metric, one pair of arms."""
    difference_interval, fisher_exact = _v1_tools()
    first, second = cs.Arm.from_lists(base), cs.Arm.from_lists(tuned)
    b, t = _counts(base), _counts(tuned)
    v1_low, v1_high = difference_interval(
        {i: [bool(x) for x in v] for i, v in enumerate(base) if v},
        {i: [bool(x) for x in v] for i, v in enumerate(tuned) if v},
    )
    row = {
        "prompts": len(base),
        "base": b,
        "tuned": t,
        "change": second.rate - first.rate,
        "v1_interval": (v1_low / 100, v1_high / 100),
        "fisher_p": fisher_exact(b[0], b[1] - b[0], t[0], t[1] - t[0]),
    }
    if len(base) == 1:
        row["wilson_base"] = cs.wilson_interval(*b)
        row["wilson_tuned"] = cs.wilson_interval(*t)
        row["newcombe"] = cs.newcombe_interval(b, t)
        return row
    samples = cs.paired_bootstrap(first, second, draws, seed)
    per_prompt = second.prompt_rates - first.prompt_rates
    positive, negative, sign_p = cs.sign_test(per_prompt)
    icc_base, icc_tuned = cs.icc_anova(first), cs.icc_anova(second)
    iid = cs.iid_variance(first, second)
    deff = float(samples.var()) / iid if iid else None
    row.update(
        clustered_interval=cs.percentile_interval(samples),
        sign=(positive, negative, sign_p),
        wilcoxon_p=cs.wilcoxon_exact(per_prompt),
        icc_base=icc_base,
        icc_tuned=icc_tuned,
        deff_base=cs.design_effect(first, icc_base),
        deff_difference=deff,
        effective_replies=(b[1] / deff) if deff else None,
        prompts_failing_base=int((first.hits > 0).sum()),
    )
    return row


def comparisons(labels: dict, split: str, base_arm: str, tuned_arm: str, args) -> list[dict]:
    rows = []
    for group, (families, metrics) in group_specs()[split].items():
        cases = group_cases(labels, split, families)
        for metric in metrics:
            base = prompt_lists(labels[split], base_arm, cases, metric)
            tuned = prompt_lists(labels[split], tuned_arm, cases, metric)
            if not _counts(base)[1] or (not _counts(base)[0] and not _counts(tuned)[0]):
                continue
            row = compare(base, tuned, args.draws, args.seed)
            rows.append({"group": group, "metric": metric, **row})
    return rows


def across_seeds(labels: dict, args) -> list[dict]:
    """Mean and spread over the three seeds and the published adapter, and a joint bootstrap."""
    rows = []
    hits = labels["primary"]
    for group, (families, metrics) in group_specs()["primary"].items():
        cases = group_cases(labels, "primary", families)
        for metric in (m for m in metrics if m in SEED_METRICS):
            base = cs.Arm.from_lists(prompt_lists(hits, "base", cases, metric))
            adapters = [cs.Arm.from_lists(prompt_lists(hits, a, cases, metric)) for a in REPLICATES]
            if not base.replies.sum() or base.hits.sum() + sum(a.hits.sum() for a in adapters) == 0:
                continue
            rows.append(_seed_row(group, metric, base, adapters, args))
    return rows


def _seed_row(group: str, metric: str, base: cs.Arm, adapters: list[cs.Arm], args) -> dict:
    changes = [a.rate - base.rate for a in adapters]
    per_prompt = np.mean([a.prompt_rates for a in adapters], axis=0) - base.prompt_rates
    samples = cs.seeds_bootstrap(base, adapters, args.draws, args.seed)
    row = {
        "group": group,
        "metric": metric,
        "prompts": len(base.hits),
        "base_rate": base.rate,
        "adapter_changes": dict(zip(REPLICATES, changes)),
        "mean_change": float(np.mean(changes)),
        "prompt_change_range": (float(per_prompt.min()), float(per_prompt.max())),
        "seeds_interval": cs.percentile_interval(samples),
    }
    if len(base.hits) > 1:
        row["wilcoxon_p"] = cs.wilcoxon_exact(per_prompt)
        row["sign"] = cs.sign_test(per_prompt)
    return row


def per_prompt_view(labels: dict, group: str, metric: str) -> list[dict]:
    families = group_specs()["primary"][group][0]
    cases = group_cases(labels, "primary", families)
    out = []
    for case in cases:
        entry = {"case": case}
        for arm in ("base", *REPLICATES):
            values = labels["primary"][arm].get(case, {}).get(metric, [])
            entry[arm] = (sum(values), len(values))
        out.append(entry)
    return out


# --- markdown -----------------------------------------------------------------------------


def _pct(value: float) -> str:
    return f"{100 * value:+.1f}"


def _interval(pair) -> str:
    return f"{_pct(pair[0])} to {_pct(pair[1])}"


def _cell(counts) -> str:
    hits, total = counts
    return f"{hits}/{total} ({100 * hits / total:.0f}%)" if total else "0/0"


def _num(value, digits: int = 2) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def multi_prompt_table(rows: list[dict]) -> list[str]:
    lines = [
        "| group | prompts (base > 0) | metric | base | adapter | change, pts | v1 interval "
        "(2k draws) | clustered 95% CI | sign +/- (p) | Wilcoxon p | v1 Fisher p "
        "| ICC base | DE of diff | eff. replies |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in (r for r in rows if r["prompts"] > 1):
        positive, negative, sign_p = r["sign"]
        lines.append(
            f"| {r['group']} | {r['prompts']} ({r['prompts_failing_base']}) | {r['metric']} | "
            f"{_cell(r['base'])} | {_cell(r['tuned'])} | {_pct(r['change'])} | "
            f"{_interval(r['v1_interval'])} | {_interval(r['clustered_interval'])} | "
            f"{positive}/{negative} ({sign_p:.2g}) | {r['wilcoxon_p']:.2g} | {r['fisher_p']:.2g} | "
            f"{_num(r['icc_base'])} | {_num(r['deff_difference'], 1)} | "
            f"{_num(r['effective_replies'], 0)} |"
        )
    return lines


def single_prompt_table(rows: list[dict]) -> list[str]:
    lines = [
        "| group | metric | base (Wilson 95%) | adapter (Wilson 95%) | change, pts "
        "(Newcombe 95%) | v1 bootstrap | Fisher p |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in (r for r in rows if r["prompts"] == 1):
        lines.append(
            f"| {r['group']} | {r['metric']} | {_cell(r['base'])} "
            f"[{100 * r['wilson_base'][0]:.0f}-{100 * r['wilson_base'][1]:.0f}%] | "
            f"{_cell(r['tuned'])} [{100 * r['wilson_tuned'][0]:.0f}-"
            f"{100 * r['wilson_tuned'][1]:.0f}%] | {_pct(r['change'])} "
            f"({_interval(r['newcombe'])}) | {_interval(r['v1_interval'])} | {r['fisher_p']:.2g} |"
        )
    return lines


def seeds_table(rows: list[dict]) -> list[str]:
    lines = [
        "| group | prompts | metric | base | change per adapter (s0, s1, s2, pub), pts | mean "
        "| per-prompt mean change, min to max | prompts x seeds 95% CI | Wilcoxon p |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        changes = ", ".join(_pct(v) for v in r["adapter_changes"].values())
        wilcoxon = f"{r['wilcoxon_p']:.2g}" if "wilcoxon_p" in r else "one prompt"
        lines.append(
            f"| {r['group']} | {r['prompts']} | {r['metric']} | {100 * r['base_rate']:.1f}% | "
            f"{changes} | {_pct(r['mean_change'])} | {_interval(r['prompt_change_range'])} | "
            f"{_interval(r['seeds_interval'])} | {wilcoxon} |"
        )
    return lines


def per_prompt_table(view: list[dict]) -> list[str]:
    lines = ["| prompt | base | s0 | s1 | s2 | pub |", "|---|---|---|---|---|---|"]
    for entry in view:
        cells = " | ".join(_cell(entry[arm]) for arm in ("base", *REPLICATES))
        lines.append(f"| {entry['case']} | {cells} |")
    return lines


def render(results: dict) -> str:
    out = ["# Clustered tables (generated by `cluster.py report`; do not edit)", "",
           f"Bootstrap: {results['draws']} draws, seed {results['seed']}. Change and intervals "
           "are adapter minus base, in points. Prompt tests use per-prompt rate differences.", ""]
    for key, rows in results["primary"].items():
        out += [f"## Primary eval: base vs {ADAPTER_LABELS[key]}", "", "### Groups with more "
                "than one prompt", "", *multi_prompt_table(rows), "",
                "### Single-prompt groups (reply-level only; says nothing about other prompts)",
                "", *single_prompt_table(rows), ""]
    out += ["## Step 5 vs step 25 (seed 0)", "", *multi_prompt_table(results["step5_vs_25"]), "",
            *single_prompt_table(results["step5_vs_25"]), ""]
    out += ["## Across seeds (s0, s1, s2, pub)", "", *seeds_table(results["seeds"]), ""]
    for name, view in results["per_prompt"].items():
        out += [f"### Per prompt: {name}", "", *per_prompt_table(view), ""]
    if results["extended"]:
        out += ["## Extended eval: base vs seed 0 step 5", "", "### More than one prompt", "",
                *multi_prompt_table(results["extended"]), "", "### One prompt", "",
                *single_prompt_table(results["extended"]), ""]
    return "\n".join(out)


def run_report(labels: dict, args: argparse.Namespace, paths: tuple[Path, Path] | None) -> dict:
    adapters = [a for a in (*REPLICATES, "seed0-step25") if a in labels["primary"]]
    results = {
        "draws": args.draws,
        "seed": args.seed,
        "primary": {a: comparisons(labels, "primary", "base", a, args) for a in adapters},
        "step5_vs_25": comparisons(labels, "primary", "seed0", "seed0-step25", args),
        "seeds": across_seeds(labels, args),
        "per_prompt": {
            f"{g}, {m}": per_prompt_view(labels, g, m) for g, m in PER_PROMPT_VIEWS
            if g in group_specs()["primary"]
        },
        "extended": comparisons(labels, "extended", "base", "seed0", args)
        if labels["extended"] else [],
    }
    text = render(results)
    if paths is None:
        print(text)
    else:
        paths[0].write_text(text + "\n")
        paths[1].write_text(json.dumps(results, indent=1, default=float))
        print(f"wrote {paths[0]} and {paths[1]}")
    return results
