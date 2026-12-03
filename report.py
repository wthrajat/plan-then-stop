"""Markdown tables for the notebook, from the labelled replies of two models.

Each row is one metric of one group: the base model's rate, the LoRA's rate, the difference in
points with a 95% interval, and Fisher's exact p. The interval comes from a bootstrap that
resamples prompts and then replies within each prompt, so a group that pools several prompts
does not pretend its replies are independent draws from one prompt.
"""

from __future__ import annotations

import random
from collections import defaultdict

from evaluate import METRICS, GroupSpec, _cell, _p_value

BOOTSTRAP_DRAWS = 2000
Hits = dict[str, list[bool]]  # case id: one entry per scored reply


def _hits_by_case(rows: list[dict], families: tuple[str, ...], metric: str) -> Hits:
    hits: Hits = defaultdict(list)
    for row in rows:
        if row["family"] not in families or row["outcome"] == "corrupt":
            continue
        hit = METRICS[metric](row)
        if hit is not None:
            hits[row["case"]].append(bool(hit))
    return dict(hits)


def _counts(hits: Hits) -> tuple[int, int]:
    return sum(sum(values) for values in hits.values()), sum(len(v) for v in hits.values())


def _resampled_rate(hits: Hits, cases: list[str], rng: random.Random) -> float:
    total = count = 0
    for case in cases:
        values = hits.get(case, [])
        if values:
            total += sum(rng.choices(values, k=len(values)))
            count += len(values)
    return total / count if count else 0.0


def difference_interval(base: Hits, tuned: Hits, seed: int = 0) -> tuple[float, float]:
    """95% bootstrap interval for the LoRA's rate minus the base model's, in points."""
    cases = sorted(set(base) | set(tuned))
    if not cases:
        return 0.0, 0.0
    rng = random.Random(seed)
    differences = []
    for _ in range(BOOTSTRAP_DRAWS):
        drawn = rng.choices(cases, k=len(cases)) if len(cases) > 1 else cases
        differences.append(
            _resampled_rate(tuned, drawn, rng) - _resampled_rate(base, drawn, rng)
        )
    differences.sort()
    low = differences[int(0.025 * BOOTSTRAP_DRAWS)]
    high = differences[int(0.975 * BOOTSTRAP_DRAWS) - 1]
    return 100 * low, 100 * high


def comparison_rows(base: list[dict], tuned: list[dict], spec: GroupSpec) -> list[dict]:
    rows = []
    for group, (families, metrics) in spec.items():
        for metric in metrics:
            first = _hits_by_case(base, families, metric)
            second = _hits_by_case(tuned, families, metric)
            counts = _counts(first), _counts(second)
            if not counts[0][1] and not counts[1][1]:
                continue
            low, high = difference_interval(first, second)
            rows.append(
                {
                    "group": group,
                    "metric": metric,
                    "base": counts[0],
                    "lora": counts[1],
                    "prompts": len(set(first) | set(second)),
                    "low": low,
                    "high": high,
                    "p": _p_value(*counts),
                }
            )
    return rows


def _rate(counts: tuple[int, int]) -> float:
    return counts[0] / counts[1] if counts[1] else 0.0


def print_markdown(rows: list[dict], skip_empty: bool = True) -> None:
    print("| group | prompts | metric | base | LoRA | change, points (95% interval) | p |")
    print("|---|---|---|---|---|---|---|")
    for row in rows:
        if skip_empty and row["base"][0] == 0 and row["lora"][0] == 0:
            continue
        change = 100 * (_rate(row["lora"]) - _rate(row["base"]))
        print(
            f"| {row['group']} | {row['prompts']} | {row['metric']} | {_cell(row['base'])} | "
            f"{_cell(row['lora'])} | {change:+.1f} ({row['low']:+.1f} to {row['high']:+.1f}) | "
            f"{row['p']:.3g} |"
        )
