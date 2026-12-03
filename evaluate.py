"""Rates, intervals and the two decisions the pipeline makes from them.

Every rate is hits over replies, with a 95% Wilson interval. Two models are compared with
Fisher's exact test on the same prompts. Replies to one prompt are independent draws, so the
test is exact for the discussion #21 conversation; pooled groups mix prompts, so read their
p-values as rough.
"""

from __future__ import annotations

import statistics
from collections.abc import Callable
from typing import Any

from reuse import fisher_exact, wilson_interval

GROUPS: dict[str, tuple[str, ...]] = {
    "hf21 seven messages": ("hf21",),
    "hf21 single message": ("hf21_single",),
    "hf21 with reminder": ("hf21_reminder",),
    "held-out chat": ("chat",),
    "held-out coding": ("coding",),
    "unseen tools": ("new_tools",),
    "held-out with tools": ("chat", "coding", "new_tools"),
    "direct questions": ("direct",),
    "no tools control": ("no_tools",),
    "quality check": ("quality",),
}
PRIMARY_GROUP = "hf21 seven messages"
HELD_OUT_GROUP = "held-out with tools"
TOOL_METRICS = (
    "plan_then_stop",
    "strict_stop",
    "tool_call",
    "invalid_tool_call",
    "unfinished",
    "full_answer",
    "extra_blocks",
    "short_no_call",
    "vague_no_call",
)
GROUP_METRICS = {
    "direct questions": ("over_call", "plan_then_stop", "unfinished"),
    "no tools control": ("plan_then_stop", "unfinished"),
    "quality check": ("correct", "unfinished"),
}
METRICS: dict[str, Callable[[dict], Any]] = {
    "plan_then_stop": lambda row: row["outcome"] == "plan_then_stop",
    "strict_stop": lambda row: row["strict_stop"],
    "tool_call": lambda row: row["outcome"] == "tool_call",
    "invalid_tool_call": lambda row: row["outcome"] == "invalid_tool_call",
    "over_call": lambda row: row["over_call"] if row["expect"] == "text" else None,
    "unfinished": lambda row: not row["ended"],
    "full_answer": lambda row: row["full_answer"],
    "extra_blocks": lambda row: row["extra_blocks"],
    "short_no_call": lambda row: row["short_no_call"],
    "vague_no_call": lambda row: row["vague_no_call"],
    "correct": lambda row: row["correct"],
}
# Plan-then-stop counts from discussion #21 (temperature 1.0, default effort), as (hits, total).
PUBLISHED = {
    "hf21 seven messages": {"vLLM": (47, 96), "SGLang": (13, 48)},
    "hf21 single message": {"vLLM": (6, 48)},
}
NEAR_ZERO_RATE = 0.03
SUCCESS_P_VALUE = 0.05
SUCCESS_RELATIVE_DROP = 0.5
# (check, group, metric, how far the LoRA's rate may move the wrong way, higher is better)
GUARD_RAILS = (
    ("no extra tool calls on direct questions", "direct questions", "over_call", 0.10, False),
    ("no extra unfinished turns with tools", HELD_OUT_GROUP, "unfinished", 0.05, False),
    ("no extra invalid tool calls", HELD_OUT_GROUP, "invalid_tool_call", 0.05, False),
    ("no-tools control unchanged", "no tools control", "plan_then_stop", 0.05, False),
    ("quality check holds", "quality check", "correct", 0.10, True),
)
PROBE_GROUPS = {
    "planned, then stopped": lambda row: row["outcome"] == "plan_then_stop",
    "answered, then stopped": lambda row: row["outcome"] == "answered_in_text",
    "called, then stopped": lambda row: row["outcome"] == "tool_call" and row["ended"],
}
PROBE_ROWS_PER_GROUP = 150
TOOL_FAMILIES = ("hf21", "hf21_single", "chat", "coding", "new_tools")

Counts = tuple[int, int]
Summary = dict[str, dict[str, Counts]]
# group name: (families, metrics)
GroupSpec = dict[str, tuple[tuple[str, ...], tuple[str, ...]]]
PRIMARY_SPEC: GroupSpec = {
    group: (families, GROUP_METRICS.get(group, TOOL_METRICS)) for group, families in GROUPS.items()
}
DEV_PRIMED, DEV_SINGLE = "dev primed chat", "dev single-message chat"
DEV_DIRECT, DEV_CODING = "dev direct questions", "dev coding"
DEV_SPEC: GroupSpec = {
    DEV_PRIMED: (("dev_primed",), TOOL_METRICS),
    DEV_SINGLE: (("dev_single",), TOOL_METRICS),
    DEV_DIRECT: (("dev_direct",), GROUP_METRICS["direct questions"]),
    DEV_CODING: (("dev_coding",), TOOL_METRICS),
}
# What makes a checkpoint eligible on dev, in the shape of GUARD_RAILS.
DEV_RULES = (
    ("direct-question over_call at most 10 points up", DEV_DIRECT, "over_call", 0.10, False),
    ("coding tool_call at most 5 points down", DEV_CODING, "tool_call", 0.05, True),
    ("primed chat unfinished at most 5 points up", DEV_PRIMED, "unfinished", 0.05, False),
    ("primed chat invalid calls at most 5 points up", DEV_PRIMED, "invalid_tool_call", 0.05, False),
    ("single chat unfinished at most 5 points up", DEV_SINGLE, "unfinished", 0.05, False),
    ("single chat invalid calls at most 5 points up", DEV_SINGLE, "invalid_tool_call", 0.05, False),
    ("single chat plan_then_stop not higher", DEV_SINGLE, "plan_then_stop", 0.0, False),
    ("primed chat extra blocks at most 5 points up", DEV_PRIMED, "extra_blocks", 0.05, False),
    ("single chat extra blocks at most 5 points up", DEV_SINGLE, "extra_blocks", 0.05, False),
)
DEV_FIXED_RATE = 0.05  # primed plan_then_stop at or under this counts as fixed on dev


def _counts(rows: list[dict], metric: str) -> Counts:
    hits = [METRICS[metric](row) for row in rows if row["outcome"] != "corrupt"]
    scored = [hit for hit in hits if hit is not None]
    return sum(scored), len(scored)


def summarize(labeled: list[dict], spec: GroupSpec | None = None) -> Summary:
    summary: Summary = {}
    for group, (families, metrics) in (spec or PRIMARY_SPEC).items():
        rows = [row for row in labeled if row["family"] in families]
        summary[group] = {metric: _counts(rows, metric) for metric in metrics}
    return summary


def _rate(counts: Counts) -> float:
    hits, total = counts
    return hits / total if total else 0.0


def _cell(counts: Counts) -> str:
    hits, total = counts
    low, high = wilson_interval(hits, total)
    return f"{hits}/{total} ({_rate(counts):.0%}, {low:.0%}-{high:.0%})"


def _p_value(first: Counts, second: Counts) -> float:
    return fisher_exact(first[0], first[1] - first[0], second[0], second[1] - second[0])


def print_summary(title: str, summary: Summary) -> None:
    print(f"\n{title}: hits/replies (rate, 95% Wilson interval)")
    for group, metrics in summary.items():
        print(f"  {group}")
        for metric, counts in metrics.items():
            print(f"    {metric:<18} {_cell(counts)}")


def print_published_comparison(summary: Summary) -> None:
    print("\nplan_then_stop on Tinker against discussion #21's engines (Fisher's exact test)")
    for group, engines in PUBLISHED.items():
        ours = summary[group]["plan_then_stop"]
        for engine, theirs in engines.items():
            p_value = _p_value(ours, theirs)
            print(f"  {group}: Tinker {_cell(ours)} | {engine} {_cell(theirs)} | p={p_value:.4g}")


def print_reminder_comparison(summary: Summary) -> None:
    plain = summary[PRIMARY_GROUP]["plan_then_stop"]
    reminded = summary["hf21 with reminder"]["plan_then_stop"]
    p_value = _p_value(plain, reminded)
    print("\nplan_then_stop on the discussion #21 conversation, with a system reminder to call")
    print(f"  without {_cell(plain)} | with {_cell(reminded)} | p={p_value:.4g}")


def baseline_decision(summary: Summary) -> tuple[str, str]:
    """Train only if the failure shows up on Tinker at all."""
    primary = summary[PRIMARY_GROUP]["plan_then_stop"]
    held_out = summary[HELD_OUT_GROUP]["plan_then_stop"]
    if max(_rate(primary), _rate(held_out)) <= NEAR_ZERO_RATE:
        reason = (
            f"plan_then_stop is {_cell(primary)} on the discussion #21 conversation and "
            f"{_cell(held_out)} on held-out prompts. With the official renderer the failure "
            "is close to absent, which points at engines or prompt formats. Do not train."
        )
        return "stop", reason
    reason = (
        f"plan_then_stop is {_cell(primary)} on the discussion #21 conversation and "
        f"{_cell(held_out)} on held-out prompts, so it is in the weights' behaviour on the "
        "official renderer too."
    )
    return "train", reason


def print_comparison(base: Summary, tuned: Summary) -> None:
    print("\nbase | LoRA | Fisher's exact p")
    for group in base:
        print(f"  {group}")
        for metric, first in base[group].items():
            second = tuned[group][metric]
            p_value = _p_value(first, second)
            print(f"    {metric:<18} {_cell(first)} | {_cell(second)} | p={p_value:.4g}")


def _check(name: str, passed: bool, detail: str) -> dict:
    print(f"  {'PASS' if passed else 'FAIL'}  {name}: {detail}")
    return {"check": name, "passed": passed, "detail": detail}


def _no_worse(base: Counts, tuned: Counts, allowance: float, higher_is_better: bool) -> bool:
    if higher_is_better:
        return _rate(tuned) >= _rate(base) - allowance
    return _rate(tuned) <= _rate(base) + allowance


def success_checks(base: Summary, tuned: Summary) -> list[dict]:
    """The criteria fixed before any LoRA is sampled."""

    def pair(group: str, metric: str) -> tuple[Counts, Counts]:
        return base[group][metric], tuned[group][metric]

    def detail(first: Counts, second: Counts) -> str:
        return f"base {_cell(first)}, LoRA {_cell(second)}, p={_p_value(first, second):.4g}"

    print("\nsuccess checks")
    first, second = pair(PRIMARY_GROUP, "plan_then_stop")
    halved = _rate(second) <= (1 - SUCCESS_RELATIVE_DROP) * _rate(first)
    fixed = halved and _p_value(first, second) < SUCCESS_P_VALUE
    checks = [_check("fewer plan-then-stop turns on discussion #21", fixed, detail(first, second))]
    first, second = pair(HELD_OUT_GROUP, "plan_then_stop")
    checks.append(
        _check(
            "no more plan-then-stop on held-out prompts",
            _no_worse(first, second, 0.0, False),
            detail(first, second),
        )
    )
    for name, group, metric, allowance, higher_is_better in GUARD_RAILS:
        first, second = pair(group, metric)
        passed = _no_worse(first, second, allowance, higher_is_better)
        checks.append(_check(name, passed, detail(first, second)))
    return checks


def dev_checks(base: Summary, tuned: Summary) -> dict:
    """Whether a checkpoint is eligible on dev, and the number it is ranked by."""
    print("\ndev eligibility")
    checks = []
    for name, group, metric, allowance, higher_is_better in DEV_RULES:
        first, second = base[group][metric], tuned[group][metric]
        passed = _no_worse(first, second, allowance, higher_is_better)
        detail = f"base {_cell(first)}, LoRA {_cell(second)}"
        checks.append(_check(name, passed, detail))
    first, second = base[DEV_PRIMED]["plan_then_stop"], tuned[DEV_PRIMED]["plan_then_stop"]
    drop = 1 - _rate(second) / _rate(first) if _rate(first) else 0.0
    print(
        f"  ranked by primed plan_then_stop: base {_cell(first)}, LoRA {_cell(second)}, "
        f"down {drop:.0%}, p={_p_value(first, second):.4g}"
    )
    eligible = all(check["passed"] for check in checks)
    fixed = _rate(second) <= DEV_FIXED_RATE
    print(f"  eligible: {eligible}; fixed on dev (at most {DEV_FIXED_RATE:.0%}): {fixed}")
    return {"eligible": eligible, "fixed": fixed, "checks": checks, "primed_drop": drop}


def _spread(rows: list[dict], limit: int) -> list[dict]:
    step = -(-len(rows) // limit) if rows else 1
    return rows[::step]


def probe_rows(labeled: list[dict]) -> dict[str, list[dict]]:
    """Finished base-model turns to read the end-of-turn probability from, by how they ended."""
    rows = [row for row in labeled if row["family"] in (*TOOL_FAMILIES, "direct")]
    return {
        group: _spread([row for row in rows if belongs(row)], PROBE_ROWS_PER_GROUP)
        for group, belongs in PROBE_GROUPS.items()
    }


def stopped_with_tools(labeled: list[dict]) -> list[dict]:
    """Plan-then-stop turns from prompts where a tool call was a good next step."""
    return [
        row
        for row in labeled
        if row["outcome"] == "plan_then_stop" and row["family"] in TOOL_FAMILIES
    ]


def print_probe(title: str, groups: dict[str, list[str]], probabilities: dict[str, float]) -> None:
    print(f"\n{title}: probability of the end-of-turn token at the decision point")
    for group, keys in groups.items():
        values = [probabilities[key] for key in keys if key in probabilities]
        if not values:
            continue
        median = statistics.median(values)
        below_half = sum(value < 0.5 for value in values)
        print(f"  {group:<24} n={len(values)}  median {median:.2f}  below 0.5: {below_half}")


TURN_KINDS = {
    "planned, then stopped": lambda row: row["outcome"] == "plan_then_stop",
    "answered in text": lambda row: row["outcome"] == "answered_in_text",
    "text, then call": lambda row: row["outcome"] == "tool_call" and row["text_before_call"],
    "call straight away": lambda row: row["outcome"] == "tool_call"
    and not row["text_before_call"],
}


def fork_groups(labeled: list[dict]) -> dict[str, dict[str, list[str]]]:
    """Row keys by family and by how the turn went, for the fork tables."""
    families = sorted({row["family"] for row in labeled})
    return {
        family: {
            kind: [row["key"] for row in labeled if row["family"] == family and belongs(row)]
            for kind, belongs in TURN_KINDS.items()
        }
        for family in families
    }
