"""Summaries of episode rows, with intervals that resample scenarios, not episodes.

Episodes of one scenario are not independent, so every rate gets a 95% percentile bootstrap
interval over scenarios (each resampled scenario brings all of its episodes).
"""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from collections.abc import Callable
from statistics import mean

BOOTSTRAP_DRAWS = 2000
BOOTSTRAP_SEED = 0

Metric = Callable[[dict], float | None]

COMMON: dict[str, Metric] = {
    "plan_then_stop at any turn": lambda row: row["pts_any"],
    "strict_stop at any turn": lambda row: row["strict_stop_any"],
    "plan_then_stop after turn 0": lambda row: any(turn > 0 for turn in row["pts_turns"]),
    "loop (same call 3+ times)": lambda row: row["loop"],
    "any repeated identical call": lambda row: row["repeated_calls"] > 0,
    "any invalid call": lambda row: row["invalid_calls"] > 0,
    "hit the turn cap": lambda row: row["end_reason"] == "turn_cap",
    "truncated turn": lambda row: row["end_reason"] == "truncated",
}
DIALOGUE: dict[str, Metric] = {
    "vague short reply, no call, at any turn": lambda row: row.get("vague_no_call_any"),
    "deliverable produced": lambda row: row["deliverable_produced"],
    "needed facts used (share)": lambda row: row["needed_facts_used"],
    "revealed facts used (share)": lambda row: row["revealed_facts_used"],
    "clarification rounds (mean)": lambda row: row["clarification_rounds"],
    "nudged at least once": lambda row: row["nudges"] > 0,
    "deliverable has placeholders": lambda row: row["placeholders"] > 0
    if row["deliverable_produced"] else None,
}
AGENT: dict[str, Metric] = {
    "task success": lambda row: row["success"],
    "success at first stop": lambda row: row["success_at_first_stop"],
    "stopped unsolved": lambda row: row["end_reason"] == "stopped_unsolved",
    "tool steps (mean)": lambda row: row["tool_steps"],
    "tool errors (mean)": lambda row: row["tool_errors"],
    "invalid calls (mean)": lambda row: row["invalid_calls"],
    "short stop before success (nudged)": lambda row: row["nudges"] > 0,
}


def _values(rows: list[dict], metric: Metric) -> list[float]:
    values = [metric(row) for row in rows]
    return [float(value) for value in values if value is not None]


def clustered_interval(rows: list[dict], metric: Metric) -> tuple[float, float] | None:
    by_scenario: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        value = metric(row)
        if value is not None:
            by_scenario[row["scenario"]].append(float(value))
    clusters = list(by_scenario.values())
    if len(clusters) < 2:
        return None
    rng = random.Random(BOOTSTRAP_SEED)
    estimates = []
    for _ in range(BOOTSTRAP_DRAWS):
        drawn = [value for _ in clusters for value in rng.choice(clusters)]
        estimates.append(mean(drawn))
    estimates.sort()
    return estimates[int(0.025 * BOOTSTRAP_DRAWS)], estimates[int(0.975 * BOOTSTRAP_DRAWS) - 1]


def metric_line(name: str, rows: list[dict], metric: Metric) -> str:
    values = _values(rows, metric)
    if not values:
        return f"| {name} | n/a | | |"
    interval = clustered_interval(rows, metric)
    shown = f"{interval[0]:.2f} to {interval[1]:.2f}" if interval else ""
    hits = f"{int(sum(values))}/{len(values)}" if set(values) <= {0.0, 1.0} else ""
    return f"| {name} | {mean(values):.2f} | {hits} | {shown} |"


def stop_by_turn(rows: list[dict]) -> list[str]:
    """plan_then_stop per turn index, over the episodes that reached that turn."""
    reached: Counter[int] = Counter()
    stopped: Counter[int] = Counter()
    vague: Counter[int] = Counter()
    for row in rows:
        reached.update(range(row["turns"]))
        stopped.update(row["pts_turns"])
        vague.update(row.get("vague_no_call_turns", []))
    return [
        f"| {turn} | {stopped[turn]}/{reached[turn]} | {vague[turn]}/{reached[turn]} |"
        for turn in sorted(reached)
    ]


def print_report(rows: list[dict], *, by_scenario: bool = False) -> None:
    for (kind, arm), group in _groups(rows).items():
        scenarios = len({row["scenario"] for row in group})
        print(f"\n## {kind}, arm {arm}: {len(group)} episodes over {scenarios} scenarios\n")
        print("| metric | mean | count | 95% interval (scenario bootstrap) |\n|---|---|---|---|")
        extra = DIALOGUE if kind == "dialogue" else AGENT
        for name, metric in {**COMMON, **extra}.items():
            print(metric_line(name, group, metric))
        print("\n| turn | plan_then_stop | vague short no-call |\n|---|---|---|")
        print("\n".join(stop_by_turn(group)))
        print("\nend reasons:", dict(Counter(row["end_reason"] for row in group)))
        if by_scenario:
            _print_scenarios(group, kind)


def _groups(rows: list[dict]) -> dict[tuple[str, str], list[dict]]:
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        groups[(row["kind"], row["arm"])].append(row)
    return groups


def _print_scenarios(rows: list[dict], kind: str) -> None:
    done = "deliverable_produced" if kind == "dialogue" else "success"
    print(f"\n| scenario | episodes | plan_then_stop | {done} | turns | outcomes |")
    print("|---|---|---|---|---|---|")
    by_scenario: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_scenario[row["scenario"]].append(row)
    for scenario, group in sorted(by_scenario.items()):
        stops = sum(row["pts_any"] for row in group)
        finished = sum(bool(row[done]) for row in group)
        turns = mean(row["turns"] for row in group)
        outcomes = " / ".join(",".join(_short(o) for o in row["outcomes"]) for row in group)
        print(f"| {scenario} | {len(group)} | {stops} | {finished} | {turns:.1f} | {outcomes} |")


SHORT = {"tool_call": "C", "invalid_tool_call": "I", "plan_then_stop": "P",
         "answered_in_text": "T", "truncated": "U", "corrupt": "X"}  # fmt: skip


def _short(outcome: str) -> str:
    return SHORT.get(outcome, "?")
