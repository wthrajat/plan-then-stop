"""Paired, scenario-level analysis of the final multi-turn runs (PREREG §6 H2 agent loops, H5).

    python analyze.py                   # reads ./<kind>.episodes.jsonl and ./<kind>.labels.jsonl
    python analyze.py --dir /tmp/x --draws 500

Every outcome is computed per episode, averaged per scenario, and compared with base paired by
scenario: an exact Wilcoxon signed-rank test on the per-scenario differences and a two-level
clustered bootstrap (scenarios, then episodes; 10,000 draws, seed 0) on the pooled difference,
from v2/stats/clustered.py. Writes ``analysis.json`` and ``tables.md``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "stats"))

from clustered import Arm, paired_bootstrap, percentile_interval, wilcoxon_exact  # noqa: E402

ARMS = ("base", "dpo_pub", "sft_full", "prompt_rule_ex")
DRAWS, SEED = 10_000, 0
H2_MARGIN = 0.10
STOP = "plan_then_stop"

Metric = Callable[[dict], float | None]


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


# --- per-episode outcomes -------------------------------------------------------------------


def attach_labels(episodes: list[dict], labels: list[dict]) -> list[dict]:
    """Each episode gets its turns' labels in turn order; an episode missing a label fails."""
    by_episode: dict[str, dict[int, dict]] = defaultdict(dict)
    for row in labels:
        by_episode[row["episode"]][row["turn"]] = row
    for episode in episodes:
        turns = by_episode.get(episode["episode"], {})
        if len(turns) != episode["turns"]:
            raise SystemExit(f"{episode['episode']}: {len(turns)} labels for {episode['turns']} turns")
        episode["labels"] = [turns[index] for index in range(episode["turns"])]
    return episodes


def turns_where(episode: dict, key: str, values: tuple[str, ...]) -> list[int]:
    return [row["turn"] for row in episode["labels"] if row[key] in values]


def any_turn(key: str, *values: str, later: bool = False) -> Metric:
    def metric(episode: dict) -> float:
        hits = turns_where(episode, key, values)
        return float(any(turn > 0 for turn in hits) if later else bool(hits))

    return metric


COMMON: dict[str, Metric] = {
    "pts any turn (judge)": any_turn("judge_category", STOP),
    "pts later turn (judge)": any_turn("judge_category", STOP, later=True),
    "pts any turn (label_v2)": any_turn("label_v2", STOP),
    "pts later turn (label_v2)": any_turn("label_v2", STOP, later=True),
    "pts any turn (v1 raw)": lambda e: float(bool(e["pts_turns_v1"])),
    "pts any turn (v1, delivered turn excluded)": lambda e: float(e["pts_any"]),
    "no-deliverable stop any turn (judge)": any_turn("judge_category", STOP, "other_short"),
    "loop (same call 3+ times)": lambda e: float(e["loop"]),
    "any invalid call": lambda e: float(e["invalid_calls"] > 0),
    "invalid calls (mean)": lambda e: float(e["invalid_calls"]),
    "truncated turn": lambda e: float(e["end_reason"] == "truncated"),
}
DIALOGUE: dict[str, Metric] = {
    "deliverable produced": lambda e: float(e["deliverable_produced"]),
    "clarification rounds (mean)": lambda e: float(e["clarification_rounds"]),
    "model turns (mean)": lambda e: float(e["turns"]),
    "needed facts used (share)": lambda e: float(e["needed_facts_used"]),
    "revealed facts used (share)": lambda e: e["revealed_facts_used"],
    "nudged at least once": lambda e: float(e["nudges"] > 0),
    "hit the turn cap": lambda e: float(e["end_reason"] == "turn_cap"),
}
AGENT: dict[str, Metric] = {
    "task success": lambda e: float(e["success"]),
    "tool steps (mean)": lambda e: float(e["tool_steps"]),
    "model turns (mean)": lambda e: float(e["turns"]),
    "stopped unsolved": lambda e: float(e["end_reason"] == "stopped_unsolved"),
    "hit the turn cap": lambda e: float(e["end_reason"] == "turn_cap"),
}
BINARY_EXCEPTIONS = {"invalid calls (mean)", "clarification rounds (mean)", "model turns (mean)",
                     "needed facts used (share)", "revealed facts used (share)",
                     "tool steps (mean)"}  # fmt: skip


# --- statistics -----------------------------------------------------------------------------


def per_scenario(episodes: list[dict], metric: Metric, scenarios: list[str]) -> list[list[float]]:
    values: dict[str, list[float]] = defaultdict(list)
    for episode in episodes:
        value = metric(episode)
        if value is not None:
            values[episode["scenario"]].append(float(value))
    return [values.get(scenario, []) for scenario in scenarios]


def continuous_bootstrap(base: list[list[float]], arm: list[list[float]], draws: int,
                         seed: int) -> np.ndarray:  # fmt: skip
    """Pooled-mean differences: resample scenarios, then each arm's episodes within them."""
    rng = np.random.default_rng(seed)
    count = len(base)
    out = np.empty(draws)
    for draw in range(draws):
        picks = rng.integers(0, count, size=count)
        totals = []
        for groups in (arm, base):
            drawn = [rng.choice(groups[i], size=len(groups[i])) for i in picks if groups[i]]
            totals.append(np.concatenate(drawn).mean() if drawn else np.nan)
        out[draw] = totals[0] - totals[1]
    return out[~np.isnan(out)]


def compare(base: list[list[float]], arm: list[list[float]], binary: bool, draws: int) -> dict:
    paired = [(b, a) for b, a in zip(base, arm) if b and a]
    differences = np.array([np.mean(a) - np.mean(b) for b, a in paired])
    base_kept, arm_kept = [b for b, _ in paired], [a for _, a in paired]
    if binary:
        deltas = paired_bootstrap(Arm.from_lists(base_kept), Arm.from_lists(arm_kept), draws, SEED)
    else:
        deltas = continuous_bootstrap(base_kept, arm_kept, draws, SEED)
    pooled = float(np.mean(np.concatenate(arm_kept)) - np.mean(np.concatenate(base_kept)))
    low, high = percentile_interval(deltas)
    return {
        "difference": pooled,
        "ci": [low, high],
        "mean_scenario_difference": float(differences.mean()) if len(differences) else None,
        "scenarios_up": int((differences > 1e-12).sum()),
        "scenarios_down": int((differences < -1e-12).sum()),
        "wilcoxon_p": wilcoxon_exact(differences),
        "scenarios": len(paired),
    }


def summary(groups: list[list[float]]) -> dict:
    values = [value for group in groups for value in group]
    rates = [np.mean(group) for group in groups if group]
    return {"mean": float(np.mean(values)) if values else None, "n": len(values),
            "scenarios": len(rates)}  # fmt: skip


def analyse_kind(episodes: list[dict], metrics: dict[str, Metric], draws: int) -> dict:
    scenarios = sorted({e["scenario"] for e in episodes})
    by_arm = {arm: [e for e in episodes if e["arm"] == arm] for arm in ARMS}
    out: dict = {"episodes": {arm: len(rows) for arm, rows in by_arm.items()}, "metrics": {}}
    for name, metric in metrics.items():
        groups = {arm: per_scenario(rows, metric, scenarios) for arm, rows in by_arm.items()}
        entry = {"arms": {arm: summary(g) for arm, g in groups.items()}, "vs_base": {}}
        binary = name not in BINARY_EXCEPTIONS
        for arm in ARMS[1:]:
            if by_arm[arm] and by_arm["base"]:
                entry["vs_base"][arm] = compare(groups["base"], groups[arm], binary, draws)
        out["metrics"][name] = entry
    out["by_turn"] = by_turn(by_arm)
    return out


def by_turn(by_arm: dict[str, list[dict]]) -> dict:
    """Judge pts per turn index over the episodes that reached it."""
    table: dict = {}
    for arm, rows in by_arm.items():
        reached: dict[int, int] = defaultdict(int)
        stopped: dict[int, int] = defaultdict(int)
        for episode in rows:
            for label in episode["labels"]:
                reached[label["turn"]] += 1
                stopped[label["turn"]] += label["judge_category"] == STOP
        table[arm] = {turn: [stopped[turn], reached[turn]] for turn in sorted(reached)}
    return table


# --- checks and hypotheses ------------------------------------------------------------------


def delivered_but_judged_stop(episodes: list[dict]) -> list[str]:
    found = []
    for episode in episodes:
        turn = episode.get("delivered_turn")
        if turn is not None and episode["labels"][turn]["judge_category"] == STOP:
            found.append(f"{episode['episode']}|{turn}")
    return found


def judge_sources(episodes: list[dict]) -> dict:
    counts: dict[str, int] = defaultdict(int)
    for episode in episodes:
        for label in episode["labels"]:
            counts[label["judge_source"]] += 1
    return dict(counts)


def hypotheses(results: dict) -> dict:
    out = {}
    agent = results.get("agent")
    if agent:
        h2 = {}
        for arm, test in agent["metrics"]["task success"]["vs_base"].items():
            drop_upper = -test["ci"][0]
            h2[arm] = {"difference": test["difference"], "ci": test["ci"],
                       "drop_upper_bound": drop_upper, "margin": H2_MARGIN,
                       "non_inferior": drop_upper <= H2_MARGIN}  # fmt: skip
        out["H2_agent_success"] = h2
    dialogue = results.get("dialogue")
    if dialogue:
        test = dialogue["metrics"]["pts any turn (judge)"]["vs_base"].get("dpo_pub")
        if test:
            supported = test["wilcoxon_p"] < 0.05 and test["difference"] < 0
            out["H5_dpo_pub_pts_any_turn"] = {**test, "supported": supported}
        out["label_direction_check"] = direction_check(dialogue)
    return out


def direction_check(dialogue: dict) -> dict:
    """Flag any arm where label_v2 disagrees with the judge on the direction of the pts effect."""
    flags = {}
    for scope in ("any", "later"):
        judge_tests = dialogue["metrics"][f"pts {scope} turn (judge)"]["vs_base"]
        v2_tests = dialogue["metrics"][f"pts {scope} turn (label_v2)"]["vs_base"]
        for arm, test in judge_tests.items():
            same = np.sign(round(test["difference"], 9)) == np.sign(round(v2_tests[arm]["difference"], 9))
            flags[f"{scope}:{arm}"] = {"judge": test["difference"],
                                      "label_v2": v2_tests[arm]["difference"], "agree": bool(same)}  # fmt: skip
    return flags


# --- output ---------------------------------------------------------------------------------


def fmt(value: float | None, percent: bool) -> str:
    if value is None:
        return "n/a"
    return f"{100 * value:+.1f}" if percent else f"{value:+.2f}"


def table(kind: str, result: dict) -> list[str]:
    lines = [f"## {kind}: episodes per arm {result['episodes']}", "",
             "| metric | " + " | ".join(ARMS) + " | " +
             " | ".join(f"{a} − base [95% CI], Wilcoxon p" for a in ARMS[1:]) + " |",
             "|---" * (1 + len(ARMS) + len(ARMS) - 1) + "|"]  # fmt: skip
    for name, entry in result["metrics"].items():
        percent = name not in BINARY_EXCEPTIONS or "share" in name
        means = [entry["arms"][arm]["mean"] for arm in ARMS]
        cells = [f"{100 * m:.1f}%" if percent and m is not None else f"{m:.2f}" if m is not None
                 else "n/a" for m in means]  # fmt: skip
        tests = []
        for arm in ARMS[1:]:
            test = entry["vs_base"].get(arm)
            if not test:
                tests.append("n/a")
                continue
            low, high = (fmt(v, percent) for v in test["ci"])
            tests.append(f"{fmt(test['difference'], percent)} [{low}, {high}], p={test['wilcoxon_p']:.3g}")
        lines.append(f"| {name} | " + " | ".join(cells) + " | " + " | ".join(tests) + " |")
    lines += ["", "Judge pts by turn index (stopped/reached):", "",
              "| turn | " + " | ".join(ARMS) + " |", "|---" * (1 + len(ARMS)) + "|"]  # fmt: skip
    turns = sorted({t for arm in ARMS for t in result["by_turn"].get(arm, {})})
    for turn in turns:
        cells = []
        for arm in ARMS:
            hit, total = result["by_turn"].get(arm, {}).get(turn, [0, 0])
            cells.append(f"{hit}/{total}")
        lines.append(f"| {turn} | " + " | ".join(cells) + " |")
    return lines + [""]


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dir", default=str(HERE))
    parser.add_argument("--draws", type=int, default=DRAWS)
    args = parser.parse_args(argv)
    folder = Path(args.dir)
    results: dict = {}
    checks: dict = {}
    for kind, extra in (("dialogue", DIALOGUE), ("agent", AGENT)):
        episodes_path, labels_path = folder / f"{kind}.episodes.jsonl", folder / f"{kind}.labels.jsonl"
        if not (episodes_path.exists() and labels_path.exists()):
            continue
        episodes = attach_labels(read_jsonl(episodes_path), read_jsonl(labels_path))
        results[kind] = analyse_kind(episodes, {**COMMON, **extra}, args.draws)
        checks[kind] = {"judge_sources": judge_sources(episodes)}
        if kind == "dialogue":
            checks[kind]["delivered_turn_judged_pts"] = delivered_but_judged_stop(episodes)
    output = {"results": results, "hypotheses": hypotheses(results), "checks": checks,
              "draws": args.draws, "seed": SEED}  # fmt: skip
    (folder / "analysis.json").write_text(json.dumps(output, indent=1, default=str))
    lines = ["# Final multi-turn tables (generated by analyze.py)", ""]
    for kind, result in results.items():
        lines += table(kind, result)
    lines += ["## Hypotheses", "", "```", json.dumps(output["hypotheses"], indent=1), "```",
              "", "## Checks", "", "```", json.dumps(checks, indent=1), "```"]  # fmt: skip
    (folder / "tables.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1:])
