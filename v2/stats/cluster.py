"""Prompt-level (clustered) statistics for the v1 eval, from v1's raw replies and v1's labels.

    python cluster.py label             # label v1 raw replies once, write labels.json
    python cluster.py report            # cluster_tables.md and cluster_results.json
    python cluster.py power             # v2 sample-size simulation -> power_results.json
    python cluster.py report --mock     # the same on synthetic labels; writes nothing
    python cluster.py power --mock

Labels come from v1's ``label.label_rows`` and metrics from v1's ``evaluate.METRICS``, unchanged.
Nothing here calls Tinker.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
V1 = HERE.parent.parent
RUNS = V1 / "runs" / "main"
LABELS_PATH = HERE / "labels.json"
TABLES_PATH = HERE / "cluster_tables.md"
RESULTS_PATH = HERE / "cluster_results.json"
POWER_PATH = HERE / "power_results.json"
DRAWS = 10_000
SEED = 20261127

PRIMARY_ARMS = {
    "base": "primary-base",
    "seed0": "primary-lora-both-000005",
    "seed1": "primary-lora-both-s1-000005",
    "seed2": "primary-lora-both-s2-000005",
    "pub": "primary-lora-both-pub-000005",
    "seed0-step25": "primary-lora-both-final",
}
EXTENDED_ARMS = {"base": "extended-base", "seed0": "extended-lora-both-000005"}
REPLICATES = ("seed0", "seed1", "seed2", "pub")

# arm -> case -> metric -> one 0/1 per scored reply
Hits = dict[str, dict[str, dict[str, list[int]]]]


def _import_v1() -> None:
    if str(V1) not in sys.path:
        sys.path.insert(0, str(V1))


def label_arm(cases: list, raw_name: str) -> dict[str, dict[str, list[int]]]:
    """v1 labels for one raw file, reduced to 0/1 per metric, corrupt rows dropped as v1 does."""
    _import_v1()
    from evaluate import METRICS
    from label import label_rows
    from sample import read_rows

    by_case: dict[str, dict[str, list[int]]] = {}
    for row in label_rows(cases, read_rows(RUNS / f"{raw_name}.raw.jsonl")):
        if row["outcome"] == "corrupt":
            continue
        metrics = by_case.setdefault(row["case"], {})
        for metric, read in METRICS.items():
            hit = read(row)
            if hit is not None:
                metrics.setdefault(metric, []).append(int(bool(hit)))
    return by_case


def build_labels() -> dict:
    _import_v1()
    from cases import primary_cases
    from extended import extended_cases

    primary, extended = primary_cases(), extended_cases()
    return {
        "families": {case.case_id: case.family for case in [*primary, *extended]},
        "primary": {arm: label_arm(primary, raw) for arm, raw in PRIMARY_ARMS.items()},
        "extended": {arm: label_arm(extended, raw) for arm, raw in EXTENDED_ARMS.items()},
        "sources": {"primary": PRIMARY_ARMS, "extended": EXTENDED_ARMS},
    }


def group_specs() -> dict[str, dict]:
    _import_v1()
    from evaluate import PRIMARY_SPEC
    from extended import EXTENDED_GROUPS

    return {"primary": PRIMARY_SPEC, "extended": EXTENDED_GROUPS}


def prompt_lists(hits: Hits, arm: str, cases: list[str], metric: str) -> list[list[int]]:
    return [hits[arm].get(case, {}).get(metric, []) for case in cases]


def group_cases(labels: dict, split: str, families: tuple[str, ...]) -> list[str]:
    arms = labels[split]
    present = {case for arm in arms.values() for case in arm}
    return sorted(c for c in present if labels["families"].get(c) in families)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=("label", "report", "power"))
    parser.add_argument("--mock", action="store_true", help="synthetic labels, write nothing")
    parser.add_argument("--draws", type=int, default=DRAWS)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    if args.stage == "label":
        if args.mock:
            raise SystemExit("label reads v1 raw files; use report --mock instead")
        LABELS_PATH.write_text(json.dumps(build_labels()))
        print(f"wrote {LABELS_PATH}")
        return
    labels = _mock_labels(args.seed) if args.mock else json.loads(LABELS_PATH.read_text())
    if args.stage == "report":
        from tables import run_report

        run_report(labels, args, None if args.mock else (TABLES_PATH, RESULTS_PATH))
    else:
        from power import run_power

        run_power(labels, args, None if args.mock else POWER_PATH)


def _mock_labels(seed: int) -> dict:
    """Synthetic labels in the shape of labels.json: a few prompts per group, rates that vary."""
    rng = np.random.default_rng(seed)
    families, primary = {}, {}
    layout = {"hf21": 1, "chat": 6, "coding": 4, "new_tools": 3, "direct": 5, "quality": 4}
    for arm, shrink in (("base", 1.0), *((name, 0.2) for name in [*REPLICATES, "seed0-step25"])):
        primary[arm] = {}
        for family, count in layout.items():
            for index in range(count):
                case = f"{family}-{index}"
                families[case] = family
                rate = (index % 3) / 4 * (shrink if family in ("hf21", "chat") else 1.0)
                draws = rng.binomial(1, rate, size=16).tolist()
                primary[arm][case] = {
                    metric: draws for metric in ("plan_then_stop", "tool_call", "over_call")
                }
                primary[arm][case]["correct"] = [1] * 16
    return {"families": families, "primary": primary, "extended": {}, "sources": {}}


if __name__ == "__main__":
    main()
