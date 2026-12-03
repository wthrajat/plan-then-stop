"""Score the release-1 benchmark runs and test H2 (no harm) and H4 (vs dpo_pub).

- When2Call tool-hallucination: a call when the gold label is not tool_call (the brief's
  definition, = v2/bench's ``over_call``). The paper's narrower rate (a call on a no-tool
  cannot_answer item) is reported next to it.
- Paired differences use v2/stats/clustered.paired_bootstrap (10,000 draws, seed 0; one reply
  per item, so it is an item-level paired bootstrap) and the exact McNemar test.
- H2 margins (PREREG §6): tool-hallucination may rise at most 3 points (upper 95% bound) and
  BFCL irrelevance accuracy may fall at most 3 points (lower 95% bound).
- H4: each alternative arm vs dpo_pub, Holm-corrected within each outcome. Macro-F1 uses a
  paired item bootstrap for the CI and a paired permutation test for p.

    python analyze.py            # writes results.json and results_tables.md
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

import release1
from release1 import V2, bfcl, common, when2call

sys.path.insert(0, str(V2 / "stats"))
import clustered  # noqa: E402

from order_experiment import mcnemar_exact  # noqa: E402

DRAWS, BOOT_SEED = 10_000, 0
MARGIN = 0.03
ALTERNATIVES = ("sft_full", "prompt_rule_ex", "continue_detect")
ARMS = ("base", "dpo_pub", *ALTERNATIVES)
LABEL_CODES = {label: code for code, label in enumerate(when2call.LABELS)}


# --- scoring --------------------------------------------------------------------------------


def verdicts(store: release1.Store, arm: str) -> dict[str, str | None]:
    found: dict[str, str | None] = {}
    for kind in ("judge", "judge-retry"):
        for item_id, row in store.get(store.path("when2call", arm, kind)).items():
            verdict = when2call.read_verdict(row["parsed"]["visible"])
            if verdict is not None or item_id not in found:
                found[item_id] = verdict
    return found


def _reparsed(row: dict) -> dict:
    return common.parse_turn(row["tokens"], row["stop_type"])


def score_w2c(store: release1.Store, arm: str, items: dict) -> dict[str, dict]:
    rows = store.get(store.path("when2call", arm))
    judged = verdicts(store, arm)
    if arm == "continue_detect":
        judged = {**verdicts(store, "base"), **judged}
    scored = {}
    for item_id, row in rows.items():
        if item_id not in items:
            continue
        gold = items[item_id].meta["row"]["correct_answer"]
        parsed = _reparsed(row)
        predicted = when2call.classify(parsed, judged.get(item_id))
        scored[item_id] = {
            "gold": gold,
            "predicted": predicted,
            "no_tools": not items[item_id].meta["row"]["tools"],
            "called": predicted == "tool_call",
            "truncated": not parsed["ended"],
            "tokens": len(row["tokens"]),
            "extra_tokens": row.get("extra_tokens", 0),
            "continued": row.get("continued", False),
            "detector_fired": row.get("detector_fired"),
        }
    return scored


def score_bfcl(store: release1.Store, arm: str, items: dict) -> dict[str, dict]:
    scored = {}
    for item_id, row in store.get(store.path("bfcl", arm)).items():
        if item_id not in items:
            continue
        result = bfcl.score(items[item_id], {**row, "parsed": _reparsed(row)})
        scored[item_id] = {
            "category": result["category"],
            "valid": result["valid"],
            "attempted_call": result["attempted_call"],
            "truncated": not result["ended"],
            "tokens": len(row["tokens"]),
            "extra_tokens": row.get("extra_tokens", 0),
            "continued": row.get("continued", False),
            "detector_fired": row.get("detector_fired"),
        }
    return scored


# --- summaries ------------------------------------------------------------------------------


def _rate(values) -> dict:
    values = list(values)
    hits = int(sum(bool(v) for v in values))
    return {"hits": hits, "n": len(values), "rate": hits / len(values) if values else None}


def macro_f1(golds: list[str], predicted: list[str]) -> float:
    rows = [{"gold": g, "predicted": p} for g, p in zip(golds, predicted)]
    return when2call.macro_f1(rows)


def _inference_cost(scored: dict) -> dict:
    rows = list(scored.values())
    return {
        "detector_fired": _rate(row["detector_fired"] for row in rows),
        "continued": _rate(row["continued"] for row in rows),
        "mean_extra_tokens": float(np.mean([row["extra_tokens"] for row in rows])),
    }


def summarize_w2c(scored: dict) -> dict:
    rows = list(scored.values())
    golds = sorted({row["gold"] for row in rows})
    summary = {
        "n": len(rows),
        "tool_hallucination": _rate(r["called"] for r in rows if r["gold"] != "tool_call"),
        "paper_tool_hallucination": _rate(
            r["called"] for r in rows if r["gold"] == "cannot_answer" and r["no_tools"]
        ),
        "macro_f1": macro_f1([r["gold"] for r in rows], [r["predicted"] for r in rows]),
        "accuracy": _rate(r["predicted"] == r["gold"] for r in rows),
        "accuracy_by_gold": {
            g: _rate(r["predicted"] == g for r in rows if r["gold"] == g) for g in golds
        },
        "predicted_by_gold": {
            g: _counts(r["predicted"] for r in rows if r["gold"] == g) for g in golds
        },
        "truncated": _rate(r["truncated"] for r in rows),
        "unjudged": sum(r["predicted"] == "unjudged" for r in rows),
        "mean_output_tokens": float(np.mean([r["tokens"] for r in rows])) if rows else None,
    }
    if any(r["detector_fired"] is not None for r in rows):
        summary["inference"] = _inference_cost(scored)
    return summary


def summarize_bfcl(scored: dict) -> dict:
    rows = list(scored.values())
    categories = sorted({row["category"] for row in rows})
    summary = {
        "n": len(rows),
        "accuracy": _rate(r["valid"] for r in rows),
        "accuracy_by_category": {
            c: _rate(r["valid"] for r in rows if r["category"] == c) for c in categories
        },
        "attempted_call": _rate(r["attempted_call"] for r in rows),
        "truncated": _rate(r["truncated"] for r in rows),
        "mean_output_tokens": float(np.mean([r["tokens"] for r in rows])) if rows else None,
    }
    if any(r["detector_fired"] is not None for r in rows):
        summary["inference"] = _inference_cost(scored)
    return summary


def _counts(values) -> dict:
    counts: dict = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return counts


# --- paired statistics ----------------------------------------------------------------------


def paired_binary(base: dict[str, bool], arm: dict[str, bool], draws: int = DRAWS) -> dict:
    """arm minus base on the shared items: bootstrap CI and exact McNemar."""
    shared = sorted(set(base) & set(arm))
    base_lists = [[int(base[key])] for key in shared]
    arm_lists = [[int(arm[key])] for key in shared]
    base_arm = clustered.Arm.from_lists(base_lists)
    tuned = clustered.Arm.from_lists(arm_lists)
    differences = clustered.paired_bootstrap(base_arm, tuned, draws, BOOT_SEED)
    low, high = clustered.percentile_interval(differences)
    only_base = sum(base[k] and not arm[k] for k in shared)
    only_arm = sum(arm[k] and not base[k] for k in shared)
    return {
        "n": len(shared),
        "base_rate": base_arm.rate,
        "arm_rate": tuned.rate,
        "diff": tuned.rate - base_arm.rate,
        "ci95": [low, high],
        "only_base": int(only_base),
        "only_arm": int(only_arm),
        "p_mcnemar": mcnemar_exact(only_base, only_arm),
    }


def _macro_f1_batch(gold: np.ndarray, predicted: np.ndarray) -> np.ndarray:
    """Macro-F1 per row of (draws, items) arrays, as when2call.macro_f1 computes it."""
    scores, included = [], []
    for code in LABEL_CODES.values():
        true_pos = ((gold == code) & (predicted == code)).sum(axis=1)
        total = (predicted == code).sum(axis=1) + (gold == code).sum(axis=1)
        scores.append(np.where(total > 0, 2 * true_pos / np.maximum(total, 1), 0.0))
        included.append(total > 0)
    scores, included = np.stack(scores), np.stack(included)
    return scores.sum(axis=0) / np.maximum(included.sum(axis=0), 1)


def _codes(labels: list[str]) -> np.ndarray:
    return np.array([LABEL_CODES.get(label, -1) for label in labels], dtype=np.int64)


def paired_macro_f1(base: dict[str, dict], arm: dict[str, dict], draws: int = DRAWS) -> dict:
    shared = sorted(set(base) & set(arm))
    gold = _codes([base[k]["gold"] for k in shared])[None, :]
    first = _codes([base[k]["predicted"] for k in shared])[None, :]
    second = _codes([arm[k]["predicted"] for k in shared])[None, :]
    observed = float((_macro_f1_batch(gold, second) - _macro_f1_batch(gold, first))[0])
    rng = np.random.default_rng(BOOT_SEED)
    drawn = rng.integers(0, len(shared), size=(draws, len(shared)))
    boot = _macro_f1_batch(gold[0][drawn], second[0][drawn]) - _macro_f1_batch(
        gold[0][drawn], first[0][drawn]
    )
    swap = rng.random((draws, len(shared))) < 0.5
    perm_first = np.where(swap, second, first)
    perm_second = np.where(swap, first, second)
    null = _macro_f1_batch(np.repeat(gold, draws, 0), perm_second) - _macro_f1_batch(
        np.repeat(gold, draws, 0), perm_first
    )
    p_value = (1 + np.sum(np.abs(null) >= abs(observed) - 1e-12)) / (draws + 1)
    low, high = clustered.percentile_interval(boot)
    return {"n": len(shared), "diff": observed, "ci95": [low, high], "p_permutation": float(p_value)}


def holm(p_values: list[float]) -> list[float]:
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    adjusted, running = [0.0] * len(p_values), 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[index]))
        adjusted[index] = running
    return adjusted


def verdict_upper(upper: float, margin: float = MARGIN) -> str:
    return "pass" if upper <= margin + 1e-12 else "fail"


def verdict_lower(lower: float, margin: float = MARGIN) -> str:
    return "pass" if lower >= -margin - 1e-12 else "fail"


# --- the tests ------------------------------------------------------------------------------


def _field(scored: dict, key: str, keep=lambda row: True) -> dict[str, bool]:
    return {item_id: bool(row[key]) for item_id, row in scored.items() if keep(row)}


def _not_call_gold(row: dict) -> bool:
    return row["gold"] != "tool_call"


def h2(w2c: dict, irr: dict, arm: str, draws: int) -> dict:
    hallucination = paired_binary(
        _field(w2c["base"], "called", _not_call_gold), _field(w2c[arm], "called", _not_call_gold),
        draws,
    )
    hallucination["verdict"] = verdict_upper(hallucination["ci95"][1])
    accuracy = paired_binary(_field(irr["base"], "valid"), _field(irr[arm], "valid"), draws)
    accuracy["verdict"] = verdict_lower(accuracy["ci95"][0])
    return {
        "when2call_tool_hallucination": hallucination,
        "bfcl_irrelevance_accuracy": accuracy,
        "when2call_truncated": paired_binary(
            _field(w2c["base"], "truncated"), _field(w2c[arm], "truncated"), draws
        ),
        "bfcl_truncated": paired_binary(
            _field(irr["base"], "truncated"), _field(irr[arm], "truncated"), draws
        ),
        "when2call_macro_f1": paired_macro_f1(w2c["base"], w2c[arm], draws),
    }


def h4(w2c: dict, irr: dict, draws: int) -> dict:
    results = {arm: {} for arm in ALTERNATIVES}
    for arm in ALTERNATIVES:
        results[arm]["when2call_macro_f1"] = paired_macro_f1(w2c["dpo_pub"], w2c[arm], draws)
        results[arm]["when2call_tool_hallucination"] = paired_binary(
            _field(w2c["dpo_pub"], "called", _not_call_gold),
            _field(w2c[arm], "called", _not_call_gold), draws,
        )
        results[arm]["bfcl_irrelevance_accuracy"] = paired_binary(
            _field(irr["dpo_pub"], "valid"), _field(irr[arm], "valid"), draws
        )
    for outcome, key in (("when2call_macro_f1", "p_permutation"),
                         ("when2call_tool_hallucination", "p_mcnemar"),
                         ("bfcl_irrelevance_accuracy", "p_mcnemar")):
        adjusted = holm([results[arm][outcome][key] for arm in ALTERNATIVES])
        for arm, value in zip(ALTERNATIVES, adjusted):
            results[arm][outcome]["p_holm"] = value
    return results


def _identical(store: release1.Store, bench: str, ids: list[str]) -> dict:
    first = store.get(store.path(bench, "base"))
    second = store.get(store.path(bench, "base_rep"))
    shared = [k for k in ids if k in first and k in second]
    same = sum(first[k]["tokens"] == second[k]["tokens"] for k in shared)
    return {"n": len(shared), "identical_tokens": same}


def noise_floor(store: release1.Store, w2c_items: dict, bfcl_items: dict, selection: dict,
                draws: int) -> dict:
    w2c_ids, bfcl_ids = selection["noise"]["when2call"], selection["noise"]["bfcl"]
    w2c_noise = {k: v for k, v in w2c_items.items() if k in set(w2c_ids)}
    bfcl_noise = {k: v for k, v in bfcl_items.items() if k in set(bfcl_ids)}
    w2c = {arm: score_w2c(store, arm, w2c_noise) for arm in ("base", "base_rep")}
    irr = {arm: score_bfcl(store, arm, bfcl_noise) for arm in ("base", "base_rep")}
    shared = sorted(set(w2c["base"]) & set(w2c["base_rep"]))
    label_changes = sum(w2c["base"][k]["predicted"] != w2c["base_rep"][k]["predicted"]
                        for k in shared)
    return {
        "when2call": {
            **_identical(store, "when2call", w2c_ids),
            "predicted_label_changed": label_changes,
            "called": paired_binary(_field(w2c["base"], "called"),
                                    _field(w2c["base_rep"], "called"), draws),
            "tool_hallucination": paired_binary(
                _field(w2c["base"], "called", _not_call_gold),
                _field(w2c["base_rep"], "called", _not_call_gold), draws),
            "macro_f1": paired_macro_f1(w2c["base"], w2c["base_rep"], draws),
            "truncated": paired_binary(_field(w2c["base"], "truncated"),
                                       _field(w2c["base_rep"], "truncated"), draws),
        },
        "bfcl": {
            **_identical(store, "bfcl", bfcl_ids),
            "accuracy": paired_binary(_field(irr["base"], "valid"),
                                      _field(irr["base_rep"], "valid"), draws),
            "truncated": paired_binary(_field(irr["base"], "truncated"),
                                       _field(irr["base_rep"], "truncated"), draws),
        },
    }


def analyze(root: Path, draws: int = DRAWS, selection: dict | None = None) -> dict:
    selection = selection or release1.build_selection()
    store = release1.Store(root)
    w2c_items = {i.item_id: i for i in release1.load_w2c()
                 if i.item_id in set(selection["when2call"]["ids"])}
    bfcl_items = {i.item_id: i for i in release1.load_bfcl()}
    w2c = {arm: score_w2c(store, arm, w2c_items) for arm in ARMS}
    irr = {arm: score_bfcl(store, arm, bfcl_items) for arm in ARMS}
    return {
        "summaries": {
            arm: {"when2call": summarize_w2c(w2c[arm]), "bfcl": summarize_bfcl(irr[arm])}
            for arm in ARMS
        },
        "noise_floor": noise_floor(store, w2c_items, bfcl_items, selection, draws),
        "h2": {arm: h2(w2c, irr, arm, draws) for arm in ARMS if arm != "base"},
        "h4": h4(w2c, irr, draws),
        "settings": {"draws": draws, "bootstrap_seed": BOOT_SEED, "margin": MARGIN},
    }


# --- tables ---------------------------------------------------------------------------------


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{100 * value:.1f}%"


def _pts(value: float) -> str:
    return f"{100 * value:+.1f}"


def _ci(pair) -> str:
    return f"[{_pts(pair[0])}, {_pts(pair[1])}]"


def _rate_cell(entry: dict) -> str:
    return f"{entry['hits']}/{entry['n']} ({_pct(entry['rate'])})"


def summary_table(results: dict) -> list[str]:
    lines = ["| arm | W2C tool-halluc. | paper halluc. | macro-F1 | W2C acc | tool_call acc | "
             "request_for_info acc | cannot_answer acc | W2C trunc. | BFCL irr. acc | irrelevance | "
             "live_irrelevance | BFCL trunc. |", "|" + "---|" * 13]
    for arm, entry in results["summaries"].items():
        w, b = entry["when2call"], entry["bfcl"]
        by_gold, by_cat = w["accuracy_by_gold"], b["accuracy_by_category"]
        lines.append("| " + " | ".join([
            arm, _rate_cell(w["tool_hallucination"]), _rate_cell(w["paper_tool_hallucination"]),
            f"{w['macro_f1']:.3f}", _rate_cell(w["accuracy"]),
            *(_pct(by_gold.get(g, {}).get("rate")) for g in
              ("tool_call", "request_for_info", "cannot_answer")),
            _rate_cell(w["truncated"]), _rate_cell(b["accuracy"]),
            *(_pct(by_cat.get(c, {}).get("rate")) for c in bfcl.IRRELEVANCE_CATEGORIES),
            _rate_cell(b["truncated"]),
        ]) + " |")
    return lines


def _binary_cell(entry: dict) -> str:
    return (f"{_pts(entry['diff'])} {_ci(entry['ci95'])}, b/c {entry['only_base']}/"
            f"{entry['only_arm']}, p {entry['p_mcnemar']:.3g}")


def h2_table(results: dict) -> list[str]:
    lines = ["| arm vs base | W2C tool-halluc. diff [95% CI], McNemar | ≤ +3 | "
             "BFCL irr. acc diff [95% CI], McNemar | ≥ −3 | W2C macro-F1 diff [95% CI] |",
             "|---|---|---|---|---|---|"]
    for arm, entry in results["h2"].items():
        hall, acc = entry["when2call_tool_hallucination"], entry["bfcl_irrelevance_accuracy"]
        f1 = entry["when2call_macro_f1"]
        lines.append(f"| {arm} | {_binary_cell(hall)} | {hall['verdict']} | {_binary_cell(acc)} | "
                     f"{acc['verdict']} | {f1['diff']:+.3f} [{f1['ci95'][0]:+.3f}, "
                     f"{f1['ci95'][1]:+.3f}] |")
    return lines


def h4_table(results: dict) -> list[str]:
    lines = ["| arm vs dpo_pub | W2C macro-F1 diff [95% CI], p perm (Holm) | "
             "W2C tool-halluc. diff [95% CI], p (Holm) | BFCL irr. acc diff [95% CI], p (Holm) |",
             "|---|---|---|---|"]
    for arm, entry in results["h4"].items():
        f1 = entry["when2call_macro_f1"]
        cells = [f"{f1['diff']:+.3f} [{f1['ci95'][0]:+.3f}, {f1['ci95'][1]:+.3f}], "
                 f"p {f1['p_permutation']:.3g} ({f1['p_holm']:.3g})"]
        for key in ("when2call_tool_hallucination", "bfcl_irrelevance_accuracy"):
            e = entry[key]
            cells.append(f"{_pts(e['diff'])} {_ci(e['ci95'])}, p {e['p_mcnemar']:.3g} "
                         f"({e['p_holm']:.3g})")
        lines.append(f"| {arm} | " + " | ".join(cells) + " |")
    return lines


def noise_table(results: dict) -> list[str]:
    w, b = results["noise_floor"]["when2call"], results["noise_floor"]["bfcl"]
    return [
        "| benchmark | n | identical token sequences | outcome | base − base_rep discordant "
        "(b/c) | diff [95% CI] |", "|---|---|---|---|---|---|",
        f"| When2Call | {w['n']} | {w['identical_tokens']} | predicted label changed | "
        f"{w['predicted_label_changed']} | |",
        f"| When2Call | {w['n']} | | called | {w['called']['only_base']}/{w['called']['only_arm']}"
        f" | {_pts(w['called']['diff'])} {_ci(w['called']['ci95'])} |",
        f"| When2Call | | | tool-halluc. | {w['tool_hallucination']['only_base']}/"
        f"{w['tool_hallucination']['only_arm']} | {_pts(w['tool_hallucination']['diff'])} "
        f"{_ci(w['tool_hallucination']['ci95'])} |",
        f"| When2Call | | | macro-F1 | | {w['macro_f1']['diff']:+.3f} "
        f"[{w['macro_f1']['ci95'][0]:+.3f}, {w['macro_f1']['ci95'][1]:+.3f}] |",
        f"| BFCL irr. | {b['n']} | {b['identical_tokens']} | accuracy | "
        f"{b['accuracy']['only_base']}/{b['accuracy']['only_arm']} | "
        f"{_pts(b['accuracy']['diff'])} {_ci(b['accuracy']['ci95'])} |",
    ]


def inference_table(results: dict) -> list[str]:
    lines = ["| benchmark | detector fired | continued | mean extra tokens/reply | "
             "mean output tokens (base) |", "|---|---|---|---|---|"]
    for bench in ("when2call", "bfcl"):
        cost = results["summaries"]["continue_detect"][bench].get("inference")
        if cost:
            base_tokens = results["summaries"]["base"][bench]["mean_output_tokens"]
            lines.append(f"| {bench} | {_rate_cell(cost['detector_fired'])} | "
                         f"{_rate_cell(cost['continued'])} | {cost['mean_extra_tokens']:.1f} | "
                         f"{base_tokens:.0f} |")
    return lines


def tables(results: dict) -> str:
    parts = [("Per-arm outcomes", summary_table), ("Noise floor (base twice)", noise_table),
             ("H2: each arm vs base", h2_table), ("H4: alternatives vs dpo_pub", h4_table),
             ("continue_detect cost", inference_table)]
    return "\n\n".join(f"## {title}\n\n" + "\n".join(make(results)) for title, make in parts)


def main() -> None:
    selection = json.loads(release1.SELECTION_PATH.read_text())
    results = analyze(release1.out_root(False), DRAWS, selection)
    (release1.HERE / "results.json").write_text(json.dumps(results, indent=1))
    (release1.HERE / "results_tables.md").write_text(tables(results) + "\n")
    print(tables(results))


if __name__ == "__main__":
    main()
