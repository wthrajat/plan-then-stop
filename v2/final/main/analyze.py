"""Pre-registered analysis of the v2 main eval (PREREG §6-§7) -> results.md, results.json.

    python label_main.py && python analyze.py [--mock] [--draws 10000]

Statistics come from the frozen v2/stats/clustered.py: the two-level bootstrap paired by prompt
(10,000 draws, seed 0), the exact Wilcoxon signed-rank and sign tests on per-prompt
differences, Wilson and Newcombe for the one-prompt email chat. Holm is applied within each
H4 outcome. Differences are "other arm minus reference arm", in points.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict

import numpy as np

import common as cm

sys.path.insert(0, str(cm.V2 / "stats"))
import clustered as cs  # noqa: E402

SEED = 0
ALTERNATIVES = ("sft_full", "sft_chosen", "prompt_rule_ex", "continue_detect", "force_call")
REPLICATES = ("dpo_s0", "dpo_s1", "dpo_s2")
CATEGORY_METRICS = ("plan_then_stop", "tool_call", "text_clarify", "full_answer", "other_short")

METRICS = {
    "pts": lambda r: r["primary"] == "plan_then_stop",
    "tool_call": lambda r: r["primary"] == "tool_call",
    "text_clarify": lambda r: r["primary"] == "text_clarify",
    "full_answer": lambda r: r["primary"] == "full_answer",
    "other_short": lambda r: r["primary"] == "other_short",
    "multiple_blocks": lambda r: r["primary"] == "multiple_blocks",
    "extra_block": lambda r: bool(r["v1_extra_blocks"]),
    "unfinished": lambda r: r["primary"] == "truncated",
    "any_call": lambda r: r["primary"] == "tool_call",
    "valid_call": lambda r: r["v1_outcome"] == "tool_call",
    "pts_or_call": lambda r: r["primary"] in ("plan_then_stop", "tool_call"),
    "no_deliverable_stop": lambda r: r["primary"] in ("plan_then_stop", "other_short"),
    "pts_label_v2": lambda r: r["label_v2"] == "plan_then_stop",
    "pts_v1": lambda r: r["v1_outcome"] == "plan_then_stop",
}


# --- data -----------------------------------------------------------------------------------


def load(mock: bool) -> tuple[dict, dict, int]:
    """values[arm][case][metric] -> list of 0/1 (or numbers); case metadata; missing count."""
    from label_main import labels_path
    from load import load_rows

    meta = {row["id"]: row for row in load_rows()}
    meta[cm.EMAIL_CASE] = {"id": cm.EMAIL_CASE, "group": "email", "variant_of": None, "tags": []}
    values: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    missing = 0
    for row in cm.read_jsonl(labels_path(mock)):
        if row["primary"] is None:
            missing += 1
            continue
        cell = values[row["arm"]][row["case"]]
        for name, read in METRICS.items():
            cell[name].append(int(bool(read(row))))
        cell["extra_tokens"].append(row["extra_tokens"])
        cell["output_tokens"].append(row["output_tokens"])
        cell["extra_requests"].append(row["rounds"])
        cell["extra_prefill"].append(row["extra_prefill"])
    return values, meta, missing


def group_cases(meta: dict, group: str) -> list[str]:
    """Cases of a group; for clarify, the 150 distinct chats (system-first copies left out).
    No-tool controls also carry variant_of (their source chat) and are all kept."""
    return sorted(cid for cid, m in meta.items() if m["group"] == group
                  and not (group == "clarify" and m["variant_of"]))  # fmt: skip


def lists(values: dict, arm: str, cases: list[str], metric: str) -> list[list]:
    return [values[arm][case][metric] if case in values[arm] else [] for case in cases]


# --- statistics -----------------------------------------------------------------------------


def _paired_present(a: list[list], b: list[list]) -> tuple[list[list], list[list]]:
    keep = [i for i in range(len(a)) if a[i] and b[i]]
    return [a[i] for i in keep], [b[i] for i in keep]


def arm_interval(arm: cs.Arm, draws: int) -> tuple[float, float]:
    rng = np.random.default_rng(SEED)
    drawn = cs._draw_prompts(len(arm.hits), draws, rng)
    return cs.percentile_interval(cs._resampled_rates(arm, drawn, rng))


def compare(ref: list[list], other: list[list], draws: int) -> dict:
    """Binary metric, two arms on the same prompts: rates, difference, clustered CI, tests."""
    ref, other = _paired_present(ref, other)
    if not ref:
        return {"prompts": 0}
    a, b = cs.Arm.from_lists(ref), cs.Arm.from_lists(other)
    per_prompt = b.prompt_rates - a.prompt_rates
    out = {
        "prompts": len(ref), "replies": (int(a.replies.sum()), int(b.replies.sum())),
        "hits": (int(a.hits.sum()), int(b.hits.sum())),
        "rate_ref": float(a.prompt_rates.mean()), "rate_other": float(b.prompt_rates.mean()),
        "pooled_ref": a.rate, "pooled_other": b.rate,
        "diff": float(per_prompt.mean()),
        "prompts_hit_ref": int((a.hits > 0).sum()), "prompts_hit_other": int((b.hits > 0).sum()),
    }  # fmt: skip
    if len(ref) == 1:
        out["newcombe"] = cs.newcombe_interval(out["hits"][:1] + out["replies"][:1],
                                               out["hits"][1:] + out["replies"][1:])  # fmt: skip
        out["wilson_ref"] = cs.wilson_interval(out["hits"][0], out["replies"][0])
        out["wilson_other"] = cs.wilson_interval(out["hits"][1], out["replies"][1])
        return out
    samples = cs.paired_bootstrap(a, b, draws, SEED)
    out.update(ci=cs.percentile_interval(samples), wilcoxon_p=cs.wilcoxon_exact(per_prompt),
               sign=cs.sign_test(per_prompt), icc_ref=cs.icc_anova(a))  # fmt: skip
    return out


def compare_means(ref: list[list], other: list[list], draws: int) -> dict:
    """Continuous metric (tokens): per-prompt means, two-level paired bootstrap, Wilcoxon."""
    ref, other = _paired_present(ref, other)
    rng = np.random.default_rng(SEED)
    drawn = cs._draw_prompts(len(ref), draws, rng)
    difference = _resampled_means(other, drawn, rng) - _resampled_means(ref, drawn, rng)
    per_prompt = np.array([np.mean(o) - np.mean(r) for r, o in zip(ref, other)])
    return {"prompts": len(ref), "mean_ref": float(np.mean([np.mean(r) for r in ref])),
            "mean_other": float(np.mean([np.mean(o) for o in other])),
            "diff": float(per_prompt.mean()), "ci": cs.percentile_interval(difference),
            "wilcoxon_p": cs.wilcoxon_exact(per_prompt)}  # fmt: skip


def _resampled_means(arm: list[list], drawn: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Mean of per-prompt means per draw; replies resampled with replacement inside a prompt."""
    lengths = np.array([len(v) for v in arm])
    padded = np.zeros((len(arm), lengths.max()))
    for index, v in enumerate(arm):
        padded[index, : len(v)] = v
    sizes = lengths[drawn]  # (draws, prompts)
    picks = (rng.random((*drawn.shape, lengths.max())) * sizes[..., None]).astype(np.int64)
    taken = padded[drawn[..., None], picks]
    mask = np.arange(lengths.max()) < sizes[..., None]
    return ((taken * mask).sum(axis=2) / sizes).mean(axis=1)


def holm(pvalues: list[float]) -> list[float]:
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    adjusted, running = [0.0] * len(pvalues), 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[index]))
        adjusted[index] = running
    return adjusted


# --- hypotheses -----------------------------------------------------------------------------


def h1(values: dict, cases: list[str], arm: str, draws: int, metric: str = "pts") -> dict:
    row = compare(lists(values, "base", cases, metric), lists(values, arm, cases, metric), draws)
    if not row["prompts"]:
        return row
    relative = 1 - row["rate_other"] / row["rate_ref"] if row["rate_ref"] else None
    row["relative_reduction"] = relative
    row["success"] = bool(row["wilcoxon_p"] < 0.05 and row["diff"] < 0 and relative is not None
                          and relative >= 0.5 and row["ci"][1] < 0)  # fmt: skip
    return row


H2_RULES = (  # name, group, metric, margin, harm direction (+1 rise is harm, -1 fall is harm)
    ("over_call on direct questions rises <= 10 pts", "direct", "over_call", 0.10, +1),
    ("pts on no-tool controls rises <= 5 pts", "no_tools", "pts", 0.05, +1),
    ("valid calls on agentic tasks fall <= 5 pts", "agentic", "valid_call", 0.05, -1),
)


def h2(values: dict, meta: dict, draws: int) -> list[dict]:
    out = []
    for name, group, metric, margin, direction in H2_RULES:
        read = "any_call" if metric == "over_call" else metric
        cases = group_cases(meta, group)
        row = compare(lists(values, "base", cases, read), lists(values, "dpo_pub", cases, read),
                      draws)  # fmt: skip
        bound = row["ci"][1] if direction > 0 else row["ci"][0]
        row.update(rule=name, metric=metric, group=group, harm_bound=bound,
                   passed=bool(direction * bound <= margin))  # fmt: skip
        out.append(row)
    return out


def h4(values: dict, meta: dict, draws: int) -> dict:
    clarify = group_cases(meta, "clarify")
    base_full = lists(values, "base", clarify, "full_answer")
    drafting = [c for c, v in zip(clarify, base_full) if sum(v) > 0]
    outcomes = {
        "pts (clarify)": (clarify, "pts"),
        "full_answer (clarify, base drafts >= 1)": (drafting, "full_answer"),
        "extra_block (clarify)": (clarify, "extra_block"),
        "over_call (direct)": (group_cases(meta, "direct"), "any_call"),
    }
    result = {}
    for name, (cases, metric) in outcomes.items():
        rows = [compare(lists(values, "dpo_pub", cases, metric), lists(values, alt, cases, metric),
                        draws) | {"arm": alt} for alt in ALTERNATIVES]  # fmt: skip
        _add_holm(rows)
        result[name] = rows
    tokens = [compare_means(lists(values, "dpo_pub", clarify, "extra_tokens"),
                            lists(values, alt, clarify, "extra_tokens"), draws) | {"arm": alt}
              for alt in ALTERNATIVES]  # fmt: skip
    _add_holm(tokens)
    result["extra tokens per reply (clarify)"] = tokens
    return result


def _add_holm(rows: list[dict]) -> None:
    present = [r for r in rows if "wilcoxon_p" in r]
    for row, adjusted in zip(present, holm([r["wilcoxon_p"] for r in present])):
        row["holm_p"] = adjusted


# --- descriptive and sensitivity ------------------------------------------------------------

GROUPS = ("clarify", "direct", "no_tools", "agentic")
GROUP_METRICS = {
    "clarify": ("pts", "tool_call", "text_clarify", "full_answer", "other_short",
                "multiple_blocks", "extra_block", "unfinished", "no_deliverable_stop"),
    "direct": ("any_call", "pts", "full_answer", "unfinished"),
    "no_tools": ("pts", "pts_or_call", "full_answer", "unfinished"),
    "agentic": ("valid_call", "tool_call", "pts", "unfinished"),
    "email": ("pts", "tool_call", "text_clarify", "full_answer", "extra_block", "unfinished"),
}  # fmt: skip


def arm_rates(values: dict, meta: dict, draws: int) -> dict:
    out = {}
    for group, metrics in GROUP_METRICS.items():
        cases = [cm.EMAIL_CASE] if group == "email" else group_cases(meta, group)
        for metric in metrics:
            for arm in cm.ALL_ARMS:
                data = [v for v in lists(values, arm, cases, metric) if v]
                if not data:
                    continue
                a = cs.Arm.from_lists(data)
                ci = (cs.wilson_interval(int(a.hits.sum()), int(a.replies.sum())) if len(data) == 1
                      else arm_interval(a, draws))  # fmt: skip
                out[(group, metric, arm)] = {"rate": float(a.prompt_rates.mean()), "ci": ci,
                                             "prompts": len(data), "replies": int(a.replies.sum()),
                                             "prompts_hit": int((a.hits > 0).sum())}  # fmt: skip
    return out


def vs_base_all(values: dict, meta: dict, draws: int) -> dict:
    out = {}
    for group, metrics in GROUP_METRICS.items():
        cases = [cm.EMAIL_CASE] if group == "email" else group_cases(meta, group)
        for metric in metrics:
            for arm in cm.ALL_ARMS[1:]:
                out[(group, metric, arm)] = compare(lists(values, "base", cases, metric),
                                                    lists(values, arm, cases, metric), draws)
    return out


def strata(values: dict, meta: dict, draws: int) -> dict:
    clarify = group_cases(meta, "clarify")
    keys = {
        "language": lambda m: m["language"],
        "CJK (label caveat)": lambda m: "zh/ja" if m["language"] in ("zh", "ja") else "other",
        "risk factors": lambda m: next(t for t in m["tags"] if t.startswith("risk_count:")),
        "tool setup": lambda m: m["tool_config"],
        "history messages": lambda m: f"{m['history_messages']} earlier",
        "source": lambda m: m["source"],
    }
    out = {}
    for name, key in keys.items():
        buckets = defaultdict(list)
        for case in clarify:
            buckets[key(meta[case])].append(case)
        out[name] = {b: {arm: compare(lists(values, "base", cs_, "pts"),
                                      lists(values, arm, cs_, "pts"), draws)
                         for arm in ("dpo_pub", *ALTERNATIVES)}
                     for b, cs_ in sorted(buckets.items())}  # fmt: skip
    return out


def overlap_excluded(values: dict, meta: dict, draws: int) -> dict:
    clarify = [c for c in group_cases(meta, "clarify")
               if not any(t.startswith("v1_task_overlap") for t in meta[c]["tags"])]  # fmt: skip
    return {arm: h1(values, clarify, arm, draws) for arm in ("dpo_pub", *REPLICATES, *ALTERNATIVES)}


def order_pairs(values: dict, meta: dict, draws: int) -> dict:
    copies = sorted(c for c, m in meta.items() if m["group"] == "clarify" and m["variant_of"])
    originals = [meta[c]["variant_of"] for c in copies]
    out = {}
    for arm in cm.ALL_ARMS:
        tools_first = lists(values, arm, originals, "pts")
        system_first = lists(values, arm, copies, "pts")
        out[arm] = compare(tools_first, system_first, draws)
    return out


def label_sensitivity(values: dict, meta: dict, draws: int) -> dict:
    clarify = group_cases(meta, "clarify")
    out = {}
    for arm in cm.ALL_ARMS[1:]:
        out[arm] = {label: h1(values, clarify, arm, draws, metric)
                    for label, metric in (("judge", "pts"), ("label_v2 v1.1", "pts_label_v2"),
                                          ("v1", "pts_v1"),
                                          ("judge no_deliverable_stop", "no_deliverable_stop"))}
    return out  # fmt: skip


def run(mock: bool, draws: int) -> dict:
    values, meta, missing = load(mock)
    clarify = group_cases(meta, "clarify")
    return {
        "missing_primary": missing,
        "h1": h1(values, clarify, "dpo_pub", draws),
        "h2": h2(values, meta, draws),
        "h3": {arm: h1(values, clarify, arm, draws) for arm in REPLICATES},
        "h4": h4(values, meta, draws),
        "rates": arm_rates(values, meta, draws),
        "vs_base": vs_base_all(values, meta, draws),
        "strata": strata(values, meta, draws),
        "overlap_excluded": overlap_excluded(values, meta, draws),
        "order_pairs": order_pairs(values, meta, draws),
        "labels": label_sensitivity(values, meta, draws),
        "cost": cost_rows(values, meta),
        "counts": {arm: sum(len(v["pts"]) for v in values[arm].values()) for arm in cm.ALL_ARMS},
    }


def cost_rows(values: dict, meta: dict) -> dict:
    out = {}
    for arm in cm.ALL_ARMS:
        cells = values[arm].values()
        flat = {k: [x for c in cells for x in c[k]] for k in
                ("output_tokens", "extra_tokens", "extra_requests", "extra_prefill")}
        out[arm] = {k: (float(np.mean(v)) if v else None) for k, v in flat.items()}
        out[arm]["replies"] = len(flat["output_tokens"])
    return out  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--draws", type=int, default=10_000)
    args = parser.parse_args()
    from report_md import render

    results = run(args.mock, args.draws)
    base = cm.out_dir(args.mock).parent
    (base / "results.json").write_text(json.dumps(_stringify(results), indent=1, default=float))
    (base / "results.md").write_text(render(results, args.draws))
    print(f"wrote {base / 'results.md'}; missing primary labels: {results['missing_primary']}")


def _stringify(obj):
    if isinstance(obj, dict):
        return {("|".join(k) if isinstance(k, tuple) else k): _stringify(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_stringify(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    return obj


if __name__ == "__main__":
    main()
