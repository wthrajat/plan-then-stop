"""PREREG §5 correction of plan_then_stop rates for per-arm judge precision and recall.

    python correct_main.py            # -> correction.json, appends nothing; prints markdown
    python correct_main.py --write    # also writes the section into results.md

Gold = rater A (v2/final/validation/rater_A.jsonl). Sensitivity: rater B as gold on the items
where A and B agree on plan_then_stop vs not. A third view bounds recall: the judge-negative
strata get a missed-stop rate at the rule-of-three upper bound for 0 misses in all negatives
(3 / n), instead of the observed 0.

Per arm, from the validation sample stratified by arm x judge verdict, with N the stratum
sizes in the eval and n the items drawn:
    p_pos = gold+ share among judge+ items     (precision)
    p_neg = gold+ share among judge- items
    recall = N_pos p_pos / (N_pos p_pos + N_neg p_neg)
    factor = precision / recall = (N_pos p_pos + N_neg p_neg) / N_pos   (reported per arm)
    corrected rate = pts share x p_pos + judged-negative share x p_neg, per prompt
With p_neg = 0 (what both raters found) this is exactly judged rate x precision / recall. The
additive form is used so the recall-bound view still counts missed stops in arms whose judged
rate is 0. p_pos and p_neg are per arm, estimated on all judged replies of that arm (every
group), and applied to the clarification chats: precision is assumed the same across groups.

CIs: each draw resamples the eval (prompts, then replies, shared prompt draw across arms, as in
v2/stats/clustered.py) and, independently, the validation sample within each stratum
(binomial, the same as resampling items); replies inside a prompt are drawn
multinomially over (pts, judged negative, structural). 10,000 draws, seed 0. Tests: exact Wilcoxon on
per-prompt corrected differences (point-estimate factors), Holm within the H4 outcome.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict

import numpy as np

import analyze as an
import common as cm
import clustered as cs

VALIDATION = cm.V2 / "final" / "validation"
DRAWS = 10_000
H4_ARMS = an.ALTERNATIVES


# --- validation counts ----------------------------------------------------------------------


def read_rater(name: str) -> dict[str, bool]:
    rows = cm.read_jsonl(VALIDATION / f"rater_{name}.jsonl")
    return {row["id"]: row["category"] == "plan_then_stop" for row in rows}


def stratum_counts(gold: dict[str, bool]) -> dict[str, dict]:
    """arm -> {pos: [k, n, N], neg: [k, n, N]} over the items that have a gold label."""
    key = json.loads((cm.HERE / "validation_key.json").read_text())
    counts: dict = defaultdict(lambda: {"pos": [0, 0, 0], "neg": [0, 0, 0]})
    for item_id, meta in key.items():
        if item_id not in gold:
            continue
        arm, verdict = meta["stratum"].split("|")
        cell = counts[arm]["pos" if verdict == "judge_pts" else "neg"]
        cell[0] += gold[item_id]
        cell[1] += 1
        cell[2] = meta["stratum_size"]
    return dict(counts)


def gold_sets() -> dict[str, dict[str, bool]]:
    a, b = read_rater("A"), read_rater("B")
    agree = {i: a[i] for i in a if i in b and a[i] == b[i]}
    return {"rater A": a, "rater B, A=B items": {i: b[i] for i in agree}}


def factor(cell: dict, p_neg_override: float | None = None) -> dict:
    k_pos, n_pos, big_pos = cell["pos"]
    k_neg, n_neg, big_neg = cell["neg"]
    p_pos = k_pos / n_pos if n_pos else 1.0
    p_neg = p_neg_override if p_neg_override is not None else (k_neg / n_neg if n_neg else 0.0)
    true_pos = big_pos * p_pos + big_neg * p_neg
    recall = big_pos * p_pos / true_pos if true_pos else float("nan")
    return {"p_pos": p_pos, "p_neg": p_neg, "precision": p_pos, "recall": recall, "factor": true_pos / big_pos if big_pos else 1.0,
            "k_pos": k_pos, "n_pos": n_pos, "N_pos": big_pos,
            "k_neg": k_neg, "n_neg": n_neg, "N_neg": big_neg}  # fmt: skip


def share_draws(cell: dict, draws: int, rng, p_neg_override: float | None):
    """Resampled gold+ shares in the judge+ and judge- strata (binomial = resampling items)."""
    k_pos, n_pos, big_pos = cell["pos"]
    k_neg, n_neg, big_neg = cell["neg"]
    p_pos = rng.binomial(n_pos, k_pos / n_pos, draws) / n_pos if n_pos else np.ones(draws)
    if p_neg_override is not None:
        p_neg = np.full(draws, p_neg_override)
    else:
        p_neg = rng.binomial(n_neg, k_neg / n_neg, draws) / n_neg if n_neg else np.zeros(draws)
    return p_pos, p_neg


# --- eval draws -----------------------------------------------------------------------------


def eval_counts(cases: list[str]) -> dict[str, np.ndarray]:
    """arm -> (prompts, 3) counts per prompt: judge-or-fallback pts, other judged, the rest."""
    from label_main import labels_path

    index = {case: i for i, case in enumerate(cases)}
    counts = {arm: np.zeros((len(cases), 3), dtype=np.int64) for arm in cm.ALL_ARMS}
    for row in cm.read_jsonl(labels_path(False)):
        if row["case"] not in index:
            continue
        judged = row["primary_source"] in ("judge", "label_v2_fallback")
        column = 0 if row["primary"] == "plan_then_stop" else (1 if judged else 2)
        counts[row["arm"]][index[row["case"]], column] += 1
    return counts


def corrected_prompt_rates(counts: np.ndarray, f: dict) -> np.ndarray:
    shares = counts / counts.sum(axis=1, keepdims=True)
    return shares[:, 0] * f["p_pos"] + shares[:, 1] * f["p_neg"]


def pooled_draws(counts: np.ndarray, drawn: np.ndarray, rng) -> tuple[np.ndarray, np.ndarray]:
    """Pooled pts and judged-negative shares per draw: prompts as drawn, replies multinomial."""
    totals = counts.sum(axis=1)
    picked = rng.multinomial(totals[drawn], (counts / totals[:, None])[drawn])
    replies = totals[drawn].sum(axis=1)
    return picked[..., 0].sum(axis=1) / replies, picked[..., 1].sum(axis=1) / replies


def compare(ref: str, other: str, counts: dict, factors: dict, draws: dict) -> dict:
    per_ref = corrected_prompt_rates(counts[ref], factors[ref])
    per_other = corrected_prompt_rates(counts[other], factors[other])
    ra, rb = float(per_ref.mean()), float(per_other.mean())
    samples = draws[other] - draws[ref]
    relative = 1 - rb / ra if ra else None
    ci = cs.percentile_interval(samples)
    p = cs.wilcoxon_exact(per_other - per_ref)
    return {"ref": ref, "arm": other, "rate_ref": ra, "rate_other": rb, "diff": rb - ra,
            "ci": ci, "wilcoxon_p": p, "relative_reduction": relative,
            "h1_rule": bool(p < 0.05 and rb < ra and relative is not None and relative >= 0.5
                            and ci[1] < 0)}  # fmt: skip


def corrected_draws(counts: dict, cells: dict, n: int, override) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(0)
    drawn = cs._draw_prompts(len(next(iter(counts.values()))), n, rng)
    out = {}
    for arm in cm.ALL_ARMS:
        pts, negative = pooled_draws(counts[arm], drawn, rng)
        p_pos, p_neg = share_draws(cells[arm], n, rng, override)
        out[arm] = pts * p_pos + negative * p_neg
    return out


def run_view(counts: dict, cells: dict, n: int, override=None) -> dict:
    factors = {arm: factor(cells[arm], override) for arm in cm.ALL_ARMS}
    draws = corrected_draws(counts, cells, n, override)
    h1 = {arm: compare("base", arm, counts, factors, draws) for arm in ("dpo_pub", *an.REPLICATES)}
    h4 = [compare("dpo_pub", arm, counts, factors, draws) for arm in H4_ARMS]
    for row, adjusted in zip(h4, an.holm([r["wilcoxon_p"] for r in h4])):
        row["holm_p"] = adjusted
    if override is not None:
        drop_rank_tests([*h1.values(), *h4])
    return {"factors": factors, "h1": h1, "h4": h4}


def drop_rank_tests(rows: list[dict]) -> None:
    """In the recall-bound view a fixed missed-stop share is added to every prompt, which makes
    nearly all per-prompt differences non-zero and the rank tests meaningless. Keep the joint CI
    and the relative reduction; the H1 rule is read on those two parts only."""
    for row in rows:
        row["wilcoxon_p"] = row["holm_p"] = None
        relative = row["relative_reduction"]
        row["h1_rule"] = bool(relative is not None and relative >= 0.5 and row["ci"][1] < 0)


def run(draws: int) -> dict:
    _values, meta, _missing = an.load(mock=False)
    counts = eval_counts(an.group_cases(meta, "clarify"))
    golds = gold_sets()
    out = {name: run_view(counts, stratum_counts(gold), draws) for name, gold in golds.items()}
    bound = 3 / len(_negative_ids())
    name = f"rater A, recall bound (missed-stop rate {bound:.2%} in every judge-negative stratum)"
    out[name] = run_view(counts, stratum_counts(golds["rater A"]), draws, bound)
    return out


def _negative_ids() -> set[str]:
    key = json.loads((cm.HERE / "validation_key.json").read_text())
    return {i for i, m in key.items() if m["stratum"].endswith("judge_other")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--draws", type=int, default=DRAWS)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    from correct_md import render

    results = run(args.draws)
    (cm.HERE / "correction.json").write_text(json.dumps(results, indent=1, default=float))
    text = render(results, json.loads((cm.HERE / "results.json").read_text()))
    print(text)
    if args.write:
        write_section(cm.HERE / "results.md", text)


def write_section(path, text: str) -> None:
    """Put the section (lead-in from correction_lead.md + tables) before the generated tables,
    replacing an earlier copy, so the hand-written summary stays on top."""
    generated = "## Generated tables"
    body = path.read_text()
    head, tail = body.split(generated, 1)
    head = head.split("\n## PREREG §5 correction")[0].rstrip("\n") + "\n"
    lead = (cm.HERE / "correction_lead.md").read_text().strip()
    section = text.strip().replace("for per-arm judge precision\n", f"for per-arm judge precision\n\n{lead}\n", 1)
    path.write_text(f"{head}\n{section}\n\n{generated}{tail}")

if __name__ == "__main__":
    main()
