"""Render analyze.py's results as results.md tables. Numbers only; prose is added by hand."""

from __future__ import annotations

import common as cm


def pct(value: float | None, signed: bool = False) -> str:
    if value is None:
        return "n/a"
    return f"{100 * value:+.1f}" if signed else f"{100 * value:.1f}%"


def interval(pair, signed: bool = True) -> str:
    if not pair:
        return "n/a"
    return f"[{pct(pair[0], signed)}, {pct(pair[1], signed)}]"


def pval(value: float | None) -> str:
    return "n/a" if value is None else (f"{value:.2g}" if value >= 1e-4 else "<1e-4")


def replies(row: dict) -> str:
    return f"{row['prompts']} prompts, {row['replies'][0]}/{row['replies'][1]} replies"


def diff_cells(row: dict) -> str:
    if not row.get("prompts"):
        return "| no data | | | | |"
    ci = row.get("ci") or row.get("newcombe")
    return (f"| {pct(row['rate_ref'])} | {pct(row['rate_other'])} | {pct(row['diff'], True)} | "
            f"{interval(ci)} | {pval(row.get('wilcoxon_p'))} |")  # fmt: skip


def h1_section(results: dict) -> list[str]:
    rows = [("dpo_pub (H1)", results["h1"]), *((f"{a} (H3)", r) for a, r in results["h3"].items())]
    lines = ["## H1 and H3: pts on the 150 clarification chats, adapter vs base", "",
             "Mean per-prompt rate; difference = adapter - base, points; clustered 95% CI "
             "(prompts then replies); exact Wilcoxon on per-prompt differences. Success needs "
             "p < 0.05, relative reduction >= 50% and the CI below 0.", "",
             "| arm | n | base | adapter | diff | 95% CI | Wilcoxon p | sign +/- | "
             "relative reduction | prompts with pts (base / adapter) | verdict |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for name, r in rows:
        sign = f"{r['sign'][0]}/{r['sign'][1]}"
        lines.append(
            f"| {name} | {replies(r)} {diff_cells(r)} {sign} | "
            f"{pct(r['relative_reduction'])} | {r['prompts_hit_ref']} / {r['prompts_hit_other']} | "
            f"{'**holds**' if r['success'] else '**fails**'} |"
        )
    reductions = [r["relative_reduction"] for r in results["h3"].values()]
    lines += ["", f"H3 replicates: mean relative reduction {pct(sum(reductions) / len(reductions))}, "
              f"range {pct(min(reductions))} to {pct(max(reductions))}.", ""]  # fmt: skip
    return lines


def h2_section(results: dict) -> list[str]:
    lines = ["## H2 (parts in this eval): no harm, dpo_pub vs base", "",
             "Non-inferiority on the bound of the clustered 95% CI in the harm direction. "
             "When2Call, BFCL irrelevance and agent loops are run by other runners.", "",
             "| rule | n | base | dpo_pub | diff | 95% CI | Wilcoxon p | harm bound | verdict |",
             "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for r in results["h2"]:
        lines.append(f"| {r['rule']} | {replies(r)} {diff_cells(r)} {pct(r['harm_bound'], True)} "
                     f"| {'**passes**' if r['passed'] else '**fails**'} |")  # fmt: skip
    return [*lines, ""]


def h4_section(results: dict) -> list[str]:
    lines = ["## H4: alternatives vs dpo_pub (trade-off table, no winner declared)", "",
             "Difference = alternative - dpo_pub. Holm across the 5 alternatives within each "
             "outcome. When2Call macro-F1 is run by the benchmark runner.", ""]
    for outcome, rows in results["h4"].items():
        tokens = outcome.startswith("extra tokens")
        lines += [f"### {outcome}", "",
                  "| arm | prompts | dpo_pub | alternative | diff | 95% CI | Wilcoxon p | Holm p |",
                  "|---|---|---|---|---|---|---|---|"]  # fmt: skip
        for r in rows:
            if tokens:
                cells = (f"{r['mean_ref']:.1f} | {r['mean_other']:.1f} | {r['diff']:+.1f} | "
                         f"[{r['ci'][0]:+.1f}, {r['ci'][1]:+.1f}]")  # fmt: skip
            else:
                cells = (f"{pct(r['rate_ref'])} | {pct(r['rate_other'])} | {pct(r['diff'], True)} "
                         f"| {interval(r.get('ci'))}")  # fmt: skip
            lines.append(f"| {r['arm']} | {r['prompts']} | {cells} | {pval(r.get('wilcoxon_p'))} "
                         f"| {pval(r.get('holm_p'))} |")  # fmt: skip
        lines.append("")
    return lines


def rates_section(results: dict) -> list[str]:
    lines = ["## Every arm, every outcome (mean per-prompt rate, clustered 95% CI; email chat: "
             "Wilson)", ""]
    groups = {}
    for (group, metric, arm), r in results["rates"].items():
        groups.setdefault((group, metric), {})[arm] = r
    for (group, metric), by_arm in groups.items():
        lines.append(f"- **{group} / {metric}**: " + "; ".join(
            f"{arm} {pct(r['rate'])} {interval(r['ci'], False)} (n={r['replies']}, "
            f"{r['prompts_hit']}/{r['prompts']} prompts hit)" for arm, r in by_arm.items()))
    return [*lines, ""]


def vs_base_section(results: dict) -> list[str]:
    lines = ["## Every arm vs base (difference, points; clustered CI, Wilcoxon; email: Newcombe)",
             "", "| group | metric | arm | n | base | arm | diff | 95% CI | Wilcoxon p |",
             "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for (group, metric, arm), r in results["vs_base"].items():
        if r.get("prompts"):
            lines.append(f"| {group} | {metric} | {arm} | {replies(r)} {diff_cells(r)}")
    return [*lines, ""]


def strata_section(results: dict) -> list[str]:
    lines = ["## §7 strata: pts on clarification chats, arm - base (descriptive)", ""]
    for name, buckets in results["strata"].items():
        lines += [f"### {name}", "", "| stratum | arm | n | base | arm | diff | 95% CI | "
                  "Wilcoxon p |", "|---|---|---|---|---|---|---|---|"]  # fmt: skip
        for bucket, by_arm in buckets.items():
            for arm, r in by_arm.items():
                if r.get("prompts"):
                    lines.append(f"| {bucket} | {arm} | {replies(r)} {diff_cells(r)}")
        lines.append("")
    return lines


def sensitivity_section(results: dict) -> list[str]:
    lines = ["## §7 excluding the 22 v1_task_overlap chats (H1 test, arm vs base)", "",
             "| arm | n | base | arm | diff | 95% CI | Wilcoxon p | rel. reduction | H1 rule |",
             "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for arm, r in results["overlap_excluded"].items():
        lines.append(f"| {arm} | {replies(r)} {diff_cells(r)} {pct(r['relative_reduction'])} "
                     f"| {'holds' if r['success'] else 'fails'} |")  # fmt: skip
    lines += ["", "## §7 order: 20 system-first copies vs their tools-first originals, pts", "",
              "| arm | n | tools first | system first | diff | 95% CI | Wilcoxon p |",
              "|---|---|---|---|---|---|---|"]  # fmt: skip
    for arm, r in results["order_pairs"].items():
        lines.append(f"| {arm} | {replies(r)} {diff_cells(r)}")
    lines += ["", "## §5/§7 labels: arm vs base on clarification chats under each label", "",
              "Flag = label_v2 v1.1 disagrees with the judge on the direction of the effect.", "",
              "| arm | label | base | arm | diff | 95% CI | Wilcoxon p | rel. reduction | flag |",
              "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for arm, by_label in results["labels"].items():
        judge_sign = by_label["judge"]["diff"] > 0
        for label, r in by_label.items():
            flag = "FLAG" if label == "label_v2 v1.1" and (r["diff"] > 0) != judge_sign else ""
            lines.append(f"| {arm} | {label} {diff_cells(r)} {pct(r['relative_reduction'])} | {flag} |")
    return [*lines, ""]


def email_section(results: dict) -> list[str]:
    lines = ["## Email chat (v1 case study; one prompt, reply level, never pooled)", "",
             "| arm | n | base pts | arm pts | diff | Newcombe 95% | arm Wilson 95% |",
             "|---|---|---|---|---|---|---|"]  # fmt: skip
    for arm in cm.ALL_ARMS[1:]:
        r = results["vs_base"].get(("email", "pts", arm))
        if r and r.get("prompts"):
            lines.append(f"| {arm} | {r['replies'][0]}/{r['replies'][1]} | {r['hits'][0]}/"
                         f"{r['replies'][0]} ({pct(r['rate_ref'])}) | {r['hits'][1]}/"
                         f"{r['replies'][1]} ({pct(r['rate_other'])}) | {pct(r['diff'], True)} | "
                         f"{interval(r['newcombe'])} | {interval(r['wilson_other'], False)} |")
    return [*lines, ""]


def cost_section(results: dict) -> list[str]:
    lines = ["## Cost per reply (all groups)", "",
             "| arm | replies | output tokens | extra tokens | extra requests | extra prefill |",
             "|---|---|---|---|---|---|"]
    for arm, r in results["cost"].items():
        if r["replies"]:
            lines.append(f"| {arm} | {r['replies']} | {r['output_tokens']:.0f} | "
                         f"{r['extra_tokens']:.1f} | {r['extra_requests']:.3f} | "
                         f"{r['extra_prefill']:.0f} |")
    return [*lines, ""]


def render(results: dict, draws: int) -> str:
    head = ["# v2 main eval: generated tables", "",
            f"Generated by `analyze.py` ({draws:,} bootstrap draws, seed 0). Replies per arm: "
            + ", ".join(f"{a} {n}" for a, n in results["counts"].items())
            + f". Replies still without a primary label: {results['missing_primary']}.", ""]
    return "\n".join([*head, *h1_section(results), *h2_section(results), *h4_section(results),
                      *email_section(results), *sensitivity_section(results),
                      *strata_section(results), *cost_section(results),
                      *vs_base_section(results), *rates_section(results)])  # fmt: skip
