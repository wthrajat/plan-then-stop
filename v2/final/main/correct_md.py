"""Markdown for correct_main.py: corrected next to uncorrected H1, H3 and H4 pts."""

from __future__ import annotations

from report_md import interval, pct, pval

HEADING = "## PREREG §5 correction for per-arm judge precision"


def factor_table(factors: dict) -> list[str]:
    lines = ["| arm | judge+ items gold+ / drawn (stratum N) | judge- items gold+ / drawn (N) | "
             "precision | recall | factor |", "|---|---|---|---|---|---|"]  # fmt: skip
    for arm, f in factors.items():
        lines.append(f"| {arm} | {f['k_pos']}/{f['n_pos']} ({f['N_pos']}) | {f['k_neg']}/"
                     f"{f['n_neg']} ({f['N_neg']}) | {f['precision']:.2f} | {f['recall']:.3f} | "
                     f"{f['factor']:.3f} |")  # fmt: skip
    return lines


def h1_table(view: dict, plain: dict) -> list[str]:
    lines = ["| arm | uncorrected: base -> arm, diff [CI], rel. red. | corrected: base -> arm | "
             "diff | 95% CI (joint) | Wilcoxon p | rel. reduction | H1 rule |",
             "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for arm, r in view["h1"].items():
        u = plain[arm]
        lines.append(
            f"| {arm} | {pct(u['rate_ref'])} -> {pct(u['rate_other'])}, {pct(u['diff'], True)} "
            f"{interval(u['ci'])}, {pct(u['relative_reduction'])} | {pct(r['rate_ref'])} -> "
            f"{pct(r['rate_other'])} | {pct(r['diff'], True)} | {interval(r['ci'])} | "
            f"{pval(r['wilcoxon_p'])} | {pct(r['relative_reduction'])} | "
            f"{'holds' if r['h1_rule'] else 'fails'} |")
    return lines


def h4_table(view: dict, plain: list[dict]) -> list[str]:
    by_arm = {row["arm"]: row for row in plain}
    lines = ["| arm | uncorrected: dpo_pub -> arm, diff [CI], Holm p | corrected: dpo_pub -> arm "
             "| diff | 95% CI (joint) | Wilcoxon p | Holm p | changed? |",
             "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for r in view["h4"]:
        u = by_arm[r["arm"]]
        before = _conclusion(u["ci"], u["holm_p"])
        after = _conclusion(r["ci"], r["holm_p"])
        flag = "same" if before == after else f"**{before} -> {after}**"
        lines.append(
            f"| {r['arm']} | {pct(u['rate_ref'])} -> {pct(u['rate_other'])}, "
            f"{pct(u['diff'], True)} {interval(u['ci'])}, {pval(u['holm_p'])} | "
            f"{pct(r['rate_ref'])} -> {pct(r['rate_other'])} | {pct(r['diff'], True)} | "
            f"{interval(r['ci'])} | {pval(r['wilcoxon_p'])} | {pval(r['holm_p'])} | {flag} |")
    return lines


def _conclusion(ci, holm_p) -> str:
    """Direction the table supports: higher / lower than dpo_pub, or not resolved."""
    significant = holm_p is None or holm_p < 0.05  # recall-bound view: CI only
    if significant and ci[0] > 0:
        return "higher"
    if significant and ci[1] < 0:
        return "lower"
    return "not resolved"


def render(results: dict, plain: dict) -> str:
    uncorrected = {"dpo_pub": plain["h1"], **plain["h3"]}
    out = [f"\n{HEADING}", ""]
    for name, view in results.items():
        note = (["Rank tests are not reported in this view (see correct_main.drop_rank_tests); "
                 "the H1 rule and the H4 reading use the joint CI only.", ""]
                if "recall bound" in name else [])
        out += [f"### Gold: {name}", "", *note, *factor_table(view["factors"]), "",
                "H1 and H3, 150 clarification chats (1,200 replies per arm):", "",
                *h1_table(view, uncorrected), "", "H4 plan_then_stop vs dpo_pub:", "",
                *h4_table(view, plain["h4"]["pts (clarify)"]), ""]  # fmt: skip
    return "\n".join(out) + "\n"
