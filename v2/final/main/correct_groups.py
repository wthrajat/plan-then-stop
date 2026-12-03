"""PREREG §5 correction for the email chat and the no-tool controls (paper audit M4).

Same method, factors and draws as correct_main.py (rater A as gold), applied to other groups
of the main eval. The validation sample holds 48 email-chat and 44 no-tool items, so it covers
both settings; the arm-level factors are the same ones used for the clarification chats.
Writes correction_groups.json only; nothing else is changed.

    python correct_groups.py
"""
import json

import correct_main as cx

GROUPS = {"email": [cx.cm.EMAIL_CASE], "no_tools": None}


def main() -> None:
    _values, meta, _missing = cx.an.load(mock=False)
    cells = cx.stratum_counts(cx.read_rater("A"))
    factors = {arm: cx.factor(cells[arm]) for arm in cx.cm.ALL_ARMS}
    out = {}
    for group, cases in GROUPS.items():
        cases = cases or cx.an.group_cases(meta, group)
        counts = cx.eval_counts(cases)
        draws = cx.corrected_draws(counts, cells, cx.DRAWS, None)
        rows = {arm: cx.compare("base", arm, counts, factors, draws)
                for arm in cx.cm.ALL_ARMS if arm != "base"}
        if len(cases) == 1:
            for row in rows.values():
                row["wilcoxon_p"] = None  # one prompt: no rank test, CI only
                row["h1_rule"] = None
        out[group] = {"prompts": len(cases), "vs_base": rows}
    path = cx.cm.HERE / "correction_groups.json"
    path.write_text(json.dumps(out, indent=1, default=float))
    for group, data in out.items():
        for arm, row in data["vs_base"].items():
            print(group, arm, round(row["rate_ref"] * 100, 2), round(row["rate_other"] * 100, 2),
                  round(row["diff"] * 100, 2), [round(x * 100, 2) for x in row["ci"]], row["wilcoxon_p"])


if __name__ == "__main__":
    main()
