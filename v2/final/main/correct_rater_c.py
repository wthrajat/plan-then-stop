"""Sensitivity: the PREREG §5 correction with rater C (full independent Opus rater) as gold.
Writes correction_rater_c.json only; correction.json (rater A) is untouched."""
import json

import correct_main as cx


def main() -> None:
    _values, meta, _missing = cx.an.load(mock=False)
    counts = cx.eval_counts(cx.an.group_cases(meta, "clarify"))
    gold = cx.read_rater("C")
    out = {"rater C": cx.run_view(counts, cx.stratum_counts(gold), cx.DRAWS)}
    (cx.cm.HERE / "correction_rater_c.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float)[:4000])


if __name__ == "__main__":
    main()
