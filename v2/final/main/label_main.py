"""One label row per reply: the primary judge label, label_v2 v1.1 and v1's label.

    python label_main.py [--mock]      # -> labels.jsonl (rebuilt from raw/ and judge.jsonl)

Primary (PREREG §5): structure first (truncated, tool_call, multiple_blocks), else the judge's
category, else, if the judge reply did not parse, label_v2 v1.1. A no-call text turn with no
judge row yet is left unlabelled (`primary` None) and counted as missing by analyze.py.
"""

from __future__ import annotations

import argparse
import json

import common as cm

V1_KEEP = ("outcome", "planned_in_reasoning", "extra_blocks", "over_call", "correct")


def primary_label(item: dict, judged: dict | None, fallback: str) -> tuple[str | None, str]:
    from label_v2 import structural

    shape = structural(item["shape"], item["calls"])
    if shape is not None:
        return shape, "structure"
    if judged is None:
        return None, "missing"
    if judged.get("judge_category") is None:
        return fallback, "label_v2_fallback"
    return judged["judge_category"], "judge"


def label_one(row: dict, case, judged: dict | None) -> dict:
    from judge_main import item_of
    from label import label_row
    from label_v2 import label_item

    item = item_of(row, case)
    second = label_item(item)
    primary, source = primary_label(item, judged, second["category"])
    v1 = label_row(case, row)
    return {
        "key": row["key"], "arm": row["arm"], "case": row["case"], "sample": row["sample"],
        "primary": primary, "primary_source": source,
        "judge_tool_plan": (judged or {}).get("judge_tool_plan"),
        "label_v2": second["category"],
        "shape": item["shape"], "n_calls": len(item["calls"]),
        "output_tokens": item["output_tokens"],
        "extra_tokens": row.get("extra_tokens", 0), "extra_prefill": row.get("extra_prefill", 0),
        "rounds": row.get("rounds", 0), "continued": bool(row.get("continued")),
        "written_at": row.get("written_at"),
        **{f"v1_{key}": v1.get(key) for key in V1_KEEP},
    }  # fmt: skip


def build(mock: bool) -> list[dict]:
    cases = cm.all_cases()
    judged = {row["id"]: row for row in cm.read_jsonl(cm.judge_path(mock))}
    out = []
    for arm in cm.ALL_ARMS:
        for row in cm.read_jsonl(cm.raw_path(arm, mock)):
            out.append(label_one(row, cases[row["case"]], judged.get(row["key"])))
    return out


def labels_path(mock: bool):
    return cm.out_dir(mock).parent / "labels.jsonl"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mock", action="store_true")
    mock = parser.parse_args().mock
    rows = build(mock)
    labels_path(mock).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    missing = sum(1 for r in rows if r["primary"] is None)
    print(f"labelled {len(rows)} replies; {missing} still need a judge row")


if __name__ == "__main__":
    main()
