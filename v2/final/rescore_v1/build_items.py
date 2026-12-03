"""Decode v1's eval replies into judge items, with v1's label and label_v2 v1.1 on every row.

    ../../../../.venv/bin/python -I build_items.py            # primary arms -> items/<arm>.jsonl
    ../../../../.venv/bin/python -I build_items.py --extended # extended arms too

Read only: runs/main/{primary,extended}-*.raw.jsonl. Deterministic, offline.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
JUDGE_DIR = HERE.parent.parent / "judge"
sys.path.insert(0, str(JUDGE_DIR))

from turn_view import V1, view_turn  # noqa: E402

from cases import eval_cases  # noqa: E402
from extended import extended_cases  # noqa: E402
from label import label_row  # noqa: E402
from label_v2 import label_item  # noqa: E402
from pool import context_of  # noqa: E402

RUNS = V1 / "runs" / "main"
ITEMS = HERE / "items"
PRIMARY_ARMS = {
    "base": "primary-base",
    "dpo_s0": "primary-lora-both-000005",
    "dpo_s1": "primary-lora-both-s1-000005",
    "dpo_s2": "primary-lora-both-s2-000005",
    "dpo_s0_step25": "primary-lora-both-final",
    "dpo_pub": "primary-lora-both-pub-000005",
}
EXTENDED_ARMS = {
    "ext_base": "extended-base",
    "ext_dpo_s0": "extended-lora-both-000005",
}
V1_FIELDS = ("outcome", "ended", "strict_stop", "full_answer", "short_no_call", "vague_no_call",
             "extra_blocks", "over_call", "correct")  # fmt: skip


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def item_of(arm: str, case, row: dict) -> dict:
    view = view_turn(row["tokens"], row["stop_type"])
    tools = [tool["name"] for tool in case.tools]
    item = {
        "id": f"{arm}|{row['key']}",
        "arm": arm,
        "key": row["key"],
        "case": case.case_id,
        "family": case.family,
        "expect": case.expect,
        "context": context_of(case.conversation, case.system, tools),
        **view,
    }
    v1 = label_row(case, row)
    item.update({f"v1_{name}": v1.get(name) for name in V1_FIELDS})
    v2 = label_item(item)
    item.update(v2_category=v2["category"], v2_pts=v2["plan_then_stop"],
                v2_no_deliverable_stop=v2["no_deliverable_stop"])  # fmt: skip
    return item


def build(arms: dict[str, str]) -> None:
    cases = {case.case_id: case for case in [*eval_cases(), *extended_cases()]}
    ITEMS.mkdir(exist_ok=True)
    for arm, stem in arms.items():
        out = ITEMS / f"{arm}.jsonl"
        rows = read_jsonl(RUNS / f"{stem}.raw.jsonl")
        items = [item_of(arm, cases[row["case"]], row) for row in rows]
        out.write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items))
        print(f"{arm}: {len(items)} items -> {out.relative_to(HERE)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--extended", action="store_true")
    args = parser.parse_args()
    build({**PRIMARY_ARMS, **(EXTENDED_ARMS if args.extended else {})})


if __name__ == "__main__":
    main()
