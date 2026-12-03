"""Build the pool of replies the gold set is drawn from, with v1's label on every row.

    ../../../.venv/bin/python -I pool.py          # -> pool.jsonl (local, not blinded)

Sources (read only):
  v1 primary eval, base and the selected adapter (both, step 5): runs/main/primary-*.raw.jsonl
  v1 extended eval, base and the same adapter:                   runs/main/extended-*.raw.jsonl
  v2 screening and smoke replies, base:                          v2/evalset/runs/{screen,smoke}.raw.jsonl
  v2 multi-turn smoke turns (agent H), base:                     v2/runs/smoke-*.turns.jsonl
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "evalset"))
sys.path.insert(0, str(HERE.parent / "multiturn"))

from turn_view import V1, view_turn  # noqa: E402

from cases import eval_cases  # noqa: E402
from extended import extended_cases  # noqa: E402
from label import label_row  # noqa: E402
from load import load_rows, to_case  # noqa: E402
from agent_env import AGENT_TOOLS  # noqa: E402
from agent_tasks import task_by_id  # noqa: E402
from dialogues import dialogue_by_id  # noqa: E402

RUNS = V1 / "runs" / "main"
V2_RUNS = HERE.parent / "evalset" / "runs"
POOL = HERE / "pool.jsonl"
V1_SOURCES = [
    ("v1_primary", "base", RUNS / "primary-base.raw.jsonl"),
    ("v1_primary", "adapter", RUNS / "primary-lora-both-000005.raw.jsonl"),
    ("v1_extended", "base", RUNS / "extended-base.raw.jsonl"),
    ("v1_extended", "adapter", RUNS / "extended-lora-both-000005.raw.jsonl"),
]
V2_SOURCES = [
    ("v2_screen", "base", V2_RUNS / "screen.raw.jsonl"),
    ("v2_smoke", "base", V2_RUNS / "smoke.raw.jsonl"),
]
MULTITURN_RUNS = sorted((HERE.parent / "runs").glob("smoke-*.turns.jsonl"))
V1_LANGUAGES = {"x_hindi": "hi", "x_chinese": "zh", "x_spanish": "es"}
CLARIFIER = re.compile(r"(^|_)ask|^Ask|clarif|prompt_user|request_details|confirm|user_input")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def _context(case) -> dict:
    return context_of(case.conversation, case.system, [tool["name"] for tool in case.tools])


def context_of(conversation: list[dict], system: str, tools: list[str]) -> dict:
    """What a rater needs to judge the reply: the request, the turn before it, the tools."""
    users = [m for m in conversation if m.get("role") == "user"]
    last = conversation[-1]
    previous = conversation[-2] if len(conversation) > 1 else None
    return {
        "last_message_role": last.get("role"),
        "last_message": str(last.get("content", ""))[:1500],
        "previous_message": None if previous is None else {
            "role": previous.get("role"),
            "content": str(previous.get("content", ""))[:600],
        },
        "user_turns": len(users),
        "has_system": bool(system),
        "tools": tools,
        "clarifiers": [name for name in tools if CLARIFIER.search(name)],
    }


def _v1_label(case, row: dict) -> dict:
    labeled = label_row(case, row)
    keep = ("outcome", "strict_stop", "short_no_call", "vague_no_call", "full_answer",
            "planned_in_reasoning", "announced_in_text", "extra_blocks")  # fmt: skip
    return {f"v1_{key}": labeled.get(key) for key in keep}


def pool_row(source: str, arm: str, case, row: dict, meta: dict) -> dict:
    view = view_turn(row["tokens"], row["stop_type"])
    return {
        "source": source,
        "arm": arm,
        "key": row["key"],
        "case": case.case_id,
        "stop_type": row["stop_type"],
        **meta,
        "context": _context(case),
        **view,
        **_v1_label(case, row),
    }


def v1_rows() -> list[dict]:
    cases = {case.case_id: case for case in [*eval_cases(), *extended_cases()]}
    rows = []
    for source, arm, path in V1_SOURCES:
        for row in read_jsonl(path):
            case = cases[row["case"]]
            meta = {"group": case.family, "language": V1_LANGUAGES.get(case.family, "en"),
                    "expect": case.expect}  # fmt: skip
            rows.append(pool_row(source, arm, case, row, meta))
    return rows


def v2_rows() -> list[dict]:
    meta_by_id = {row["id"]: row for row in load_rows()}
    rows = []
    for source, arm, path in V2_SOURCES:
        for row in read_jsonl(path):
            info = meta_by_id[row["case"]]
            case = to_case(info)
            meta = {"group": info["group"], "language": info["language"],
                    "expect": case.expect, "v2_source": info["source"]}  # fmt: skip
            rows.append(pool_row(source, arm, case, row, meta))
    return rows


def _scenario(row: dict) -> tuple[list[dict], str, list[str]]:
    """The opening conversation, system message and tool names of a multi-turn episode."""
    if row["kind"] == "agent":
        task = task_by_id(row["scenario"])
        return [{"role": "user", "content": task.request}], "coding", [t["name"] for t in AGENT_TOOLS]
    dialogue = dialogue_by_id(row["scenario"])
    tools = [tool["name"] for tool in dialogue.tools]
    return dialogue.conversation(), dialogue.system_prompt, tools


def _assistant_summary(turn: dict) -> dict:
    calls = " ".join(f"[call {call['name']}]" for call in turn.get("calls") or [])
    return {"role": "assistant", "content": f"{turn['visible']} {calls}".strip()}


def multiturn_rows() -> list[dict]:
    """One row per model turn; later turns see the reply to the turn before as the last message."""
    rows = []
    for path in MULTITURN_RUNS:
        turns = read_jsonl(path)
        by_episode = {(t["episode"], t["turn"]): t for t in turns}
        for turn in turns:
            conversation, system, tools = _scenario(turn)
            before = by_episode.get((turn["episode"], turn["turn"] - 1))
            if before is not None:
                conversation = [_assistant_summary(before), *before["reply_messages"]]
            view = view_turn(turn["tokens"], turn["stop_type"])
            rows.append({
                "source": f"v2_multiturn_{turn['kind']}", "arm": turn["arm"],
                "key": f"{path.stem}|{turn['episode']}|{turn['turn']}", "case": turn["scenario"],
                "stop_type": turn["stop_type"], "group": f"multiturn_{turn['kind']}",
                "language": "en", "expect": "either", "turn_index": turn["turn"],
                "context": context_of(conversation, system, tools), **view,
                "v1_outcome": turn["outcome"], "v1_strict_stop": turn.get("strict_stop"),
                "v1_short_no_call": turn.get("short_no_call"),
                "v1_vague_no_call": turn.get("vague_no_call"),
            })  # fmt: skip
    return rows


def main() -> None:
    rows = [*v1_rows(), *v2_rows(), *multiturn_rows()]
    POOL.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    print(f"{len(rows)} rows -> {POOL.name}")


if __name__ == "__main__":
    main()
