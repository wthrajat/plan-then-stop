"""Label every model turn of the final multi-turn runs (PREREG §5).

    python label_final.py --kind dialogue --yes
    python label_final.py --kind agent --mock --out-dir /tmp/x     # contacts nothing

Per turn:
- primary: the frozen Inkling-judge (v2/judge/judge.py, prompt 85af3b4b9c45). Turns with a call
  or cut by the cap are labelled from structure; an unparseable judge reply falls back to
  label_v2 v1.1;
- label_v2 v1.1 (deterministic);
- v1's label (``outcome`` from the turn row) for comparison.

The judge's item is built the way v2/judge/pool.py built the multi-turn smoke items it was
validated on. Output: ``<kind>.labels.jsonl``, one row per turn, resumable.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
V2 = HERE.parents[1]
JUDGE_DIR = V2 / "judge"
sys.path.insert(0, str(JUDGE_DIR))

import judge  # noqa: E402
from label_v2 import label_item  # noqa: E402
from pool import _assistant_summary, _scenario, context_of, read_jsonl  # noqa: E402
from turn_view import view_turn  # noqa: E402

from budget import FREE_MODEL, Ledger, Usage  # noqa: E402

PROMPT_HASH = "85af3b4b9c45"
FROZEN = {"judge.py": "1ef6f9e2f4466448fe36557e0fa2cd47a639d75f315f2eec7962e431ad5e2dfc",
          "label_v2.py": "ffa20dace88b9d4164770db655b79b4040828de9e0f65d3417a5d4550e90c9b6"}  # fmt: skip
PARALLEL = 4


def check_frozen() -> None:
    for name, expected in FROZEN.items():
        actual = hashlib.sha256((JUDGE_DIR / name).read_bytes()).hexdigest()
        if actual != expected:
            raise SystemExit(f"{name} hash {actual[:12]} is not the frozen {expected[:12]}")
    if judge.prompt_hash() != PROMPT_HASH:
        raise SystemExit(f"judge prompt hash {judge.prompt_hash()} is not {PROMPT_HASH}")


def turn_item(turn: dict, before: dict | None) -> dict:
    conversation, system, tools = _scenario(turn)
    if before is not None:
        conversation = [_assistant_summary(before), *before["reply_messages"]]
    view = view_turn(turn["tokens"], turn["stop_type"])
    return {
        "id": f"{turn['episode']}|{turn['turn']}",
        "episode": turn["episode"], "kind": turn["kind"], "scenario": turn["scenario"],
        "arm": turn["arm"], "sample": turn["sample"], "turn": turn["turn"],
        "context": context_of(conversation, system, tools), **view,
        "v1_outcome": turn["outcome"],
    }  # fmt: skip


def label_row(item: dict) -> dict:
    v2 = label_item(item)
    return {
        "id": item["id"], "episode": item["episode"], "kind": item["kind"],
        "scenario": item["scenario"], "arm": item["arm"], "sample": item["sample"],
        "turn": item["turn"], "shape": item["shape"], "visible": item["visible"][:400],
        "label_v2": v2["category"], "label_v2_tool_plan": v2["tool_plan"],
        "v1_outcome": item["v1_outcome"],
    }  # fmt: skip


def interleaved(items: list[dict]) -> list[dict]:
    """Round-robin over arms so the judge sees the arms in the same hour."""
    by_arm: dict[str, list[dict]] = {}
    for item in items:
        by_arm.setdefault(item["arm"], []).append(item)
    queues = list(by_arm.values())
    order = []
    for index in range(max((len(q) for q in queues), default=0)):
        order.extend(queue[index] for queue in queues if index < len(queue))
    return order


async def judge_all(items: list[dict], out: Path, client, tally: dict) -> None:
    _renderer, tokenizer = judge.load_renderer()
    gate = asyncio.Semaphore(PARALLEL)

    async def one(item: dict) -> None:
        row = label_row(item)
        structural = judge.structural(item["shape"], item["calls"])
        if structural is not None:
            row.update(judge_category=structural, judge_source="structure")
        else:
            tokens = judge.prompt_tokens(item)
            async with gate:
                if client is None:
                    text, stop, sampled = judge._mock_text(item), "stop", 0
                else:
                    out_tokens, stop = await judge._sample(client, tokens)
                    text, sampled = tokenizer.decode(out_tokens), len(out_tokens)
            category, plan = judge.parse_answer(text)
            source = "judge" if category else "fallback_label_v2"
            row.update(judge_category=category or row["label_v2"], judge_source=source,
                       judge_tool_plan=plan, judge_raw=text, judge_stop=stop,
                       prompt_hash=judge.prompt_hash())  # fmt: skip
            tally["usage"] += Usage(prefill=len(tokens), sampled=sampled)
            tally["sent"] += 1
        row["at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        with out.open("a") as file:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")

    await asyncio.gather(*(one(item) for item in items))


def build_items(turns_path: Path, done: set[str]) -> list[dict]:
    turns = read_jsonl(turns_path)
    by_key = {(t["episode"], t["turn"]): t for t in turns}
    items = []
    for turn in turns:
        if f"{turn['episode']}|{turn['turn']}" in done:
            continue
        items.append(turn_item(turn, by_key.get((turn["episode"], turn["turn"] - 1))))
    return interleaved(items)


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--kind", choices=("dialogue", "agent"), required=True)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--yes", action="store_true")
    parser.add_argument("--out-dir", default=str(HERE))
    args = parser.parse_args(argv)
    check_frozen()
    out_dir = Path(args.out_dir)
    out = out_dir / f"{args.kind}.labels.jsonl"
    done = {row["id"] for row in read_jsonl(out)} if out.exists() else set()
    items = build_items(out_dir / f"{args.kind}.turns.jsonl", done)
    to_judge = sum(judge.needs_judge(item) for item in items)
    print(f"{len(items)} turns to label, {to_judge} need the judge ({len(done)} done)", flush=True)
    if not items or not (args.yes or args.mock):
        return
    client = None if args.mock else judge._client()
    tally = {"usage": Usage(), "sent": 0}
    try:
        asyncio.run(judge_all(items, out, client, tally))
    finally:
        if not args.mock:
            ledger = Ledger(out_dir / "ledger.json")
            step = f"final-multiturn-judge-{args.kind} prompt {PROMPT_HASH}"
            ledger.record(step, FREE_MODEL, tally["usage"])
            ledger.entries[-1]["calls"] = tally["sent"]
            ledger.path.write_text(json.dumps(ledger.entries, indent=1))
        print(f"judged {tally['sent']}")


if __name__ == "__main__":
    main(sys.argv[1:])
