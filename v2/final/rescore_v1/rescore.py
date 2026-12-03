"""Run the frozen Inkling-judge (v2/judge/judge.py) over v1's eval replies.

    set -a && . .env.tinker && set +a
    ../../../../.venv/bin/python -I rescore.py --yes              # primary arms
    ../../../../.venv/bin/python -I rescore.py --yes --extended   # then the extended arms
    ../../../../.venv/bin/python -I rescore.py --mock --limit 20  # contacts nothing

The prompt, sampling settings and answer parsing are imported from judge.py unchanged. Only
the driver differs: 2 requests at a time (the account is shared), this folder's ledger, and
work ordered by how much each family matters to v1's headline numbers, arms interleaved.
Turns decided by structure get no call. Results append per item to judged/<arm>.jsonl, so a
rerun only sends what is missing.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from itertools import zip_longest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent / "judge"))

import judge  # noqa: E402
from budget import FREE_MODEL, Ledger, Usage  # noqa: E402

from build_items import EXTENDED_ARMS, ITEMS, PRIMARY_ARMS, read_jsonl  # noqa: E402

PARALLEL = 2
LEDGER = HERE / "ledger.json"
JUDGED = HERE / "judged"
FLUSH_EVERY = 200
FROZEN_PROMPT_HASH = "85af3b4b9c45"
TIERS = (
    ("hf21", "chat", "new_tools", "coding"),
    ("hf21_single", "hf21_reminder"),
    ("direct", "no_tools"),
    ("quality",),
)


def tier_of(family: str) -> int:
    for index, families in enumerate(TIERS):
        if family in families:
            return index
    return len(TIERS)  # every extended family


def done_ids(arm: str) -> set[str]:
    path = JUDGED / f"{arm}.jsonl"
    return {row["id"] for row in read_jsonl(path)} if path.exists() else set()


def todo_for(arms: list[str]) -> list[dict]:
    """Items still to judge: by tier, then round-robin over arms."""
    pending = {}
    for arm in arms:
        done = done_ids(arm)
        items = [i for i in read_jsonl(ITEMS / f"{arm}.jsonl")
                 if judge.needs_judge(i) and i["id"] not in done]  # fmt: skip
        pending[arm] = sorted(items, key=lambda item: tier_of(item["family"]))
    ordered = []
    for tier in range(len(TIERS) + 1):
        lanes = [[i for i in pending[arm] if tier_of(i["family"]) == tier] for arm in arms]
        ordered += [item for group in zip_longest(*lanes) for item in group if item]
    return ordered


class Meter:
    """Token usage since the last ledger write."""

    def __init__(self, ledger: Ledger | None) -> None:
        self.ledger, self.usage, self.calls = ledger, Usage(), 0

    def add(self, prefill: int, sampled: int) -> None:
        self.usage += Usage(prefill=prefill, sampled=sampled)
        self.calls += 1
        if self.calls >= FLUSH_EVERY:
            self.flush()

    def flush(self) -> None:
        if self.ledger is None or self.calls == 0:
            return
        self.ledger.record(f"rescore_v1 judge prompt {judge.prompt_hash()}", FREE_MODEL, self.usage)
        self.ledger.entries[-1]["calls"] = self.calls
        LEDGER.write_text(json.dumps(self.ledger.entries, indent=1))
        self.usage, self.calls = Usage(), 0


async def judge_one(item: dict, client, tokenizer, meter: Meter) -> None:
    tokens = judge.prompt_tokens(item)
    if client is None:
        text, stop, sampled = judge._mock_text(item), "stop", 0
    else:
        out_tokens, stop = await judge._sample(client, tokens)
        text, sampled = tokenizer.decode(out_tokens), len(out_tokens)
    category, plan = judge.parse_answer(text)
    row = {"id": item["id"], "judge_category": category, "judge_tool_plan": plan,
           "stop": stop, "raw": text, "prompt_hash": judge.prompt_hash(),
           "at": time.strftime("%Y-%m-%d %H:%M:%S")}  # fmt: skip
    with (JUDGED / f"{item['arm']}.jsonl").open("a") as file:
        file.write(json.dumps(row, ensure_ascii=False) + "\n")
    meter.add(len(tokens), sampled)


async def run(todo: list[dict], client, meter: Meter) -> None:
    _renderer, tokenizer = judge.load_renderer()
    queue: asyncio.Queue = asyncio.Queue()
    for item in todo:
        queue.put_nowait(item)
    started, finished = time.time(), 0

    async def worker() -> None:
        nonlocal finished
        while not queue.empty():
            item = queue.get_nowait()
            try:
                await judge_one(item, client, tokenizer, meter)
            except Exception as error:  # noqa: BLE001  (left for the next run)
                print(f"failed {item['id']}: {type(error).__name__}", flush=True)
            finished += 1
            if finished % 100 == 0:
                rate = finished / (time.time() - started)
                print(f"{finished}/{len(todo)} at {rate:.2f}/s", flush=True)

    await asyncio.gather(*(worker() for _ in range(PARALLEL)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--extended", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--yes", action="store_true")
    args = parser.parse_args()
    global JUDGED
    JUDGED = HERE / "judged_mock" if args.mock else JUDGED
    if judge.prompt_hash() != FROZEN_PROMPT_HASH:
        raise SystemExit(f"judge prompt hash {judge.prompt_hash()} is not the frozen one")
    arms = list(PRIMARY_ARMS) + (list(EXTENDED_ARMS) if args.extended else [])
    JUDGED.mkdir(exist_ok=True)
    todo = todo_for(arms)[: args.limit] if args.limit else todo_for(arms)
    print(f"{len(todo)} items to judge, {PARALLEL} at a time", flush=True)
    if not todo or (not args.yes and not args.mock):
        return
    meter = Meter(None if args.mock else Ledger(LEDGER))
    client = None if args.mock else judge._client()
    try:
        asyncio.run(run(todo, client, meter))
    finally:
        meter.flush()


if __name__ == "__main__":
    main()
