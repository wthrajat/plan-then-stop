"""Label main-eval replies with the frozen Inkling-judge (v2/judge/judge.py, prompt 85af3b4b9c45).

    python judge_main.py --mock                 # judge mock/ replies with judge.py's mock text
    python judge_main.py --yes --parallel 2 --follow   # keep up with the sampler until it is done
    python judge_main.py --yes --parallel 8     # one pass over everything not judged yet

judge.py is imported, never edited: the prompt, the message builder, the sampling call
(temperature 0, seed 0, one sample, effort 0.5, 3,000 tokens) and the answer parser are its
own. Only the driver differs: judge.py's main() writes to v2/judge/ledger.json and stops at a
600-call development cap, so this driver keeps its own ledger and gate.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import time
from pathlib import Path

import common as cm
from budget import Usage

FROZEN_PROMPT_HASH = "85af3b4b9c45"
FROZEN_JUDGE_SHA256 = "1ef6f9e2f4466448fe36557e0fa2cd47a639d75f315f2eec7962e431ad5e2dfc"
FLUSH_EVERY = 200
FOLLOW_SLEEP_SECONDS = 60
MAX_ERROR_SHARE = 0.05


def verify_frozen() -> None:
    import judge

    source = (cm.V2 / "judge" / "judge.py").read_bytes()
    if hashlib.sha256(source).hexdigest() != FROZEN_JUDGE_SHA256:
        raise SystemExit("judge.py does not match FROZEN.sha256; refusing to judge")
    if judge.prompt_hash() != FROZEN_PROMPT_HASH:
        raise SystemExit(f"judge prompt hash {judge.prompt_hash()} != {FROZEN_PROMPT_HASH}")


def item_of(row: dict, case) -> dict:
    """A judge item for one reply: the decoded turn plus the case context (pool.context_of)."""
    from pool import context_of
    from turn_view import view_turn

    view = view_turn(row["tokens"], row["stop_type"])
    tools = [tool["name"] for tool in case.tools]
    return {"id": row["key"], "arm": row["arm"], "case": row["case"],
            "context": context_of(case.conversation, case.system, tools), **view}  # fmt: skip


def pending_items(cases: dict, mock: bool, seen: set[str] | None = None) -> list[dict]:
    """Rows that need the judge and have no judge row yet. ``seen`` skips keys handled earlier
    in this session (structural ones, or already queued), so follow mode decodes each once."""
    from judge import needs_judge

    seen = set() if seen is None else seen
    done = {row["id"] for row in cm.read_jsonl(cm.judge_path(mock))}
    items = []
    for arm in cm.ALL_ARMS:
        for row in cm.read_jsonl(cm.raw_path(arm, mock)):
            if row["key"] in done or row["key"] in seen:
                continue
            seen.add(row["key"])
            item = item_of(row, cases[row["case"]])
            if needs_judge(item):
                items.append(item)
    return items


class Judge:
    def __init__(self, parallel: int, mock: bool) -> None:
        import judge

        self.judge = judge
        self.mock = mock
        self.gate = asyncio.Semaphore(parallel)
        self.client = None if mock else judge._client()
        self.usage, self.recorded, self.sent, self.unrecorded = Usage(), Usage(), 0, 0
        self.errors = 0

    async def one(self, item: dict, tokenizer) -> None:
        tokens = self.judge.prompt_tokens(item)
        async with self.gate:
            if self.mock:
                text, stop, sampled = self.judge._mock_text(item), "stop", 0
            else:
                out_tokens, stop = await self.judge._sample(self.client, tokens)
                text, sampled = tokenizer.decode(out_tokens), len(out_tokens)
        category, plan = self.judge.parse_answer(text)
        row = {"id": item["id"], "arm": item["arm"], "case": item["case"],
               "judge_category": category, "judge_tool_plan": plan, "stop": stop, "raw": text,
               "prompt_hash": self.judge.prompt_hash(),
               "at": time.strftime("%Y-%m-%d %H:%M:%S")}  # fmt: skip
        cm.append_jsonl(cm.judge_path(self.mock), [row])
        self.usage += Usage(prefill=len(tokens), sampled=sampled)
        self.sent += 1
        self.unrecorded += 1
        if self.unrecorded >= FLUSH_EVERY:
            self.flush()

    async def safe_one(self, item: dict, tokenizer) -> None:
        try:
            await self.one(item, tokenizer)
        except Exception as error:  # noqa: BLE001 - logged; a rerun retries it
            self.errors += 1
            path = cm.HERE / ("mock" if self.mock else "") / "judge_errors.jsonl"
            cm.append_jsonl(path, [{"id": item["id"], "error": repr(error),
                                    "at": time.strftime("%Y-%m-%d %H:%M:%S")}])  # fmt: skip

    def flush(self) -> None:
        delta = Usage(self.usage.prefill - self.recorded.prefill,
                      self.usage.sampled - self.recorded.sampled)  # fmt: skip
        cm.record_usage(f"main judge prompt {FROZEN_PROMPT_HASH}", delta, self.unrecorded, self.mock)
        self.recorded, self.unrecorded = self.usage, 0

    async def run(self, items: list[dict]) -> None:
        from render import load_renderer

        _renderer, tokenizer = load_renderer()
        await asyncio.gather(*(self.safe_one(item, tokenizer) for item in items))
        if items and self.errors > MAX_ERROR_SHARE * max(self.sent + self.errors, 1):
            raise SystemExit(f"judge failing at scale: {self.errors} errors, {self.sent} judged")


def sampling_done(mock: bool) -> bool:
    return (cm.out_dir(mock) / "SAMPLING_DONE").exists()


async def follow(judge: Judge, cases: dict, mock: bool) -> None:
    import progress

    last_progress = time.time()
    seen: set[str] = set()
    while True:
        finished = sampling_done(mock)
        items = pending_items(cases, mock, seen)
        print(f"{time.strftime('%H:%M:%S')} judging {len(items)} items")
        await judge.run(items)
        if time.time() - last_progress > 30 * 60:
            progress.write(mock, note=f"judge: {judge.sent} calls this session")
            last_progress = time.time()
        if finished and not items:
            return
        if not items:
            await asyncio.sleep(FOLLOW_SLEEP_SECONDS)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--yes", action="store_true")
    parser.add_argument("--follow", action="store_true")
    parser.add_argument("--parallel", type=int, default=4)
    args = parser.parse_args()
    if args.parallel > cm.MAX_PARALLEL:
        raise SystemExit(f"at most {cm.MAX_PARALLEL} concurrent requests")
    if not (args.yes or args.mock):
        raise SystemExit("pass --yes to judge on the free id, or --mock")
    verify_frozen()
    cases = cm.all_cases()
    judge = Judge(args.parallel, args.mock)
    if args.follow:
        asyncio.run(follow(judge, cases, args.mock))
    else:
        asyncio.run(judge.run(pending_items(cases, args.mock)))
    judge.flush()
    import progress

    progress.write(args.mock, note=f"judge: {judge.sent} calls this session")
    print(f"judged {judge.sent}, errors {judge.errors}")


if __name__ == "__main__":
    main()
