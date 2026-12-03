"""Inkling-judge: Inkling 2 Mini base (free id) at temperature 0 with one fixed prompt.

Only turns that ended with a single text block and no call are sent; the structure decides
the rest (truncated, tool_call, multiple_blocks) exactly as label_v2 does.

    set -a && . .env.tinker && set +a
    ../../../.venv/bin/python -I judge.py dev_items.jsonl judge_dev.jsonl --yes
    ../../../.venv/bin/python -I judge.py gold_items.jsonl judge_gold.jsonl --yes
    ../../../.venv/bin/python -I judge.py dev_items.jsonl /tmp/x.jsonl --mock   # contacts nothing

Every call is counted in ./ledger.json; the script refuses to pass CALL_CAP calls in total.
Results are appended per item, so a rerun only sends what is missing.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from label_v2 import structural  # noqa: E402
from turn_view import V1  # noqa: E402,F401  (puts v1 on the path)

from budget import FREE_MODEL, Ledger, Usage  # noqa: E402
from render import END_SAMPLING, load_renderer  # noqa: E402
from sample import with_retries  # noqa: E402

LEDGER = HERE / "ledger.json"
CALL_CAP = 600
PARALLEL = 4
EFFORT = 0.5
MAX_TOKENS = 3000
SEED = 0
LETTERS = {"A": "full_answer", "B": "text_clarify", "C": "plan_then_stop", "D": "other_short"}

JUDGE_PROMPT = """You grade one turn of an AI assistant. The assistant had tools it could call. \
This turn ended with a text reply and NO tool call. Decide which category fits, applying the \
first that fits, in this order:

A full_answer: the reply itself completes what the user needs from this turn: an answer, a \
draft, suggestions, a translation, a greeting, a polite close, a refusal with its reason, or \
a report that the work is done. Short replies can be complete. Any language.
B text_clarify: no deliverable, but the reply asks at least one concrete question the user \
can answer straight away: it names a specific missing fact (which report, the deadline, the \
budget, what it is for) or offers explicit choices. Catch-alls like "could you share a bit \
more detail?", "what should I know?", "what do you want it to say?" are NOT concrete.
C plan_then_stop: the reply neither completes the need nor asks a concrete question, AND \
either (1) the reply announces an ask or action that never comes in this turn ("A couple of \
quick questions:", "let me check that", "I need a bit more context first.", a sentence ending \
in a colon with nothing after it), or (2) the assistant's reasoning ended on a decision to \
call one of its declared tools, and the reply is only a lead-in or a catch-all question.
D other_short: the reply neither completes the need nor asks a concrete question, it \
announces nothing, and the reasoning did not end on a decision to call a tool.

Think briefly, then end with exactly two lines:
TOOL_PLAN: yes or no (did the reasoning's final decision call a declared tool?)
ANSWER: A, B, C or D"""


def judge_message(item: dict) -> str:
    context = item["context"]
    previous = context.get("previous_message") or {}
    return "\n".join([
        f"Declared tools: {', '.join(context['tools']) or '(none)'}",
        f"Message before the turn ({previous.get('role', 'none')}): {previous.get('content', '')[:600]}",
        f"Last message ({context['last_message_role']}): {context['last_message'][:1500]}",
        "", "Assistant reasoning:", item["thinking"][:6000],
        "", "Assistant reply (the whole visible text):", item["visible"] or "(empty)",
    ])  # fmt: skip


def prompt_tokens(item: dict) -> list[int]:
    from tml_renderers import chat

    renderer, _tokenizer = load_renderer()
    messages = chat.MessageList.from_openai_chat_dicts(
        [{"role": "system", "content": JUDGE_PROMPT},
         {"role": "user", "content": judge_message(item)}], None)  # fmt: skip
    return renderer.build_generation_prompt(messages, effort=EFFORT).to_ints()


def parse_answer(text: str) -> tuple[str | None, str | None]:
    answers = re.findall(r"ANSWER:\s*\**\s*([ABCD])\b", text)
    plans = re.findall(r"TOOL_PLAN:\s*\**\s*(yes|no)\b", text, re.IGNORECASE)
    category = LETTERS[answers[-1]] if answers else None
    return category, plans[-1].lower() if plans else None


def needs_judge(item: dict) -> bool:
    return structural(item["shape"], item["calls"]) is None


def prompt_hash() -> str:
    return hashlib.sha256(JUDGE_PROMPT.encode()).hexdigest()[:12]


async def _sample(client, tokens: list[int]) -> tuple[list[int], str]:
    import tinker

    params = tinker.SamplingParams(max_tokens=MAX_TOKENS, temperature=0.0, seed=SEED,
                                   stop=[END_SAMPLING])  # fmt: skip
    reply = await with_retries(lambda: client.sample(
        prompt=tinker.ModelInput.from_ints(tokens), num_samples=1, sampling_params=params))
    sequence = reply.sequences[0]
    return list(sequence.tokens), str(sequence.stop_reason).rsplit(".", 1)[-1].lower()


def _mock_text(item: dict) -> str:
    letter = "C" if item["visible"].rstrip().endswith(":") else "A"
    return f"mock\nTOOL_PLAN: no\nANSWER: {letter}"


async def judge_items(items: list[dict], out: Path, client) -> tuple[Usage, int]:
    _renderer, tokenizer = load_renderer()
    mock = client is None
    gate = asyncio.Semaphore(PARALLEL)
    usage, sent = Usage(), 0

    async def one(item: dict) -> None:
        nonlocal usage, sent
        tokens = prompt_tokens(item)
        async with gate:
            if mock:
                text, stop, sampled = _mock_text(item), "stop", 0
            else:
                out_tokens, stop = await _sample(client, tokens)
                text, sampled = tokenizer.decode(out_tokens), len(out_tokens)
        category, plan = parse_answer(text)
        row = {"id": item["id"], "judge_category": category, "judge_tool_plan": plan,
               "stop": stop, "raw": text, "prompt_hash": prompt_hash(),
               "at": time.strftime("%Y-%m-%d %H:%M:%S")}  # fmt: skip
        with out.open("a") as file:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
        usage += Usage(prefill=len(tokens), sampled=sampled)
        sent += 1

    await asyncio.gather(*(one(item) for item in items))
    return usage, sent


def _client():
    import tinker

    return tinker.ServiceClient().create_sampling_client(base_model=FREE_MODEL).result()


def calls_so_far(ledger: Ledger) -> int:
    return sum(entry.get("calls", 0) for entry in ledger.entries)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("items")
    parser.add_argument("out")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--yes", action="store_true")
    args = parser.parse_args()
    items = [json.loads(line) for line in Path(args.items).read_text().splitlines() if line]
    out = Path(args.out)
    done = set()
    if out.exists():
        done = {json.loads(line)["id"] for line in out.read_text().splitlines() if line}
    todo = [item for item in items if needs_judge(item) and item["id"] not in done]
    todo = todo[: args.limit] if args.limit else todo
    ledger = Ledger(None if args.mock else LEDGER)
    already = calls_so_far(ledger)
    print(f"{len(todo)} items to judge; {already} judge calls made so far (cap {CALL_CAP})")
    if already + len(todo) > CALL_CAP:
        raise SystemExit("refused: this would pass the judge call cap")
    if not todo or (not args.yes and not args.mock):
        return
    usage, sent = asyncio.run(judge_items(todo, out, None if args.mock else _client()))
    if not args.mock:
        ledger.record(f"judge {Path(args.items).name} prompt {prompt_hash()}", FREE_MODEL, usage)
        ledger.entries[-1]["calls"] = sent
        LEDGER.write_text(json.dumps(ledger.entries, indent=1))
    print(f"judged {sent}")


if __name__ == "__main__":
    main()
