"""What the model would write next at each point where a turn can change direction.

A turn has two kinds of decision. After a block's ``<|end_message|>`` the model either ends the
turn or opens another block. After ``<|message_model|>`` it picks the kind of block: thinking,
text, or a tool call, which starts with the tool's name. One prefill of a sampled turn returns
the top tokens at every one of those positions, so a turn costs one request.

Four points are read from each finished turn:

- fork:       the block opener right after the first thinking block. Text or call?
- after_text: the token after the text block that follows the thinking, when there is one.
              End the turn or open another block? A turn that stops there and a turn that goes
              on to call both pass through this point.
- final:      the token after the last block. End the turn or open another block?
- forced:     the block opener if ``<|message_model|>`` is put where the turn ended.
"""

from __future__ import annotations

import asyncio
import math
import statistics
from typing import Any

from budget import Usage
from cases import Case
from render import (
    CONTENT_TEXT,
    CONTENT_THINKING,
    END_MESSAGE,
    END_SAMPLING,
    MESSAGE_MODEL,
    call_header_for,
    decision_prefix,
    prompt_tokens,
)
from sample import with_retries

TOP_K = 10
COLUMNS = {
    "fork": ("call", "text"),
    "after_text": ("end", "open"),
    "final": ("end", "open"),
    "forced": ("call", "text", "thinking"),
}
POINTS = ("fork", "after_text", "final", "forced")
Top = dict[int, float]


def thinking_end(turn: list[int]) -> int | None:
    """Index of the ``<|end_message|>`` that closes a turn's opening thinking block."""
    if turn[:2] != [MESSAGE_MODEL, CONTENT_THINKING] or END_MESSAGE not in turn:
        return None
    return turn.index(END_MESSAGE)


def fork_prefix(turn: list[int]) -> list[int] | None:
    """The opening thinking block and the ``<|message_model|>`` that opens the next block."""
    end = thinking_end(turn)
    if end is None or turn[end + 1 : end + 2] != [MESSAGE_MODEL]:
        return None
    return turn[: end + 2]


def text_end(turn: list[int]) -> int | None:
    """Index of the ``<|end_message|>`` closing the text block that follows the thinking."""
    prefix = fork_prefix(turn)
    if prefix is None or turn[len(prefix) : len(prefix) + 1] != [CONTENT_TEXT]:
        return None
    if END_MESSAGE not in turn[len(prefix) :]:
        return None
    return turn.index(END_MESSAGE, len(prefix))


def fork_items(cases: list[Case], rows: list[dict]) -> dict[str, list[int]]:
    """Prompt, finished turn, and a forced block opener in place of the end-of-turn token."""
    prompts = {case.case_id: prompt_tokens(case) for case in cases}
    items = {}
    for row in rows:
        prefix = decision_prefix(row["turn"])
        if prefix is not None and fork_prefix(row["turn"]) is not None:
            items[row["key"]] = [*prompts[row["case"]], *prefix, MESSAGE_MODEL]
    return items


def fork_usage(items: dict[str, list[int]]) -> Usage:
    return Usage(prefill=sum(len(tokens) for tokens in items.values()), sampled=len(items))


def _as_probabilities(top: list[tuple[int, float]] | None) -> Top:
    return {int(token): math.exp(logprob) for token, logprob in top or []}


async def _top_tokens(client: Any, tokens: list[int], turn_length: int, gate: asyncio.Semaphore):
    import tinker

    params = tinker.SamplingParams(max_tokens=1, temperature=1.0)
    async with gate:
        reply = await with_retries(
            lambda: client.sample(
                prompt=tinker.ModelInput.from_ints(tokens),
                num_samples=1,
                sampling_params=params,
                include_prompt_logprobs=True,
                topk_prompt_logprobs=TOP_K,
                topk_sample_logprobs=TOP_K,
                prompt_logprobs_last_n=turn_length,
            )
        )
    return reply.topk_prompt_logprobs, reply.sequences[0].topk_logprobs[0]


async def _read_points(client: Any, tokens: list[int], turn: list[int], gate: Any) -> dict:
    """The top tokens at each of the POINTS of one turn."""
    prompt_length = len(tokens) - len(turn)
    in_prompt, after_prompt = await _top_tokens(client, tokens, len(turn), gate)
    fork_index = prompt_length + len(fork_prefix(turn) or [])
    after_text = text_end(turn)
    return {
        "fork": _as_probabilities(in_prompt[fork_index]),
        "after_text": (
            None if after_text is None else _as_probabilities(in_prompt[prompt_length + after_text + 1])
        ),
        "final": _as_probabilities(in_prompt[len(tokens) - 1]),
        "forced": _as_probabilities(after_prompt),
    }


async def _read_all(client: Any, items: dict, turns: dict, parallel: int) -> dict[str, dict]:
    gate = asyncio.Semaphore(parallel)
    points = await asyncio.gather(
        *(_read_points(client, tokens, turns[key], gate) for key, tokens in items.items()),
        return_exceptions=True,
    )
    failed = sum(isinstance(point, BaseException) for point in points)
    if failed:
        print(f"  {failed} fork reads failed and are left for a rerun")
    return {key: point for key, point in zip(items, points) if isinstance(point, dict)}


def read_forks(
    client: Any, items: dict[str, list[int]], rows: list[dict], parallel: int = 4
) -> dict[str, dict]:
    """Top tokens at the three points of every item, as {key: {point: {token: probability}}}."""
    turns = {row["key"]: row["turn"] for row in rows if row["key"] in items}
    return asyncio.run(_read_all(client, items, turns, parallel))


def _first_name_tokens(case: Case) -> set[int]:
    return {call_header_for(tool["name"])[1] for tool in case.tools}


def shares(case: Case, top: dict | None) -> dict[str, float] | None:
    """Probability of each way to go on at one point. ``call`` is a declared tool's first token."""
    if top is None:
        return None
    top = {int(token): probability for token, probability in top.items()}
    call = sum(top.get(token, 0.0) for token in _first_name_tokens(case))
    return {
        "call": call,
        "text": top.get(CONTENT_TEXT, 0.0),
        "thinking": top.get(CONTENT_THINKING, 0.0),
        "end": top.get(END_SAMPLING, 0.0),
        "open": top.get(MESSAGE_MODEL, 0.0),
    }


def print_forks(title: str, cases: list[Case], groups: dict[str, list[str]], forks: dict) -> None:
    """Median share of each continuation at each point, by how the turn ended."""
    case_of = {case.case_id: case for case in cases}
    print(f"\n{title}: median probability at each point (turns above 0.5 / turns)")
    for group, keys in groups.items():
        known = [key for key in keys if key in forks]
        if not known:
            continue
        print(f"  {group} (n={len(known)})")
        for point, names in COLUMNS.items():
            read = [shares(case_of[key.split("|")[0]], forks[key][point]) for key in known]
            read = [share for share in read if share is not None]
            cells = [_cell(name, [share[name] for share in read]) for name in names if read]
            print(f"    {point:<10} " + "   ".join(cells))


def _cell(name: str, values: list[float]) -> str:
    above = sum(value > 0.5 for value in values)
    return f"{name} {statistics.median(values):.2f} ({above}/{len(values)})"
