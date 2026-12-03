"""Cheap looks at the decision points of a finished turn.

- continuation: put ``<|message_model|>`` where the model wrote its end-of-turn token and let it
  go on. This is what an engine-side "reject the end-of-turn once" rule would produce, and it is
  where the chosen side of a call_after_plan pair comes from.
- forced call: put a call header right after the turn's thinking, in place of the text block
  the model opened, and let it write the arguments. A call_after_thinking pair is kept only if
  the model completes a valid call this way.
- end-of-turn probability: the probability the model gave its end-of-turn token at that point,
  read from one prefill with no sampling.
"""

from __future__ import annotations

import asyncio
import math
from pathlib import Path
from typing import Any

from budget import Usage
from cases import Case
from label import label_row
from fork import fork_prefix
from render import (
    MESSAGE_MODEL,
    call_header_for,
    decision_prefix,
    opens_with_call,
    prompt_tokens,
)
from sample import Request, read_rows

CONTINUATION_MAX_TOKENS = 1200  # an ask_user call with three questions runs to 400-700 tokens


def continuation_requests(cases: list[Case], stops: list[dict], samples: int) -> list[Request]:
    """One request per stopped turn: the prompt, the turn so far, and a forced new block."""
    prompts = {case.case_id: prompt_tokens(case) for case in cases}
    requests = []
    for row in stops:
        prefix = decision_prefix(row["turn"])
        if prefix is None:
            continue
        prompt = [*prompts[row["case"]], *prefix, MESSAGE_MODEL]
        meta = {"case": row["case"], "source": row["key"]}
        key = f"continue|{row['key']}"
        requests.append(Request(key, prompt, samples, CONTINUATION_MAX_TOKENS, meta))
    return requests


def continued_turns(cases: list[Case], stops: list[dict], continuation_path: Path) -> list[dict]:
    """Label each stopped turn as it reads once its sampled continuation is attached."""
    by_id = {case.case_id: case for case in cases}
    prefixes = {row["key"]: decision_prefix(row["turn"]) for row in stops}
    labeled = []
    for row in read_rows(continuation_path):
        prefix = prefixes.get(row["source"])
        if prefix is None:
            continue
        whole = {**row, "tokens": [*prefix, MESSAGE_MODEL, *row["tokens"]]}
        scored = label_row(by_id[row["case"]], whole)
        valid = scored["outcome"] == "tool_call" and opens_with_call(row["tokens"])
        labeled.append({**scored, "source": row["source"], "valid_call": valid})
    return labeled


def _forced_prefix(case: Case, turn: list[int]) -> list[int] | None:
    """The turn's thinking, then the header of a call to the case's first tool."""
    prefix = fork_prefix(turn)
    if prefix is None:
        return None
    return [*prefix, *call_header_for(case.tools[0]["name"])[1:]]


def forced_call_requests(cases: list[Case], stops: list[dict], samples: int) -> list[Request]:
    """One request per stopped turn: the prompt, its thinking, and a forced call header."""
    by_id = {case.case_id: case for case in cases}
    prompts = {case.case_id: prompt_tokens(case) for case in cases}
    requests = []
    for row in stops:
        prefix = _forced_prefix(by_id[row["case"]], row["turn"])
        if prefix is None:
            continue
        meta = {"case": row["case"], "source": row["key"]}
        prompt = [*prompts[row["case"]], *prefix]
        requests.append(
            Request(f"forced|{row['key']}", prompt, samples, CONTINUATION_MAX_TOKENS, meta)
        )
    return requests


def forced_turns(cases: list[Case], stops: list[dict], forced_path: Path) -> list[dict]:
    """Label each stopped turn as it reads with a call in place of its text block."""
    by_id = {case.case_id: case for case in cases}
    turns = {row["key"]: row["turn"] for row in stops}
    labeled = []
    for row in read_rows(forced_path):
        if row["source"] not in turns:
            continue
        case = by_id[row["case"]]
        prefix = _forced_prefix(case, turns[row["source"]])
        scored = label_row(case, {**row, "tokens": [*(prefix or []), *row["tokens"]]})
        valid = scored["outcome"] == "tool_call" and scored["ended"]
        labeled.append({**scored, "source": row["source"], "valid_call": valid})
    return labeled


def rescue_counts(continued: list[dict]) -> tuple[int, int]:
    """How many stopped turns reach a valid call in their first forced continuation."""
    first: dict[str, bool] = {}
    for row in continued:
        first.setdefault(row["source"], row["valid_call"])
    return sum(first.values()), len(first)


async def _end_of_turn_probability(
    client: Any, tokens: list[int], gate: asyncio.Semaphore
) -> float:
    import tinker

    async with gate:
        logprobs = await client.compute_logprobs(
            tinker.ModelInput.from_ints(tokens), prompt_logprobs_last_n=1
        )
    return math.exp(logprobs[-1])


async def _probabilities(
    client: Any, items: dict[str, list[int]], parallel: int
) -> dict[str, float]:
    gate = asyncio.Semaphore(parallel)
    values = await asyncio.gather(
        *(_end_of_turn_probability(client, tokens, gate) for tokens in items.values())
    )
    return dict(zip(items, values))


def probe_items(cases: list[Case], rows: list[dict]) -> dict[str, list[int]]:
    """Prompt plus finished turn for every row; the last token is the end-of-turn token."""
    prompts = {case.case_id: prompt_tokens(case) for case in cases}
    return {
        row["key"]: [*prompts[row["case"]], *row["turn"]]
        for row in rows
        if decision_prefix(row["turn"]) is not None
    }


def probe_usage(items: dict[str, list[int]]) -> Usage:
    return Usage(prefill=sum(len(tokens) for tokens in items.values()))


def end_of_turn_probabilities(
    client: Any, items: dict[str, list[int]], parallel: int = 4
) -> dict[str, float]:
    return asyncio.run(_probabilities(client, items, parallel))
