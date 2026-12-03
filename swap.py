"""Which part of a turn decides that it stops: the thinking or the lead-in text?

A turn that plans a call, writes a lead-in and stops, and a turn that plans a call, writes a
lead-in and then calls, both pass through the same point after the text block. The model gives
the end-of-turn token a probability near 1 in the first and near 0 in the second. To see what
carries that difference, take one turn of each kind from the same prompt and swap their text
blocks. Each of the four combinations of thinking and text is read with one prefill:

    thinking from the stopped turn or the calling turn  x  text from either

If the probability follows the text, the lead-in's wording decides. If it follows the thinking,
the decision was made before the text was written.
"""

from __future__ import annotations

import random
import statistics
from collections import defaultdict

from cases import Case
from fork import text_end, thinking_end
from render import END_SAMPLING, prompt_tokens

CELLS = ("stop+stop", "stop+call", "call+stop", "call+call")  # thinking source + text source


def _blocks(turn: list[int]) -> tuple[list[int], list[int]] | None:
    """A turn's thinking block and the text block that follows it."""
    first, second = thinking_end(turn), text_end(turn)
    if first is None or second is None:
        return None
    return turn[: first + 1], turn[first + 1 : second + 1]


def _by_case(rows: list[dict]) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        if _blocks(row["turn"]) is not None:
            grouped[row["case"]].append(row)
    return grouped


def swap_items(
    cases: list[Case], labeled: list[dict], per_case: int = 2, seed: int = 0
) -> dict[str, list[int]]:
    """Up to per_case pairs of a strict stop and a text-then-call turn from each prompt, as the
    four sequences that end right after the text block with the end-of-turn token."""
    stops = _by_case([row for row in labeled if row["strict_stop"]])
    calls = _by_case(
        [row for row in labeled if row["outcome"] == "tool_call" and row["text_before_call"]]
    )
    rng = random.Random(seed)
    items = {}
    for case in cases:
        if case.case_id not in stops or case.case_id not in calls or case.expect == "text":
            continue
        prompt = prompt_tokens(case)
        for _ in range(per_case):
            stop, call = rng.choice(stops[case.case_id]), rng.choice(calls[case.case_id])
            sources = {"stop": _blocks(stop["turn"]), "call": _blocks(call["turn"])}
            for cell in CELLS:
                thinking_from, text_from = cell.split("+")
                thinking, text = sources[thinking_from][0], sources[text_from][1]
                key = f"{stop['key']}>{call['key']}>{cell}"
                items[key] = [*prompt, *thinking, *text, END_SAMPLING]
    return items


def print_swaps(probabilities: dict[str, float]) -> dict[str, list[float]]:
    by_cell: dict[str, list[float]] = defaultdict(list)
    for key, probability in probabilities.items():
        by_cell[key.rsplit(">", 1)[-1]].append(probability)
    print("\nprobability of the end-of-turn token after the text block")
    print("  thinking from + text from    n   median   mean   above 0.5")
    for cell in CELLS:
        values = by_cell[cell]
        if not values:
            continue
        above = sum(value > 0.5 for value in values)
        print(
            f"  {cell:<26} {len(values):>4}   {statistics.median(values):.2f}     "
            f"{statistics.mean(values):.2f}   {above}/{len(values)}"
        )
    return dict(by_cell)
