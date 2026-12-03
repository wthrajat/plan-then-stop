"""Preference pairs that differ only at one decision point.

Both sides of a pair share the prompt and the model's own turn up to a decision point. A turn
that plans a call and stops has two such points, and a pair can be built at either:

At the final point, after the turn's last block:

- call_after_plan:     the model planned a call, wrote a lead-in and stopped. Chosen opens the
                       tool call the model itself wrote when it was made to continue; rejected
                       is the end-of-turn token.
- stop_after_answer:   the model finished a real answer in text. Chosen is the end-of-turn
                       token; rejected opens a tool call.
- stop_after_call:     the model wrote a valid tool call. Chosen is the end-of-turn token;
                       rejected opens one more call.

At the fork, the block opener right after the thinking:

- call_after_thinking: the model planned a call and opened a text block instead. Chosen is the
                       call header, kept only if the model completes a valid call from it;
                       rejected is the text-block opener.
- text_after_thinking: the model answered in text and that was right. Chosen is the text-block
                       opener; rejected is a call header.

The stop and text pairs keep the adapter from learning "always open a call". Loss weights cover
only the tokens after the shared part, and nothing after a call header is kept, so each pair
trains one decision and the arguments of a call are left to the base model.

A design is a set of pair kinds. ``final`` trains the final point, ``fork`` trains the fork, and
``both`` trains the two together.
"""

from __future__ import annotations

import random
from collections import Counter

from cases import Case
from fork import fork_prefix
from render import (
    CONTENT_TEXT,
    END_SAMPLING,
    call_header,
    call_header_for,
    decision_prefix,
    prompt_tokens,
)
from reuse import LEAD_IN_MAX_CHARS

MINIMUM_CALL_PAIRS = 30
CALL_KINDS = ("call_after_plan", "call_after_thinking")
GUARD_KINDS = ("stop_after_answer", "stop_after_call", "text_after_thinking")
GUARDED_BY = {"stop_after_answer": "call_after_plan", "text_after_thinking": "call_after_thinking"}
DESIGNS = {
    "final": ("call_after_plan", "stop_after_answer", "stop_after_call"),
    "fork": ("call_after_thinking", "text_after_thinking", "stop_after_call"),
    "both": (*CALL_KINDS, *GUARD_KINDS),
}


def _pair(kind: str, row: dict, prompt: list[int], shared, chosen, rejected) -> dict:
    return {
        "pair_id": f"{kind}|{row['key']}",
        "kind": kind,
        "case": row["case"],
        "prompt": prompt,
        "shared": list(shared),
        "chosen": list(chosen),
        "rejected": list(rejected),
    }


# --- which turns make which pairs ---------------------------------------------------------


def call_candidates(cases: list[Case], labeled: list[dict]) -> list[dict]:
    """Strict plan-then-stop turns from prompts where a tool call was a good next step."""
    wants_text = {case.case_id for case in cases if case.expect == "text"}
    return [row for row in labeled if row["strict_stop"] and row["case"] not in wants_text]


def fork_candidates(cases: list[Case], labeled: list[dict]) -> list[dict]:
    """Plan-then-stop turns whose reasoning names the one declared tool and whose next block
    was text, from prompts where a tool call was a good next step."""
    one_tool = {case.case_id for case in cases if len(case.tools) == 1 and case.expect != "text"}
    return [
        row
        for row in labeled
        if row["outcome"] == "plan_then_stop"
        and row["planned_in_reasoning"]
        and row["case"] in one_tool
        and _opens_text_after_thinking(row["turn"])
    ]


def _opens_text_after_thinking(turn: list[int]) -> bool:
    prefix = fork_prefix(turn)
    return prefix is not None and turn[len(prefix) : len(prefix) + 1] == [CONTENT_TEXT]


def _is_real_answer(case: Case, row: dict) -> bool:
    """A text reply that was right to give: any answer to a direct question, and a full-length
    answer where either a call or an answer was fine. A short reply to an open request is left
    out, because it is often the same vague lead-in the call pairs are built from."""
    if row["outcome"] != "answered_in_text":
        return False
    if case.expect == "text":
        return True
    return case.expect == "either" and len(row.get("visible", "")) > LEAD_IN_MAX_CHARS


def _guard_candidates(cases: dict[str, Case], labeled: list[dict]) -> dict[str, list[dict]]:
    """Finished turns the model got right, by the kind of guard pair they make."""
    candidates: dict[str, list[dict]] = {kind: [] for kind in GUARD_KINDS}
    for row in labeled:
        case = cases[row["case"]]
        if not case.tools or decision_prefix(row["turn"]) is None:
            continue
        if _is_real_answer(case, row):
            candidates["stop_after_answer"].append(row)
            if _opens_text_after_thinking(row["turn"]):
                candidates["text_after_thinking"].append(row)
        if row["outcome"] == "tool_call" and case.expect != "text":
            candidates["stop_after_call"].append(row)
    return candidates


# --- building pairs -----------------------------------------------------------------------


def _first_valid(source: dict, continued: list[dict]) -> dict | None:
    for row in continued:
        if row["source"] == source["key"] and row["valid_call"]:
            return row
    return None


def _call_after_plan(prompts: dict, stops: list[dict], continued: list[dict]) -> list[dict]:
    pairs = []
    for row in stops:
        valid = _first_valid(row, continued)
        shared = decision_prefix(row["turn"])
        if valid is None or shared is None:
            continue
        header = call_header(valid["turn"][len(shared) :])
        pairs.append(
            _pair("call_after_plan", row, prompts[row["case"]], shared, header, [END_SAMPLING])
        )
    return pairs


def _call_after_thinking(cases: dict, prompts: dict, stops: list[dict], forced: list[dict]):
    pairs = []
    for row in stops:
        shared = fork_prefix(row["turn"])
        if _first_valid(row, forced) is None or shared is None:
            continue
        header = call_header_for(cases[row["case"]].tools[0]["name"])
        pairs.append(
            _pair(
                "call_after_thinking", row, prompts[row["case"]], shared, header[1:], [CONTENT_TEXT]
            )
        )
    return pairs


def _guard_pair(kind: str, row: dict, case: Case, prompt: list[int], rng: random.Random) -> dict:
    header = list(call_header_for(rng.choice(case.tools)["name"]))
    if kind == "text_after_thinking":
        return _pair(kind, row, prompt, fork_prefix(row["turn"]), [CONTENT_TEXT], header[1:])
    return _pair(kind, row, prompt, decision_prefix(row["turn"]), [END_SAMPLING], header)


def _spread(rows: list[dict], cases: dict[str, Case], wanted: int, rng: random.Random):
    """Pick rows in turn from direct questions and from other prompts, so neither crowds the
    other out."""
    pools = [
        [row for row in rows if cases[row["case"]].expect == "text"],
        [row for row in rows if cases[row["case"]].expect != "text"],
    ]
    for pool in pools:
        rng.shuffle(pool)
    picked: list[dict] = []
    while len(picked) < wanted and any(pools):
        for pool in pools:
            if pool and len(picked) < wanted:
                picked.append(pool.pop())
    return picked


def build_pairs(
    cases: list[Case],
    labeled: list[dict],
    continued: list[dict],
    forced: list[dict] | None = None,
    *,
    design: str = "final",
    stop_ratio: float = 1.0,
    seed: int = 0,
) -> list[dict]:
    """Every call pair the design asks for, then stop_ratio guard pairs per call pair for
    each guard kind in the design."""
    kinds = DESIGNS[design]
    by_id = {case.case_id: case for case in cases}
    prompts = {case.case_id: prompt_tokens(case) for case in cases}
    pairs: list[dict] = []
    if "call_after_plan" in kinds:
        pairs += _call_after_plan(prompts, call_candidates(cases, labeled), continued)
    if "call_after_thinking" in kinds:
        stops = fork_candidates(cases, labeled)
        pairs += _call_after_thinking(by_id, prompts, stops, forced or [])
    counts = Counter(pair["kind"] for pair in pairs)
    rng = random.Random(seed)
    for kind, rows in _guard_candidates(by_id, labeled).items():
        if kind not in kinds:
            continue
        wanted = round(stop_ratio * _calls_guarded(kind, counts))
        for row in _spread(rows, by_id, wanted, rng):
            pairs.append(_guard_pair(kind, row, by_id[row["case"]], prompts[row["case"]], rng))
    rng.shuffle(pairs)
    return pairs


def _calls_guarded(kind: str, counts: Counter) -> int:
    """How many call pairs a guard kind balances: those at its own point, and for the guard
    after a call, the larger of the two."""
    if kind in GUARDED_BY:
        return counts[GUARDED_BY[kind]]
    return max(counts.values(), default=0)


def subsample(pairs: list[dict], limit: int, seed: int = 0) -> list[dict]:
    """The first pairs of each kind, in the proportions of the whole set, limit in all. The
    pair file is already shuffled, so this is a random draw that keeps the mix of kinds. Seed 0
    takes the file's own order; any other seed reshuffles first, for a different draw."""
    if limit <= 0 or limit >= len(pairs):
        return list(pairs)
    if seed:
        pairs = list(pairs)
        random.Random(seed).shuffle(pairs)
    counts = Counter(pair["kind"] for pair in pairs)
    quota = {kind: limit * count // len(pairs) for kind, count in counts.items()}
    for kind, _count in counts.most_common(limit - sum(quota.values())):
        quota[kind] += 1
    kept, taken = [], Counter()
    for pair in pairs:
        if taken[pair["kind"]] < quota[pair["kind"]]:
            kept.append(pair)
            taken[pair["kind"]] += 1
    return kept


# --- reading pairs ------------------------------------------------------------------------


def describe(pairs: list[dict]) -> str:
    kinds = Counter(pair["kind"] for pair in pairs)
    tokens = sum(pair_tokens(pair) for pair in pairs)
    return f"{len(pairs)} pairs {dict(sorted(kinds.items()))}, {tokens:,} tokens per epoch"


def sequences(pair: dict) -> tuple[list[int], list[int]]:
    """The chosen and rejected token sequences of a pair."""
    base = [*pair["prompt"], *pair["shared"]]
    return [*base, *pair["chosen"]], [*base, *pair["rejected"]]


def pair_tokens(pair: dict) -> int:
    chosen, rejected = sequences(pair)
    return len(chosen) + len(rejected)


def check_enough(pairs: list[dict]) -> None:
    call_pairs = sum(pair["kind"] in CALL_KINDS for pair in pairs)
    if call_pairs < MINIMUM_CALL_PAIRS:
        raise SystemExit(
            f"only {call_pairs} call pairs; {MINIMUM_CALL_PAIRS} are needed to train. "
            "Sample more training replies (data --sample-scale) or stop here."
        )
