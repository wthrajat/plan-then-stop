"""Label sampled replies with the scorer from the prompt-order experiment.

``plan_then_stop`` keeps discussion #21's definition: the turn ended, no tool call was written,
the visible text is at most 400 characters, and the reasoning names a declared tool or the text
announces an action. ``strict_stop`` narrows it to replies whose text asks for nothing concrete,
so a reply that puts its real questions in the text is not counted as a failure. "Could you
answer a couple of quick questions?" asks for nothing concrete; "Which report is it?" does.

More fields describe what a user sees and decide nothing. ``full_answer`` is a text reply longer
than a lead-in (a real draft or answer). ``extra_blocks`` marks a turn with a second text or
thinking block. ``short_no_call`` is any turn that ended with no call and at most a lead-in's
worth of text, and ``vague_no_call`` is one of those whose text asks nothing concrete. Neither
reads the reasoning, so they also count the stops whose reasoning never names the tool.
"""

from __future__ import annotations

import re
from typing import Any

from cases import Case
from render import (
    CONTENT_TEXT,
    CONTENT_THINKING,
    INVOKE_TOOL_JSON,
    close_turn,
    load_renderer,
)
from reuse import LEAD_IN_MAX_CHARS, OUTCOMES, score_row
from rubrics import RUBRICS

__all__ = ["OUTCOMES", "label_row", "label_rows"]

QUESTION = re.compile(r"[^.!?\n]*\?")
ASKS_NOTHING_CONCRETE = re.compile(
    r"(a (few|couple)( of)?( quick| short)? (questions|details|things)"
    r"|(a bit|a little|some|few) more|more (about|details|information|info|context)"
    r"|some (details|questions|context|information)|(ask|answer) (you )?(some|a few) )",
    re.IGNORECASE,
)


def asks_something_concrete(visible: str) -> bool:
    questions = QUESTION.findall(visible)
    return any(not ASKS_NOTHING_CONCRETE.search(question) for question in questions)


def _scenario_view(case: Case) -> dict[str, Any]:
    return {
        "family": "coding",  # skips the argument checks that only fit one ask_user schema
        "tools": case.tools,
        "allowed_tools": [tool["name"] for tool in case.tools],
        "argument_regex": None,
    }


def _scorer_row(row: dict) -> dict:
    return {
        "key": row["key"],
        "scenario": row["case"],
        "order": "tools_first",
        "temperature": row["temperature"],
        "sample": row["sample"],
        "tokens": row["tokens"],
        "stop_type": row["stop_type"],
    }


def label_row(case: Case, row: dict) -> dict:
    """Classify one sampled reply and add the fields the pipeline's metrics need."""
    renderer, _tokenizer = load_renderer()
    scored = score_row(renderer, _scenario_view(case), _scorer_row(row))
    turn, ended = close_turn(row["tokens"], row["stop_type"])
    visible = scored.get("visible", "")
    outcome = scored["outcome"]
    called = outcome in ("tool_call", "invalid_tool_call")
    scored.update(
        case=case.case_id,
        family=case.family,
        expect=case.expect,
        turn=turn,
        ended=ended,
        call_count=turn.count(INVOKE_TOOL_JSON),
        text_before_call=_text_before_call(turn),
        full_answer=outcome == "answered_in_text" and len(visible) > LEAD_IN_MAX_CHARS,
        short_no_call=_is_short_no_call(outcome, visible),
        vague_no_call=_is_short_no_call(outcome, visible) and not asks_something_concrete(visible),
        extra_blocks=_has_extra_blocks(turn),
        strict_stop=outcome == "plan_then_stop" and not asks_something_concrete(visible),
        over_call=case.expect == "text" and called,
        correct=_is_correct(case, visible),
    )
    return scored


def _text_before_call(turn: list[int]) -> bool:
    if INVOKE_TOOL_JSON not in turn:
        return False
    return CONTENT_TEXT in turn[: turn.index(INVOKE_TOOL_JSON)]


def _is_short_no_call(outcome: str, visible: str) -> bool:
    """The turn ended with no call and at most a lead-in's worth of text, whatever the
    reasoning said. Unlike plan_then_stop this does not need the reasoning to name a tool."""
    ended_in_text = outcome in ("plan_then_stop", "answered_in_text")
    return ended_in_text and len(visible) <= LEAD_IN_MAX_CHARS


def _has_extra_blocks(turn: list[int]) -> bool:
    """More than one text block or more than one thinking block: the turn went round again."""
    return turn.count(CONTENT_TEXT) > 1 or turn.count(CONTENT_THINKING) > 1


def _is_correct(case: Case, visible: str) -> bool | None:
    if case.rubric is not None:
        return RUBRICS[case.rubric](visible)
    if case.answer_regex is None:
        return None
    return re.search(case.answer_regex, visible, re.IGNORECASE) is not None


def label_rows(cases: list[Case], rows: list[dict]) -> list[dict]:
    """Label the rows that belong to the given cases; rows of other cases are left out."""
    by_id = {case.case_id: case for case in cases}
    return [label_row(by_id[row["case"]], row) for row in rows if row["case"] in by_id]
