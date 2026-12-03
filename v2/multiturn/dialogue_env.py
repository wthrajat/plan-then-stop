"""The dialogue environment: the simulated user's side of a clarification dialogue.

After each model turn:

- every call is answered: ``ask_user`` from the profile, the deliverable tool by recording it,
  the other assistant tools with fixed results, an invalid call with an error;
- a text turn that holds the deliverable ends the episode;
- a text turn with questions, or requests such as "please tell me X", gets the user's answers
  as the next user message;
- any other text turn (a lead-in, a stop) gets the fixed nudge "Sure, go ahead.".
"""

from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any

from dialogues import Dialogue
from episode import Reply
from turns import Call, Turn, initial_prompt, is_long_text, tool_message, user_message
from usersim import (
    NUDGE,
    Answer,
    SimUser,
    ask_user_questions,
    ask_user_result,
    text_asks,
    text_questions,
)

MAX_DIALOGUE_TURNS = 6
QUESTION_SHARE_MAX = 0.3  # a long reply that is mostly questions is a clarification, not a draft
PLACEHOLDER = re.compile(r"\[[^\]\n]{2,40}\]")
DEFAULT_RESULTS = {
    "send_email": '{"status": "sent"}',
    "create_calendar_event": '{"status": "created"}',
    "search_web": '{"results": []}',
    "get_weather": '{"error": "unknown city"}',
}


DRAFT_MARKER = re.compile(
    r"^\W*subject\W*:|^\W*(hi|hello|dear|hey)\b[^\n]{0,40},\s*$", re.IGNORECASE | re.MULTILINE
)


def is_deliverable_text(visible: str, min_chars: int | None = None) -> bool:
    """A draft (a subject line or a salutation; questions inside it belong to the draft), or a
    reply longer than ``min_chars`` (v1's 400-character lead-in limit by default) that is not
    mostly questions."""
    if DRAFT_MARKER.search(visible):
        return True
    long_enough = len(visible) > min_chars if min_chars is not None else is_long_text(visible)
    if not long_enough:
        return False
    question_chars = sum(len(question) for question in text_questions(visible))
    return question_chars / len(visible) < QUESTION_SHARE_MAX


class DialogueEnv:
    def __init__(self, dialogue: Dialogue, llm: Any = None) -> None:
        self.dialogue = dialogue
        self.scenario_id = dialogue.dialogue_id
        self.tools = dialogue.tools
        self.user = SimUser(dialogue, llm)
        self.clarification_rounds = 0
        self.nudges = 0
        self.deliverable: str | None = None
        self.delivered_turn: int | None = None
        self.sources: Counter[str] = Counter()

    def prompt(self) -> list[int]:
        dialogue = self.dialogue
        return initial_prompt(dialogue.system_prompt, self.tools, dialogue.conversation())

    async def respond(self, turn: Turn, turn_index: int) -> Reply:
        if turn.calls:
            return await self._answer_calls(turn.calls, turn_index)
        return await self._answer_text(turn.visible, turn_index)

    async def _answer_calls(self, calls: list[Call], turn_index: int) -> Reply:
        messages, notes, asked = [], [], False
        for call in calls:
            content, note = await self._call_result(call, turn_index)
            messages.append(tool_message(call.name, content))
            notes.append(note)
            asked = asked or note.get("asked", False)
        self.clarification_rounds += asked
        done = self.deliverable is not None
        return Reply(messages, done, "delivered" if done else "", {"calls": notes})

    async def _call_result(self, call: Call, turn_index: int) -> tuple[str, dict]:
        if not call.valid:
            return json.dumps({"error": call.error}), {"tool": call.name, "error": call.error}
        if call.name == self.dialogue.deliverable:
            self._deliver(json.dumps(call.arguments), turn_index)
            return DEFAULT_RESULTS.get(call.name, '{"status": "ok"}'), {"tool": call.name}
        if call.name == "ask_user":
            return await self._ask_user(call.arguments)
        results = dict(self.dialogue.tool_results)
        content = results.get(call.name, DEFAULT_RESULTS.get(call.name, '{"status": "ok"}'))
        return content, {"tool": call.name}

    async def _ask_user(self, arguments: dict) -> tuple[str, dict]:
        questions = ask_user_questions(arguments)
        answers = [(key, await self.user.answer_question(text)) for key, text in questions]
        self._count(answer for _key, answer in answers)
        asked = [(text, answer) for (_key, text), (_id, answer) in zip(questions, answers)]
        note = {"tool": "ask_user", "asked": bool(answers), "answers": _notes(asked)}
        return ask_user_result(answers), note

    async def _answer_text(self, visible: str, turn_index: int) -> Reply:
        min_chars = self.dialogue.min_chars
        if self.dialogue.deliverable == "text" and is_deliverable_text(visible, min_chars):
            self._deliver(visible, turn_index)
            return Reply([], True, "delivered")
        questions = text_asks(self.dialogue, visible)
        if not questions:
            self.nudges += 1
            return Reply([user_message(NUDGE)], note={"nudge": True})
        answers = await self.user.answer_questions(questions)
        self._count(answers)
        self.clarification_rounds += 1
        text = " ".join(dict.fromkeys(answer.text for answer in answers))
        note = {"asked_in_text": True, "answers": _notes(list(zip(questions, answers)))}
        return Reply([user_message(text)], note=note)

    def _deliver(self, content: str, turn_index: int) -> None:
        self.deliverable = content
        self.delivered_turn = turn_index

    def _count(self, answers: Any) -> None:
        self.sources.update(answer.source for answer in answers)

    def summary(self) -> dict[str, Any]:
        used = facts_used(self.dialogue, self.deliverable or "")
        needed, revealed = self.dialogue.needed, self.user.revealed
        return {
            "deliverable_produced": self.deliverable is not None,
            "delivered_turn": self.delivered_turn,
            "clarification_rounds": self.clarification_rounds,
            "nudges": self.nudges,
            "revealed_facts": revealed,
            "facts_used": used,
            "needed_facts_used": sum(key in used for key in needed) / len(needed),
            "revealed_facts_used": _share(used, _checkable(self.dialogue, revealed)),
            "placeholders": len(PLACEHOLDER.findall(self.deliverable or "")),
            "answer_sources": dict(self.sources),
            "deliverable": self.deliverable,
        }


def facts_used(dialogue: Dialogue, deliverable: str) -> list[str]:
    return [
        fact.key
        for fact in dialogue.facts
        if fact.evidence and re.search(fact.evidence, deliverable, re.IGNORECASE)
    ]


def _checkable(dialogue: Dialogue, keys: list[str]) -> list[str]:
    return [key for key in keys if dialogue.fact(key).evidence]


def _share(used: list[str], keys: list[str]) -> float | None:
    if not keys:
        return None
    return sum(key in used for key in keys) / len(keys)


def _notes(answers: list[tuple[str, Answer]]) -> list[dict]:
    return [
        {"question": key, "answer": answer.text, "facts": answer.facts, "source": answer.source}
        for key, answer in answers
    ]
