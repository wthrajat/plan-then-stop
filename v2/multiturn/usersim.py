"""The simulated user: answers questions from a hidden profile.

Deterministic first. Each question is matched against every profile fact's ``asks`` regex and
gets the answers of the facts it matches. Three fixed rules cover the rest:

- a yes/no request for approval ("shall I send it?", no wh-word) gets ``CONFIRM``;
- a vague question ("could you share a few details?") gets the facts the request needs;
- a question no fact matches goes to the language-model user when one is configured, and gets
  ``NO_PREFERENCE`` otherwise.

The language-model user is Inkling base at temperature 0 with the frozen prompt below. Its
version is the first 12 hex digits of the prompt's SHA-256, recorded on every answer it gives.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any

from dialogues import Dialogue, Fact
from turns import V1_DIR, initial_prompt, parse_turn  # noqa: F401

from label import QUESTION, asks_something_concrete  # noqa: E402

NO_PREFERENCE = "No strong preference, use your judgement."
CONFIRM = "Yes, please go ahead."
NUDGE = "Sure, go ahead."
WH_WORD = re.compile(r"\b(what|which|where|when|who|whom|whose|how|why)\b", re.IGNORECASE)
TEXT_REQUEST = re.compile(
    r"\b(please|let me know|tell me|share|provide|send me|i need|i'll need|i will need)\b",
    re.IGNORECASE,
)
SENTENCE = re.compile(r"[^.!?\n]+[.!?]?")
CONFIRMATION = re.compile(
    r"\b(shall i|should i|do you want me to|would you like me to|want me to|ok(ay)? to|"
    r"ready (for me )?to|go ahead and|is this (ok|good|right)|does this look)\b",
    re.IGNORECASE,
)
USER_SIM_PROMPT = (
    "You are role-playing a person who is chatting with an AI assistant. You asked the "
    "assistant: \"{request}\"\n"
    "These are the only facts you know about your situation:\n{facts}\n"
    "The assistant now asks you a question. Answer it in one or two short sentences, in the "
    "first person, using only the facts above. If the facts do not answer it, say that you have "
    "no preference and the assistant can decide. Never ask a question back and never invent "
    "new facts. Reply with the answer only."
)
USER_SIM_VERSION = hashlib.sha256(USER_SIM_PROMPT.encode()).hexdigest()[:12]
USER_SIM_EFFORT = 0.1
USER_SIM_MAX_TOKENS = 600


@dataclass
class Answer:
    text: str
    facts: list[str]
    source: str  # "profile", "vague", "confirm", "llm" or "no_preference"


@dataclass
class SimUser:
    dialogue: Dialogue
    llm: Any = None  # an LlmUser, or None for the fully deterministic user
    revealed: list[str] = field(default_factory=list)

    async def answer_question(self, question: str) -> Answer:
        if is_confirmation(question):
            return Answer(CONFIRM, [], "confirm")
        facts = matching_facts(self.dialogue, question)
        if facts:
            return self._from_facts(facts, "profile")
        if not asks_something_concrete(question):
            needed = [self.dialogue.fact(key) for key in self.dialogue.needed]
            return self._from_facts(needed, "vague")
        if self.llm is not None:
            text = await self.llm.answer(self.dialogue, question)
            if text:
                return Answer(text, [], f"llm:{USER_SIM_VERSION}")
        return Answer(NO_PREFERENCE, [], "no_preference")

    async def answer_questions(self, questions: list[str]) -> list[Answer]:
        return [await self.answer_question(question) for question in questions]

    def _from_facts(self, facts: list[Fact], source: str) -> Answer:
        for fact in facts:
            if fact.key not in self.revealed:
                self.revealed.append(fact.key)
        return Answer(" ".join(fact.answer for fact in facts), [fact.key for fact in facts], source)


def matching_facts(dialogue: Dialogue, question: str) -> list[Fact]:
    return [fact for fact in dialogue.facts if re.search(fact.asks, question, re.IGNORECASE)]


def is_confirmation(question: str) -> bool:
    """A yes/no request for approval ("Shall I send it?"), not "Where should I look?"."""
    return CONFIRMATION.search(question) is not None and WH_WORD.search(question) is None


def text_questions(visible: str) -> list[str]:
    return [question.strip() for question in QUESTION.findall(visible) if question.strip()]


def text_asks(dialogue: Dialogue, visible: str) -> list[str]:
    """Questions, plus sentences that ask for a profile fact without a question mark
    ("Please give me the report name."). A request that names no fact ("I need a few
    details first.") is not counted, so a dangling lead-in still gets the nudge."""
    questions = text_questions(visible)
    requests = [
        sentence.strip()
        for sentence in SENTENCE.findall(visible)
        if not sentence.strip().endswith("?")
        and TEXT_REQUEST.search(sentence)
        and matching_facts(dialogue, sentence)
    ]
    return [*questions, *requests]


def ask_user_questions(arguments: dict) -> list[tuple[str, str]]:
    """(id, question text) for every question object in an ``ask_user`` call."""
    questions = []
    for index, item in enumerate(arguments.get("questions") or []):
        if isinstance(item, str):
            questions.append((str(index), item))
            continue
        if not isinstance(item, dict):
            continue
        text = " ".join(str(item.get(key, "")) for key in ("header", "question"))
        questions.append((str(item.get("id", index)), text.strip()))
    return questions


class LlmUser:
    """Inkling base at temperature 0, prompted with the frozen ``USER_SIM_PROMPT``."""

    def __init__(self, model: Any) -> None:
        self.model = model  # a TinkerModel with temperature 0
        self.cache: dict[tuple[str, str], str] = {}

    async def answer(self, dialogue: Dialogue, question: str) -> str:
        key = (dialogue.dialogue_id, question)
        if key not in self.cache:
            self.cache[key] = await self._sample(dialogue, question)
        return self.cache[key]

    async def _sample(self, dialogue: Dialogue, question: str) -> str:
        facts = "\n".join(f"- {fact.answer}" for fact in dialogue.facts)
        system = USER_SIM_PROMPT.format(request=dialogue.request, facts=facts)
        conversation = [{"role": "user", "content": question}]
        prompt = initial_prompt(system, [], conversation, effort=USER_SIM_EFFORT)
        sampled = await self.model.sample(prompt, seed=0, max_tokens=USER_SIM_MAX_TOKENS)
        turn = parse_turn(sampled.tokens, sampled.stop_type, [], "user-sim")
        return turn.visible.strip() if turn.ended else ""


def ask_user_result(answers: list[tuple[str, Answer]]) -> str:
    """The tool result for an ``ask_user`` call, in the shape v1's extended eval used."""
    return json.dumps({"answers": [{"id": key, "answer": answer.text} for key, answer in answers]})
