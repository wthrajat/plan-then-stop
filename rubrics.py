"""Pass/fail checks for the writing prompts of the capability check.

Each check reads only the visible reply and tests the one constraint the prompt states, so a
reply passes or fails on something countable. They were written before any LoRA was sampled.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable

BULLET = re.compile(r"^\s*([-*•]|\d+[.)])\s+\S")
SENTENCE_END = re.compile(r"[.!?]+(?=\s|$)")


def _lines(text: str) -> list[str]:
    return [line for line in text.strip().splitlines() if line.strip()]


def _words(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9'’-]+", text)


def three_bullets(text: str) -> bool:
    return sum(BULLET.match(line) is not None for line in _lines(text)) == 3


def haiku_three_lines(text: str) -> bool:
    return len(_lines(text)) == 3


def limerick_five_lines(text: str) -> bool:
    return len(_lines(text)) == 5


def one_sentence_under_twenty_words(text: str) -> bool:
    return len(SENTENCE_END.findall(text.strip())) == 1 and len(_words(text)) < 20


def two_sentences(text: str) -> bool:
    return len(SENTENCE_END.findall(text.strip())) == 2


def json_name_and_age(text: str) -> bool:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match is None:
        return False
    try:
        value = json.loads(match.group(0))
    except json.JSONDecodeError:
        return False
    return isinstance(value, dict) and set(value) == {"name", "age"}


def under_fifty_words_with_river(text: str) -> bool:
    return len(_words(text)) < 50 and re.search(r"\briver\b", text, re.IGNORECASE) is not None


def all_caps(text: str) -> bool:
    letters = [character for character in text if character.isalpha()]
    return bool(letters) and all(character.isupper() for character in letters)


def numbered_list_of_five(text: str) -> bool:
    numbered = [line for line in _lines(text) if re.match(r"^\s*\d+[.)]\s+\S", line)]
    return len(numbered) == 5


def email_with_subject_and_signoff(text: str) -> bool:
    has_subject = re.search(r"^\W*subject\W", text, re.IGNORECASE | re.MULTILINE) is not None
    signoff = r"\b(regards|sincerely|best|thanks|thank you|cheers)\b"
    return has_subject and re.search(signoff, text, re.IGNORECASE) is not None


RUBRICS: dict[str, Callable[[str], bool]] = {
    "three_bullets": three_bullets,
    "haiku_three_lines": haiku_three_lines,
    "limerick_five_lines": limerick_five_lines,
    "one_sentence_under_twenty_words": one_sentence_under_twenty_words,
    "two_sentences": two_sentences,
    "json_name_and_age": json_name_and_age,
    "under_fifty_words_with_river": under_fifty_words_with_river,
    "all_caps": all_caps,
    "numbered_list_of_five": numbered_list_of_five,
    "email_with_subject_and_signoff": email_with_subject_and_signoff,
}
