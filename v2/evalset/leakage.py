"""Overlap checks between the v2 set and everything v1 used, and inside the v2 set.

Method, all embedding-free and exact (the sets are small, so no MinHash approximation):

- Text is NFKC-normalised, lower-cased, and every run of non-word characters becomes a space.
- exact:  a normalised v2 message equals a normalised v1 message.
- word8:  Jaccard of word 8-gram sets over a chat's user text. Requests shorter than eight
          words have no 8-grams, so a second measure covers them:
- char5:  Jaccard of character 5-gram sets of single messages.
- pairs:  every v1 preference pair names its case, which must be a v1 train case; and each
          distinct pair prompt is decoded with the tokenizer and searched for every v2
          request as a normalised substring.

v1's prompts are every case in ``cases.eval_cases``, ``train_cases``, ``dev_cases`` and
``extended.extended_cases`` (which include all of ``order_experiment.scenarios``'s requests that
v1 used), plus the decoded prompts of every ``runs/main/pairs-*.jsonl``.
"""

from __future__ import annotations

import json
import re
import sys
import unicodedata
from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path

V1 = Path(__file__).resolve().parents[2]
if str(V1) not in sys.path:
    sys.path.insert(0, str(V1))

NON_WORD = re.compile(r"[\W_]+", re.UNICODE)
WORD_N = 8
CHAR_N = 5
CHAR5_FLAG = 0.5  # flag for a human read; checked by hand in NOTES.md
WORD8_FLAG = 0.3
PAIRS_GLOB = "runs/main/pairs-*.jsonl"


def normalise(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    return NON_WORD.sub(" ", text).strip()


def word_ngrams(text: str, n: int = WORD_N) -> set[tuple[str, ...]]:
    words = normalise(text).split()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def char_ngrams(text: str, n: int = CHAR_N) -> set[str]:
    flat = normalise(text)
    if len(flat) < n:
        return {flat} if flat else set()
    return {flat[i : i + n] for i in range(len(flat) - n + 1)}


def jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def user_texts(conversation: list[dict]) -> list[str]:
    return [m["content"] for m in conversation if m["role"] == "user" and m.get("content")]


def all_texts(conversation: list[dict]) -> list[str]:
    return [m["content"] for m in conversation if m.get("content")]


# --- v1 ---------------------------------------------------------------------------------


@lru_cache(maxsize=1)
def v1_cases() -> tuple:
    from cases import dev_cases, eval_cases, train_cases
    from extended import extended_cases

    return tuple([*eval_cases(), *train_cases(), *dev_cases(), *extended_cases()])


def v1_messages() -> dict[str, list[str]]:
    """Normalised v1 message text -> the v1 case ids it appears in."""
    found: dict[str, list[str]] = {}
    for case in v1_cases():
        for text in all_texts(case.conversation):
            found.setdefault(normalise(text), []).append(case.case_id)
    return found


def v1_systems() -> set[str]:
    return {normalise(case.system) for case in v1_cases() if case.system}


def _pair_files() -> list[Path]:
    return sorted(V1.glob(PAIRS_GLOB))


def pair_prompts() -> tuple[set[str], dict[tuple[int, ...], str]]:
    """The v1 case ids named by pairs, and each distinct pair prompt by its tokens."""
    cases, prompts = set(), {}
    for path in _pair_files():
        for line in path.read_text().splitlines():
            if line:
                pair = json.loads(line)
                cases.add(pair["case"])
                prompts.setdefault(tuple(pair["prompt"]), pair["case"])
    return cases, prompts


def decoded_pair_prompts() -> list[str]:
    from render import load_renderer

    _renderer, tokenizer = load_renderer()
    _cases, prompts = pair_prompts()
    return [normalise(tokenizer.decode(list(tokens))) for tokens in prompts]


# --- checks -----------------------------------------------------------------------------


def _final_request(row: dict) -> str:
    texts = user_texts(row["case"]["conversation"])
    return texts[-1] if texts else ""


def exact_hits(rows: Iterable[dict], v1: dict[str, list[str]]) -> list[dict]:
    hits = []
    for row in rows:
        for text in all_texts(row["case"]["conversation"]):
            key = normalise(text)
            if key in v1:
                final = text == _final_request(row)
                hits.append({"id": row["id"], "text": text, "final_request": final,
                             "v1_cases": sorted(set(v1[key]))[:5]})  # fmt: skip
    return hits


def near_hits(rows: list[dict], v1_texts: list[str]) -> tuple[list[dict], list[dict]]:
    """Each v2 request's closest v1 message by char5 and by word8 Jaccard."""
    v1_char = [(text, char_ngrams(text)) for text in v1_texts]
    v1_word = [(text, word_ngrams(text)) for text in v1_texts]
    by_char, by_word = [], []
    for row in rows:
        request = _final_request(row)
        if not request:
            continue
        grams = char_ngrams(request)
        score, match = max((jaccard(grams, g), t) for t, g in v1_char)
        by_char.append({"id": row["id"], "request": request, "v1": match, "char5": score})
        words = word_ngrams(" ".join(user_texts(row["case"]["conversation"])))
        score, match = max((jaccard(words, g), t) for t, g in v1_word)
        by_word.append({"id": row["id"], "request": request, "v1": match, "word8": score})
    return by_char, by_word


def internal_pairs(rows: list[dict]) -> list[dict]:
    """Every pair of distinct v2 chats (variants excluded), ranked by char5 Jaccard."""
    base = [(row["id"], _final_request(row)) for row in rows if not row["variant_of"]]
    grams = [(case_id, text, char_ngrams(text)) for case_id, text in base if text]
    scored = []
    for i, (id_a, text_a, gram_a) in enumerate(grams):
        for id_b, text_b, gram_b in grams[i + 1 :]:
            score = jaccard(gram_a, gram_b)
            exact = normalise(text_a) == normalise(text_b)
            scored.append({"a": id_a, "b": id_b, "text_a": text_a, "text_b": text_b,
                           "char5": score, "exact": exact})  # fmt: skip
    return sorted(scored, key=lambda item: -item["char5"])


def variant_problems(rows: list[dict]) -> list[str]:
    """A variant must repeat its base chat except for tools, order and what it expects."""
    by_id = {row["id"]: row for row in rows}
    problems = []
    for row in rows:
        base_id = row["variant_of"]
        if base_id is None:
            continue
        base = by_id.get(base_id)
        if base is None:
            problems.append(f"{row['id']}: base {base_id} missing")
            continue
        for key in ("conversation", "system"):
            if row["case"][key] != base["case"][key]:
                problems.append(f"{row['id']}: {key} differs from {base_id}")
    return problems


def pair_case_problems(train_ids: set[str]) -> list[str]:
    cases, _prompts = pair_prompts()
    return [f"pair case {case} is not a v1 train case" for case in sorted(cases - train_ids)]


def pair_substring_hits(rows: list[dict], decoded: list[str]) -> list[dict]:
    hits = []
    for row in rows:
        request = normalise(_final_request(row))
        if len(request.split()) < 3:
            continue  # too short to mean anything as a substring
        if any(request in prompt for prompt in decoded):
            hits.append({"id": row["id"], "request": request})
    return hits
