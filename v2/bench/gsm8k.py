"""GSM8K (Cobbe et al. 2021), test split, a fixed random slice, exact match on the final number.

Prompt and scoring follow lm-eval's ``gsm8k-cot-llama`` task (lm-evaluation-harness commit
d6de816): its instruction text as the only user message, then exact match after its two filters,
"strict-match" (the number after "The final answer is") and "flexible-extract" (the last number
in the reply), with its ``regexes_to_ignore`` and ``ignore_case``. The task's 8-shot examples
are not used (zero-shot); only the reply's visible text is scored.

    python gsm8k.py run --arm base --n 16 --yes
    python gsm8k.py compare --base base --arm both-pub
"""

from __future__ import annotations

import argparse
import re

import bench_common as common

DATA = common.DATA_DIR / "gsm8k" / "test.jsonl"
PROMPT = (
    "Given the following problem, reason and give a final answer to the problem.\n"
    "Problem: {question}\n"
    'Your response should end with "The final answer is [answer]" where [answer] is the '
    "response to the problem.\n"
)
STRICT = re.compile(r"The final answer is ((-?[$0-9.,]{2,})|(-?[0-9]+))")
FLEXIBLE = re.compile(r"(-?[$0-9.,]{2,})|(-?[0-9]+)")
IGNORE = [re.compile(pattern) for pattern in (",", r"\$", r"(?s).*#### ", r"\.$")]
INVALID = "[invalid]"


def load_items(args: argparse.Namespace) -> list[common.Item]:
    items = []
    for index, row in enumerate(common.read_jsonl(DATA)):
        content = PROMPT.format(question=row["question"])
        messages = [{"role": "user", "content": content}]
        target = row["answer"].split("####")[-1].strip()
        items.append(common.Item(f"gsm8k_test_{index:04d}", messages, None, {"target": target}))
    return items


def extract(pattern: re.Pattern, text: str) -> str:
    """lm-eval's RegexFilter with group_select=-1: the last match, its first non-empty group."""
    matches = pattern.findall(text)
    if not matches:
        return INVALID
    match = matches[-1]
    if isinstance(match, tuple):
        match = next((group for group in match if group), INVALID)
    return match.strip()


def normalise(text: str) -> str:
    for pattern in IGNORE:
        text = pattern.sub("", text)
    return text.lower()


def exact_match(prediction: str, target: str) -> bool:
    return normalise(prediction) == normalise(target)


def score(item: common.Item, row: dict) -> dict:
    visible = row["parsed"]["visible"]
    strict = extract(STRICT, visible)
    flexible = extract(FLEXIBLE, visible)
    target = item.meta["target"]
    return {
        "target": target,
        "strict_prediction": strict,
        "flexible_prediction": flexible,
        "ended": row["parsed"]["ended"],
        "output_tokens": len(row["tokens"]),
        "binary": {
            "strict_match": exact_match(strict, target),
            "flexible_extract": exact_match(flexible, target),
        },
    }


def summarize(scored: list[dict]) -> dict:
    return {
        "strict_match": common.rate([row["binary"]["strict_match"] for row in scored]),
        "flexible_extract": common.rate([row["binary"]["flexible_extract"] for row in scored]),
        "truncated": common.rate([not row["ended"] for row in scored]),
    }


def mock_reply(item: common.Item) -> object:
    from tinker_cookbook.renderers import Message, TextPart, ThinkingPart

    thinking = ThinkingPart(type="thinking", thinking="Mock reasoning.")
    text = TextPart(type="text", text=f"Working it out. The final answer is {item.meta['target']}")
    return Message(role="assistant", content=[thinking, text])


BENCH = common.Bench(
    name="gsm8k",
    load_items=load_items,
    score=score,
    summarize=summarize,
    mock_reply=mock_reply,
    max_tokens=8192,
)

if __name__ == "__main__":
    common.main(BENCH)
