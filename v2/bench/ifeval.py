"""IFEval (Zhou et al. 2023, arXiv 2311.07911): verifiable instruction following.

Prompts: the Hugging Face ``google/IFEval`` file (541 prompts), the copy lm-eval reads. Checker:
lm-eval's port of Google's ``instruction_following_eval`` (vendor/ifeval_lm, only its import
paths changed). Each prompt is the only user message, no system prompt, greedy decoding. Only the
reply's visible text is checked; the thinking block is not part of the response.

Reports the four official numbers: prompt-level and instruction-level accuracy, strict and loose.
The paired comparison uses the prompt-level ones, since instructions within a prompt are not
independent.

    python ifeval.py run --arm base --n 16 --yes
    python ifeval.py compare --base base --arm both-pub
"""

from __future__ import annotations

import argparse

import bench_common as common
from vendor.ifeval_lm import utils as ifeval_utils

DATA = common.DATA_DIR / "ifeval" / "hf_ifeval_input_data.jsonl"


def load_items(args: argparse.Namespace) -> list[common.Item]:
    items = []
    for row in common.read_jsonl(DATA):
        messages = [{"role": "user", "content": row["prompt"]}]
        items.append(common.Item(str(row["key"]), messages, None, {"row": row}))
    return items


def score(item: common.Item, row: dict) -> dict:
    response = row["parsed"]["visible"]
    result = ifeval_utils.process_results(item.meta["row"], [response])
    return {
        "ended": row["parsed"]["ended"],
        "output_tokens": len(row["tokens"]),
        "inst_strict": result["inst_level_strict_acc"],
        "inst_loose": result["inst_level_loose_acc"],
        "binary": {
            "prompt_strict": result["prompt_level_strict_acc"],
            "prompt_loose": result["prompt_level_loose_acc"],
        },
    }


def summarize(scored: list[dict]) -> dict:
    instructions_strict = [value for row in scored for value in row["inst_strict"]]
    instructions_loose = [value for row in scored for value in row["inst_loose"]]
    return {
        "prompt_level_strict": common.rate([row["binary"]["prompt_strict"] for row in scored]),
        "inst_level_strict": common.rate(instructions_strict),
        "prompt_level_loose": common.rate([row["binary"]["prompt_loose"] for row in scored]),
        "inst_level_loose": common.rate(instructions_loose),
        "truncated": common.rate([not row["ended"] for row in scored]),
    }


def mock_reply(item: common.Item) -> object:
    from tinker_cookbook.renderers import Message, TextPart, ThinkingPart

    thinking = ThinkingPart(type="thinking", thinking="Mock reasoning.")
    text = TextPart(type="text", text="This is a short mock reply without any commas.")
    return Message(role="assistant", content=[thinking, text])


BENCH = common.Bench(
    name="ifeval",
    load_items=load_items,
    score=score,
    summarize=summarize,
    mock_reply=mock_reply,
    max_tokens=8192,
)

if __name__ == "__main__":
    common.main(BENCH)
