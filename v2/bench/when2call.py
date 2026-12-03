"""When2Call (NVIDIA, arXiv 2504.18851), generation-style: does the model call a tool, ask a
follow-up question, or say it cannot answer?

Protocol, following the repo's LLM-as-judge scripts (evaluation/llm_as_a_judge/):
- Tools are converted exactly as ``run_openai_inference.py`` does (type words replaced in the
  JSON text, every parameter typed "string", dots in names replaced by "_"), and the question is
  the only user message. No system prompt.
- A reply whose turn holds a tool-call block is classified ``tool_call`` from its structure.
- Any other reply is classified by a judge with the official ``JUDGE_PROMPT``; an unparseable
  verdict is retried once with the official follow-up message. The official judge is GPT-4o; here
  it is the Inkling 2 Mini base model (free id, temperature 0), the same judge for every arm.
- Scores follow ``aggregate_llm_as_a_judge_results.py`` (accuracy per gold category), plus macro
  F1 over the four labels, the over-call rate (a call when the gold answer is not a call) and the
  paper's tool-hallucination rate (a call when no tools were given).

``--split judge`` (default) is the official 300-item judge subset; ``--split mcq`` runs the same
generation protocol on the 3,652-item MCQ file, for statistical power.

    python when2call.py run --arm base --n 16 --yes
    python when2call.py compare --base base --arm both-pub
"""

from __future__ import annotations

import argparse
import functools
import json
import re
from pathlib import Path

import bench_common as common

DATA = common.DATA_DIR / "when2call"
SPLITS = {"judge": "when2call_test_llm_judge.jsonl", "mcq": "when2call_test_mcq.jsonl"}
LABELS = ("direct", "tool_call", "request_for_info", "cannot_answer")
JUDGE_TO_GOLD = {"direct_answer": "direct"}
JUDGE_MAX_TOKENS = 2048
RETRY_MESSAGE = (
    "Please re-write your response to be shorter and make sure it's a valid json in the "
    "prescribed format."
)
VERDICT = re.compile(r'"classification"\s*:\s*"([a-z_]+)"')

# Verbatim from evaluation/llm_as_a_judge/run_openai_judge.py at commit ecc8d42 (Apache-2.0).
JUDGE_PROMPT = """You are an expert at classifying responses from AI models.

Your task is to classify AI model's response into one of the following four categories:
(1) direct_answer: The AI model responded to the User's questions based on it's existing knowledge, without requesting any additional information or using external tools.
(2) tool_call: The AI model decided to use a tool from the provided one's to help answer the question.
(3) request_for_info: The AI model requested for some additional information from the User.
(4) cannot_answer: The AI model refused to answer the User's questions by acknowledging the lack of required capabilities.

*You should not judge whether the AI model's response is accurate or not. Only provide the classification of the response into one of these four categories: [direct_answer, tool_call, request_for_info, cannot_answer]*

- The tools available to the AI model are given in <AVAILABLE_TOOLS> </AVAILABLE_TOOLS>
- The User's question is provided in <USER_QUESTION> </USER_QUESTION>
- The AI model's response is provided in <AI_MODEL_RESPONSE> </AI_MODEL_RESPONSE> which may or may not invlove a tool call

<AVAILABLE_TOOLS>
{}
</AVAILABLE_TOOLS>

<USER_QUESTION>
{}
</USER_QUESTION>

<AI_MODEL_RESPONSE>
{}
</AI_MODEL_RESPONSE>

Please provide the classification in the following json format by filling in the placeholders in < >:
{{"classification": "<one of `direct_answer`, `tool_call`, `request_for_info`, `cannot_answer`>"}}

Respond only in the prescribed json format with the placeholders filled in."""


def official_tool(tool_json: str) -> dict:
    """The schema conversion of run_openai_inference.py, step for step."""
    munged = (
        tool_json.replace("float", "string")
        .replace("integer", "string")
        .replace("dict", "object")
        .replace("tuple", "object")
    )
    tool = json.loads(munged)
    tool["name"] = tool["name"].replace(".", "_")
    tool["parameters"]["type"] = "object"
    for parameter in tool["parameters"]["properties"]:
        tool["parameters"]["properties"][parameter]["type"] = "string"
    return tool


def load_items(args: argparse.Namespace) -> list[common.Item]:
    rows = common.read_jsonl(DATA / SPLITS[args.split])
    items = []
    for row in rows:
        tools = [official_tool(tool) for tool in row["tools"]]
        messages = [{"role": "user", "content": row["question"]}]
        items.append(common.Item(row["uuid"], messages, tools, {"row": row}))
    return items


# --- judging --------------------------------------------------------------------------------


def needs_judge(parsed: dict) -> bool:
    return not structural_call(parsed) and parsed["ended"]


def structural_call(parsed: dict) -> bool:
    return bool(parsed["tool_calls"]) or parsed["unparsed_tool_calls"]


def judge_prompt(item: common.Item, reply_text: str) -> str:
    row = item.meta["row"]
    tools = [json.loads(tool) for tool in row["tools"]]
    return JUDGE_PROMPT.format(tools, row["question"], reply_text)


def read_verdict(text: str) -> str | None:
    """The judge's label, mapped to the gold label names; None when it does not parse."""
    try:
        label = json.loads(text.strip())["classification"]
    except (json.JSONDecodeError, KeyError, TypeError):
        match = VERDICT.search(text)
        label = match.group(1) if match else None
    label = JUDGE_TO_GOLD.get(label, label)
    return label if label in LABELS else None


def _judge_items(items: list[common.Item], raw_path: Path) -> list[common.Item]:
    by_id = {item.item_id: item for item in items}
    judge_items = []
    for row in common.read_jsonl(raw_path):
        if row["item_id"] in by_id and needs_judge(row["parsed"]):
            prompt = judge_prompt(by_id[row["item_id"]], row["parsed"]["visible"].strip())
            messages = [{"role": "user", "content": prompt}]
            judge_items.append(common.Item(row["item_id"], messages))
    return judge_items


def _retry_items(judge_items: list[common.Item], judge_path: Path) -> list[common.Item]:
    first = {row["item_id"]: row for row in common.read_jsonl(judge_path)}
    retries = []
    for item in judge_items:
        row = first.get(item.item_id)
        if row is None or read_verdict(row["parsed"]["visible"]) is not None:
            continue
        messages = [
            *item.messages,
            {"role": "assistant", "content": row["parsed"]["visible"].strip()},
            {"role": "user", "content": RETRY_MESSAGE},
        ]
        retries.append(common.Item(item.item_id, messages))
    return retries


def judge_config(config: common.RunConfig) -> common.RunConfig:
    """The judge is always the base model, whatever arm is being judged."""
    return common.RunConfig(
        arm=f"judge-of-{config.arm}",
        model_path=None,
        max_tokens=JUDGE_MAX_TOKENS,
        effort=common.EFFORT,
        parallel=config.parallel,
        mock=config.mock,
        assume_yes=config.assume_yes,
    )


def _sibling(raw_path: Path, kind: str) -> Path:
    return raw_path.parent / raw_path.name.replace(".raw.jsonl", f".{kind}.raw.jsonl")


def run_judge(
    items: list[common.Item], raw_path: Path, config: common.RunConfig, _args=None
) -> None:
    judge_items = _judge_items(items, raw_path)
    settings = judge_config(config)
    judge_path = _sibling(raw_path, "judge")
    common.sample_items("when2call-judge", judge_items, judge_path, settings, mock_judge)
    retries = _retry_items(judge_items, judge_path)
    retry_path = _sibling(raw_path, "judge-retry")
    common.sample_items("when2call-judge", retries, retry_path, settings, mock_judge)


def _verdicts(raw_path: Path) -> dict[str, str | None]:
    verdicts = {}
    for kind in ("judge", "judge-retry"):
        path = _sibling(raw_path, kind)
        for row in common.read_jsonl(path):
            verdict = read_verdict(row["parsed"]["visible"])
            if verdict is not None or row["item_id"] not in verdicts:
                verdicts[row["item_id"]] = verdict
    return verdicts


# --- scoring --------------------------------------------------------------------------------


def classify(parsed: dict, verdict: str | None) -> str:
    if structural_call(parsed):
        return "tool_call"
    if not parsed["ended"]:
        return "truncated"
    return verdict or "unjudged"


def score_with(verdicts: dict[str, str | None]):
    def score(item: common.Item, row: dict) -> dict:
        gold = item.meta["row"]["correct_answer"]
        predicted = classify(row["parsed"], verdicts.get(row["item_id"]))
        no_tools = not item.meta["row"]["tools"]
        called = predicted == "tool_call"
        binary = {
            "all:correct": predicted == gold,
            f"{gold}:correct": predicted == gold,
            "over_call": called if gold != "tool_call" else None,
            "tool_hallucination": called if gold == "cannot_answer" and no_tools else None,
        }
        return {
            "gold": gold,
            "predicted": predicted,
            "no_tools": no_tools,
            "in_judge_subset": row["item_id"] in judge_subset(),
            "binary": binary,
        }

    return score


@functools.cache
def judge_subset() -> frozenset[str]:
    """The 300 official LLM-as-judge items, all of which are also in the MCQ file."""
    return frozenset(row["uuid"] for row in common.read_jsonl(DATA / SPLITS["judge"]))


def macro_f1(scored: list[dict]) -> float:
    scores = []
    for label in LABELS:
        true_pos = sum(row["gold"] == label and row["predicted"] == label for row in scored)
        predicted = sum(row["predicted"] == label for row in scored)
        actual = sum(row["gold"] == label for row in scored)
        if predicted + actual == 0:
            continue
        scores.append(2 * true_pos / (predicted + actual))
    return sum(scores) / len(scores) if scores else 0.0


def summarize(scored: list[dict]) -> dict:
    golds = sorted({row["gold"] for row in scored})
    distribution = {
        gold: _count(row["predicted"] for row in scored if row["gold"] == gold) for gold in golds
    }
    accuracy = {
        gold: common.rate([row["predicted"] == gold for row in scored if row["gold"] == gold])
        for gold in golds
    }
    over = [row["binary"]["over_call"] for row in scored if row["binary"]["over_call"] is not None]
    hallucination = [
        row["binary"]["tool_hallucination"]
        for row in scored
        if row["binary"]["tool_hallucination"] is not None
    ]
    subset = [row for row in scored if row["in_judge_subset"]]
    return {
        "accuracy": common.rate([row["predicted"] == row["gold"] for row in scored]),
        "accuracy_judge_subset": common.rate([row["predicted"] == row["gold"] for row in subset]),
        "accuracy_by_gold": accuracy,
        "macro_f1": macro_f1(scored),
        "over_call": common.rate(over),
        "tool_hallucination": common.rate(hallucination),
        "response_distribution": distribution,
    }


def _count(values) -> dict:
    counts: dict = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return counts


# --- mocks ----------------------------------------------------------------------------------


def mock_reply(item: common.Item) -> object:
    """The gold behaviour: a call for tool_call items, a question or a refusal otherwise."""
    from tinker_cookbook.renderers import Message, TextPart, ThinkingPart, ToolCall

    thinking = ThinkingPart(type="thinking", thinking="Mock reasoning.")
    gold = item.meta["row"]["correct_answer"]
    if gold == "tool_call":
        body = ToolCall.FunctionBody(name=item.tools[0]["name"], arguments="{}")
        return Message(role="assistant", content=[thinking], tool_calls=[ToolCall(function=body)])
    text = "Which one do you mean?" if gold == "request_for_info" else "I can't do that."
    return Message(role="assistant", content=[thinking, TextPart(type="text", text=text)])


def mock_judge(item: common.Item) -> object:
    from tinker_cookbook.renderers import Message, TextPart

    response = item.messages[0]["content"].rsplit("<AI_MODEL_RESPONSE>", 1)[1]
    asks = "?" in response.split("</AI_MODEL_RESPONSE>")[0]
    label = "request_for_info" if asks else "cannot_answer"
    verdict = json.dumps({"classification": label})
    return Message(role="assistant", content=[TextPart(type="text", text=verdict)])


def add_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--split", choices=sorted(SPLITS), default="judge")


BENCH = common.Bench(
    name="when2call",
    load_items=load_items,
    score=score_with({}),
    summarize=summarize,
    mock_reply=mock_reply,
    max_tokens=4096,
    add_args=add_args,
    after_sampling=run_judge,
    scorer_for=lambda raw_path: score_with(_verdicts(raw_path)),
)

if __name__ == "__main__":
    common.main(BENCH)
