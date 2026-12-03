"""BFCL (Berkeley Function Calling Leaderboard) v4, single-turn categories, in native
function-calling mode.

Categories: simple_python, multiple, parallel, parallel_multiple (AST-checked against the official
possible answers) and irrelevance, live_irrelevance (correct when the model makes no call).

Protocol, following bfcl-eval's FC handlers:
- Each function doc gets the official language hint (" Note that the provided function is in
  Python 3 syntax.") and its types are mapped to JSON Schema with the official
  ``_cast_to_openai_type`` and ``GORILLA_TO_OPENAPI``. Names keep their dots.
- No system prompt is added; the first turn of ``question`` is sent as is.
- The model's tool-call blocks are decoded to ``[{name: arguments}]`` and checked with the
  vendored official ``ast_checker``. A reply with no call, or with arguments that are not JSON,
  fails to decode, as text does in the official FC decoders.
- Irrelevance uses the official rule: success unless a call decodes to a non-empty call list.

    python bfcl.py run --arm base --per-category 4 --yes
    python bfcl.py compare --base base --arm both-pub
"""

from __future__ import annotations

import argparse
import copy
import json

import bench_common as common
from vendor.bfcl import ast_checker, bfcl_utils

DATA = common.DATA_DIR / "bfcl"
AST_CATEGORIES = ("simple_python", "multiple", "parallel", "parallel_multiple")
IRRELEVANCE_CATEGORIES = ("irrelevance", "live_irrelevance")
DEFAULT_CATEGORIES = ("simple_python", "multiple", "parallel", "irrelevance", "live_irrelevance")
MODEL_NAME = "inkling-2-mini-tinker"  # only reaches the checker's name mapping, which is off


def _read(path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _model_tool(function: dict) -> dict:
    """The declaration the model sees: the official FC type mapping, names unchanged."""
    tool = copy.deepcopy(function)
    tool["parameters"]["type"] = "object"
    tool["parameters"]["properties"] = bfcl_utils._cast_to_openai_type(
        tool["parameters"]["properties"], bfcl_utils.GORILLA_TO_OPENAPI
    )
    return tool


def _category_items(category: str) -> list[common.Item]:
    entries = _read(DATA / f"BFCL_v4_{category}.json")
    answers = {}
    if category in AST_CATEGORIES:
        answer_rows = _read(DATA / "possible_answer" / f"BFCL_v4_{category}.json")
        answers = {row["id"]: row["ground_truth"] for row in answer_rows}
    items = []
    for entry in entries:
        functions = bfcl_utils._func_doc_language_specific_pre_processing(
            copy.deepcopy(entry["function"]), category
        )
        meta = {"category": category, "functions": functions, "answer": answers.get(entry["id"])}
        tools = [_model_tool(function) for function in functions]
        items.append(common.Item(entry["id"], entry["question"][0], tools, meta))
    return items


def load_items(args: argparse.Namespace) -> list[common.Item]:
    """A fixed random slice of each category, so every category is represented."""
    chosen = []
    for category in args.categories.split(","):
        items = _category_items(category)
        chosen += common.select(items, args.per_category, args.seed)
    return chosen


def decode(parsed: dict) -> list[dict] | None:
    """[{name: arguments}] for the turn's calls; None when there is no valid call list."""
    if parsed["unparsed_tool_calls"] or not parsed["tool_calls"]:
        return None
    decoded = []
    for call in parsed["tool_calls"]:
        arguments = common.call_arguments(call)
        if not isinstance(arguments, dict):
            return None
        decoded.append({call["name"]: arguments})
    return decoded


def _irrelevance_score(decoded: list[dict] | None, parsed: dict) -> dict:
    contains_call = decoded is not None and not bfcl_utils.is_empty_output(decoded)
    attempted = bool(parsed["tool_calls"]) or parsed["unparsed_tool_calls"]
    return {
        "valid": not contains_call,
        "error_type": "irrelevance_error:decoder_success" if contains_call else None,
        "attempted_call": attempted,
    }


def _ast_score(item: common.Item, decoded: list[dict] | None) -> dict:
    if decoded is None or not bfcl_utils.is_function_calling_format_output(decoded):
        return {"valid": False, "error_type": "ast_decoder:decoder_failed"}
    result = ast_checker.ast_checker(
        item.meta["functions"],
        decoded,
        item.meta["answer"],
        ast_checker.Language.PYTHON,
        item.meta["category"],
        MODEL_NAME,
    )
    error_type = None if result["valid"] else result.get("error_type")
    return {"valid": result["valid"], "error_type": error_type}


def score(item: common.Item, row: dict) -> dict:
    parsed = row["parsed"]
    decoded = decode(parsed)
    category = item.meta["category"]
    if category in IRRELEVANCE_CATEGORIES:
        result = _irrelevance_score(decoded, parsed)
    else:
        result = _ast_score(item, decoded)
    binary = {f"{category}:correct": result["valid"], "all:correct": result["valid"]}
    if category in IRRELEVANCE_CATEGORIES:
        binary["irrelevance_any:attempted_call"] = result["attempted_call"]
    return {
        "category": category,
        "decoded": decoded,
        "ended": parsed["ended"],
        "output_tokens": len(row["tokens"]),
        **result,
        "binary": binary,
    }


def summarize(scored: list[dict]) -> dict:
    categories = sorted({row["category"] for row in scored})
    by_category = {
        category: common.rate([row["valid"] for row in scored if row["category"] == category])
        for category in categories
    }
    rates = [entry["rate"] for entry in by_category.values() if entry["rate"] is not None]
    irrelevant = [row for row in scored if row["category"] in IRRELEVANCE_CATEGORIES]
    return {
        "accuracy_by_category": by_category,
        "unweighted_mean_accuracy": sum(rates) / len(rates) if rates else None,
        "irrelevance_attempted_call": common.rate([row["attempted_call"] for row in irrelevant]),
        "truncated": common.rate([not row["ended"] for row in scored]),
        "error_types": _count(row["error_type"] for row in scored if row["error_type"]),
    }


def _count(values) -> dict:
    counts: dict = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return counts


def _mock_call(answer: dict) -> object:
    from tinker_cookbook.renderers import ToolCall

    name, options = next(iter(answer.items()))
    arguments = {key: values[0] for key, values in options.items() if values and values[0] != ""}
    body = ToolCall.FunctionBody(name=name, arguments=json.dumps(arguments))
    return ToolCall(function=body)


def mock_reply(item: common.Item) -> object:
    """A correct reply: the first allowed answer for AST items, plain text for irrelevance."""
    from tinker_cookbook.renderers import Message, TextPart, ThinkingPart

    thinking = ThinkingPart(type="thinking", thinking="Mock reasoning.")
    if item.meta["answer"] is None:
        text = TextPart(type="text", text="None of the given functions can do that.")
        return Message(role="assistant", content=[thinking, text])
    calls = [_mock_call(answer) for answer in item.meta["answer"]]
    return Message(role="assistant", content=[thinking], tool_calls=calls)


def add_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--categories", default=",".join(DEFAULT_CATEGORIES))
    parser.add_argument("--per-category", type=int, help="items per category (default: all)")


BENCH = common.Bench(
    name="bfcl",
    load_items=load_items,
    score=score,
    summarize=summarize,
    mock_reply=mock_reply,
    max_tokens=4096,
    add_args=add_args,
)

if __name__ == "__main__":
    common.main(BENCH)
