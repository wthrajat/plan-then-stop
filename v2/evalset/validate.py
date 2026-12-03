"""Validate cases_v2.jsonl: schema, rendering through v1's renderer, and leakage.

    ../../../.venv/bin/python -I validate.py            # everything; writes validate_report.json
    ../../../.venv/bin/python -I validate.py --no-render  # skip the tokenizer

Exits non-zero on any hard failure. Near-duplicates between CHAR5_FLAG and CHAR5_FAIL are
listed for a human read, not failed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import leakage  # noqa: E402
from load import CASES_PATH, load_rows, to_case  # noqa: E402

REPORT = HERE / "validate_report.json"
GROUP_EXPECT = {"clarify": "either", "direct": "text", "no_tools": "text", "agentic": "call"}
LANGUAGES = {"en", "hi", "es", "de", "zh", "ja"}
SOURCES = {"wildchat", "in3", "authored"}
ROW_KEYS = {"id", "group", "source", "source_ref", "licence", "language", "domain",
            "history_messages", "history_kind", "tool_config", "clarifier", "system_kind",
            "variant_of", "tags", "case"}  # fmt: skip
CHAR5_FAIL = 0.7
WORD8_FAIL = 0.5


# --- schema -----------------------------------------------------------------------------


def _tool_problems(row: dict) -> list[str]:
    case, problems = row["case"], []
    names = [tool["name"] for tool in case["tools"]]
    if len(names) != len(set(names)):
        problems.append("duplicate tool names")
    for tool in case["tools"]:
        if tool.get("parameters", {}).get("type") != "object":
            problems.append(f"tool {tool['name']} has no object schema")
    for message in case["conversation"]:
        for call in message.get("tool_calls", []):
            problems += _call_problems(call, case["tools"], names)
    return problems


def _call_problems(call: dict, tools: list[dict], names: list[str]) -> list[str]:
    name = call["function"]["name"]
    if name not in names:
        return [f"history calls undeclared tool {name}"]
    arguments = json.loads(call["function"]["arguments"])
    required = next(t for t in tools if t["name"] == name)["parameters"].get("required", [])
    missing = [key for key in required if key not in arguments]
    return [f"call to {name} misses {missing}"] if missing else []


def _conversation_problems(row: dict) -> list[str]:
    conversation, problems = row["case"]["conversation"], []
    if not conversation or conversation[0]["role"] != "user":
        problems.append("conversation must start with a user message")
    last = conversation[-1]["role"] if conversation else None
    if last not in ("user", "tool"):
        problems.append(f"conversation ends with {last}")
    if row["history_messages"] != len(conversation) - (1 if last == "user" else 0):
        problems.append("history_messages does not match the conversation")
    return problems


def row_problems(row: dict) -> list[str]:
    problems = []
    if set(row) != ROW_KEYS:
        problems.append(f"keys differ: {sorted(set(row) ^ ROW_KEYS)}")
        return problems
    if GROUP_EXPECT.get(row["group"]) != row["case"]["expect"]:
        problems.append(f"group {row['group']} with expect {row['case']['expect']}")
    if row["language"] not in LANGUAGES or row["source"] not in SOURCES:
        problems.append("unknown language or source")
    if not row["licence"] or (row["source"] != "authored" and not row["source_ref"]):
        problems.append("missing licence or source_ref")
    if row["id"] != row["case"]["case_id"]:
        problems.append("id differs from case_id")
    if row["group"] in ("clarify", "direct") and not row["case"]["tools"]:
        problems.append("tool group without tools")
    if row["group"] == "no_tools" and row["case"]["tools"]:
        problems.append("no_tools case declares tools")
    try:
        to_case(row)
    except TypeError as error:
        problems.append(f"not a v1 Case: {error}")
    return problems + _tool_problems(row) + _conversation_problems(row)


def schema_report(rows: list[dict]) -> dict:
    ids = [row["id"] for row in rows]
    problems = {row["id"]: row_problems(row) for row in rows}
    problems = {case_id: found for case_id, found in problems.items() if found}
    duplicates = sorted({case_id for case_id in ids if ids.count(case_id) > 1})
    return {"rows": len(rows), "problems": problems, "duplicate_ids": duplicates}


# --- render -----------------------------------------------------------------------------


def render_report(rows: list[dict]) -> dict:
    from render import prompt_tokens

    lengths, failures = {}, {}
    for row in rows:
        try:
            lengths[row["id"]] = len(prompt_tokens(to_case(row)))
        except Exception as error:  # report every failure, not just the first
            failures[row["id"]] = repr(error)
    values = sorted(lengths.values())
    summary = {"min": values[0], "median": values[len(values) // 2], "max": values[-1]}
    return {"rendered": len(lengths), "failures": failures, "prompt_tokens": summary}


# --- leakage ----------------------------------------------------------------------------


def leakage_report(rows: list[dict], decode_pairs: bool) -> dict:
    from cases import train_cases

    v1 = leakage.v1_messages()
    v1_texts = sorted(v1)
    exact = leakage.exact_hits(rows, v1)
    by_char, by_word = leakage.near_hits(rows, v1_texts)
    internal = leakage.internal_pairs(rows)
    train_ids = {case.case_id for case in train_cases()}
    report = {
        "v1_cases": len(leakage.v1_cases()),
        "v1_distinct_messages": len(v1),
        "v1_systems_reused": sorted(
            {row["case"]["system"] for row in rows if row["case"]["system"]
             and leakage.normalise(row["case"]["system"]) in leakage.v1_systems()}
        ),  # fmt: skip
        "exact_final_requests": [hit for hit in exact if hit["final_request"]],
        "exact_history_messages": [hit for hit in exact if not hit["final_request"]],
        "char5_top": sorted(by_char, key=lambda item: -item["char5"])[:15],
        "word8_top": sorted(by_word, key=lambda item: -item["word8"])[:10],
        "internal_exact": [pair for pair in internal if pair["exact"]],
        "internal_top": internal[:15],
        "variant_problems": leakage.variant_problems(rows),
        "pair_case_problems": leakage.pair_case_problems(train_ids),
        "pair_files": [str(path.relative_to(leakage.V1)) for path in leakage._pair_files()],
    }
    if decode_pairs:
        decoded = leakage.decoded_pair_prompts()
        report["pair_prompts_decoded"] = len(decoded)
        report["pair_substring_hits"] = leakage.pair_substring_hits(rows, decoded)
    return report


def leakage_failures(report: dict) -> list[str]:
    failures = []
    for key in ("exact_final_requests", "internal_exact", "variant_problems",
                "pair_case_problems", "pair_substring_hits", "v1_systems_reused"):  # fmt: skip
        if report.get(key):
            failures.append(f"{key}: {len(report[key])}")
    if report["char5_top"] and report["char5_top"][0]["char5"] >= CHAR5_FAIL:
        failures.append(f"char5 >= {CHAR5_FAIL} against v1")
    if report["word8_top"] and report["word8_top"][0]["word8"] >= WORD8_FAIL:
        failures.append(f"word8 >= {WORD8_FAIL} against v1")
    if report["internal_top"] and report["internal_top"][0]["char5"] >= CHAR5_FAIL:
        failures.append(f"internal char5 >= {CHAR5_FAIL}")
    return failures


# --- main -------------------------------------------------------------------------------


def validate(path: Path, render: bool, decode_pairs: bool) -> tuple[dict, list[str]]:
    rows = load_rows(path)
    report = {"schema": schema_report(rows), "leakage": leakage_report(rows, decode_pairs)}
    failures = leakage_failures(report["leakage"])
    if report["schema"]["problems"] or report["schema"]["duplicate_ids"]:
        failures.append("schema problems")
    if render:
        report["render"] = render_report(rows)
        if report["render"]["failures"]:
            failures.append(f"render failures: {len(report['render']['failures'])}")
    return report, failures


def _print_summary(report: dict, failures: list[str]) -> None:
    leak = report["leakage"]
    print(f"rows: {report['schema']['rows']}; schema problems: {len(report['schema']['problems'])}")
    if "render" in report:
        print(f"rendered: {report['render']['rendered']}; tokens {report['render']['prompt_tokens']}")
    print(f"v1 cases {leak['v1_cases']}, distinct v1 messages {leak['v1_distinct_messages']}")
    print(f"exact final-request matches with v1: {len(leak['exact_final_requests'])}")
    print(f"exact history-message matches with v1: {len(leak['exact_history_messages'])}")
    print(f"max char5 vs v1: {leak['char5_top'][0]['char5']:.3f}  {leak['char5_top'][0]}")
    print(f"max word8 vs v1: {leak['word8_top'][0]['word8']:.3f}")
    print(f"max char5 inside v2: {leak['internal_top'][0]['char5']:.3f}  {leak['internal_top'][0]}")
    if "pair_substring_hits" in leak:
        print(f"pair prompts decoded {leak['pair_prompts_decoded']}, "
              f"substring hits {len(leak['pair_substring_hits'])}")  # fmt: skip
    print("FAIL: " + "; ".join(failures) if failures else "OK")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=Path, default=CASES_PATH)
    parser.add_argument("--no-render", action="store_true")
    parser.add_argument("--no-decode-pairs", action="store_true")
    args = parser.parse_args()
    render = not args.no_render
    report, failures = validate(args.cases, render, render and not args.no_decode_pairs)
    REPORT.write_text(json.dumps({**report, "failures": failures}, indent=1, ensure_ascii=False))
    _print_summary(report, failures)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
