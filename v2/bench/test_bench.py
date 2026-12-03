"""Offline tests for the benchmark harnesses. Nothing here contacts Tinker.

../../../.venv/bin/python -m unittest test_bench -v
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import bench_common as common
import bfcl
import gsm8k
import ifeval
import when2call


def _turn(message) -> list[int]:
    """A sampled turn as the model would write it, without the end-of-turn token."""
    from tinker_cookbook.renderers import Message

    renderer, _tokenizer = common.load_renderer()
    user = Message(role="user", content="Hi")
    prefix = len(renderer.build_generation_prompt([user]).to_ints())
    return renderer.build_supervised_example([user, message])[0].to_ints()[prefix:-1]


def _call_message(calls: list[tuple[str, dict]], text: str | None = None):
    from tinker_cookbook.renderers import Message, TextPart, ThinkingPart, ToolCall

    content = [ThinkingPart(type="thinking", thinking="plan")]
    if text:
        content.append(TextPart(type="text", text=text))
    tool_calls = [
        ToolCall(function=ToolCall.FunctionBody(name=name, arguments=json.dumps(arguments)))
        for name, arguments in calls
    ]
    return Message(role="assistant", content=content, tool_calls=tool_calls)


def _row(message, stop_type: str = "stop") -> dict:
    tokens = _turn(message)
    return {
        "tokens": tokens,
        "stop_type": stop_type,
        "parsed": common.parse_turn(tokens, stop_type),
    }


def _quiet(function, *args):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args)


class CommonTests(unittest.TestCase):
    def test_prompt_puts_tools_before_system(self):
        tools = [{"name": "f", "description": "d", "parameters": {"type": "object"}}]
        messages = [{"role": "system", "content": "SYS"}, {"role": "user", "content": "hi"}]
        _renderer, tokenizer = common.load_renderer()
        text = tokenizer.decode(common.prompt_tokens(common.Item("x", messages, tools)))
        self.assertLess(text.index("tool_declare"), text.index("SYS"))
        self.assertIn("Thinking effort level: 0.9", text)

    def test_parse_turn_reads_parallel_calls(self):
        message = _call_message([("get", {"city": "Paris"}), ("get", {"city": "Rome"})])
        parsed = _row(message)["parsed"]
        self.assertEqual([call["name"] for call in parsed["tool_calls"]], ["get", "get"])
        self.assertEqual(json.loads(parsed["tool_calls"][1]["arguments"]), {"city": "Rome"})
        self.assertEqual(parsed["thinking"], "plan")
        self.assertTrue(parsed["ended"])

    def test_parse_turn_marks_truncation(self):
        from tinker_cookbook.renderers import Message, ThinkingPart

        message = Message(
            role="assistant", content=[ThinkingPart(type="thinking", thinking="x" * 50)]
        )
        tokens = _turn(message)[:-3]
        self.assertFalse(common.parse_turn(tokens, "length")["ended"])

    def test_select_is_fixed_and_nested_by_seed(self):
        items = [common.Item(f"i{index:03d}", []) for index in range(100)]
        first = [item.item_id for item in common.select(items, 10, seed=3)]
        self.assertEqual(first, [item.item_id for item in common.select(items, 10, seed=3)])
        self.assertNotEqual(first, [item.item_id for item in common.select(items, 10, seed=4)])
        self.assertEqual(len(common.select(items, None, seed=0)), 100)

    def test_paired_counts_discordant_items(self):
        base = {"a": True, "b": True, "c": False, "d": True}
        arm = {"a": True, "b": False, "c": False, "d": False, "e": True}
        result = common.paired(base, arm)
        self.assertEqual((result["n"], result["only_base"], result["only_arm"]), (4, 2, 0))
        self.assertAlmostEqual(result["diff"], -0.5)
        self.assertEqual(result["p_mcnemar"], 0.5)

    def test_mcnemar_items_needed(self):
        self.assertEqual(common.mcnemar_items_needed(0.10, 0.03), 870)
        self.assertLess(common.mcnemar_items_needed(0.06, 0.03), 600)


class BfclTests(unittest.TestCase):
    @staticmethod
    def _items(category: str) -> list[common.Item]:
        args = argparse.Namespace(categories=category, per_category=None, seed=0)
        return bfcl.load_items(args)

    def test_tool_declaration_uses_official_mapping(self):
        item = next(i for i in self._items("simple_python") if i.item_id == "simple_python_0")
        tool = item.tools[0]
        self.assertEqual(tool["parameters"]["type"], "object")
        self.assertEqual(tool["parameters"]["properties"]["base"]["type"], "integer")
        self.assertTrue(
            tool["description"].endswith("Note that the provided function is in Python 3 syntax.")
        )
        self.assertEqual(item.meta["functions"][0]["parameters"]["type"], "dict")

    def test_first_allowed_answer_passes_the_official_checker(self):
        passed = total = 0
        for category in bfcl.AST_CATEGORIES:
            for item in self._items(category):
                answers = item.meta["answer"]
                if any(
                    isinstance(v[0], dict)
                    for a in answers
                    for o in a.values()
                    for v in o.values()
                    if v
                ):
                    continue  # nested dict answers need the checker's per-key options; skipped
                calls = [bfcl._mock_call(answer) for answer in answers]
                parsed = {
                    "tool_calls": [
                        {"name": c.function.name, "arguments": c.function.arguments} for c in calls
                    ],
                    "unparsed_tool_calls": False,
                    "ended": True,
                }
                total += 1
                passed += bfcl._ast_score(item, bfcl.decode(parsed))["valid"]
        self.assertGreater(total, 900)
        self.assertGreaterEqual(passed / total, 0.99)

    def test_wrong_value_and_wrong_name_fail(self):
        item = next(i for i in self._items("simple_python") if i.item_id == "simple_python_0")
        wrong_value = _row(_call_message([("calculate_triangle_area", {"base": 11, "height": 5})]))
        wrong_name = _row(_call_message([("triangle_area", {"base": 10, "height": 5})]))
        right = _row(_call_message([("calculate_triangle_area", {"base": 10, "height": 5})]))
        self.assertFalse(bfcl.score(item, wrong_value)["valid"])
        self.assertFalse(bfcl.score(item, wrong_name)["valid"])
        self.assertTrue(bfcl.score(item, right)["valid"])

    def test_text_reply_fails_ast_and_passes_irrelevance(self):
        from tinker_cookbook.renderers import Message, TextPart

        text = _row(Message(role="assistant", content=[TextPart(type="text", text="I can't.")]))
        ast_item = self._items("simple_python")[0]
        irrelevant = self._items("irrelevance")[0]
        self.assertEqual(bfcl.score(ast_item, text)["error_type"], "ast_decoder:decoder_failed")
        self.assertTrue(bfcl.score(irrelevant, text)["valid"])
        call = _row(_call_message([(irrelevant.tools[0]["name"], {})]))
        scored = bfcl.score(irrelevant, call)
        self.assertFalse(scored["valid"])
        self.assertTrue(scored["binary"]["irrelevance_any:attempted_call"])

    def test_parallel_order_does_not_matter(self):
        item = next(i for i in self._items("parallel") if i.item_id == "parallel_0")
        calls = [bfcl._mock_call(answer) for answer in reversed(item.meta["answer"])]
        pairs = [(c.function.name, json.loads(c.function.arguments)) for c in calls]
        self.assertTrue(bfcl.score(item, _row(_call_message(pairs)))["valid"])


class When2CallTests(unittest.TestCase):
    def test_official_tool_conversion(self):
        raw = json.dumps(
            {
                "name": "a.b",
                "description": "a dict of integer",
                "parameters": {"type": "dict", "properties": {"n": {"type": "integer"}}},
            }
        )
        tool = when2call.official_tool(raw)
        self.assertEqual(tool["name"], "a_b")
        self.assertEqual(tool["description"], "a object of string")
        self.assertEqual(
            tool["parameters"], {"type": "object", "properties": {"n": {"type": "string"}}}
        )

    def test_read_verdict(self):
        self.assertEqual(when2call.read_verdict('{"classification": "direct_answer"}'), "direct")
        self.assertEqual(
            when2call.read_verdict('```json\n{"classification": "cannot_answer"}\n```'),
            "cannot_answer",
        )
        self.assertIsNone(when2call.read_verdict("no idea"))

    def test_judge_prompt_matches_official_format(self):
        args = argparse.Namespace(split="judge")
        item = when2call.load_items(args)[0]
        prompt = when2call.judge_prompt(item, "Sorry.")
        self.assertIn(
            "<USER_QUESTION>\n" + item.meta["row"]["question"] + "\n</USER_QUESTION>", prompt
        )
        self.assertTrue(
            prompt.endswith(
                "Respond only in the prescribed json format with the placeholders filled in."
            )
        )
        self.assertIn('{"classification": "<one of', prompt)

    def test_classify_prefers_structure(self):
        call = {
            "tool_calls": [{"name": "f", "arguments": "{}"}],
            "unparsed_tool_calls": False,
            "ended": True,
        }
        text = {"tool_calls": [], "unparsed_tool_calls": False, "ended": True}
        self.assertEqual(when2call.classify(call, "cannot_answer"), "tool_call")
        self.assertEqual(when2call.classify(text, "request_for_info"), "request_for_info")
        self.assertEqual(when2call.classify({**text, "ended": False}, None), "truncated")
        self.assertEqual(when2call.classify(text, None), "unjudged")

    def test_macro_f1(self):
        rows = [
            {"gold": "tool_call", "predicted": "tool_call"},
            {"gold": "cannot_answer", "predicted": "tool_call"},
        ]
        self.assertAlmostEqual(when2call.macro_f1(rows), (2 / 3 + 0) / 2)


class IfevalTests(unittest.TestCase):
    def test_official_gpt4_responses_reproduce_the_paper(self):
        """The paper's Table 3 GPT-4 row is 76.89 / 83.57 / 79.30 / 85.37 on these responses."""
        responses = common.read_jsonl(
            common.DATA_DIR / "ifeval" / "input_response_data_gpt4_20231107_145030.jsonl"
        )
        items = {item.meta["row"]["prompt"]: item for item in ifeval.load_items(None)}
        scored = [
            ifeval.score(
                items[row["prompt"]],
                {"tokens": [], "parsed": {"visible": row["response"], "ended": True}},
            )
            for row in responses
        ]
        summary = ifeval.summarize(scored)
        paper = {
            "prompt_level_strict": 76.89,
            "inst_level_strict": 83.57,
            "prompt_level_loose": 79.30,
            "inst_level_loose": 85.37,
        }
        for metric, value in paper.items():
            self.assertAlmostEqual(100 * summary[metric]["rate"], value, delta=0.5, msg=metric)


class Gsm8kTests(unittest.TestCase):
    def test_extraction_and_match(self):
        self.assertEqual(
            gsm8k.extract(gsm8k.STRICT, "so... The final answer is $1,234."), "$1,234."
        )
        self.assertTrue(gsm8k.exact_match("$1,234.", "1234"))
        self.assertEqual(gsm8k.extract(gsm8k.FLEXIBLE, "3 apples and 18 eggs"), "18")
        self.assertEqual(gsm8k.extract(gsm8k.STRICT, "18"), gsm8k.INVALID)
        self.assertFalse(gsm8k.exact_match("18.5", "18"))

    def test_targets_come_from_the_answer_line(self):
        item = gsm8k.load_items(None)[0]
        self.assertEqual(item.meta["target"], "18")
        self.assertIn("Problem: Janet", item.messages[0]["content"])


class MockRunTests(unittest.TestCase):
    """Every harness end to end against the mock client, written to a temporary folder."""

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.patch = mock.patch.object(common, "RUNS_DIR", Path(self.folder.name))
        self.patch.start()

    def tearDown(self):
        self.patch.stop()
        self.folder.cleanup()

    def _summary(self, name: str, arm: str = "base") -> dict:
        path = Path(self.folder.name) / "mock" / name / f"{arm}.summary.json"
        return json.loads(path.read_text())

    def test_bfcl(self):
        _quiet(common.main, bfcl.BENCH, ["run", "--arm", "base", "--per-category", "2", "--mock"])
        summary = self._summary("bfcl")
        self.assertEqual(summary["n_items"], 10)
        self.assertEqual(summary["irrelevance_attempted_call"]["hits"], 0)

    def test_when2call_with_judge(self):
        _quiet(common.main, when2call.BENCH, ["run", "--arm", "base", "--n", "9", "--mock"])
        self.assertEqual(self._summary("when2call")["accuracy"]["rate"], 1.0)

    def test_ifeval_and_compare(self):
        for arm in ("base", "lora"):
            _quiet(common.main, ifeval.BENCH, ["run", "--arm", arm, "--n", "4", "--mock"])
        output = _quiet(
            lambda: _capture(
                common.main, ifeval.BENCH, ["compare", "--base", "base", "--arm", "lora", "--mock"]
            )
        )
        self.assertEqual(json.loads(output)["prompt_strict"]["n"], 4)

    def test_gsm8k_resumes_without_resampling(self):
        argv = ["run", "--arm", "base", "--n", "3", "--mock"]
        _quiet(common.main, gsm8k.BENCH, argv)
        _quiet(common.main, gsm8k.BENCH, argv)
        raw = Path(self.folder.name) / "mock" / "gsm8k" / "base.raw.jsonl"
        rows = common.read_jsonl(raw)
        self.assertEqual(len(rows), 3)
        self.assertTrue(all(row["started_at"] and row["parsed"]["text"] for row in rows))
        self.assertEqual(self._summary("gsm8k")["strict_match"]["rate"], 1.0)


def _capture(function, *args) -> str:
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        function(*args)
    return buffer.getvalue()


if __name__ == "__main__":
    unittest.main()
