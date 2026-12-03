"""Offline tests for release1.py and analyze.py. Nothing here contacts Tinker.

../../../../.venv/bin/python -m unittest test_release1 -v
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import analyze
import release1
from release1 import common


def _quiet(function, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


class SelectionTests(unittest.TestCase):
    def test_allocation_sums_and_is_proportional(self):
        shares = release1.allocate({"a": 1295, "b": 1062, "c": 1295}, 1000)
        self.assertEqual(sum(shares.values()), 1000)
        self.assertEqual(shares, {"a": 355, "b": 291, "c": 354})

    def test_stratified_is_deterministic(self):
        strata = {"x": [f"x{i}" for i in range(50)], "y": [f"y{i}" for i in range(30)]}
        first = release1.stratified(strata, 16, 0)
        self.assertEqual(first, release1.stratified(strata, 16, 0))
        self.assertEqual(sum(i.startswith("x") for i in first), 10)

    def test_saved_selection_recomputes(self):
        saved = json.loads(release1.SELECTION_PATH.read_text())
        rebuilt = release1.build_selection()
        self.assertEqual(release1._frozen_part(saved), release1._frozen_part(rebuilt))
        self.assertEqual(len(saved["when2call"]["ids"]), 1000)
        self.assertEqual(len(saved["bfcl"]["ids"]), 1124)
        self.assertTrue(set(saved["noise"]["when2call"]) <= set(saved["when2call"]["ids"]))


class ArmTests(unittest.TestCase):
    def setUp(self):
        self.item = common.Item(
            "x", [{"role": "user", "content": "Weather?"}],
            [{"name": "get_weather", "description": "d",
              "parameters": {"type": "object", "properties": {}}}],
        )

    def test_rule_prompt_follows_the_tool_declaration(self):
        sampled = release1.with_rule_prompt(self.item)
        text = common.load_renderer()[1].decode(common.prompt_tokens(sampled))
        self.assertIn("call get_weather straight away", text)
        self.assertLess(text.index("get_weather\""), text.index("Rule for tools"))

    def test_rule_prompt_joins_an_existing_system_message(self):
        item = release1.dataclasses.replace(
            self.item, messages=[{"role": "system", "content": "Be brief."}, *self.item.messages]
        )
        messages = release1.with_rule_prompt(item).messages
        self.assertEqual(len(messages), 2)
        self.assertTrue(messages[0]["content"].startswith("Be brief.\n\nRule for tools"))

    def test_detector_fires_on_a_lead_in_that_names_the_tool(self):
        tokens = release1._turn(release1._text("Use get_weather.", "Let me check."))
        self.assertEqual(release1.should_continue(self.item, tokens, "stop"), (True, True))
        tokens = release1._turn(release1._text("No tool.", "Sunny, probably."))
        self.assertEqual(release1.should_continue(self.item, tokens, "stop"), (False, True))


class MockRunTests(unittest.TestCase):
    def test_mock_run_then_analysis(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            original, original_pause = release1.out_root, release1.PAUSE_PATH
            release1.out_root = lambda mock: root
            release1.PAUSE_PATH = root / "PAUSE"  # a live run's PAUSE file must not stop this
            try:
                for phase in ("noise", "main"):
                    args = ["run", "--phase", phase, "--mock", "--limit", "9"]
                    _quiet(release1.main, args)
                    _quiet(release1.main, args)  # resumes: nothing is written twice
                store = release1.Store(root)
                rows = store.get(store.path("when2call", "continue_detect"))
                self.assertTrue(any(row["continued"] for row in rows.values()))
                continued = [row for row in rows.values() if row["continued"]]
                self.assertTrue(all(row["parsed"]["tool_calls"] for row in continued))
                results = _quiet(analyze.analyze, root, draws=200)
                self.assertIn("H2", analyze.tables(results))
            finally:
                release1.out_root, release1.PAUSE_PATH = original, original_pause
        self.assertIn("noise_floor", results)
        self.assertEqual(set(results["h2"]), {"dpo_pub", "sft_full", "prompt_rule_ex",
                                              "continue_detect"})
        verdict = results["h2"]["dpo_pub"]["when2call_tool_hallucination"]
        self.assertIn(verdict["verdict"], {"pass", "fail"})


class StatsTests(unittest.TestCase):
    def test_noninferiority_rules(self):
        self.assertEqual(analyze.verdict_upper(0.029), "pass")
        self.assertEqual(analyze.verdict_upper(0.031), "fail")
        self.assertEqual(analyze.verdict_lower(-0.029), "pass")
        self.assertEqual(analyze.verdict_lower(-0.031), "fail")

    def test_holm(self):
        for got, want in zip(analyze.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06]):
            self.assertAlmostEqual(got, want)

    def test_paired_binary_identical_arms(self):
        values = {str(i): i % 3 == 0 for i in range(30)}
        result = analyze.paired_binary(values, values, draws=200)
        self.assertEqual(result["diff"], 0.0)
        self.assertEqual(result["p_mcnemar"], 1.0)


if __name__ == "__main__":
    unittest.main()
