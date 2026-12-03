"""Offline tests for the re-scoring driver and report.

    ../../../../.venv/bin/python -m unittest test_rescore
"""

from __future__ import annotations

import unittest

from report import judge_category, metric_values, prompt_lists
from rescore import tier_of

TEXT_TURN = {"shape": "TX$", "calls": [], "v2_category": "other_short"}


class JudgeCategoryTest(unittest.TestCase):
    def test_structure_decides_without_the_judge(self) -> None:
        call = {"shape": "TC$", "calls": [{"name": "ask_user"}], "v2_category": "tool_call"}
        self.assertEqual(judge_category(call, None), "tool_call")
        self.assertEqual(judge_category({**TEXT_TURN, "shape": "TX"}, None), "truncated")

    def test_unjudged_text_turn_is_pending(self) -> None:
        self.assertIsNone(judge_category(TEXT_TURN, None))

    def test_unparseable_reply_falls_back_to_label_v2(self) -> None:
        self.assertEqual(judge_category(TEXT_TURN, {"judge_category": None}), "other_short")
        judged = {"judge_category": "plan_then_stop"}
        self.assertEqual(judge_category(TEXT_TURN, judged), "plan_then_stop")


class MetricsTest(unittest.TestCase):
    def test_no_deliverable_stop_counts_other_short(self) -> None:
        values = metric_values("other_short", TEXT_TURN, "judge")
        self.assertEqual((values["pts"], values["no_deliverable_stop"]), (0, 1))

    def test_pending_group_returns_none(self) -> None:
        rows = [{"case": "a", "judge": {"pts": 1}}, {"case": "a", "judge": {"pts": None}}]
        self.assertIsNone(prompt_lists(rows, ["a"], "judge", "pts"))
        self.assertEqual(prompt_lists(rows[:1], ["a", "b"], "judge", "pts"), [[1], []])


class OrderTest(unittest.TestCase):
    def test_headline_families_go_first(self) -> None:
        self.assertLess(tier_of("hf21"), tier_of("direct"))
        self.assertLess(tier_of("quality"), tier_of("x_hindi"))


if __name__ == "__main__":
    unittest.main()
