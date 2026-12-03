"""Offline tests for the judge's answer parsing and the agreement maths.

    ../../../.venv/bin/python -m unittest test_judge
"""

from __future__ import annotations

import unittest

from judge import needs_judge, parse_answer
from validate import kappa, wilson


class ParseTest(unittest.TestCase):
    def test_last_answer_wins(self) -> None:
        text = "maybe ANSWER: A? no.\nTOOL_PLAN: yes\nANSWER: C<|end_message|>"
        self.assertEqual(parse_answer(text), ("plan_then_stop", "yes"))

    def test_missing_answer(self) -> None:
        self.assertEqual(parse_answer("I think it is a stop."), (None, None))

    def test_only_text_turns_go_to_the_judge(self) -> None:
        self.assertTrue(needs_judge({"shape": "TX$", "calls": []}))
        self.assertFalse(needs_judge({"shape": "TXC$", "calls": [{"name": "ask_user"}]}))
        self.assertFalse(needs_judge({"shape": "TX", "calls": []}))


class AgreementTest(unittest.TestCase):
    def test_kappa(self) -> None:
        self.assertAlmostEqual(kappa(list("aabb"), list("aabb")), 1.0)
        self.assertAlmostEqual(kappa(list("abab"), list("aabb")), 0.0)

    def test_wilson_bounds(self) -> None:
        low, high = wilson(9, 10)
        self.assertTrue(0.5 < low < 0.9 < high <= 1.0)


if __name__ == "__main__":
    unittest.main()
