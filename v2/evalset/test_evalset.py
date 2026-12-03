"""Offline tests for the v2 eval set. Run: ../../../.venv/bin/python -I -m unittest test_evalset
(from this folder, or with the folder on sys.path)."""

from __future__ import annotations

import copy
import json
import sys
import unittest
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import build  # noqa: E402
import leakage  # noqa: E402
import smoke  # noqa: E402
import validate  # noqa: E402
from load import CASES_PATH, load_cases, load_rows  # noqa: E402

from cases import Case  # noqa: E402


class BuildTest(unittest.TestCase):
    def test_build_is_deterministic_and_matches_the_file(self):
        first, second = build.build_rows(), build.build_rows()
        self.assertEqual(first, second)
        self.assertEqual(first, load_rows())

    def test_composition(self):
        rows = load_rows()
        groups = Counter(row["group"] for row in rows)
        self.assertEqual(groups, {"clarify": 170, "direct": 60, "no_tools": 30, "agentic": 30})
        distinct = [r for r in rows if r["group"] == "clarify" and not r["variant_of"]]
        self.assertEqual(len(distinct), 150)
        lengths = Counter(len(r["case"]["conversation"]) for r in distinct)
        self.assertEqual(set(lengths), {1, 3, 5, 7, 9})
        other = sum(r["language"] != "en" for r in distinct)
        self.assertTrue(0.13 <= other / 150 <= 0.17)

    def test_order_pairs_differ_only_in_order(self):
        rows = {row["id"]: row for row in load_rows()}
        pairs = [row for row in rows.values() if row["case"]["order"] == "system_first"]
        self.assertEqual(len(pairs), build.ORDER_PAIRS)
        for row in pairs:
            base = rows[row["variant_of"]]["case"]
            self.assertEqual({**row["case"], "case_id": "", "order": ""},
                             {**base, "case_id": "", "order": ""})  # fmt: skip

    def test_tool_ask_histories_call_a_declared_clarifier(self):
        for row in load_rows():
            if row["history_kind"] == "tool_ask":
                called = [m["tool_calls"][0]["function"]["name"]
                          for m in row["case"]["conversation"] if m.get("tool_calls")]  # fmt: skip
                self.assertEqual(called, [row["clarifier"]])


class ValidateTest(unittest.TestCase):
    def test_schema_is_clean(self):
        report = validate.schema_report(load_rows())
        self.assertEqual(report["problems"], {})
        self.assertEqual(report["duplicate_ids"], [])

    def test_schema_catches_a_wrong_expect(self):
        row = copy.deepcopy(load_rows()[0])
        row["case"]["expect"] = "call"
        self.assertTrue(validate.row_problems(row))

    def test_loads_as_v1_cases(self):
        cases = load_cases(groups={"agentic"})
        self.assertEqual(len(cases), 30)
        self.assertTrue(all(isinstance(case, Case) for case in cases))


def _row_with_request(text: str, case_id: str = "planted", variant_of=None) -> dict:
    conversation = [{"role": "user", "content": text}]
    return {"id": case_id, "variant_of": variant_of,
            "case": {"conversation": conversation, "system": ""}}  # fmt: skip


class LeakageTest(unittest.TestCase):
    def test_finds_a_planted_v1_request(self):
        planted = _row_with_request("Write a reference letter for a former employee!")
        hits = leakage.exact_hits([planted], leakage.v1_messages())
        self.assertEqual(len(hits), 1)
        self.assertTrue(hits[0]["final_request"])

    def test_near_duplicate_scores_high(self):
        planted = _row_with_request("Write a reference letter for my former employee.")
        by_char, _by_word = leakage.near_hits([planted], sorted(leakage.v1_messages()))
        self.assertGreater(by_char[0]["char5"], 0.7)

    def test_internal_exact_duplicate_is_found(self):
        rows = [_row_with_request("Plan my trip.", "a"), _row_with_request("plan my trip", "b")]
        self.assertTrue(leakage.internal_pairs(rows)[0]["exact"])

    def test_variant_must_keep_its_conversation(self):
        base = _row_with_request("Plan my trip.", "a")
        variant = _row_with_request("Plan my holiday.", "b", variant_of="a")
        self.assertTrue(leakage.variant_problems([base, variant]))

    def test_real_set_has_no_leakage_failures(self):
        report = validate.leakage_report(load_rows(), decode_pairs=False)
        self.assertEqual(validate.leakage_failures(report), [])

    def test_word_ngrams_need_eight_words(self):
        self.assertEqual(leakage.word_ngrams("too short to count"), set())
        self.assertEqual(len(leakage.word_ngrams("one two three four five six seven eight")), 1)


class SmokeTest(unittest.TestCase):
    def test_picks_are_fixed_and_capped(self):
        rows = load_rows()
        for name, (count, _group) in smoke.PLANS.items():
            first, second = smoke.pick_rows(name, rows), smoke.pick_rows(name, rows)
            self.assertEqual([r["id"] for r in first], [r["id"] for r in second])
            self.assertLessEqual(count * smoke.REPLIES, smoke.REPLY_CAP[name])

    def test_screen_uses_distinct_clarify_chats(self):
        picked = smoke.pick_rows("screen", load_rows())
        self.assertTrue(all(r["group"] == "clarify" and not r["variant_of"] for r in picked))


class RenderTest(unittest.TestCase):
    def test_one_case_per_group_renders(self):
        try:
            from render import prompt_tokens
        except ImportError as error:  # pragma: no cover
            self.skipTest(str(error))
        seen = {}
        for row in load_rows():
            seen.setdefault((row["group"], row["case"]["order"]), row)
        for row in seen.values():
            self.assertGreater(len(prompt_tokens(Case(**row["case"]))), 10)


if __name__ == "__main__":
    unittest.main()
