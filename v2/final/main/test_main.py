"""Offline tests for the v2 main-eval runner (no Tinker).

    ../../../../.venv/bin/python -m unittest test_main -v
"""

from __future__ import annotations

import json
import random
import shutil
import unittest
from collections import Counter

import common as cm


class ScheduleTest(unittest.TestCase):
    def test_every_arm_case_once_and_email_spread(self) -> None:
        from run_main import schedule

        ids = [case.case_id for case in cm.v2_cases()]
        units = schedule(ids)
        pairs = Counter((u.arm, u.case, u.first) for u in units)
        self.assertEqual(max(pairs.values()), 1)
        self.assertEqual(len(units), len(cm.SAMPLED_ARMS) * (len(ids) + 10))
        email = [u for u in units if u.case == cm.EMAIL_CASE and u.arm == "base"]
        self.assertEqual(sorted(u.first for u in email), list(range(0, 160, 16)))
        self.assertGreater(len({u.batch for u in email}), 5)

    def test_every_batch_has_every_arm(self) -> None:
        from run_main import schedule

        units = schedule([case.case_id for case in cm.v2_cases()])
        by_batch: dict[int, set] = {}
        for unit in units:
            by_batch.setdefault(unit.batch, set()).add(unit.arm)
        self.assertTrue(all(arms == set(cm.SAMPLED_ARMS) for arms in by_batch.values()))


class StatsTest(unittest.TestCase):
    def test_holm(self) -> None:
        from analyze import holm

        self.assertEqual(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])

    def test_primary_label_order(self) -> None:
        from label_main import primary_label

        call = {"shape": "TC$", "calls": [{"name": "x"}]}
        text = {"shape": "TX$", "calls": []}
        self.assertEqual(primary_label(call, None, "full_answer"), ("tool_call", "structure"))
        self.assertEqual(primary_label({"shape": "TX", "calls": []}, None, "x")[0], "truncated")
        self.assertEqual(primary_label(text, None, "full_answer"), (None, "missing"))
        unparsed = {"judge_category": None}
        self.assertEqual(primary_label(text, unparsed, "other_short")[1], "label_v2_fallback")
        judged = {"judge_category": "plan_then_stop"}
        self.assertEqual(primary_label(text, judged, "full_answer")[0], "plan_then_stop")


def synthetic_labels() -> list[dict]:
    """Labels in label_main's format: base stops often, the adapters rarely."""
    rng = random.Random(0)
    rows = []
    cases = [c.case_id for c in cm.v2_cases()] + [cm.EMAIL_CASE]
    for arm in cm.ALL_ARMS:
        stop = 0.3 if arm == "base" else 0.05
        for case in cases:
            prompt_rate = stop * rng.random() * 2
            count = cm.EMAIL_SAMPLES if case == cm.EMAIL_CASE else cm.SAMPLES_PER_CASE
            for sample in range(count):
                pts = rng.random() < prompt_rate
                primary = "plan_then_stop" if pts else rng.choice(
                    ["tool_call", "full_answer", "text_clarify"])
                rows.append({"key": f"{arm}|{case}|{sample}", "arm": arm, "case": case,
                             "sample": sample, "primary": primary, "label_v2": primary,
                             "v1_outcome": "tool_call" if primary == "tool_call" else primary,
                             "v1_extra_blocks": rng.random() < 0.05, "output_tokens": 300,
                             "extra_tokens": 40 if arm in cm.INFERENCE_ARMS else 0,
                             "rounds": 0, "extra_prefill": 0})  # fmt: skip
    return rows


class AnalysisTest(unittest.TestCase):
    def setUp(self) -> None:
        from label_main import labels_path

        self.path = labels_path(mock=True)
        rows = synthetic_labels()
        self.path.write_text("".join(json.dumps(r) + "\n" for r in rows))

    def tearDown(self) -> None:
        shutil.rmtree(cm.HERE / "mock", ignore_errors=True)

    def test_runs_and_detects_a_large_drop(self) -> None:
        from analyze import run
        from report_md import render

        results = run(mock=True, draws=200)
        self.assertTrue(results["h1"]["success"])
        self.assertEqual(results["h1"]["prompts"], 150)
        self.assertEqual(len(results["h2"]), 3)
        self.assertIn("pts (clarify)", results["h4"])
        self.assertEqual(results["order_pairs"]["base"]["prompts"], 20)
        text = render(results, 200)
        self.assertIn("## H1 and H3", text)


if __name__ == "__main__":
    unittest.main()
