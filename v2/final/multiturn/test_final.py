"""Offline tests for the final multi-turn driver, labeller and analysis.

    ../../../../.venv/bin/python -m unittest test_final -v
"""

from __future__ import annotations

import unittest

import analyze
import label_final
import run_final
from dialogues import DIALOGUES


class DriverTests(unittest.TestCase):
    def test_prompted_arm_appends_the_registered_rule_after_the_system_message(self) -> None:
        dialogue = next(d for d in DIALOGUES if d.system)
        system = run_final.rule_system(dialogue.system_prompt, dialogue.tools, "prompt_rule_ex")
        self.assertTrue(system.startswith(dialogue.system_prompt + "\n\n"))
        self.assertIn("call ask_user straight away", system)

    def test_prompted_arm_without_a_system_message_gets_the_rule_alone(self) -> None:
        dialogue = next(d for d in DIALOGUES if not d.system)
        system = run_final.rule_system("", dialogue.tools, "prompt_rule_ex")
        self.assertTrue(system.startswith("Rule for tools:"))

    def test_queue_interleaves_arms_within_each_sample(self) -> None:
        todo = run_final.interleaved_todo("agent", 2, list(run_final.ARMS), set(), None, True)
        arms = [entry["meta"]["arm"] for entry in todo[:8]]
        self.assertEqual(arms, list(run_final.ARMS) * 2)
        self.assertEqual(len(todo), 32 * 2 * 4)

    def test_finished_episodes_are_not_queued_again(self) -> None:
        todo = run_final.interleaved_todo("agent", 1, ["base"], set(), None, True)
        done = {todo[0]["meta"]["episode"]}
        again = run_final.interleaved_todo("agent", 1, ["base"], done, None, True)
        self.assertEqual(len(again), len(todo) - 1)


class LabelTests(unittest.TestCase):
    def test_judge_queue_round_robins_over_arms(self) -> None:
        items = [{"arm": "a"}, {"arm": "a"}, {"arm": "b"}, {"arm": "b"}]
        self.assertEqual([i["arm"] for i in label_final.interleaved(items)], ["a", "b", "a", "b"])

    def test_frozen_judge_files_and_prompt_hash_match(self) -> None:
        label_final.check_frozen()


def episode(scenario: str, arm: str, success: bool) -> dict:
    return {"scenario": scenario, "arm": arm, "success": success}


class AnalysisTests(unittest.TestCase):
    def test_labels_must_cover_every_turn(self) -> None:
        episodes = [{"episode": "e", "turns": 2}]
        with self.assertRaises(SystemExit):
            analyze.attach_labels(episodes, [{"episode": "e", "turn": 0}])

    def test_later_turn_metric_ignores_turn_zero(self) -> None:
        row = {"labels": [{"turn": 0, "judge_category": "plan_then_stop"},
                          {"turn": 1, "judge_category": "tool_call"}]}  # fmt: skip
        self.assertEqual(analyze.any_turn("judge_category", "plan_then_stop")(row), 1.0)
        self.assertEqual(analyze.any_turn("judge_category", "plan_then_stop", later=True)(row), 0.0)

    def test_h2_uses_the_lower_end_of_the_difference_interval(self) -> None:
        results = {"agent": {"metrics": {"task success": {"vs_base": {
            "dpo_pub": {"difference": -0.02, "ci": [-0.12, 0.05]},
            "sft_full": {"difference": 0.0, "ci": [-0.06, 0.05]}}}}}}  # fmt: skip
        h2 = analyze.hypotheses(results)["H2_agent_success"]
        self.assertFalse(h2["dpo_pub"]["non_inferior"])
        self.assertTrue(h2["sft_full"]["non_inferior"])

    def test_paired_comparison_of_identical_arms_is_null(self) -> None:
        base = [[1.0, 0.0, 1.0], [0.0, 0.0, 1.0], [1.0, 1.0, 1.0]]
        test = analyze.compare(base, [list(g) for g in base], True, 200)
        self.assertEqual(test["difference"], 0.0)
        self.assertEqual(test["wilcoxon_p"], 1.0)


if __name__ == "__main__":
    unittest.main()
