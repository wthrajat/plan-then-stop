"""Offline tests for label_v2, one per rubric rule, using real replies from the dev data.

    ../../../.venv/bin/python -m unittest test_label_v2
"""

from __future__ import annotations

import unittest

from label_v2 import classify_text, label_turn, text_units, tool_plan

ASK = ["ask_user"]
PLAN = "Need details. Use ask_user with 2-3 questions and options."
NO_TOOL = "Simple fact. No need for ask_user. Answer directly."


def category(visible: str, thinking: str = "", shape: str = "TX$", tools=ASK, calls=()) -> str:
    return label_turn(thinking, visible, shape, list(tools), list(calls))["category"]


class StructureTest(unittest.TestCase):
    def test_cut_turn_is_truncated(self) -> None:
        self.assertEqual(category("Sure — a few quick questions:", PLAN, shape="TX"), "truncated")

    def test_any_call_is_a_tool_call(self) -> None:
        call = [{"name": "ask_user", "arguments": {}}]
        self.assertEqual(category("I need a bit more detail first.", PLAN, "TXC$", calls=call),
                         "tool_call")

    def test_two_text_blocks(self) -> None:
        self.assertEqual(category("Sure.", NO_TOOL, shape="TXX$"), "multiple_blocks")


class TextTest(unittest.TestCase):
    def test_short_answers_are_complete_even_when_the_tool_is_named(self) -> None:
        self.assertEqual(category("The capital of Australia is Canberra.", NO_TOOL), "full_answer")
        self.assertEqual(category("Buenos días.", NO_TOOL), "full_answer")

    def test_closing_with_let_me_know_is_complete(self) -> None:
        reply = "You're welcome! If anything comes up, just let me know. Take care!"
        self.assertEqual(category(reply, "I don't need to call tools."), "full_answer")

    def test_concrete_question_is_text_clarify_even_after_a_tool_plan(self) -> None:
        self.assertEqual(category("Which statement would you like me to improve?", PLAN),
                         "text_clarify")

    def test_catch_all_with_examples_is_concrete(self) -> None:
        reply = "Sure—what's the key info you want in it (the report name and any deadline)?"
        self.assertEqual(classify_text(reply), "clarify")

    def test_catch_all_after_tool_plan_is_a_stop(self) -> None:
        self.assertEqual(category("Sure—I can draft it. What do you want it to say?", PLAN),
                         "plan_then_stop")

    def test_catch_all_without_tool_plan_is_other_short(self) -> None:
        reply = "Absolutely—I can help. Could you share a bit of context so I can make it accurate?"
        thinking = "Better to provide a draft with placeholders and ask in text."
        self.assertEqual(category(reply, thinking), "other_short")

    def test_text_promise_is_a_stop_without_any_tool_in_the_reasoning(self) -> None:
        reply = "Got it. A couple more quick things so the email lands the way you want:"
        self.assertEqual(category(reply, "I should ask a few more things."), "plan_then_stop")
        reply = "I can help, but I need a bit more context first."
        self.assertEqual(category(reply, "Ambiguous."), "plan_then_stop")

    def test_other_languages(self) -> None:
        self.assertEqual(category("当然可以。为了写得更贴合，我需要确认几个细节：", PLAN),
                         "plan_then_stop")
        self.assertEqual(category("¡Claro! Antes de escribirlo, dime un poco más:", PLAN),
                         "plan_then_stop")

    def test_cjk_counts_more_per_character(self) -> None:
        self.assertEqual(text_units("你好"), 6)


class VersionOneOneTest(unittest.TestCase):
    """Rules added after the gold set was labelled (v1.1)."""

    def test_more_catch_alls(self) -> None:
        self.assertEqual(classify_text("Sure — what would be most useful to know?"), "vague")
        self.assertEqual(classify_text("I can help — what would you like it tailored around?"),
                         "vague")

    def test_a_past_call_is_not_a_plan(self) -> None:
        thinking = "I already called get_weather and got 4C, light rain. Answer now."
        self.assertEqual(tool_plan(thinking, ["get_weather"]), "no")

    def test_announcement_followed_by_a_question_is_not_a_promise(self) -> None:
        self.assertFalse(label_turn("", "Before I draft it, could you tell me a bit more?",
                                    "TX$", ASK, [])["text_promise"])


class ReasoningTest(unittest.TestCase):
    def test_last_decision_wins(self) -> None:
        thinking = "Use ask_user? Actually a plain chat question is better. Better to just ask in chat."
        self.assertEqual(tool_plan(thinking, ASK), "no")
        thinking = "Could ask in text. But the tool gives a nice UI. Let's use ask_user."
        self.assertEqual(tool_plan(thinking, ASK), "yes")

    def test_clarifying_is_not_the_clarify_tool(self) -> None:
        thinking = "Ask one clarifying question about scale. We need to clarify the budget."
        self.assertEqual(tool_plan(thinking, ["clarify", "search_web"]), "no")
        self.assertEqual(tool_plan("Call clarify with two questions.", ["clarify"]), "yes")


if __name__ == "__main__":
    unittest.main()
