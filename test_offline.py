"""Offline tests: rendering, parsing, labelling, pairing, the DPO update path, the budget guard
and a mock run of every stage. Nothing here contacts Tinker.

    python -m unittest test_offline -v
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock as unittest_mock

import budget
import cases
import dpo_data
import evaluate
import extended
import fakes
import fork
import pairs as pair_builder
import probe
import pts
import render
import report
import rubrics
import sample
import swap
import train
from label import asks_something_concrete, label_row
from reuse import fisher_exact, wilson_interval

SPECIAL = re.compile(r"(<\|[a-z_]+\|>)")
TOKEN_OF = {text: token for token, text in render.SPECIAL_TOKENS.items()}
# The failing reply quoted in discussion #21, shortened in the middle of its reasoning.
HF21_FAILING_REPLY = (
    "<|message_model|><|content_thinking|>The user wants help drafting a polite follow-up email "
    "to their manager about a delayed report. The ask_user tool is available and appropriate. "
    "I'll ask a concise set of questions (1-3).<|end_message|><|message_model|><|content_text|>"
    "I can help with that—it would help if I knew a little more about the situation."
    "<|end_message|>"
)


def tokens_of(text: str) -> list[int]:
    _renderer, tokenizer = render.load_renderer()
    tokens: list[int] = []
    for piece in SPECIAL.split(text):
        if piece in TOKEN_OF:
            tokens.append(TOKEN_OF[piece])
        elif piece:
            tokens.extend(tokenizer.encode(piece, add_special_tokens=False))
    return tokens


def case_named(case_id: str) -> cases.Case:
    every = [*cases.eval_cases(), *cases.train_cases()]
    return next(case for case in every if case.case_id == case_id)


def raw_row(case: cases.Case, tokens: list[int], stop_type: str = "stop", key: str = "k") -> dict:
    row = {"key": key, "case": case.case_id, "sample": 0, "temperature": 1.0}
    return {**row, "tokens": tokens, "stop_type": stop_type}


def mock_turn(kind: str, case: cases.Case) -> list[int]:
    tool = case.tools[0] if case.tools else None
    return fakes._turn(kind, tool)[:-1]


def labeled_turn(kind: str, case: cases.Case, key: str = "k") -> dict:
    stop_type = "length" if kind == "truncated" else "stop"
    tokens = mock_turn(kind, case)
    tokens = tokens[:-4] if kind == "truncated" else tokens
    return label_row(case, raw_row(case, tokens, stop_type, key))


class RenderingTest(unittest.TestCase):
    def setUp(self) -> None:
        _renderer, self.tokenizer = render.load_renderer()

    def text(self, case_id: str) -> str:
        return self.tokenizer.decode(render.prompt_tokens(case_named(case_id)))

    def test_hf21_prompt_declares_the_tool_first_and_has_no_system_message(self) -> None:
        text = self.text(cases.PRIMARY_CASE)
        self.assertTrue(text.startswith("<|message_system|>tool_declare<|content_xml|>"))
        self.assertEqual(text.count("<|message_system|>"), 2)  # the declaration and the effort
        self.assertIn('"name":"ask_user"', text)
        self.assertTrue(text.endswith("about a delayed report<|end_message|>"))

    def test_tools_come_before_the_system_message(self) -> None:
        text = self.text("eval-coding-00")
        self.assertLess(text.index("tool_declare"), text.index("You are a coding agent"))

    def test_no_tools_control_has_no_declaration(self) -> None:
        self.assertNotIn("tool_declare", self.text("hf21-seven-no-tools"))

    def test_splits_are_disjoint(self) -> None:
        cases.check_splits_are_disjoint()
        train_ids = {case.case_id for case in cases.train_cases()}
        self.assertFalse(train_ids & {case.case_id for case in cases.eval_cases()})

    def test_stage_0_case_matches_discussion_21_sample_count(self) -> None:
        self.assertEqual(case_named(cases.PRIMARY_CASE).samples, 96)


class LabelTest(unittest.TestCase):
    def setUp(self) -> None:
        self.case = case_named(cases.PRIMARY_CASE)

    def test_the_reply_quoted_in_discussion_21_is_a_strict_plan_then_stop(self) -> None:
        labeled = label_row(self.case, raw_row(self.case, tokens_of(HF21_FAILING_REPLY)))
        self.assertEqual(labeled["outcome"], "plan_then_stop")
        self.assertTrue(labeled["strict_stop"])
        self.assertTrue(labeled["ended"])

    def test_each_kind_of_turn_gets_its_outcome(self) -> None:
        expected = {
            "tool_call": "tool_call",
            "plan_then_stop": "plan_then_stop",
            "asked_in_text": "plan_then_stop",
            "answered": "answered_in_text",
            "truncated": "truncated",
        }
        for kind, outcome in expected.items():
            self.assertEqual(labeled_turn(kind, self.case)["outcome"], outcome, kind)

    def test_a_real_question_in_the_text_is_not_a_strict_stop(self) -> None:
        self.assertTrue(labeled_turn("plan_then_stop", self.case)["strict_stop"])
        self.assertFalse(labeled_turn("asked_in_text", self.case)["strict_stop"])

    def test_questions_that_ask_for_nothing_concrete(self) -> None:
        self.assertFalse(asks_something_concrete("Could you answer a couple of quick questions?"))
        self.assertFalse(asks_something_concrete("Let me get a few details first."))
        self.assertTrue(asks_something_concrete("Sure. Which report is it?"))

    def test_a_call_with_arguments_that_miss_the_schema_is_invalid(self) -> None:
        turn = tokens_of(
            "<|message_model|>ask_user<|content_invoke_tool_json|>"
            '{"name":"ask_user","args":{"allow_other":true}}<|end_message|>'
        )
        self.assertEqual(
            label_row(self.case, raw_row(self.case, turn))["outcome"], "invalid_tool_call"
        )

    def test_a_call_on_a_direct_question_is_over_calling(self) -> None:
        direct = case_named("eval-direct-00")
        self.assertTrue(labeled_turn("tool_call", direct)["over_call"])
        self.assertFalse(labeled_turn("answered", direct)["over_call"])
        self.assertFalse(labeled_turn("tool_call", self.case)["over_call"])

    def test_side_effect_fields(self) -> None:
        self.assertTrue(labeled_turn("answered", self.case)["full_answer"])
        self.assertFalse(labeled_turn("plan_then_stop", self.case)["full_answer"])
        self.assertFalse(labeled_turn("plan_then_stop", self.case)["extra_blocks"])
        twice = tokens_of(
            "<|message_model|><|content_thinking|>Use ask_user.<|end_message|>"
            "<|message_model|><|content_text|>One moment.<|end_message|>"
            "<|message_model|><|content_text|>What is it about?<|end_message|>"
        )
        self.assertTrue(label_row(self.case, raw_row(self.case, twice))["extra_blocks"])

    def test_a_short_reply_with_no_call_is_counted_whatever_the_reasoning_says(self) -> None:
        unnamed = tokens_of(
            "<|message_model|><|content_thinking|>I should ask for details.<|end_message|>"
            "<|message_model|><|content_text|>A couple of quick things:<|end_message|>"
        )
        row = label_row(self.case, raw_row(self.case, unnamed))
        self.assertEqual(row["outcome"], "answered_in_text")
        self.assertTrue(row["short_no_call"] and row["vague_no_call"])
        asked = labeled_turn("asked_in_text", self.case)
        self.assertTrue(asked["short_no_call"])
        self.assertFalse(asked["vague_no_call"])
        self.assertFalse(labeled_turn("answered", self.case)["short_no_call"])
        self.assertFalse(labeled_turn("tool_call", self.case)["short_no_call"])

    def test_quality_answers_are_checked_against_their_regex(self) -> None:
        quality = case_named("quality-00")
        right = tokens_of("<|message_model|><|content_text|>17 * 23 = 391.<|end_message|>")
        wrong = tokens_of("<|message_model|><|content_text|>It is 381.<|end_message|>")
        self.assertTrue(label_row(quality, raw_row(quality, right))["correct"])
        self.assertFalse(label_row(quality, raw_row(quality, wrong))["correct"])


class TurnSurgeryTest(unittest.TestCase):
    def setUp(self) -> None:
        self.case = case_named(cases.PRIMARY_CASE)

    def test_decision_prefix_drops_only_the_end_of_turn_token(self) -> None:
        turn = labeled_turn("plan_then_stop", self.case)["turn"]
        self.assertEqual(render.decision_prefix(turn), turn[:-1])
        self.assertIsNone(render.decision_prefix(labeled_turn("truncated", self.case)["turn"]))

    def test_call_header_matches_the_renderer(self) -> None:
        turn = labeled_turn("tool_call", self.case)["turn"]
        header = render.call_header(turn)
        self.assertEqual(tuple(header), render.call_header_for("ask_user"))
        self.assertEqual(header[0], render.MESSAGE_MODEL)
        self.assertEqual(header[-1], render.INVOKE_TOOL_JSON)

    def test_opens_with_call_rejects_a_block_before_the_call(self) -> None:
        call = fakes._turn("call_only", self.case.tools[0])
        thinks_first = fakes._turn("tool_call", self.case.tools[0])
        self.assertTrue(render.opens_with_call(call[1:]))
        self.assertFalse(render.opens_with_call(thinks_first[1:]))


def example_pairs(case: cases.Case, design: str = "final") -> list[dict]:
    """One pair of each kind in the design, built from mock turns through the real pairing code."""
    stop = labeled_turn("plan_then_stop", case, key="stop")
    labeled = [
        stop,
        labeled_turn("answered", case, "text"),
        labeled_turn("tool_call", case, "call"),
    ]
    prefix = render.decision_prefix(stop["turn"])
    continuation = fakes._turn("call_only", case.tools[0])[1:-1]
    whole = raw_row(case, [*prefix, render.MESSAGE_MODEL, *continuation], key="continued")
    continued = [{**label_row(case, whole), "source": "stop", "valid_call": True}]
    forced = [{"source": "stop", "valid_call": True}]
    return pair_builder.build_pairs([case], labeled, continued, forced, design=design, seed=0)


class PairTest(unittest.TestCase):
    def setUp(self) -> None:
        self.case = case_named(cases.PRIMARY_CASE)
        self.pairs = {pair["kind"]: pair for pair in example_pairs(self.case)}

    def test_one_pair_of_each_kind(self) -> None:
        self.assertEqual(set(self.pairs), set(pair_builder.DESIGNS["final"]))

    def test_a_call_pair_prefers_the_call_header_to_the_end_of_turn(self) -> None:
        pair = self.pairs["call_after_plan"]
        self.assertEqual(tuple(pair["chosen"]), render.call_header_for("ask_user"))
        self.assertEqual(pair["rejected"], [render.END_SAMPLING])
        self.assertEqual(pair["prompt"], render.prompt_tokens(self.case))

    def test_stop_pairs_prefer_the_end_of_turn(self) -> None:
        for kind in ("stop_after_answer", "stop_after_call"):
            self.assertEqual(self.pairs[kind]["chosen"], [render.END_SAMPLING])
            self.assertEqual(self.pairs[kind]["rejected"][-1], render.INVOKE_TOOL_JSON)

    def test_both_sides_share_everything_before_the_decision(self) -> None:
        for pair in self.pairs.values():
            chosen, rejected = pair_builder.sequences(pair)
            shared = len(pair["prompt"]) + len(pair["shared"])
            self.assertEqual(chosen[:shared], rejected[:shared])
            self.assertEqual(chosen[shared - 1], render.END_MESSAGE)

    def test_loss_weights_cover_only_the_tokens_after_the_shared_part(self) -> None:
        for pair in self.pairs.values():
            for datum, side in zip(dpo_data.pair_datums(pair), ("chosen", "rejected")):
                weights = datum.loss_fn_inputs["weights"].data
                targets = datum.loss_fn_inputs["target_tokens"].data
                scored = [target for target, weight in zip(targets, weights) if weight]
                self.assertEqual(scored, pair[side])
                self.assertEqual(len(weights), datum.model_input.length)

    def test_no_stop_pair_is_built_where_a_call_was_needed(self) -> None:
        coding = case_named("train-coding-00")
        labeled = [labeled_turn("answered", coding, "text")]
        self.assertEqual(pair_builder.build_pairs([coding], labeled, [], stop_ratio=5), [])

    def test_a_stop_on_a_direct_question_is_not_turned_into_a_call(self) -> None:
        direct = case_named("train-direct-00")
        stop = labeled_turn("plan_then_stop", direct)
        self.assertTrue(stop["strict_stop"])
        self.assertEqual(pair_builder.call_candidates([direct], [stop]), [])
        self.assertEqual(len(pair_builder.call_candidates([self.case], [stop])), 1)

    def test_too_few_call_pairs_stops_training(self) -> None:
        with self.assertRaises(SystemExit):
            pair_builder.check_enough(list(self.pairs.values()))


class ForkPairTest(unittest.TestCase):
    def setUp(self) -> None:
        self.case = case_named(cases.PRIMARY_CASE)
        self.pairs = {pair["kind"]: pair for pair in example_pairs(self.case, "fork")}

    def test_the_fork_design_has_its_three_kinds(self) -> None:
        self.assertEqual(set(self.pairs), set(pair_builder.DESIGNS["fork"]))
        both = {pair["kind"] for pair in example_pairs(self.case, "both")}
        self.assertEqual(both, set(pair_builder.DESIGNS["both"]))

    def test_a_fork_pair_prefers_the_call_header_to_a_text_block(self) -> None:
        pair = self.pairs["call_after_thinking"]
        header = render.call_header_for("ask_user")
        self.assertEqual(pair["shared"][-1], render.MESSAGE_MODEL)
        self.assertEqual(pair["shared"][1], render.CONTENT_THINKING)
        self.assertEqual(pair["shared"].count(render.MESSAGE_MODEL), 2)
        self.assertEqual(tuple(pair["chosen"]), header[1:])
        self.assertEqual(pair["rejected"], [render.CONTENT_TEXT])

    def test_a_text_guard_prefers_the_text_block_to_a_call_header(self) -> None:
        pair = self.pairs["text_after_thinking"]
        self.assertEqual(pair["chosen"], [render.CONTENT_TEXT])
        self.assertEqual(pair["rejected"][-1], render.INVOKE_TOOL_JSON)
        self.assertEqual(pair["shared"][-1], render.MESSAGE_MODEL)

    def test_fork_pairs_keep_their_weights_on_the_tokens_after_the_fork(self) -> None:
        for pair in self.pairs.values():
            for datum, side in zip(dpo_data.pair_datums(pair), ("chosen", "rejected")):
                weights = datum.loss_fn_inputs["weights"].data
                targets = datum.loss_fn_inputs["target_tokens"].data
                scored = [target for target, weight in zip(targets, weights) if weight]
                self.assertEqual(scored, pair[side])

    def test_no_fork_pair_without_a_valid_forced_call(self) -> None:
        stop = labeled_turn("plan_then_stop", self.case, key="stop")
        forced = [{"source": "stop", "valid_call": False}]
        pairs = pair_builder.build_pairs([self.case], [stop], [], forced, design="fork")
        self.assertEqual(pairs, [])

    def test_a_short_reply_to_an_open_request_is_not_a_guard(self) -> None:
        short = tokens_of(
            "<|message_model|><|content_thinking|>They need an email.<|end_message|>"
            "<|message_model|><|content_text|>Could you tell me a bit more?<|end_message|>"
        )
        row = label_row(self.case, raw_row(self.case, short))
        self.assertEqual(row["outcome"], "answered_in_text")
        self.assertFalse(pair_builder._is_real_answer(self.case, row))
        direct = case_named("train-direct-00")
        self.assertTrue(pair_builder._is_real_answer(direct, label_row(direct, raw_row(direct, short))))

    def test_a_subsample_keeps_the_mix_of_kinds(self) -> None:
        pairs = [{"kind": kind, "n": n} for n in range(30) for kind in ("a", "b", "b")]
        kept = pair_builder.subsample(pairs, 10)
        self.assertEqual(len(kept), 10)
        self.assertEqual(sum(pair["kind"] == "b" for pair in kept), 7)
        self.assertEqual(kept[0], pairs[0])
        self.assertEqual(pair_builder.subsample(pairs, 0), pairs)
        other = pair_builder.subsample(pairs, 10, seed=1)
        self.assertNotEqual(other, kept)
        self.assertEqual(sum(pair["kind"] == "b" for pair in other), 7)
        self.assertEqual(pair_builder.subsample(pairs, 10, seed=1), other)
        self.assertEqual(pair_builder.subsample(pairs, 500), pairs)

    def test_guards_balance_the_call_pairs_at_their_own_point(self) -> None:
        counts = {"call_after_plan": 3, "call_after_thinking": 7}
        from collections import Counter

        self.assertEqual(pair_builder._calls_guarded("stop_after_answer", Counter(counts)), 3)
        self.assertEqual(pair_builder._calls_guarded("text_after_thinking", Counter(counts)), 7)
        self.assertEqual(pair_builder._calls_guarded("stop_after_call", Counter(counts)), 7)


class ForkProbeTest(unittest.TestCase):
    def setUp(self) -> None:
        self.case = case_named(cases.PRIMARY_CASE)

    def test_fork_prefix_ends_with_the_opener_after_the_thinking(self) -> None:
        turn = labeled_turn("plan_then_stop", self.case)["turn"]
        prefix = fork.fork_prefix(turn)
        self.assertEqual(prefix[-2:], [render.END_MESSAGE, render.MESSAGE_MODEL])
        self.assertEqual(turn[len(prefix)], render.CONTENT_TEXT)
        self.assertEqual(turn[fork.text_end(turn)], render.END_MESSAGE)
        self.assertEqual(fork.text_end(turn), len(turn) - 2)
        self.assertIsNone(fork.text_end(labeled_turn("tool_call", self.case)["turn"]))

    def test_the_points_are_read_at_the_right_positions(self) -> None:
        row = labeled_turn("plan_then_stop", self.case)
        items = fork.fork_items([self.case], [row])
        self.assertEqual(items["k"][-1], render.MESSAGE_MODEL)
        points = fork.read_forks(fakes.MockSampler(fakes.BASE_PROFILE), items, [row])["k"]
        self.assertEqual(set(points), set(fork.POINTS))
        self.assertEqual(list(points["fork"]), [render.CONTENT_TEXT])
        self.assertEqual(list(points["after_text"]), [render.MESSAGE_MODEL])  # the forced opener
        self.assertEqual(list(points["final"]), [render.MESSAGE_MODEL])
        self.assertAlmostEqual(fork.shares(self.case, points["forced"])["text"], 0.6)

    def test_call_share_counts_a_declared_tool_name(self) -> None:
        ask = render.call_header_for("ask_user")[1]
        share = fork.shares(self.case, {str(ask): 0.7, str(render.CONTENT_TEXT): 0.2})
        self.assertAlmostEqual(share["call"], 0.7)
        self.assertAlmostEqual(share["text"], 0.2)
        self.assertIsNone(fork.shares(self.case, None))

    def test_a_forced_call_request_puts_the_header_after_the_thinking(self) -> None:
        stop = labeled_turn("plan_then_stop", self.case)
        request = probe.forced_call_requests([self.case], [stop], samples=2)[0]
        header = render.call_header_for("ask_user")
        self.assertEqual(tuple(request.prompt[-len(header) :]), header)
        self.assertEqual(request.prompt[-len(header) - 1], render.END_MESSAGE)
        self.assertNotIn(render.CONTENT_TEXT, request.prompt[len(render.prompt_tokens(self.case)) :])

    def test_a_forced_call_is_labelled_as_a_whole_turn(self) -> None:
        stop = labeled_turn("plan_then_stop", self.case, key="stop")
        client = fakes.MockSampler(fakes.BASE_PROFILE)
        requests = probe.forced_call_requests([self.case], [stop], samples=1)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "forced.jsonl"
            sample.run_requests(client, requests, path)
            forced = probe.forced_turns([self.case], [stop], path)
        self.assertEqual(len(forced), 1)
        self.assertTrue(forced[0]["valid_call"])
        self.assertFalse(forced[0]["text_before_call"])


class SwapTest(unittest.TestCase):
    def test_the_four_cells_cross_thinking_and_text(self) -> None:
        case = case_named(cases.PRIMARY_CASE)
        stop = labeled_turn("plan_then_stop", case, key="stop")
        lead_in = tokens_of(
            "<|message_model|><|content_thinking|>Use ask_user here.<|end_message|>"
            "<|message_model|><|content_text|>Two quick questions:<|end_message|>"
        )
        call = [*lead_in, *fakes._turn("call_only", case.tools[0])[:-1]]
        called = label_row(case, raw_row(case, call, key="call"))
        self.assertTrue(called["text_before_call"])
        items = swap.swap_items([case], [stop, called], per_case=1)
        self.assertEqual(len(items), 4)
        prompt = render.prompt_tokens(case)
        own = items["stop>call>stop+stop"]
        self.assertEqual(own, [*prompt, *stop["turn"]])
        crossed = items["stop>call>stop+call"]
        self.assertEqual(crossed[-len(lead_in) // 2 :], [*lead_in, render.END_SAMPLING][-len(lead_in) // 2 :])
        self.assertEqual(crossed[: len(prompt) + 5], own[: len(prompt) + 5])
        self.assertTrue(all(tokens[-1] == render.END_SAMPLING for tokens in items.values()))


class ReportTest(unittest.TestCase):
    def rows(self, case: str, stops: int, total: int) -> list[dict]:
        outcomes = ["plan_then_stop"] * stops + ["tool_call"] * (total - stops)
        return [{"family": "chat", "case": case, "outcome": outcome} for outcome in outcomes]

    def test_a_row_reports_counts_change_and_an_interval_around_it(self) -> None:
        base = [*self.rows("a", 30, 100), *self.rows("b", 10, 100)]
        tuned = [*self.rows("a", 5, 100), *self.rows("b", 5, 100)]
        spec = {"chat": (("chat",), ("plan_then_stop",))}
        row = report.comparison_rows(base, tuned, spec)[0]
        self.assertEqual((row["base"], row["lora"], row["prompts"]), ((40, 200), (10, 200), 2))
        self.assertLess(row["low"], -15)
        self.assertLess(row["high"], 0)
        self.assertGreater(row["high"], -15)
        self.assertLess(row["p"], 0.001)

    def test_identical_models_give_an_interval_around_zero(self) -> None:
        rows = self.rows("a", 20, 100)
        low, high = report.difference_interval({"a": [True] * 20 + [False] * 80}, {"a": [True] * 20 + [False] * 80})
        self.assertLess(low, 0)
        self.assertGreater(high, 0)
        self.assertEqual(len(rows), 100)


class SplitTest(unittest.TestCase):
    def test_dev_cases_are_held_back_from_training(self) -> None:
        train_ids = {case.case_id for case in cases.train_cases()}
        dev_ids = {case.case_id for case in cases.dev_cases()}
        self.assertFalse(train_ids & dev_ids)
        self.assertEqual({case.split for case in cases.dev_cases()}, {"dev"})
        tools = {case.tools[0]["name"] for case in cases.dev_cases() if case.family == "dev_primed"}
        self.assertEqual(len(tools), 3)  # every clarification tool the training split declares

    def test_primary_sizes_meet_the_registered_minimum(self) -> None:
        primary = {case.case_id: case for case in cases.primary_cases()}
        self.assertGreaterEqual(primary[cases.PRIMARY_CASE].samples, 300)
        eval_ids = [case.case_id for case in cases.eval_cases()]
        self.assertEqual(list(primary), eval_ids)

    def test_rows_of_other_cases_are_left_out_of_labelling(self) -> None:
        case = case_named(cases.PRIMARY_CASE)
        rows = [raw_row(case, mock_turn("answered", case)), {**raw_row(case, []), "case": "gone"}]
        from label import label_rows

        self.assertEqual(len(label_rows([case], rows)), 1)


class ExtendedTest(unittest.TestCase):
    def setUp(self) -> None:
        self.cases = {case.case_id: case for case in extended.extended_cases()}
        _renderer, self.tokenizer = render.load_renderer()

    def test_every_family_is_in_one_group_and_ids_are_unique(self) -> None:
        self.assertEqual(len(self.cases), len(extended.extended_cases()))
        grouped = [family for families, _ in extended.EXTENDED_GROUPS.values() for family in families]
        self.assertEqual(sorted(grouped), sorted({case.family for case in self.cases.values()}))

    def test_both_orders_hold_the_same_tokens(self) -> None:
        tools_first = render.prompt_tokens(self.cases["x-order-tools_first-hf21"])
        system_first = render.prompt_tokens(self.cases["x-order-system_first-hf21"])
        self.assertNotEqual(tools_first, system_first)
        self.assertEqual(sorted(tools_first), sorted(system_first))
        self.assertTrue(self.tokenizer.decode(system_first).startswith("<|message_system|><|content_text|>"))

    def test_effort_and_temperature_reach_the_prompt_and_the_request(self) -> None:
        low = self.tokenizer.decode(render.prompt_tokens(self.cases["x-effort-low"]))
        self.assertIn("Thinking effort level: 0.1", low)
        request = sample.case_requests([self.cases["x-hf21-t06"]], max_tokens=10)[0]
        self.assertEqual(request.temperature, 0.6)
        default = sample.case_requests([case_named(cases.PRIMARY_CASE)], max_tokens=10)[0]
        self.assertEqual(default.temperature, 1.0)

    def test_a_tool_result_ends_the_prompt_of_a_follow_up_turn(self) -> None:
        text = self.tokenizer.decode(render.prompt_tokens(self.cases["x-after-answers-hf21"]))
        self.assertIn("<|content_model_end_sampling|><|message_tool|>ask_user", text)
        self.assertTrue(text.endswith("<|end_message|>"))

    def test_many_tools_declares_forty_with_ask_user_inside(self) -> None:
        names = [tool["name"] for tool in extended.many_tools()]
        self.assertEqual(len(names), 40)
        self.assertEqual(len(set(names)), 40)
        self.assertNotIn(names.index("ask_user"), (0, 39))

    def test_writing_rubrics(self) -> None:
        self.assertTrue(rubrics.three_bullets("- a\n- b\n- c"))
        self.assertFalse(rubrics.three_bullets("- a\n- b"))
        self.assertTrue(rubrics.two_sentences("One. Two."))
        self.assertTrue(rubrics.json_name_and_age('```json\n{"name": "Ada", "age": 36}\n```'))
        self.assertFalse(rubrics.json_name_and_age('{"name": "Ada"}'))
        self.assertTrue(rubrics.all_caps("HELLO THERE!"))
        self.assertTrue(rubrics.one_sentence_under_twenty_words("The ocean is vast."))
        writing = self.cases["x-writing-00"]
        reply = tokens_of("<|message_model|><|content_text|>- a\n- b\n- c<|end_message|>")
        self.assertTrue(label_row(writing, raw_row(writing, reply))["correct"])


class DpoUpdateTest(unittest.TestCase):
    def test_pairs_run_through_the_cookbook_update_with_the_right_gradient_signs(self) -> None:
        case = case_named(cases.PRIMARY_CASE)
        with tempfile.TemporaryDirectory() as folder:
            pairs_path = Path(folder) / "pairs.jsonl"
            pairs = example_pairs(case)
            dpo_data.save_pairs(pairs_path, pairs)
            config = train.dpo_config(
                pairs_path,
                pairs,
                Path(folder) / "dpo",
                budget.FREE_MODEL,
                lora_rank=32,
                learning_rate=1e-4,
                dpo_beta=0.5,
                epochs=1,
                batch_size=8,
            )
            with contextlib.redirect_stdout(io.StringIO()):
                trainer = fakes.run_mock_training(config, steps=1)
            dataset, _test = config.dataset_builder()
            batch = dataset.get_batch(0)
        self.assertEqual(trainer.steps, 1)
        for index, (datum, gradient) in enumerate(zip(batch, trainer.gradients[0])):
            weights = datum.loss_fn_inputs["weights"].to_torch()
            self.assertTrue(bool((gradient[weights == 0] == 0).all()))
            pushed_up = bool((gradient[weights == 1] < 0).all())
            self.assertEqual(pushed_up, index % 2 == 0)  # chosen up, rejected down

    def test_rank_above_the_cap_is_refused(self) -> None:
        with self.assertRaises(SystemExit):
            train.dpo_config(
                Path("pairs.jsonl"),
                [],
                Path("dpo"),
                budget.FREE_MODEL,
                lora_rank=128,
                learning_rate=1e-4,
                dpo_beta=0.5,
                epochs=1,
                batch_size=8,
            )

    def test_frequent_checkpoints_are_refused(self) -> None:
        pairs = [{}] * 200
        settings = dict(lora_rank=32, learning_rate=1e-4, dpo_beta=0.5, epochs=1, batch_size=8)
        paths = (Path("pairs.jsonl"), pairs, Path("dpo"), budget.FREE_MODEL)
        with self.assertRaises(SystemExit):
            train.dpo_config(*paths, **settings, save_every=5)
        self.assertEqual(train.dpo_config(*paths, **settings, save_every=13).save_every, 13)
        allowed = train.dpo_config(*paths, **settings, save_every=5, mid_run_saves=4)
        self.assertEqual(allowed.save_every, 5)
        self.assertEqual(train.dpo_config(*paths, **settings).save_every, 25)

    def test_training_is_billed_as_one_reference_pass_and_two_trained_passes(self) -> None:
        pair = {"prompt": [1] * 90, "shared": [1] * 5, "chosen": [1] * 5, "rejected": [1]}
        usage = train.training_usage([pair], epochs=2)
        self.assertEqual(usage, budget.Usage(prefill=392, trained=784))


class BudgetTest(unittest.TestCase):
    def test_prices(self) -> None:
        usage = budget.Usage(prefill=1_000_000, sampled=1_000_000, trained=1_000_000)
        self.assertAlmostEqual(usage.usd(budget.rates_for(budget.PAID_MODEL)), 1.40)
        self.assertEqual(usage.usd(budget.rates_for(budget.FREE_MODEL)), 0.0)
        with self.assertRaises(SystemExit):
            budget.rates_for("thinkingmachines/Inkling-2-Small")

    def approve(self, ledger: budget.Ledger, worst: budget.Usage, limit: float) -> None:
        with contextlib.redirect_stdout(io.StringIO()):
            budget.approve(
                ledger, "step", budget.PAID_MODEL, worst, worst, budget=limit, assume_yes=True
            )

    def test_a_step_that_could_pass_the_cap_is_refused(self) -> None:
        ledger = budget.Ledger(None)
        self.approve(ledger, budget.Usage(sampled=9_000_000), 5.0)  # $4.50
        with self.assertRaises(SystemExit):
            self.approve(ledger, budget.Usage(sampled=11_000_000), 5.0)  # $5.50

    def test_the_cap_cannot_be_raised_above_five_dollars(self) -> None:
        with self.assertRaises(SystemExit):
            self.approve(budget.Ledger(None), budget.Usage(sampled=11_000_000), 50.0)

    def test_earlier_spending_counts_against_the_cap(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "ledger.json"
            with contextlib.redirect_stdout(io.StringIO()):
                budget.Ledger(path).record(
                    "earlier", budget.PAID_MODEL, budget.Usage(trained=5_000_000)
                )
            reloaded = budget.Ledger(path)
            self.assertAlmostEqual(reloaded.spent_usd(), 3.75)
            with self.assertRaises(SystemExit):
                self.approve(reloaded, budget.Usage(sampled=3_000_000), 5.0)

    def test_declining_the_prompt_stops_the_step(self) -> None:
        with unittest_mock.patch("builtins.input", return_value="n"):
            with self.assertRaises(SystemExit), contextlib.redirect_stdout(io.StringIO()):
                budget.approve(
                    budget.Ledger(None),
                    "step",
                    budget.PAID_MODEL,
                    budget.Usage(),
                    budget.Usage(),
                    budget=5.0,
                    assume_yes=False,
                )


class SamplingTest(unittest.TestCase):
    def test_requests_split_samples_and_bound_the_cost(self) -> None:
        case = case_named(cases.PRIMARY_CASE)
        requests = sample.case_requests([case], max_tokens=2000)
        self.assertEqual(sum(request.samples for request in requests), 96)
        self.assertEqual(sample.worst_usage(requests).sampled, 96 * 2000)
        self.assertEqual(
            sample.worst_usage(requests).prefill, len(requests) * len(requests[0].prompt)
        )

    def test_a_finished_request_is_not_sampled_again(self) -> None:
        case = case_named("hf21-single-message")
        requests = sample.case_requests([case], max_tokens=2000)
        client = fakes.MockSampler(fakes.BASE_PROFILE)
        with tempfile.TemporaryDirectory() as folder:
            out_path = Path(folder) / "raw.jsonl"
            usage = sample.run_requests(client, requests[:1], out_path)
            self.assertEqual(usage.prefill, len(requests[0].prompt))
            self.assertEqual(sample.pending(requests, out_path), requests[1:])
            rows = sample.read_rows(out_path)
        self.assertEqual(len(rows), requests[0].samples)
        self.assertEqual(usage.sampled, sum(len(row["tokens"]) for row in rows))

    def test_a_failed_request_is_left_for_a_rerun(self) -> None:
        class Failing:
            async def sample(self, **_kwargs):
                raise RuntimeError("throttled")

        requests = sample.case_requests([case_named("quality-00")], max_tokens=10)
        with (
            tempfile.TemporaryDirectory() as folder,
            unittest_mock.patch.object(sample, "RETRIES", 1),
        ):
            out_path = Path(folder) / "raw.jsonl"
            with contextlib.redirect_stdout(io.StringIO()):
                usage = sample.run_requests(Failing(), requests, out_path)
            self.assertEqual(usage, budget.Usage())
            self.assertEqual(sample.pending(requests, out_path), requests)


class ProbeTest(unittest.TestCase):
    def test_a_continuation_request_forces_a_new_block_after_the_stopped_turn(self) -> None:
        case = case_named(cases.PRIMARY_CASE)
        stop = labeled_turn("plan_then_stop", case)
        request = probe.continuation_requests([case], [stop], samples=4)[0]
        prompt = render.prompt_tokens(case)
        self.assertEqual(request.prompt, [*prompt, *stop["turn"][:-1], render.MESSAGE_MODEL])
        self.assertEqual(request.samples, 4)

    def test_probe_items_end_with_the_end_of_turn_token(self) -> None:
        case = case_named(cases.PRIMARY_CASE)
        items = probe.probe_items([case], [labeled_turn("plan_then_stop", case)])
        self.assertEqual(items["k"][-1], render.END_SAMPLING)
        probabilities = probe.end_of_turn_probabilities(
            fakes.MockSampler(fakes.BASE_PROFILE), items
        )
        self.assertAlmostEqual(probabilities["k"], 0.6)


class ProbeCacheTest(unittest.TestCase):
    def test_a_saved_probability_is_not_paid_for_again(self) -> None:
        case = case_named(cases.PRIMARY_CASE)
        items = probe.probe_items([case], [labeled_turn("plan_then_stop", case)])
        with tempfile.TemporaryDirectory() as folder:
            context = pts.Context(
                Path(folder), budget.PAID_MODEL, 5.0, True, True, 4, 2000, 0, budget.Ledger(None)
            )
            with contextlib.redirect_stdout(io.StringIO()):
                first = pts._probe(
                    context, "eval-base", items, fakes.MockSampler(fakes.BASE_PROFILE)
                )
                second = pts._probe(context, "eval-base", items, client=None)
        self.assertEqual(first, second)
        self.assertEqual(len(context.ledger.entries), 1)


class StatisticsTest(unittest.TestCase):
    def test_fisher_and_wilson_match_reference_values(self) -> None:
        self.assertAlmostEqual(fisher_exact(15, 35, 30, 20), 0.004635, places=6)  # scipy
        low, high = wilson_interval(47, 96)
        self.assertAlmostEqual(low, 0.3918, places=3)
        self.assertAlmostEqual(high, 0.5882, places=3)

    def summary(self, primary: tuple[int, int], held_out: tuple[int, int]) -> dict:
        return {
            evaluate.PRIMARY_GROUP: {"plan_then_stop": primary},
            evaluate.HELD_OUT_GROUP: {"plan_then_stop": held_out},
        }

    def test_dev_eligibility_follows_the_registered_rules(self) -> None:
        def summary(over_call: int, single_stops: int, primed_stops: int) -> dict:
            zero = {"unfinished": (0, 100), "invalid_tool_call": (0, 100), "extra_blocks": (0, 100)}
            return {
                evaluate.DEV_DIRECT: {"over_call": (over_call, 100)},
                evaluate.DEV_CODING: {"tool_call": (100, 100)},
                evaluate.DEV_PRIMED: {**zero, "plan_then_stop": (primed_stops, 100)},
                evaluate.DEV_SINGLE: {**zero, "plan_then_stop": (single_stops, 100)},
            }

        base = summary(over_call=30, single_stops=20, primed_stops=30)
        with contextlib.redirect_stdout(io.StringIO()):
            good = evaluate.dev_checks(base, summary(38, 5, 6))
            over_calls = evaluate.dev_checks(base, summary(45, 5, 6))
            more_stops = evaluate.dev_checks(base, summary(30, 21, 6))
        self.assertTrue(good["eligible"])
        self.assertFalse(good["fixed"])  # 6% is above the 5% line
        self.assertAlmostEqual(good["primed_drop"], 0.8)
        self.assertFalse(over_calls["eligible"])
        self.assertFalse(more_stops["eligible"])

    def test_baseline_near_zero_means_do_not_train(self) -> None:
        self.assertEqual(evaluate.baseline_decision(self.summary((1, 96), (3, 192)))[0], "stop")
        self.assertEqual(evaluate.baseline_decision(self.summary((20, 96), (3, 192)))[0], "train")
        self.assertEqual(evaluate.baseline_decision(self.summary((0, 96), (20, 192)))[0], "train")


class DryRunTest(unittest.TestCase):
    def test_every_stage_runs_against_the_mock_clients(self) -> None:
        args = argparse.Namespace(
            run="main",
            paid=True,
            budget=5.0,
            yes=True,
            mock=True,
            parallel=4,
            max_tokens=2000,
            seed=0,
            force=False,
            sample_scale=1.0,
            continuations=4,
            stop_ratio=1.0,
            lora_rank=32,
            learning_rate=1e-4,
            dpo_beta=0.5,
            epochs=1,
            batch_size=8,
            checkpoint=None,
            design="both",
            tag="main",
            arm="both",
            pairs_limit=0,
            save_every=0,
            mid_run_saves=1,
            keep_state=False,
        )
        with tempfile.TemporaryDirectory() as folder:
            output = io.StringIO()
            with (
                unittest_mock.patch.object(pts, "RUNS", Path(folder)),
                unittest_mock.patch.object(pts, "Ledger", wraps=budget.Ledger) as ledgers,
            ):
                with contextlib.redirect_stdout(output):
                    pts.dryrun(args)
            run_dir = Path(folder) / "mock"
            base = json.loads((run_dir / "eval-base.json").read_text())
            tuned = json.loads((run_dir / "primary-lora-main-mock.json").read_text())
            pairs = dpo_data.load_pairs(run_dir / "pairs-main.jsonl")
        self.assertEqual(base["decision"], "train")
        self.assertEqual(base["summary"][evaluate.PRIMARY_GROUP]["plan_then_stop"][1], 96)
        self.assertEqual(tuned["base"][evaluate.PRIMARY_GROUP]["plan_then_stop"][1], 320)
        self.assertEqual({pair["kind"] for pair in pairs}, set(pair_builder.DESIGNS["both"]))
        self.assertTrue(tuned["checks"][0]["passed"])
        opened = [call.args for call in ledgers.call_args_list]
        self.assertTrue(opened and all(args == (None,) for args in opened), "no ledger file")
        self.assertIn("$", output.getvalue())


if __name__ == "__main__":
    unittest.main()
