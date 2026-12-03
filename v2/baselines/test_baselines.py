"""Offline tests for the baseline arms and the SFT data. None of them contacts Tinker.

    ../../../.venv/bin/python -m unittest test_baselines
"""

from __future__ import annotations

import asyncio
import collections
import dataclasses
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import arms
import sft_train
from arms import Runner
from cases import ASK_CLARIFYING_QUESTION, eval_cases
from fakes import _turn
from reuse import ASK_USER_OPEN_WEBUI
from label import label_rows
from render import CONTENT_TEXT, END_SAMPLING, MESSAGE_MODEL, load_renderer, prompt_tokens

ASK = ASK_USER_OPEN_WEBUI


def _sequence(tokens: list[int], stop: str = "stop") -> SimpleNamespace:
    return SimpleNamespace(tokens=tokens, stop_reason=stop)


class ScriptedSampler:
    """Returns the given turns in order and records each prompt it was sent."""

    def __init__(self, replies: list[list[int]]) -> None:
        self.replies = list(replies)
        self.prompts: list[list[int]] = []
        self.params: list = []

    async def sample(self, prompt, num_samples, sampling_params, **_options):
        self.prompts.append(prompt.to_ints())
        self.params.append(sampling_params)
        return SimpleNamespace(sequences=[_sequence(self.replies.pop(0)) for _ in range(num_samples)])


def _runner(client) -> Runner:
    return Runner(client, asyncio.Semaphore(arms.PARALLEL))


def _case(case_id: str = "eval-chat-01") -> object:
    return {case.case_id: case for case in eval_cases()}[case_id]


def _stop() -> list[int]:
    """A planned-then-stopped turn as the sampler returns it (no end-of-turn token)."""
    return _turn("plan_then_stop", ASK)[:-1]


def _continuation(kind: str) -> list[int]:
    turn = _turn(kind, ASK)
    return turn[turn.index(MESSAGE_MODEL) + 1 : -1]


def _first_row(tokens: list[int]) -> dict:
    case = _case()
    timing = {"seed": None, "started_at": "", "finished_at": "", "request_seconds": 0.0}
    return arms.make_row("base", case, 0, [1, 2, 3], _sequence(tokens), timing)


class TurnShapeTest(unittest.TestCase):
    def test_stop_after_text_is_detected(self) -> None:
        self.assertTrue(arms.ends_after_text_without_call(_stop(), "stop"))

    def test_calls_and_cut_off_turns_are_not(self) -> None:
        call = _turn("tool_call", ASK)[:-1]
        self.assertFalse(arms.ends_after_text_without_call(call, "stop"))
        self.assertFalse(arms.ends_after_text_without_call(_stop()[:-3], "length"))

    def test_blocks_are_parsed_in_order(self) -> None:
        kinds = [block["kind"] for block in arms.parse_blocks(_turn("tool_call", ASK))]
        self.assertEqual(kinds, ["thinking", "tool_call"])
        kinds = [block["kind"] for block in arms.parse_blocks(_stop())]
        self.assertEqual(kinds, ["thinking", "text"])

    def test_detector_reads_the_thinking(self) -> None:
        case = _case()
        self.assertTrue(arms.thinking_names_tool(case, _stop(), "stop"))
        answered = _turn("answered", ASK)[:-1]
        self.assertFalse(arms.thinking_names_tool(case, answered, "stop"))


class SeedTest(unittest.TestCase):
    def test_multi_sample_requests_are_not_seeded(self) -> None:
        self.assertIsNone(arms.seed_for("x", count=16))
        self.assertEqual(arms.seed_for("x"), arms.seed_for("x"))
        self.assertNotEqual(arms.seed_for("x"), arms.seed_for("y"))


class ContinueTest(unittest.TestCase):
    def _run(self, arm: str, first: list[int], later: list[list[int]]) -> tuple[dict, ScriptedSampler]:
        client = ScriptedSampler(later)
        run = arms.build_arms()[arm]["run"]
        rows = asyncio.run(run(_runner(client), _case(), 1, [_first_row(first)]))
        return rows[0], client

    def test_continue_once_writes_the_call_and_is_labelled(self) -> None:
        row, client = self._run("continue_always", _stop(), [_continuation("call_only")])
        self.assertEqual(client.prompts[0][-1], MESSAGE_MODEL)
        self.assertEqual(client.params[0].max_tokens, arms.CONTINUE_MAX_TOKENS)
        self.assertTrue(row["continued"])
        self.assertEqual(row["rounds"], 1)
        self.assertGreater(row["extra_tokens"], 1)
        self.assertEqual(row["key"], "continue_always|eval-chat-01|0")
        self.assertEqual(label_rows(eval_cases(), [row])[0]["outcome"], "tool_call")

    def test_continue_once_stops_after_one_round(self) -> None:
        texts = [_continuation("answered")] * 3
        row, client = self._run("continue_always", _stop(), texts)
        self.assertEqual(len(client.prompts), 1)
        self.assertEqual(row["rounds"], 1)

    def test_eos_ban_repeats_up_to_its_cap(self) -> None:
        texts = [_continuation("answered")] * 10
        row, client = self._run("eos_ban", _stop(), texts)
        self.assertEqual(row["rounds"], arms.BAN_MAX_ROUNDS)
        self.assertEqual(len(client.prompts), arms.BAN_MAX_ROUNDS)

    def test_detector_arm_leaves_unplanned_text_alone(self) -> None:
        answered = _turn("answered", ASK)[:-1]
        row, client = self._run("continue_detect", answered, [])
        self.assertFalse(row["continued"])
        self.assertFalse(row["detector_fired"])
        self.assertEqual(client.prompts, [])

    def test_calls_are_never_continued(self) -> None:
        call = _turn("tool_call", ASK)[:-1]
        row, client = self._run("continue_always", call, [])
        self.assertFalse(row["continued"])
        self.assertEqual(row["extra_tokens"], 0)

    def test_resampling_starts_from_the_prompt(self) -> None:
        later = [_stop(), _turn("tool_call", ASK)[:-1]]
        row, client = self._run("resample_k4", _stop(), later)
        self.assertEqual(client.prompts[0], prompt_tokens(_case()))
        self.assertEqual(row["rounds"], 2)
        self.assertEqual(label_rows(eval_cases(), [row])[0]["outcome"], "tool_call")


class PromptArmTest(unittest.TestCase):
    def _decoded(self, case) -> str:
        _renderer, tokenizer = load_renderer()
        return tokenizer.decode(prompt_tokens(case))

    def test_system_prompt_comes_after_the_tools_and_names_the_tool(self) -> None:
        case = arms.with_system_prompt(_case("eval-chat-03"), arms.PROMPTS["prompt_rule_example"])
        text = self._decoded(case)
        self.assertLess(text.index("tool_declare"), text.index("Rule for tools"))
        self.assertIn("call ask_user straight away", text)
        self.assertIn(_case("eval-chat-03").system, text)

    def test_fewshot_puts_a_called_tool_first_in_the_history(self) -> None:
        case = arms.with_fewshot(_case("hf21-seven-messages"))
        self.assertEqual(len(case.conversation), 4 + 7)
        text = self._decoded(case)
        self.assertIn("<|message_model|>ask_user<|content_invoke_tool_json|>", text)
        self.assertLess(text.index(arms.FEWSHOT_REQUEST), text.index("Hello"))

    def test_fewshot_knows_every_training_tool_and_refuses_others(self) -> None:
        clarify = dataclasses.replace(_case(), tools=[ASK_CLARIFYING_QUESTION])
        self.assertIn("ask_clarifying_question", self._decoded(arms.with_fewshot(clarify)))
        with self.assertRaises(ValueError):
            arms.fewshot_exchange("get_weather")

    def test_prompt_arm_keeps_the_original_case_id(self) -> None:
        client = ScriptedSampler([_stop()] * 2)
        run = arms.build_arms()["prompt_rule"]["run"]
        rows = asyncio.run(run(_runner(client), _case(), 2))
        self.assertEqual({row["case"] for row in rows}, {"eval-chat-01"})
        self.assertIsNone(client.params[0].seed)
        self.assertIn("Rule for tools", load_renderer()[1].decode(client.prompts[0]))


class RegistryTest(unittest.TestCase):
    def test_registry_lists_every_arm_with_its_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            registry = arms.write_registry(Path(folder) / "arms.json")
        for name in ("base", "continue_always", "continue_detect", "eos_ban", "resample_k4",
                     "prompt_soft", "prompt_rule", "prompt_rule_example", "prompt_fewshot",
                     "sft_chosen", "sft_full", "dpo_seed0", "dpo_pub"):
            self.assertIn(name, registry)
        self.assertTrue(registry["dpo_seed0"]["checkpoint"].startswith("tinker://64acbb1c"))
        self.assertTrue(registry["dpo_pub"]["checkpoint"].startswith("tinker://9d8b6d22"))

    def test_adapter_without_checkpoint_refuses_to_run(self) -> None:
        with self.assertRaises(SystemExit):
            arms.make_client({"kind": "adapter", "checkpoint": None}, mock=True)


class SftDataTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.pairs = sft_train.seen_pairs()
        cls.examples = sft_train.build_examples()

    def test_the_pairs_are_the_ones_dpo_saw(self) -> None:
        kinds = collections.Counter(pair["kind"] for pair in self.pairs)
        expected = {"call_after_thinking": 15, "call_after_plan": 3, "text_after_thinking": 9,
                    "stop_after_call": 9, "stop_after_answer": 4}
        self.assertEqual(dict(kinds), expected)
        self.assertEqual(len({pair["case"] for pair in self.pairs}), 27)

    def test_chosen_examples_score_only_the_chosen_tokens(self) -> None:
        for pair, example in zip(self.pairs, self.examples["sft_chosen"]):
            self.assertEqual(example["tokens"][example["loss_from"] :], pair["chosen"])

    def test_full_examples_score_the_whole_turn(self) -> None:
        for pair, example in zip(self.pairs, self.examples["sft_full"]):
            self.assertEqual(example["loss_from"], len(pair["prompt"]))
            self.assertEqual(example["tokens"][-1], END_SAMPLING)
            if pair["kind"].startswith("call"):
                self.assertIn(arms.INVOKE_TOOL_JSON, example["tokens"][example["loss_from"] :])

    def test_a_turn_that_does_not_extend_the_pair_is_refused(self) -> None:
        pair = self.pairs[0]
        with self.assertRaises(ValueError):
            sft_train.full_example(pair, [CONTENT_TEXT, *pair["shared"]])

    def test_first_epoch_keeps_dpo_order_and_later_epochs_shuffle(self) -> None:
        dataset = sft_train.FixedOrderDataset(self.examples["sft_chosen"], 8)
        dataset.set_epoch(0)
        self.assertEqual(dataset.examples, self.examples["sft_chosen"])
        dataset.set_epoch(1)
        self.assertNotEqual(dataset.examples, self.examples["sft_chosen"])
        self.assertEqual(len(dataset), 5)

    def test_datum_weights_cover_only_the_loss_tokens(self) -> None:
        example = self.examples["sft_chosen"][0]
        datum = sft_train.to_datum(example)
        weight = sum(datum.loss_fn_inputs["weights"].data)
        self.assertEqual(weight, len(example["tokens"]) - example["loss_from"])


class SelectionTest(unittest.TestCase):
    @staticmethod
    def _result(name: str, eligible: bool, fixed: bool) -> dict:
        return {"checkpoint": {"name": name}, "selection": {"eligible": eligible, "fixed": fixed}}

    def test_earliest_eligible_and_fixed_wins(self) -> None:
        results = [self._result("000005", False, True), self._result("000010", True, True),
                   self._result("final", True, True)]
        picked, _reason = sft_train.select(results)
        self.assertEqual(picked["checkpoint"]["name"], "000010")

    def test_then_the_final_checkpoint_then_the_latest_eligible(self) -> None:
        results = [self._result("000005", True, False), self._result("final", True, False)]
        self.assertEqual(sft_train.select(results)[0]["checkpoint"]["name"], "final")
        results = [self._result("000005", True, False), self._result("final", False, False)]
        self.assertEqual(sft_train.select(results)[0]["checkpoint"]["name"], "000005")
        self.assertIsNone(sft_train.select([self._result("final", False, True)])[0])


if __name__ == "__main__":
    unittest.main()
