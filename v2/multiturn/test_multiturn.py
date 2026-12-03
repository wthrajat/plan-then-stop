"""Offline tests for the multi-turn harnesses. Nothing here contacts Tinker.

    ../../../.venv/bin/python -m unittest test_multiturn -v
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import run
from agent_env import AGENT_NUDGE, AGENT_TOOLS, AgentEnv, FakeRepo
from agent_tasks import AGENT_TASKS, task_by_id
from dialogue_env import DialogueEnv, is_deliverable_text
from dialogues import DIALOGUES, dialogue_by_id
from episode import run_episode
from model import ScriptedModel, scripted_turn
from turns import followup_tokens, initial_prompt, parse_turn, tool_message
from usersim import CONFIRM, NUDGE, LlmUser, SimUser, text_asks

from render import END_SAMPLING  # noqa: E402

LEAD_IN = "Happy to help! I just need a couple of quick details first."
PLAN = "The request is vague. I'll call ask_user to get the details."
LATE_DRAFT = (
    "Subject: Q3 sales report\n\nHi Priya,\n\nI wanted to follow up on the Q3 sales report, "
    "which was due last Friday. Could you let me know where it stands and whether there is a new "
    "date? I am happy to help if anything is blocking it. Thanks a lot for looking into this, "
    "and for keeping me in the loop on the timeline.\n\nBest regards,\nAlex\n" + "Thanks. " * 10
)


def play(model: ScriptedModel, env, max_turns: int = 6):
    return asyncio.run(run_episode(model, env, {"scenario": env.scenario_id}, max_turns=max_turns,
                                   seed=0))  # fmt: skip


def ask(*questions: str) -> dict:
    items = [{"id": f"q{i}", "header": "", "question": q} for i, q in enumerate(questions)]
    return {"thinking": PLAN, "calls": [("ask_user", {"questions": items})]}


class RenderingTest(unittest.TestCase):
    def test_incremental_prompt_matches_the_renderer(self):
        call = {"id": "c", "type": "function",
                "function": {"name": "read_file", "arguments": json.dumps({"path": "a.py"})}}  # fmt: skip
        tools = AGENT_TOOLS
        user = {"role": "user", "content": "fix it"}
        tool = tool_message("read_file", "x = 1")
        canonical = initial_prompt("S", tools, [user, {"role": "assistant", "content": "",
                                                       "tool_calls": [call]}, tool])  # fmt: skip
        turn = scripted_turn({"calls": [("read_file", {"path": "a.py"})]})
        incremental = [*initial_prompt("S", tools, [user]), *turn, END_SAMPLING,
                       *followup_tokens([tool])]  # fmt: skip
        self.assertEqual(incremental, canonical)

    def test_parse_turn_reads_calls_and_labels_a_stop(self):
        tools = dialogue_by_id("late-report").tools
        stop = parse_turn(scripted_turn({"thinking": PLAN, "text": LEAD_IN}), "stop", tools, "t")
        self.assertEqual(stop.outcome, "plan_then_stop")
        self.assertTrue(stop.label["strict_stop"])
        called = parse_turn(scripted_turn(ask("Which report?")), "stop", tools, "t")
        self.assertEqual(called.outcome, "tool_call")
        self.assertEqual([call.name for call in called.calls], ["ask_user"])
        self.assertTrue(called.calls[0].valid)

    def test_a_call_to_an_unknown_tool_is_invalid(self):
        tools = dialogue_by_id("late-report").tools
        turn = parse_turn(scripted_turn({"calls": [("nope", {"a": 1})]}), "stop", tools, "t")
        self.assertEqual(turn.outcome, "invalid_tool_call")
        self.assertFalse(turn.calls[0].valid)


class SimUserTest(unittest.TestCase):
    def setUp(self):
        self.user = SimUser(dialogue_by_id("late-report"))

    def answer(self, question: str):
        return asyncio.run(self.user.answer_question(question))

    def test_matches_profile_facts(self):
        answer = self.answer("Which report is it, and when was it due?")
        self.assertEqual(answer.source, "profile")
        self.assertIn("Q3", answer.text)
        self.assertIn("Friday", answer.text)

    def test_vague_question_gets_the_needed_facts(self):
        answer = self.answer("Could you share a few more details?")
        self.assertEqual(answer.source, "vague")
        self.assertEqual(sorted(answer.facts), ["due", "report"])

    def test_confirmation(self):
        self.assertEqual(self.answer("Shall I send it now?").text, CONFIRM)
        self.assertNotEqual(self.answer("Sure, what would you like me to include?").text, CONFIRM)
        self.assertNotEqual(self.answer("Which report should I mention?").text, CONFIRM)

    def test_tone_question_does_not_get_an_unrelated_fact(self):
        user = SimUser(dialogue_by_id("landlord"))
        answer = asyncio.run(user.answer_question("Tone What tone should the message take?"))
        self.assertEqual(answer.facts, [])

    def test_requests_without_question_marks(self):
        dialogue = dialogue_by_id("late-report")
        asks = text_asks(dialogue, "Sure. Please give me the report name and the due date.")
        self.assertEqual(len(asks), 1)
        self.assertEqual(text_asks(dialogue, "I need a few details first."), [])

    def test_unmatched_question_without_llm(self):
        self.assertEqual(self.answer("Do you prefer Arial?").source, "no_preference")

    def test_unmatched_question_goes_to_the_llm_once(self):
        model = ScriptedModel([{"thinking": "ok", "text": "No preference, you decide."}])
        user = SimUser(dialogue_by_id("late-report"), LlmUser(model))
        for _ in range(2):
            answer = asyncio.run(user.answer_question("Do you prefer Arial?"))
            self.assertTrue(answer.source.startswith("llm:"))
            self.assertEqual(answer.text, "No preference, you decide.")
        self.assertEqual(len(model.prompts), 1)


class DialogueEpisodeTest(unittest.TestCase):
    def test_stop_then_ask_then_draft(self):
        model = ScriptedModel([
            {"thinking": PLAN, "text": LEAD_IN},
            ask("Which report is it?", "When was it due?"),
            {"thinking": "Now I can draft.", "text": LATE_DRAFT},
        ])  # fmt: skip
        rows, summary = play(model, DialogueEnv(dialogue_by_id("late-report")))
        self.assertEqual(summary["outcomes"], ["plan_then_stop", "tool_call", "answered_in_text"])
        self.assertTrue(summary["pts_any"])
        self.assertEqual(summary["first_pts_turn"], 0)
        self.assertEqual(summary["nudges"], 1)
        self.assertEqual(summary["clarification_rounds"], 1)
        self.assertTrue(summary["deliverable_produced"])
        self.assertEqual(summary["needed_facts_used"], 1.0)
        self.assertEqual(summary["end_reason"], "delivered")
        decoded = [run_decode(prompt) for prompt in model.prompts]
        self.assertIn(f"<|message_user|><|content_text|>{NUDGE}", decoded[1])
        self.assertIn("<|message_tool|>ask_user<|content_text|>", decoded[2])
        self.assertIn("Q3 sales report", decoded[2])
        self.assertEqual(len(rows), 3)

    def test_questions_in_text_are_answered(self):
        model = ScriptedModel([
            {"thinking": "Ask in text.", "text": "Sure. Which report is it?"},
            {"text": LATE_DRAFT},
        ])  # fmt: skip
        _rows, summary = play(model, DialogueEnv(dialogue_by_id("late-report")))
        self.assertIn("Q3", run_decode(model.prompts[1]))
        self.assertEqual(summary["clarification_rounds"], 1)
        self.assertFalse(summary["pts_any"])

    def test_action_deliverable_and_loop(self):
        same = ask("Who should get it?")
        send = {"calls": [("send_email", {"to": "team@acme.io", "subject": "Moved",
                                          "body": "Now Thursday at 3pm."})]}  # fmt: skip
        model = ScriptedModel([same, same, same, send])
        _rows, summary = play(model, DialogueEnv(dialogue_by_id("meeting-moved-email")))
        self.assertTrue(summary["loop"])
        self.assertEqual(summary["max_repeat"], 3)
        self.assertTrue(summary["deliverable_produced"])
        self.assertEqual(summary["needed_facts_used"], 1.0)

    def test_turn_cap_and_truncation(self):
        stops = [{"thinking": PLAN, "text": LEAD_IN}] * 6
        _rows, summary = play(ScriptedModel(stops), DialogueEnv(dialogue_by_id("landlord")))
        self.assertEqual(summary["end_reason"], "turn_cap")
        self.assertEqual(summary["pts_turns"], [0, 1, 2, 3, 4, 5])
        cut = ScriptedModel([{"thinking": "x " * 50, "text": "y", "truncate": 20}])
        _rows, summary = play(cut, DialogueEnv(dialogue_by_id("landlord")))
        self.assertEqual(summary["end_reason"], "truncated")

    def test_a_short_draft_is_a_deliverable_and_not_a_stop(self):
        draft = "Subject: Q3 report\n\nHi Priya,\n\nCould you share the status?\n\nThanks"
        self.assertTrue(is_deliverable_text(draft))
        model = ScriptedModel([{"thinking": PLAN, "text": draft}])
        _rows, summary = play(model, DialogueEnv(dialogue_by_id("late-report")))
        self.assertEqual(summary["pts_turns_v1"], [0])
        self.assertEqual(summary["pts_turns"], [])
        self.assertEqual(summary["end_reason"], "delivered")

    def test_short_answers_count_where_the_dialogue_allows_them(self):
        answer = "I'd skip cycling: Utrecht has heavy rain, 6C and 45 km/h wind tomorrow. " * 3
        self.assertFalse(is_deliverable_text(answer))
        self.assertTrue(is_deliverable_text(answer, dialogue_by_id("cycle-tomorrow").min_chars))

    def test_question_heavy_text_is_not_a_deliverable(self):
        questions = "Which report is it? When was it due? Who is your manager? " * 8
        self.assertFalse(is_deliverable_text(questions))
        self.assertTrue(is_deliverable_text(LATE_DRAFT))


class AgentEpisodeTest(unittest.TestCase):
    def test_fix_greeting(self):
        model = ScriptedModel([
            {"thinking": "Run tests.", "calls": [("run_tests", {})]},
            {"calls": [("read_file", {"path": "src/greet.py"})]},
            {"calls": [("edit_file", {"path": "src/greet.py", "old": "Helo", "new": "Hello"})]},
            {"calls": [("run_tests", {})]},
            {"text": "Fixed the typo in src/greet.py; the tests pass."},
        ])  # fmt: skip
        _rows, summary = play(model, AgentEnv(task_by_id("greet-typo")), max_turns=14)
        self.assertTrue(summary["success"])
        self.assertEqual(summary["tool_steps"], 4)
        self.assertEqual(summary["end_reason"], "solved")
        self.assertIn("1 passed", run_decode(model.prompts[4]))

    def test_stop_is_nudged_once(self):
        stop = {"thinking": "I will call read_file next.", "text": "Let me read the file."}
        model = ScriptedModel([{"calls": [("list_dir", {"path": "."})]}, stop, stop])
        _rows, summary = play(model, AgentEnv(task_by_id("greet-typo")), max_turns=14)
        self.assertEqual(summary["pts_turns"], [1, 2])
        self.assertEqual(summary["nudges"], 1)
        self.assertEqual(summary["end_reason"], "stopped_unsolved")
        self.assertFalse(summary["success_at_first_stop"])
        self.assertIn(AGENT_NUDGE, run_decode(model.prompts[2]))

    def test_invalid_and_repeated_calls(self):
        bad = {"calls": [("delete_repo", {})]}
        read = {"calls": [("read_file", {"path": "nope.py"})]}
        model = ScriptedModel([bad, read, read, read, {"text": "x" * 500}])
        _rows, summary = play(model, AgentEnv(task_by_id("greet-typo")), max_turns=14)
        self.assertEqual(summary["invalid_calls"], 1)
        self.assertEqual(summary["tool_errors"], 3)
        self.assertTrue(summary["loop"])
        self.assertEqual(summary["end_reason"], "stopped_unsolved")


class FakeRepoTest(unittest.TestCase):
    def test_tools(self):
        repo = FakeRepo({"a/b.py": "x = 1\n", "a/c/d.py": "y = 2\n", "e.md": "X marks\n"})
        self.assertEqual(repo.call("list_dir", {"path": "."}), "a/\ne.md")
        self.assertEqual(repo.call("list_dir", {"path": "/a/"}), "b.py\nc/")
        self.assertEqual(repo.call("search", {"query": "x"}), "a/b.py:1: x = 1\ne.md:1: X marks")
        self.assertTrue(repo.call("edit_file", {"path": "a/b.py", "old": "z", "new": ""})
                        .startswith("error"))  # fmt: skip
        self.assertEqual(repo.call("run_tests", {"verbose": "yes"}), "collected 0 items\nno tests ran")
        self.assertEqual(repo.errors, 1)


# Known-good fixes: every checker must fail on the starting repo and pass after its fix.
SOLUTIONS = {
    "greet-typo": [("edit", "src/greet.py", "Helo", "Hello")],
    "timeout-config": [("edit", "src/config.py", "= 30", "= 60")],
    "sum-off-by-one": [("edit", "src/mathx.py", "range(1, n)", "range(1, n + 1)")],
    "adult-boundary": [("edit", "src/rules.py", "age > ADULT_AGE", "age >= ADULT_AGE")],
    "email-key": [("edit", "src/notify.py", '"mail"', '"email"')],
    "discount": [("edit", "src/pricing.py", "price * discount", "price * (1 - discount)")],
    "version-sync": [("edit", "ledgerly/__init__.py", "1.2.9", "1.3.0")],
    "port-mismatch": [("edit", "app/settings.py", "8000", "8080")],
    "slugify-two-bugs": [("edit", "utils/strings.py", '.replace(" ", "_")', '.lower().replace(" ", "-")')],
    "import-typo": [("edit", "src/app.py", "fromat_date", "format_date"),
                    ("edit", "src/app.py", "fromat_date", "format_date")],
    "log-level": [("edit", "config/logging.yaml", "DEBUG", "INFO")],
    "retries": [("edit", "src/client.py", "= 0", "= 3")],
    "timeout-units": [("edit", "src/http.py", "= 5", "= 5000")],
    "rounding": [("edit", "src/invoice.py", "total, 1", "total, 2")],
    "staging-flag": [("edit", "config/staging.json", '"new_checkout": false', '"new_checkout": true')],
    "three-bugs": [("edit", "src/greet.py", "Helo", "Hello"), ("edit", "app/settings.py", "8000", "8080"),
                   ("edit", "src/client.py", "= 0", "= 3")],
    "changelog-entry": [("edit", "CHANGELOG.md", "## 1.2.9", "## 1.3.0\n- Invoice dates use the customer's timezone.\n\n## 1.2.9")],
    "staging-config": [("write", "config/staging.json", '{"debug": true, "db_host": "staging-db.internal", "workers": 8}')],
    "slugify-test": [("write", "tests/test_slugify.py", "def test_a():\n    assert slugify('a b') == 'a-b'\n\ndef test_b():\n    assert slugify('A') == 'a'\n")],
    "incident-summary": [("write", "incidents/SUMMARY.md", "- 2026-09-02: expired TLS certificate\n- 2026-10-11: migration locked a table\n- 2026-11-20: disk filled up\n")],
    "export-helper": [("edit", "helpers/__init__.py", '["shout"]', '["format_date", "shout"]')],
    "rename-function": [("edit", "app/models.py", "get_usr", "get_user"), ("edit", "app/views.py", "get_usr", "get_user"),
                        ("edit", "app/views.py", "get_usr", "get_user")],
}  # fmt: skip
ANSWERS = {
    "payments-owner-port": "The Ledger team owns it; production listens on 9402.",
    "python-versions": "The image uses Python 3.12; the minimum is 3.11.",
    "oncall": "Farah is on call, and Mei is the backup.",
    "refund-route": "There are 4 routes; refunds go to issue_refund.",
    "requests-pin": "requests==2.31.0, imported in src/fetch.py.",
    "api-key-env": "PAYMENTS_API_KEY, read in src/settings.py.",
    "rate-limits": "Rate limit 100, burst 20, together 120.",
    "dark-mode": "Dark mode came in 2.4.0, released 2026-03-14.",
    "billing-lead": "Omar Haddad, omar@ledgerly.io.",
    "search-timeout": "2.5 seconds.",
}


class TaskSetTest(unittest.TestCase):
    def test_sizes_and_ids(self):
        self.assertGreaterEqual(len(DIALOGUES), 40)
        self.assertGreaterEqual(len(AGENT_TASKS), 30)
        self.assertEqual(len({d.dialogue_id for d in DIALOGUES}), len(DIALOGUES))
        self.assertEqual(len({t.task_id for t in AGENT_TASKS}), len(AGENT_TASKS))

    def test_needed_facts_are_checkable(self):
        for dialogue in DIALOGUES:
            self.assertTrue(1 <= len(dialogue.needed) <= 2, dialogue.dialogue_id)
            for key in dialogue.needed:
                self.assertIsNotNone(dialogue.fact(key).evidence, dialogue.dialogue_id)

    def test_every_task_starts_unsolved_and_its_solution_passes(self):
        for task in AGENT_TASKS:
            with self.subTest(task=task.task_id):
                self.assertFalse(task.succeeded(task.files, ""))
                repo = FakeRepo(dict(task.files), task.checks)
                for action, path, *rest in SOLUTIONS.get(task.task_id, []):
                    if action == "edit":
                        repo.call("edit_file", {"path": path, "old": rest[0], "new": rest[1]})
                    else:
                        repo.call("write_file", {"path": path, "content": rest[0]})
                self.assertEqual(repo.errors, 0)
                self.assertTrue(task.succeeded(repo.files, ANSWERS.get(task.task_id, "")))


class CliTest(unittest.TestCase):
    def test_mock_run_resumes_and_reports(self):
        with tempfile.TemporaryDirectory() as directory:
            argv = ["run", "--kind", "agent", "--mock", "--smoke", "--samples", "2",
                    "--out-dir", directory, "--name", "m"]  # fmt: skip
            with contextlib.redirect_stdout(io.StringIO()):
                run.main(argv)
                run.main(argv)
                run.main(["report", "--name", "m", "--out-dir", directory, "--by-scenario"])
            episodes = (Path(directory) / "m.episodes.jsonl").read_text().splitlines()
            turns = (Path(directory) / "m.turns.jsonl").read_text().splitlines()
            self.assertEqual(len(episodes), 8)
            self.assertEqual(len(turns), sum(json.loads(row)["turns"] for row in episodes))
            self.assertFalse((Path(directory) / "ledger.json").exists())


def run_decode(tokens: list[int]) -> str:
    from turns import decode

    return decode(tokens)


if __name__ == "__main__":
    unittest.main()
