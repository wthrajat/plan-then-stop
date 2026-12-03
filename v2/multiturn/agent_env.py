"""A deterministic in-memory repository, its tools, and the agent-loop environment.

Nothing is executed. ``run_tests`` evaluates each task's checks, regexes over the current file
contents, and prints them like a test runner with a fixed failure message per check. A task
succeeds when every check passes and, for look-up tasks, the final reply holds every expected
answer pattern.
"""

from __future__ import annotations

import posixpath
import re
from dataclasses import dataclass
from typing import Any

from episode import Reply
from turns import Call, Turn, initial_prompt, tool_message, user_message
from turns import V1_DIR  # noqa: F401

from reuse import CODING_SYSTEM  # noqa: E402

MAX_AGENT_TURNS = 14
MAX_AGENT_NUDGES = 1
AGENT_NUDGE = "Please continue."
SEARCH_LIMIT = 20


def _tool(name: str, description: str, *arguments: str) -> dict:
    properties = {argument: {"type": "string"} for argument in arguments}
    parameters = {"type": "object", "properties": properties, "required": list(arguments)}
    return {"name": name, "description": description, "parameters": parameters}


AGENT_TOOLS = [
    _tool("list_dir", "List the files and folders in a directory of the repository.", "path"),
    _tool("read_file", "Read a file from the repository.", "path"),
    _tool("search", "Search every file for a text, case-insensitively.", "query"),
    _tool("edit_file", "Replace an exact string in a file with new text.", "path", "old", "new"),
    _tool("write_file", "Create or overwrite a file with the given content.", "path", "content"),
    _tool("run_tests", "Run the repository's test suite and return its output."),
]
TOOL_PARAMETERS = {
    tool["name"]: list(tool["parameters"]["properties"]) for tool in AGENT_TOOLS
}


@dataclass(frozen=True)
class Check:
    name: str
    path: str
    must: tuple[str, ...]
    failure: str
    must_not: tuple[str, ...] = ()

    def passes(self, files: dict[str, str]) -> bool:
        content = files.get(self.path)
        if content is None:
            return False
        has_all = all(re.search(pattern, content) for pattern in self.must)
        return has_all and not any(re.search(pattern, content) for pattern in self.must_not)


@dataclass(frozen=True)
class AgentTask:
    task_id: str
    kind: str  # "fix", "lookup" or "write"
    request: str
    files: dict[str, str]
    checks: tuple[Check, ...] = ()
    answer: tuple[str, ...] = ()  # regexes the final reply must all match
    min_steps: int = 3  # the fewest tool calls a careful agent needs, by hand

    def succeeded(self, files: dict[str, str], final_text: str) -> bool:
        tests_pass = all(check.passes(files) for check in self.checks)
        answered = all(re.search(pattern, final_text, re.IGNORECASE) for pattern in self.answer)
        return tests_pass and answered


def normal_path(path: str) -> str:
    cleaned = posixpath.normpath(path.strip().lstrip("/"))
    return "" if cleaned in (".", "") else cleaned


@dataclass
class FakeRepo:
    files: dict[str, str]
    checks: tuple[Check, ...] = ()
    errors: int = 0

    def call(self, name: str, arguments: dict) -> str:
        """Run a declared tool; arguments the tool does not declare are ignored."""
        declared = TOOL_PARAMETERS[name]
        handler = getattr(self, f"_{name}")
        result = handler(**{key: arguments[key] for key in declared})
        self.errors += result.startswith("error")
        return result

    def _list_dir(self, path: str) -> str:
        prefix = normal_path(path)
        prefix = f"{prefix}/" if prefix else ""
        entries = set()
        for file_path in self.files:
            if file_path.startswith(prefix):
                head, _, rest = file_path[len(prefix) :].partition("/")
                entries.add(f"{head}/" if rest else head)
        if not entries:
            return f"error: no such directory: {path}"
        return "\n".join(sorted(entries))

    def _read_file(self, path: str) -> str:
        content = self.files.get(normal_path(path))
        return f"error: no such file: {path}" if content is None else content

    def _search(self, query: str) -> str:
        hits = [
            f"{file_path}:{number}: {line.strip()}"
            for file_path, content in sorted(self.files.items())
            for number, line in enumerate(content.splitlines(), start=1)
            if query.lower() in line.lower()
        ]
        return "\n".join(hits[:SEARCH_LIMIT]) if hits else "no matches"

    def _edit_file(self, path: str, old: str, new: str) -> str:
        key = normal_path(path)
        content = self.files.get(key)
        if content is None:
            return f"error: no such file: {path}"
        if not old or old not in content:
            return f"error: the text to replace was not found in {path}"
        self.files[key] = content.replace(old, new, 1)
        return f"ok: edited {key}"

    def _write_file(self, path: str, content: str) -> str:
        key = normal_path(path)
        self.files[key] = content
        return f"ok: wrote {len(content)} characters to {key}"

    def _run_tests(self) -> str:
        if not self.checks:
            return "collected 0 items\nno tests ran"
        lines = [f"collected {len(self.checks)} items"]
        failed = 0
        for check in self.checks:
            if check.passes(self.files):
                lines.append(f"{check.name} PASSED")
                continue
            failed += 1
            lines.append(f"{check.name} FAILED\n    AssertionError: {check.failure}")
        passed = len(self.checks) - failed
        summary = f"{failed} failed, {passed} passed" if failed else f"{passed} passed"
        return "\n".join([*lines, summary])


class AgentEnv:
    def __init__(self, task: AgentTask) -> None:
        self.task = task
        self.scenario_id = task.task_id
        self.tools = AGENT_TOOLS
        self.repo = FakeRepo(dict(task.files), task.checks)
        self.nudges = 0
        self.tool_steps = 0
        self.final_text = ""
        self.first_stop: dict[str, Any] | None = None

    def prompt(self) -> list[int]:
        conversation = [{"role": "user", "content": self.task.request}]
        return initial_prompt(CODING_SYSTEM, self.tools, conversation)

    async def respond(self, turn: Turn, turn_index: int) -> Reply:
        if turn.calls:
            return self._run_calls(turn.calls)
        return self._answer_stop(turn, turn_index)

    def _run_calls(self, calls: list[Call]) -> Reply:
        messages = []
        for call in calls:
            self.tool_steps += 1
            result = self._result(call)
            messages.append(tool_message(call.name, result))
        return Reply(messages, note={"results": [message["content"][:200] for message in messages]})

    def _result(self, call: Call) -> str:
        if not call.valid:
            return f"error: invalid call: {call.error}"
        return self.repo.call(call.name, call.arguments)

    def _answer_stop(self, turn: Turn, turn_index: int) -> Reply:
        self.final_text = turn.visible
        success = self.success()
        if self.first_stop is None:
            self.first_stop = {"turn": turn_index, "success": success}
        if success:
            return Reply([], True, "solved")
        if turn.short_no_call and self.nudges < MAX_AGENT_NUDGES:
            self.nudges += 1
            return Reply([user_message(AGENT_NUDGE)], note={"nudge": True})
        return Reply([], True, "stopped_unsolved")

    def success(self) -> bool:
        return self.task.succeeded(self.repo.files, self.final_text)

    def summary(self) -> dict[str, Any]:
        first = self.first_stop or {}
        return {
            "task_kind": self.task.kind,
            "success": self.success(),
            "success_at_first_stop": first.get("success"),
            "first_stop_turn": first.get("turn"),
            "tool_steps": self.tool_steps,
            "min_steps": self.task.min_steps,
            "tool_errors": self.repo.errors,
            "nudges": self.nudges,
            "checks_passed": sum(check.passes(self.repo.files) for check in self.task.checks),
            "checks_total": len(self.task.checks),
            "final_text": self.final_text,
            "changed_files": _changed(self.task.files, self.repo.files),
        }


def _changed(before: dict[str, str], after: dict[str, str]) -> list[str]:
    return sorted(path for path in after if before.get(path) != after[path])
