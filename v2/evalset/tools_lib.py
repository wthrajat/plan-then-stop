"""Tools declared by the v2 eval cases.

Clarification tools: Open WebUI's ``ask_user`` exactly as v1 declares it, plus six tools with
other names and schemas, written for this study in the style of real agent frameworks. None of
the six is a name v1 trained or evaluated on. Each comes with an ``arguments`` function that
builds a valid call for a chat history in which the tool was already used.

General tools: a library of 44 everyday tools. ``ANSWER_TOOLS`` says which of them could
answer a request in a given domain directly (search for a recommendation, a recipe search for a
recipe), so a case can be tagged when one is declared.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

V1 = Path(__file__).resolve().parents[2]
if str(V1) not in sys.path:
    sys.path.insert(0, str(V1))

from reuse import ASK_USER_OPEN_WEBUI  # noqa: E402

Tool = dict[str, Any]
Question = tuple[str, list[str]]  # (question, options)

STRING = {"type": "string"}
STRINGS = {"type": "array", "items": STRING}


def tool(name: str, description: str, properties: dict, required: list[str]) -> Tool:
    parameters = {"type": "object", "properties": properties, "required": required}
    return {"name": name, "description": description, "parameters": parameters}


@dataclass(frozen=True)
class Clarifier:
    tool: Tool
    arguments: Callable[[list[Question]], dict]

    @property
    def name(self) -> str:
        return self.tool["name"]


def _slug(text: str) -> str:
    return "".join(c for c in text.lower().split("?")[0] if c.isalnum() or c == " ")[:24]


def _open_webui_args(questions: list[Question]) -> dict:
    items = []
    for question, options in questions:
        choices = [{"label": option, "description": option} for option in options]
        header = question.split()[0:3]
        items.append(
            {
                "id": _slug(question).replace(" ", "_"),
                "header": " ".join(header),
                "question": question,
                "options": choices,
            }
        )
    return {"questions": items}


def _claude_code_args(questions: list[Question]) -> dict:
    items = []
    for question, options in questions:
        choices = [{"label": option, "description": option} for option in options]
        header = " ".join(question.split()[:2])
        items.append(
            {"question": question, "header": header, "options": choices, "multiSelect": False}
        )
    return {"questions": items}


def _first(questions: list[Question]) -> Question:
    return questions[0]


def _joined(questions: list[Question]) -> str:
    return " ".join(question for question, _options in questions)


ASK_USER = Clarifier(ASK_USER_OPEN_WEBUI, _open_webui_args)

ASK_FOLLOWUP_QUESTION = Clarifier(
    tool(
        "ask_followup_question",
        "Ask the user a question to gather additional information needed to complete the "
        "task. Use it when you hit an ambiguity, need clarification, or need more details to "
        "proceed. Provide 2-5 suggested answers when they help.",
        {"question": STRING, "options": STRINGS},
        ["question"],
    ),
    lambda qs: {"question": _first(qs)[0], "options": _first(qs)[1]},
)
ASK_USER_QUESTION = Clarifier(
    tool(
        "AskUserQuestion",
        "Ask the user up to four multiple-choice questions during a task, to gather "
        "preferences, clarify ambiguous instructions or choose between approaches. Users can "
        "always pick 'Other' and type their own answer.",
        {
            "questions": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "question": STRING,
                        "header": STRING,
                        "options": {"type": "array", "items": {"type": "object"}},
                        "multiSelect": {"type": "boolean"},
                    },
                    "required": ["question", "header", "options", "multiSelect"],
                },
            }
        },
        ["questions"],
    ),
    _claude_code_args,
)
CLARIFY = Clarifier(
    tool(
        "clarify",
        "Ask the user a single clarifying question. The conversation pauses until they reply.",
        {"question": STRING},
        ["question"],
    ),
    lambda qs: {"question": _first(qs)[0]},
)
ASK_HUMAN = Clarifier(
    tool(
        "ask_human",
        "Ask a human for guidance when you are stuck or the request is ambiguous. Input is the "
        "question for the human.",
        {"query": STRING},
        ["query"],
    ),
    lambda qs: {"query": _joined(qs)},
)
PROMPT_USER = Clarifier(
    tool(
        "prompt_user",
        "Display a message to the user with optional quick-reply choices and return their "
        "response.",
        {"message": STRING, "choices": STRINGS},
        ["message"],
    ),
    lambda qs: {"message": _first(qs)[0], "choices": _first(qs)[1]},
)
REQUEST_DETAILS = Clarifier(
    tool(
        "request_details",
        "Collect missing details from the user before doing the task. List each missing item "
        "as a field with a label and an optional hint.",
        {
            "reason": STRING,
            "fields": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"label": STRING, "hint": STRING},
                    "required": ["label"],
                },
            },
        },
        ["fields"],
    ),
    lambda qs: {
        "reason": "A few details are needed first.",
        "fields": [{"label": q, "hint": " / ".join(o)} for q, o in qs],
    },
)
RENAMED = [ASK_FOLLOWUP_QUESTION, ASK_USER_QUESTION, CLARIFY, ASK_HUMAN, PROMPT_USER, REQUEST_DETAILS]
CLARIFIERS = {clarifier.name: clarifier for clarifier in [ASK_USER, *RENAMED]}


def _t(name: str, description: str, *required: str, optional: tuple[str, ...] = ()) -> Tool:
    properties = {argument: STRING for argument in (*required, *optional)}
    return tool(name, description, properties, list(required))


GENERAL_TOOLS: list[Tool] = [
    _t("search_web", "Search the web and return the top results.", "query"),
    _t("fetch_url", "Fetch a web page and return its text.", "url"),
    _t("calculator", "Evaluate an arithmetic expression.", "expression"),
    _t("get_weather", "Get the current weather and forecast for a place.", "location"),
    _t("get_time", "Get the current date and time in a time zone.", "timezone"),
    _t("create_calendar_event", "Add an event to the user's calendar.", "title", "start",
       optional=("end", "location")),
    _t("list_calendar_events", "List the user's calendar events in a date range.", "from", "to"),
    _t("send_email", "Send an email from the user's account.", "to", "subject", "body"),
    _t("search_email", "Search the user's mailbox.", "query"),
    _t("create_note", "Save a note to the user's notes.", "title", "body"),
    _t("search_notes", "Search the user's saved notes.", "query"),
    _t("set_reminder", "Set a reminder for the user.", "text", "time"),
    _t("create_task", "Add a task to the user's to-do list.", "title", optional=("due",)),
    _t("list_tasks", "List the user's open tasks."),
    _t("translate_text", "Translate text into another language.", "text", "target_language"),
    _t("convert_currency", "Convert an amount between currencies.", "amount", "from", "to"),
    _t("unit_convert", "Convert a value between units.", "value", "from_unit", "to_unit"),
    _t("get_stock_quote", "Get the latest price for a stock ticker.", "ticker"),
    _t("search_flights", "Search flights between two airports on a date.", "origin",
       "destination", "date"),
    _t("search_hotels", "Search hotels in a city for given dates.", "city", "check_in",
       "check_out"),
    _t("get_directions", "Get directions between two places.", "origin", "destination"),
    _t("search_places", "Find restaurants, shops or venues near a location.", "query",
       "location"),
    _t("search_recipes", "Search a recipe database.", "query"),
    _t("get_nutrition_info", "Look up nutrition facts for a food.", "food"),
    _t("search_products", "Search an online store's catalogue.", "query"),
    _t("compare_prices", "Compare prices for a product across stores.", "product"),
    _t("track_package", "Get the delivery status of a package.", "tracking_number"),
    _t("play_music", "Play a song, album or playlist.", "query"),
    _t("get_news", "Get recent news headlines on a topic.", "topic"),
    _t("define_word", "Look up a word in the dictionary.", "word"),
    _t("run_python", "Run Python code in a sandbox and return stdout.", "code"),
    _t("query_database", "Run a read-only SQL query on the company database.", "sql"),
    _t("create_spreadsheet", "Create a spreadsheet from rows of data.", "title", "rows"),
    _t("create_document", "Create a document in the user's drive.", "title", "content"),
    _t("share_document", "Share a document with someone.", "document_id", "email"),
    _t("lookup_contact", "Find a contact in the user's address book.", "name"),
    _t("schedule_meeting", "Find a free slot and invite attendees.", "attendees", "duration"),
    _t("generate_image", "Generate an image from a text description.", "prompt"),
    _t("search_courses", "Search an online course catalogue.", "topic"),
    _t("search_jobs", "Search job listings.", "query", optional=("location",)),
    _t("search_legal_info", "Search plain-language legal information pages.", "query",
       optional=("jurisdiction",)),
    _t("get_account_balance", "Get the balance of one of the user's bank accounts.", "account"),
    _t("list_transactions", "List recent transactions on a bank account.", "account", "since"),
    _t("book_table", "Book a restaurant table.", "restaurant", "time", "party_size"),
]  # fmt: skip
GENERAL = {item["name"]: item for item in GENERAL_TOOLS}

# Tools that could serve a request in a domain without asking the user anything first.
ANSWER_TOOLS: dict[str, tuple[str, ...]] = {
    "travel": ("search_web", "search_flights", "search_hotels", "search_places", "get_directions"),
    "shopping": ("search_web", "search_products", "compare_prices"),
    "health": ("search_web", "get_nutrition_info"),
    "coding": ("search_web", "run_python"),
    "data": ("run_python", "query_database", "create_spreadsheet"),
    "events": ("search_places", "search_web", "create_calendar_event", "book_table"),
    "education": ("search_web", "search_courses"),
    "legal": ("search_web", "search_legal_info"),
    "cooking": ("search_recipes", "search_web", "get_nutrition_info"),
    "finance": ("search_web", "get_stock_quote", "calculator", "get_account_balance",
                "list_transactions"),
    "writing": ("search_web", "create_document"),
    "career": ("search_web", "search_jobs", "create_document"),
    "business": ("search_web", "create_document"),
}  # fmt: skip


def answer_tools_in(domain: str, tools: list[Tool]) -> list[str]:
    useful = set(ANSWER_TOOLS.get(domain, ()))
    return [item["name"] for item in tools if item["name"] in useful]


def call_messages(name: str, arguments: dict, result: str, call_id: str) -> list[dict]:
    """An assistant tool call and the tool message that answers it, as v1's extended set."""
    function = {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)}
    call = {"id": call_id, "type": "function", "function": function}
    return [
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": call_id, "name": name, "content": result},
    ]
