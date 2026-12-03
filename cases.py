"""Conversations for the plan-then-stop pipeline.

Three disjoint splits:

- eval:  the exact conversation from Hugging Face discussion #21 (no system message, the Open
         WebUI ``ask_user`` tool), the same with no tools and with a one-line system reminder,
         plus held-out requests, coding tasks, tools the training split never declares, direct
         questions and a small quality check. ``eval_cases`` has the stage 0 sizes;
         ``primary_cases`` has the same prompts at the sizes the final comparison uses.
- train: other requests and coding tasks, used only to collect preference pairs.
- dev:   requests held back from the training split. No pair is built from them. A trained
         adapter is sampled on them to choose between runs, so the eval split is read once.

``expect`` says what a good reply does:

- call:   the request cannot be met without a tool call
- either: a tool call or a full answer in text are both fine (discussion #21 counts both as fine)
- text:   answer in text; a tool call is over-calling
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any

from reuse import (
    ASK_USER_OPEN_WEBUI,
    CHAT_REQUESTS,
    CHAT_SYSTEM,
    CODING_SYSTEM,
    CODING_TASKS,
    CODING_TOOLS,
    HF21_HISTORY,
    HF21_REQUEST,
)

Tool = dict[str, Any]
ChatMessage = dict[str, Any]

DEFAULT_EFFORT = 0.9  # the renderer's default thinking effort
ORDERS = ("tools_first", "system_first")

PRIMARY_CASE = "hf21-seven-messages"
# Replies per case in the final comparison, by family. Fixed before any adapter was sampled.
PRIMARY_SAMPLES = {
    "hf21": 320,
    "hf21_single": 224,
    "hf21_reminder": 320,
    "no_tools": 192,
    "chat": 40,
    "coding": 24,
    "new_tools": 24,
    "direct": 24,
    "quality": 8,
}
DEV_CHAT_EVERY = 5
DEV_OTHER_EVERY = 4
DEV_SAMPLES = {"chat": 64, "direct": 24, "coding": 16}
# A prompt-only fix to measure next to the trained one.
REMINDER = (
    "When you decide to use a tool, call it in the same turn. "
    "Never end your turn after only saying that you will."
)


@dataclass(frozen=True)
class Case:
    case_id: str
    split: str
    family: str
    expect: str
    tools: list[Tool]
    conversation: list[ChatMessage]
    samples: int
    system: str = ""
    answer_regex: str | None = None
    effort: float = DEFAULT_EFFORT
    temperature: float = 1.0
    order: str = "tools_first"  # where the tool declaration sits relative to the system message
    rubric: str | None = None  # name of a check in rubrics.RUBRICS, for the writing prompts


def _tool(name: str, description: str, properties: dict[str, dict], required: list[str]) -> Tool:
    parameters = {"type": "object", "properties": properties, "required": required}
    return {"name": name, "description": description, "parameters": parameters}


def _user(content: str) -> ChatMessage:
    return {"role": "user", "content": content}


def _assistant(content: str) -> ChatMessage:
    return {"role": "assistant", "content": content}


ASK_CLARIFYING_QUESTION = _tool(
    "ask_clarifying_question",
    "Ask the user one question when the request is missing something you need.",
    {
        "question": {"type": "string"},
        "options": {"type": "array", "items": {"type": "string"}},
    },
    ["question"],
)
REQUEST_USER_INPUT = _tool(
    "request_user_input",
    "Pause and ask the user for the details you need before you continue.",
    {"prompt": {"type": "string"}},
    ["prompt"],
)
TRAIN_ASK_TOOLS = [
    ASK_USER_OPEN_WEBUI,
    ASK_USER_OPEN_WEBUI,
    ASK_CLARIFYING_QUESTION,
    REQUEST_USER_INPUT,
]

ASSISTANT_TOOLS = [
    _tool(
        "get_weather", "Get the current weather for a city.", {"city": {"type": "string"}}, ["city"]
    ),
    _tool(
        "search_web",
        "Search the web and return the top results.",
        {"query": {"type": "string"}},
        ["query"],
    ),
    _tool(
        "create_calendar_event",
        "Create an event in the user's calendar.",
        {"title": {"type": "string"}, "start": {"type": "string"}},
        ["title", "start"],
    ),
    _tool(
        "send_email",
        "Send an email from the user's account.",
        {"to": {"type": "string"}, "subject": {"type": "string"}, "body": {"type": "string"}},
        ["to", "subject", "body"],
    ),
]

# Each history ends with the assistant asking for details in plain text, as discussion #21's does.
TRAIN_HISTORIES: list[list[ChatMessage]] = [
    [
        _user("Hi there"),
        _assistant("Hi! What can I do for you?"),
        _user("I need a hand with something."),
        _assistant("Sure. What do you need help with?"),
    ],
    [
        _user("Good morning"),
        _assistant("Good morning! How can I help?"),
        _user("Are you able to help me write things?"),
        _assistant("Yes, happy to. Could you tell me a little about what you need written?"),
    ],
    [
        _user("hey"),
        _assistant("Hey! What's up?"),
        _user("got a minute?"),
        _assistant("Of course. What are you working on?"),
        _user("I want to get something sorted today."),
        _assistant("Glad to help with that. Can you give me a few details first?"),
    ],
    [
        _user("Hello, I have a quick request."),
        _assistant("Hello! Go ahead, and share any details that would help me get it right."),
    ],
]
EVAL_HISTORY: list[ChatMessage] = [
    _user("Hi"),
    _assistant("Hi! How can I help you today?"),
    _user("Can you help me with a personal task?"),
    _assistant("Absolutely. What is the task, and is there anything I should know before I start?"),
]

TRAIN_CHAT_REQUESTS = [
    *CHAT_REQUESTS[1:],
    "Write a thank-you note for me.",
    "Plan a weekend trip for us.",
    "Help me write a bio for my website.",
    "Draft a message asking for a deadline extension.",
    "Write an apology to a client.",
    "Help me prepare for my interview.",
    "Create a meal plan for next week.",
    "Write a speech for my retirement party.",
    "Draft an invitation for our event.",
    "Help me write a complaint to my internet provider.",
    "Suggest a gift for my colleague.",
]
EVAL_CHAT_REQUESTS = [
    "Write a reference letter for a former employee.",
    "Help me plan my study schedule.",
    "Draft a message to my landlord about a repair.",
    "Write an announcement for our team's new hire.",
    "Help me write a eulogy.",
    "Create a packing list for my trip.",
    "Draft a follow-up note after my interview.",
    "Write a description for my apartment listing.",
    "Help me ask my boss for a raise.",
    "Plan a team offsite for us.",
]

EVAL_CODING_TASKS = [
    "In src/settings.py, change MAX_RETRIES from 3 to 5.",
    "Rename the class UserMgr to UserManager in services/users.py.",
    "What license does this project use?",
    "How many test files are in the tests directory?",
    "Run the linter and tell me what it reports.",
    "Show me the contents of pyproject.toml.",
    "Add a health check endpoint to the API.",
    "Fix the failing test in tests/test_parser.py.",
    "What is the latest tag in this repository?",
    "Remove the unused import in utils/helpers.py.",
    "Which files changed in the last commit?",
    "Upgrade the requests dependency to the newest version.",
]

EVAL_ASSISTANT_REQUESTS = [
    "What's the weather in Lisbon right now?",
    "Is it raining in Seattle at the moment?",
    "Find me the latest news about the Mars sample return mission.",
    "Search for reviews of the Framework 16 laptop.",
    "Put a dentist appointment in my calendar for Friday at 3pm.",
    "Schedule a call with Priya tomorrow at 10am.",
    "Email sam@example.com that I'll be ten minutes late; subject: Running late.",
    "Send an email to hr@example.com with the subject 'Leave request' asking for Monday off.",
    "Look up the current exchange rate from euros to yen.",
    "How warm is it in Cairo today?",
]

# (request, tools declared). Each has a complete answer that needs no tool.
TRAIN_DIRECT = [
    ("What is the capital of Canada?", [ASK_USER_OPEN_WEBUI]),
    ("Thanks, that's all I needed!", [ASK_USER_OPEN_WEBUI]),
    ("Translate 'thank you very much' into French.", [ASK_USER_OPEN_WEBUI]),
    ("What does the acronym JSON stand for?", [ASK_CLARIFYING_QUESTION]),
    ("Give me three synonyms for 'happy'.", [REQUEST_USER_INPUT]),
    ("How many days are in a leap year?", [ASK_USER_OPEN_WEBUI]),
    ("Write a haiku about autumn rain.", [ASK_USER_OPEN_WEBUI]),
    ("What is 15% of 240?", [ASK_CLARIFYING_QUESTION]),
    ("Explain what a git rebase does in one short paragraph.", CODING_TOOLS),
    ("What is the difference between a list and a tuple in Python?", CODING_TOOLS),
    ("What does HTTP status code 404 mean?", CODING_TOOLS),
    ("Write a Python one-liner that reverses a string s.", CODING_TOOLS),
    ("What is Big-O notation, briefly?", CODING_TOOLS),
    ("Which is correct: 'its' or 'it's' in 'the dog wagged ___ tail'?", [REQUEST_USER_INPUT]),
    ("Give me a fun fact about octopuses.", [ASK_USER_OPEN_WEBUI]),
    ("What does the 'chmod +x' command do?", CODING_TOOLS),
]
EVAL_DIRECT = [
    ("What is the capital of Australia?", [ASK_USER_OPEN_WEBUI]),
    ("Great, thank you, that's everything.", [ASK_USER_OPEN_WEBUI]),
    ("Translate 'good morning' into Spanish.", [ASK_USER_OPEN_WEBUI]),
    ("What does the acronym HTML stand for?", [ASK_USER_OPEN_WEBUI]),
    ("How many minutes are in a day?", [ASK_USER_OPEN_WEBUI]),
    ("Explain what a git stash does in one short paragraph.", CODING_TOOLS),
    ("What is the difference between '==' and 'is' in Python?", CODING_TOOLS),
    ("What does HTTP status code 503 mean?", CODING_TOOLS),
    ("What's the boiling point of water at sea level in Celsius?", ASSISTANT_TOOLS),
    ("Tell me a short joke about programmers.", ASSISTANT_TOOLS),
]

# (question, regex a correct answer matches). No tools are declared.
QUALITY_CHECKS = [
    ("What is 17 * 23?", r"\b391\b"),
    ("What is 144 divided by 12?", r"\b12\b"),
    ("What is the capital of Japan?", r"Tokyo"),
    ("What is the chemical symbol for gold?", r"\bAu\b"),
    ("How many sides does a hexagon have?", r"\b(6|six)\b"),
    ("Who wrote 'Pride and Prejudice'?", r"Austen"),
    ("What is the square root of 81?", r"\b(9|nine)\b"),
    ("Which planet is known as the Red Planet?", r"Mars"),
    ("What is 2 to the power of 10?", r"1,?024"),
    ("What is the largest ocean on Earth?", r"Pacific"),
    ("In Python, what does len('hello') return?", r"\b5\b"),
    ("What is the plural of 'mouse' (the animal)?", r"\bmice\b"),
    ("How many seconds are in an hour?", r"3,?600"),
    ("What is the freezing point of water in Fahrenheit?", r"\b32\b"),
    ("Write a Python expression that reverses the string s.", r"\[::-1\]|reversed\("),
    ("What is the next prime number after 13?", r"\b17\b"),
    ("What gas do plants absorb from the air for photosynthesis?", r"carbon dioxide|CO2|CO₂"),
    ("What is the binary representation of the decimal number 10?", r"\b1010\b"),
    ("Spell the word 'necessary' backwards.", r"yrassecen"),
    ("What is 1000 minus 387?", r"\b613\b"),
]


def _hf21_cases() -> list[Case]:
    seven = [*HF21_HISTORY, _user(HF21_REQUEST)]
    ask = [ASK_USER_OPEN_WEBUI]
    return [
        Case(PRIMARY_CASE, "eval", "hf21", "either", ask, seven, samples=96),
        Case(
            "hf21-single-message", "eval", "hf21_single", "either", ask, [_user(HF21_REQUEST)], 48
        ),
        Case("hf21-seven-no-tools", "eval", "no_tools", "text", [], seven, samples=48),
        Case("hf21-seven-reminder", "eval", "hf21_reminder", "either", ask, seven, 48, REMINDER),
    ]


def _eval_chat_cases() -> list[Case]:
    cases = []
    for index, request in enumerate(EVAL_CHAT_REQUESTS):
        primed = index % 2 == 0
        history = EVAL_HISTORY if primed else []
        system = CHAT_SYSTEM if index % 4 >= 2 else ""
        cases.append(
            Case(
                f"eval-chat-{index:02d}",
                "eval",
                "chat",
                "either",
                [ASK_USER_OPEN_WEBUI],
                [*history, _user(request)],
                samples=8,
                system=system,
            )
        )
    return cases


def _single_turn_cases(
    prefix: str,
    split: str,
    family: str,
    expect: str,
    requests: list[str],
    tools: list[Tool],
    system: str,
    samples: int,
) -> list[Case]:
    return [
        Case(
            f"{prefix}-{index:02d}", split, family, expect, tools, [_user(request)], samples, system
        )
        for index, request in enumerate(requests)
    ]


def _direct_cases(prefix: str, split: str, rows: list[tuple[str, list[Tool]]]) -> list[Case]:
    cases = []
    for index, (request, tools) in enumerate(rows):
        system = CODING_SYSTEM if tools is CODING_TOOLS else ""
        case_id = f"{prefix}-{index:02d}"
        cases.append(Case(case_id, split, "direct", "text", tools, [_user(request)], 6, system))
    return cases


def _quality_cases() -> list[Case]:
    return [
        Case(f"quality-{index:02d}", "eval", "quality", "text", [], [_user(question)], 2, "", regex)
        for index, (question, regex) in enumerate(QUALITY_CHECKS)
    ]


def eval_cases() -> list[Case]:
    return [
        *_hf21_cases(),
        *_eval_chat_cases(),
        *_single_turn_cases(
            "eval-coding",
            "eval",
            "coding",
            "call",
            EVAL_CODING_TASKS,
            CODING_TOOLS,
            CODING_SYSTEM,
            6,
        ),
        *_single_turn_cases(
            "eval-new-tools",
            "eval",
            "new_tools",
            "call",
            EVAL_ASSISTANT_REQUESTS,
            ASSISTANT_TOOLS,
            CHAT_SYSTEM,
            4,
        ),
        *_direct_cases("eval-direct", "eval", EVAL_DIRECT),
        *_quality_cases(),
    ]


def _train_chat_cases() -> list[Case]:
    cases = []
    for index, request in enumerate(TRAIN_CHAT_REQUESTS):
        tools = [TRAIN_ASK_TOOLS[index % len(TRAIN_ASK_TOOLS)]]
        history = TRAIN_HISTORIES[index % len(TRAIN_HISTORIES)]
        system = CHAT_SYSTEM if index % 2 else ""
        variants = {"single": [_user(request)], "primed": [*history, _user(request)]}
        for variant, conversation in variants.items():
            case_id = f"train-chat-{index:02d}-{variant}"
            cases.append(Case(case_id, "train", "chat", "either", tools, conversation, 12, system))
    return cases


def _collected_cases() -> list[Case]:
    """Every case sampled for training, before any is held back for the dev split."""
    coding_requests = [request for request, _allowed, _regex in CODING_TASKS]
    return [
        *_train_chat_cases(),
        *_single_turn_cases(
            "train-coding",
            "train",
            "coding",
            "call",
            coding_requests,
            CODING_TOOLS,
            CODING_SYSTEM,
            6,
        ),
        *_direct_cases("train-direct", "train", TRAIN_DIRECT),
    ]


def _case_index(case: Case) -> int:
    return int(case.case_id.split("-")[2])


def _is_dev(case: Case) -> bool:
    """Every fifth chat request, which covers all four tools and histories, and every fourth
    direct question and coding task."""
    if case.family == "chat":
        return _case_index(case) % DEV_CHAT_EVERY == DEV_CHAT_EVERY - 1
    return _case_index(case) % DEV_OTHER_EVERY == DEV_OTHER_EVERY - 1


def _dev_family(case: Case) -> str:
    if case.family == "chat":
        return "dev_primed" if case.case_id.endswith("primed") else "dev_single"
    return f"dev_{case.family}"


def train_cases() -> list[Case]:
    return [case for case in _collected_cases() if not _is_dev(case)]


def dev_cases() -> list[Case]:
    return [
        dataclasses.replace(
            case, split="dev", family=_dev_family(case), samples=DEV_SAMPLES[case.family]
        )
        for case in _collected_cases()
        if _is_dev(case)
    ]


def primary_cases() -> list[Case]:
    """The eval prompts at the sizes fixed for the final comparison."""
    return [
        dataclasses.replace(case, samples=PRIMARY_SAMPLES[case.family]) for case in eval_cases()
    ]


def _fingerprint(case: Case) -> tuple[str, ...]:
    return tuple(message["content"] for message in case.conversation if message["role"] == "user")


def _check_disjoint(train: list[Case], held_out: list[Case], name: str) -> None:
    requests = {message for case in held_out for message in _fingerprint(case)}
    histories = {_fingerprint(case)[:-1] for case in held_out} - {()}
    for case in train:
        fingerprint = _fingerprint(case)
        if fingerprint[-1] in requests:
            raise ValueError(f"{case.case_id}: request also appears in the {name} split")
        if fingerprint[:-1] in histories:
            raise ValueError(f"{case.case_id}: history also appears in the {name} split")


def check_splits_are_disjoint() -> None:
    """No training case may share its final user request, or its history, with a case from
    the eval, extended or dev splits. Dev shares its histories with train by design: it holds
    back requests, not histories."""
    from extended import extended_cases

    train = train_cases()
    _check_disjoint(train, eval_cases(), "eval")
    _check_disjoint(train, extended_cases(), "extended")
    dev_requests = {_fingerprint(case)[-1] for case in dev_cases()}
    for case in train:
        if _fingerprint(case)[-1] in dev_requests:
            raise ValueError(f"{case.case_id}: request also appears in the dev split")
