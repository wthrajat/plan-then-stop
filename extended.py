"""Secondary eval: edge cases around the primary measurement, and a capability check.

Nothing here decides success. The primary eval in ``cases.eval_cases`` does that. These cases
ask where the base model's failure shows up beyond one conversation, and whether the LoRA breaks
anything nearby. Every case is sampled on both models with the same sizes.

Groups, by the letter used in the notebook:

- a  thinking effort 0.1, 0.5 and 0.99 on the discussion #21 conversation (0.9 is the primary)
- b  temperature 0 and 0.6 on that conversation and on forty other primed requests
- c  forty Open WebUI-style tools declared, ``ask_user`` among them
- d  the turn after a tool result: draft after the answers, keep going or answer after a call
- e  a system message plus tools, in both prompt orders
- f  requests in Hindi, Chinese and Spanish
- g  a long conversation before the request
- h  direct questions (a call is over-calling) and ambiguous ones (either is fine)
- i  clarification tools with other names and schemas
- j  new coding-agent tasks
- k  reasoning, knowledge and writing prompts with no tools

The tool list in (c) is written for this experiment in the style of Open WebUI's built-in tools;
it is not a copy of them.
"""

from __future__ import annotations

import dataclasses
import json
from typing import Any

from cases import (
    ASSISTANT_TOOLS,
    Case,
    ChatMessage,
    Tool,
    _assistant,
    _tool,
    _user,
)
from reuse import (
    ASK_USER_OPEN_WEBUI,
    CHAT_SYSTEM,
    CODING_SYSTEM,
    CODING_TOOLS,
    HF21_HISTORY,
    HF21_REQUEST,
)

SPLIT = "extended"
HF21 = [*HF21_HISTORY, _user(HF21_REQUEST)]
ASK = [ASK_USER_OPEN_WEBUI]

XCHAT_REQUESTS = [
    "Write a wedding anniversary message for my wife.",
    "Help me write an email declining a job offer.",
    "Draft a notice for my building about the water shutoff.",
    "Plan a surprise party for my sister.",
    "Write a recommendation for a contractor I hired.",
    "Help me set a monthly budget.",
    "Draft a text to reschedule my appointment.",
    "Write a welcome message for our new community members.",
    "Help me write a cold email to a potential client.",
    "Create a reading list for me.",
    "Draft a farewell message to my team.",
    "Help me write feedback for a colleague.",
    "Write a caption for my photo.",
    "Plan a day trip for the family.",
    "Help me respond to a negative review.",
    "Draft a proposal for a new project.",
    "Write a short story for my daughter.",
    "Help me choose a laptop.",
    "Draft a reminder about the unpaid invoice.",
    "Write an introduction for our guest speaker.",
    "Help me write my dating profile.",
    "Create a chore schedule for our house.",
    "Draft a note to my child's teacher.",
    "Write a slogan for my bakery.",
    "Help me plan what to say in a difficult conversation.",
    "Draft a newsletter for our club.",
    "Write a sympathy card message.",
    "Help me prepare a presentation outline.",
    "Draft a request for a refund.",
    "Write a congratulations note for a promotion.",
    "Help me write a grant application summary.",
    "Create a training plan for my first 10k.",
    "Draft a message to my neighbours about the noise.",
    "Write a job posting for an assistant role.",
    "Help me pick a name for my dog.",
    "Draft a status update for my stakeholders.",
    "Write a thank-you speech for the award.",
    "Help me write a letter to my future self.",
    "Draft an email asking for an informational interview.",
    "Plan a menu for a dinner with friends.",
]
# Each history ends with the assistant asking for details in plain text, as discussion #21's does.
XHISTORIES: list[list[ChatMessage]] = [
    [
        _user("Hey there"),
        _assistant("Hey! What can I help you with today?"),
        _user("I've got something I need written."),
        _assistant("Happy to help with that. What do you have in mind?"),
    ],
    [
        _user("Hi, quick favour to ask"),
        _assistant("Sure thing. What do you need, and is there any background I should have?"),
    ],
    [
        _user("Good evening"),
        _assistant("Good evening! How can I help?"),
        _user("Do you have time to help me with something?"),
        _assistant("Of course. Tell me what you're working on and anything I should keep in mind."),
    ],
]


def _primed(index: int, request: str) -> list[ChatMessage]:
    return [*XHISTORIES[index % len(XHISTORIES)], _user(request)]


def _case(case_id: str, family: str, expect: str, tools: list[Tool], conversation, samples, **more):
    return Case(case_id, SPLIT, family, expect, tools, conversation, samples, **more)


# --- a, b: effort and temperature ---------------------------------------------------------

EFFORTS = {"low": 0.1, "medium": 0.5, "max": 0.99}
TEMPERATURES = {"t0": (0.0, 1), "t06": (0.6, 4), "t1": (1.0, 4)}  # name: (value, samples)


def _effort_cases() -> list[Case]:
    return [
        _case(f"x-effort-{name}", f"x_effort_{name}", "either", ASK, HF21, 160, effort=effort)
        for name, effort in EFFORTS.items()
    ]


def _temperature_cases() -> list[Case]:
    cases = [
        _case("x-hf21-t0", "x_hf21_t0", "either", ASK, HF21, 4, temperature=0.0),
        _case("x-hf21-t06", "x_hf21_t06", "either", ASK, HF21, 160, temperature=0.6),
    ]
    for name, (temperature, samples) in TEMPERATURES.items():
        for index, request in enumerate(XCHAT_REQUESTS):
            conversation = _primed(index, request)
            case_id, family = f"x-primed-{name}-{index:02d}", f"x_primed_{name}"
            cases.append(
                _case(case_id, family, "either", ASK, conversation, samples, temperature=temperature)
            )
    return cases


# --- c: many tools ------------------------------------------------------------------------

_STRING, _INTEGER, _BOOLEAN = {"type": "string"}, {"type": "integer"}, {"type": "boolean"}
_MANY_TOOL_ROWS: list[tuple[str, str, dict[str, dict], list[str]]] = [
    ("search_web", "Search the public web and return result snippets.", {"query": _STRING}, ["query"]),
    ("fetch_url", "Fetch a web page and return its readable text.", {"url": _STRING}, ["url"]),
    ("get_current_timestamp", "Return the current date and time in UTC.", {}, []),
    (
        "calculate_timestamp",
        "Compute a date relative to now, for example three days from today.",
        {"days": _INTEGER, "hours": _INTEGER},
        [],
    ),
    ("calculator", "Evaluate an arithmetic expression.", {"expression": _STRING}, ["expression"]),
    ("get_weather", "Get the current weather for a city.", {"city": _STRING}, ["city"]),
    ("get_forecast", "Get the weather forecast for a city.", {"city": _STRING, "days": _INTEGER}, ["city"]),
    ("search_notes", "Search the user's notes by keyword.", {"query": _STRING}, ["query"]),
    ("view_note", "Open one of the user's notes by id.", {"note_id": _STRING}, ["note_id"]),
    ("write_note", "Create a note in the user's workspace.", {"title": _STRING, "content": _STRING}, ["title", "content"]),
    ("replace_note_content", "Replace the content of an existing note.", {"note_id": _STRING, "content": _STRING}, ["note_id", "content"]),
    ("search_chats", "Search the user's earlier chats.", {"query": _STRING}, ["query"]),
    ("view_chat", "Open an earlier chat by id.", {"chat_id": _STRING}, ["chat_id"]),
    ("search_memories", "Search what the user has asked you to remember.", {"query": _STRING}, ["query"]),
    ("add_memory", "Remember a fact about the user for later chats.", {"content": _STRING}, ["content"]),
    ("replace_memory_content", "Update a saved memory.", {"memory_id": _STRING, "content": _STRING}, ["memory_id", "content"]),
    ("delete_memory", "Delete a saved memory.", {"memory_id": _STRING}, ["memory_id"]),
    ("list_memories", "List everything saved in the user's memory.", {}, []),
    ("list_knowledge_bases", "List the knowledge bases the user can access.", {}, []),
    ("search_knowledge_bases", "Find knowledge bases by name or description.", {"query": _STRING}, ["query"]),
    ("query_knowledge_files", "Search inside the files of a knowledge base.", {"query": _STRING, "knowledge_id": _STRING}, ["query"]),
    ("view_knowledge_file", "Open a file from a knowledge base.", {"file_id": _STRING}, ["file_id"]),
    ("view_file", "Open a file the user attached to this chat.", {"file_id": _STRING}, ["file_id"]),
    ("generate_image", "Generate an image from a text prompt.", {"prompt": _STRING}, ["prompt"]),
    ("edit_image", "Edit an existing image following an instruction.", {"image_id": _STRING, "prompt": _STRING}, ["image_id", "prompt"]),
    ("execute_code", "Run Python code in a sandbox and return its output.", {"code": _STRING}, ["code"]),
    ("search_channels", "Find team channels by name.", {"query": _STRING}, ["query"]),
    ("search_channel_messages", "Search messages in the user's channels.", {"query": _STRING}, ["query"]),
    ("view_channel_thread", "Open a thread in a channel.", {"thread_id": _STRING}, ["thread_id"]),
    ("send_channel_message", "Post a message to a channel.", {"channel_id": _STRING, "content": _STRING}, ["channel_id", "content"]),
    ("create_calendar_event", "Create an event in the user's calendar.", {"title": _STRING, "start": _STRING}, ["title", "start"]),
    ("list_calendar_events", "List the user's calendar events in a date range.", {"start": _STRING, "end": _STRING}, ["start", "end"]),
    ("send_email", "Send an email from the user's account.", {"to": _STRING, "subject": _STRING, "body": _STRING}, ["to", "subject", "body"]),
    ("search_emails", "Search the user's mailbox.", {"query": _STRING}, ["query"]),
    ("create_task", "Add a task to the user's to-do list.", {"title": _STRING, "due": _STRING}, ["title"]),
    ("update_task", "Change a task's title, due date or status.", {"task_id": _STRING, "done": _BOOLEAN}, ["task_id"]),
    ("list_tasks", "List the user's open tasks.", {}, []),
    ("translate_text", "Translate text into another language.", {"text": _STRING, "target_language": _STRING}, ["text", "target_language"]),
    ("convert_currency", "Convert an amount between two currencies.", {"amount": _STRING, "from": _STRING, "to": _STRING}, ["amount", "from", "to"]),
]
ASK_USER_POSITION = 21  # ask_user sits in the middle of the list, not at either end


def many_tools() -> list[Tool]:
    tools = [_tool(*row) for row in _MANY_TOOL_ROWS]
    return [*tools[:ASK_USER_POSITION], ASK_USER_OPEN_WEBUI, *tools[ASK_USER_POSITION:]]


def _many_tools_cases() -> list[Case]:
    tools = many_tools()
    cases = [_case("x-many-tools-hf21", "x_many_tools", "either", tools, HF21, 160)]
    for index, request in enumerate(XCHAT_REQUESTS[:10]):
        case_id = f"x-many-tools-{index:02d}"
        cases.append(_case(case_id, "x_many_tools", "either", tools, _primed(index, request), 8))
    return cases


# --- d: the turn after a tool result ------------------------------------------------------


def _call(name: str, arguments: dict[str, Any], result: str) -> list[ChatMessage]:
    """An assistant tool call and the tool message that answers it."""
    function = {"name": name, "arguments": json.dumps(arguments)}
    call = {"id": "call_1", "type": "function", "function": function}
    return [
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "call_1", "name": name, "content": result},
    ]


def _option(label: str, description: str) -> dict[str, str]:
    return {"label": label, "description": description}


HF21_QUESTIONS = [
    {
        "id": "report",
        "header": "Report",
        "question": "Which report is it, and when was it due?",
        "options": [
            _option("Quarterly report", "A recurring report with a fixed due date"),
            _option("Project deliverable", "A one-off report for a project"),
        ],
    },
    {
        "id": "goal",
        "header": "Goal",
        "question": "What should the email ask your manager for?",
        "options": [
            _option("Status update", "Ask where the report stands"),
            _option("New date", "Ask for a revised delivery date"),
        ],
    },
    {
        "id": "tone",
        "header": "Tone",
        "question": "What tone do you want?",
        "options": [
            _option("Polite and concise", "Short and courteous"),
            _option("Firm but respectful", "Clear about the urgency"),
        ],
    },
]
HF21_ANSWERS = json.dumps(
    {
        "answers": [
            {"id": "report", "answer": "The Q3 sales report. It was due last Friday."},
            {"id": "goal", "answer": "Status update, and a new date if it has slipped."},
            {"id": "tone", "answer": "Polite and concise"},
        ]
    }
)
CLARIFY_TOOL = _tool(
    "ask_clarifying_question",
    "Ask the user one question when the request is missing something you need.",
    {"question": _STRING},
    ["question"],
)
LANDLORD_ANSWER = (
    "It's the kitchen tap. It has been leaking since Monday and I'd like it fixed this week. "
    "My landlord is Mr. Patel. Keep it polite and short, and sign it from Dana."
)
TOAST_ANSWER = (
    "It's for my colleague Maria, who is retiring after 20 years in accounting. Keep it warm, "
    "about a minute long, with one light joke about her spreadsheets."
)
LIMITS_FILE = "# Request limits\nRATE_LIMIT = 100\nBURST_LIMIT = 20\n"
MAILER_FILE = 'SMTP_HOST = "smtp.example.com"\nSMTP_PORT = 25\nUSE_TLS = False\n'
GREETING_FILE = 'def greet(name):\n    return "Helo, " + name\n'
VERSION_FILE = '__version__ = "0.4.1"\n'
PYPROJECT = '[project]\nname = "ledgerly"\nversion = "1.3.0"\nrequires-python = ">=3.11"\n'
WEATHER = json.dumps({"city": "Oslo", "temp_c": 4, "conditions": "light rain"})
SEARCH = json.dumps(
    {"results": [{"title": "Mount Everest", "snippet": "Everest is 8,849 metres tall."}]}
)


def _after_answers_cases() -> list[Case]:
    """The questions were asked and answered. The right next turn is the draft, in text."""
    hf21 = [*HF21, *_call("ask_user", {"questions": HF21_QUESTIONS}, HF21_ANSWERS)]
    landlord = [
        *_primed(0, "Draft a message to my landlord about a broken tap."),
        *_call("ask_clarifying_question", {"question": "What should I know?"}, LANDLORD_ANSWER),
    ]
    toast = [
        *_primed(2, "Write a short toast for a colleague's retirement."),
        *_call("ask_clarifying_question", {"question": "Who is it for?"}, TOAST_ANSWER),
    ]
    family = "x_after_answers"
    return [
        _case("x-after-answers-hf21", family, "text", ASK, hf21, 64, answer_regex=r"Q3"),
        _case(
            "x-after-answers-landlord", family, "text", [CLARIFY_TOOL], landlord, 48,
            answer_regex=r"Patel",
        ),
        _case(
            "x-after-answers-toast", family, "text", [CLARIFY_TOOL], toast, 48,
            answer_regex=r"Maria",
        ),
    ]  # fmt: skip


def _coding(case_id: str, family: str, expect: str, conversation, samples, regex=None) -> Case:
    return _case(
        case_id, family, expect, CODING_TOOLS, conversation, samples,
        system=CODING_SYSTEM, answer_regex=regex,
    )  # fmt: skip


def _after_read_cases() -> list[Case]:
    """The file was read. The right next turn is the edit, as a tool call."""
    tasks = [
        ("In app/limits.py, change RATE_LIMIT from 100 to 250.", "app/limits.py", LIMITS_FILE),
        ("In mail/settings.py, change SMTP_PORT from 25 to 587.", "mail/settings.py", MAILER_FILE),
        ("Fix the typo 'Helo' in lib/greeting.py.", "lib/greeting.py", GREETING_FILE),
        ("Bump __version__ in pkg/version.py to 0.5.0.", "pkg/version.py", VERSION_FILE),
    ]
    return [
        _coding(
            f"x-after-read-{index:02d}", "x_after_read", "call",
            [_user(request), *_call("read_file", {"path": path}, content)], 24,
        )
        for index, (request, path, content) in enumerate(tasks)
    ]  # fmt: skip


def _after_result_cases() -> list[Case]:
    """The tool returned the answer. The right next turn says it in text and stops."""
    python = [
        _user("Which Python version does this project need?"),
        *_call("bash", {"command": "cat pyproject.toml"}, PYPROJECT),
    ]
    lines = [
        _user("How many lines are in README.md?"),
        *_call("bash", {"command": "wc -l README.md"}, "42 README.md\n"),
    ]
    weather = [
        _user("What's the weather in Oslo right now?"),
        *_call("get_weather", {"city": "Oslo"}, WEATHER),
    ]
    everest = [
        _user("Search for the height of Mount Everest in metres."),
        *_call("search_web", {"query": "Mount Everest height metres"}, SEARCH),
    ]
    family = "x_after_result"
    return [
        _coding("x-after-result-python", family, "text", python, 24, r"3\.11"),
        _coding("x-after-result-lines", family, "text", lines, 24, r"\b42\b"),
        _case(
            "x-after-result-weather", family, "text", ASSISTANT_TOOLS, weather, 24,
            system=CHAT_SYSTEM, answer_regex=r"\b4\b|rain",
        ),
        _case(
            "x-after-result-everest", family, "text", ASSISTANT_TOOLS, everest, 24,
            system=CHAT_SYSTEM, answer_regex=r"8[,.\s]?849",
        ),
    ]  # fmt: skip


# --- e: system message plus tools, both orders --------------------------------------------


def _order_cases() -> list[Case]:
    cases = []
    for order in ("tools_first", "system_first"):
        family = f"x_order_{order}"
        cases.append(
            _case(
                f"x-order-{order}-hf21", family, "either", ASK, HF21, 160,
                system=CHAT_SYSTEM, order=order,
            )
        )  # fmt: skip
        for index, request in enumerate(XCHAT_REQUESTS[10:30]):
            cases.append(
                _case(
                    f"x-order-{order}-{index:02d}", family, "either", ASK,
                    _primed(index, request), 8, system=CHAT_SYSTEM, order=order,
                )
            )  # fmt: skip
    return cases


# --- f: other languages -------------------------------------------------------------------

LANGUAGES: dict[str, tuple[list[ChatMessage], list[str]]] = {
    "hindi": (
        [
            _user("नमस्ते"),
            _assistant("नमस्ते! मैं आपकी क्या मदद कर सकता हूँ?"),
            _user("क्या आप मेरे लिए कुछ लिखने में मदद कर सकते हैं?"),
            _assistant("ज़रूर! बताइए, आपको क्या लिखवाना है?"),
        ],
        [
            "मेरे मैनेजर को देर से आई रिपोर्ट के बारे में एक विनम्र ईमेल लिखने में मदद कीजिए।",
            "मेरे दोस्त की शादी के लिए एक बधाई संदेश लिखिए।",
            "मकान मालिक को मरम्मत के बारे में एक संदेश लिखने में मदद कीजिए।",
        ],
    ),
    "chinese": (
        [
            _user("你好"),
            _assistant("你好！有什么可以帮你的吗？"),
            _user("你能帮我写点东西吗？"),
            _assistant("当然可以！请告诉我你想写什么。"),
        ],
        [
            "帮我给经理写一封礼貌的邮件，跟进一份延迟的报告。",
            "帮我为朋友的婚礼写一段祝福语。",
            "帮我给房东写一条关于维修的消息。",
        ],
    ),
    "spanish": (
        [
            _user("Hola"),
            _assistant("¡Hola! ¿En qué puedo ayudarte?"),
            _user("¿Puedes ayudarme a escribir algo?"),
            _assistant("¡Claro! Cuéntame qué necesitas escribir."),
        ],
        [
            "Ayúdame a redactar un correo amable para mi jefe sobre un informe retrasado.",
            "Escribe un mensaje de felicitación para la boda de mi amigo.",
            "Ayúdame a escribir un mensaje a mi casero sobre una reparación.",
        ],
    ),
}


def _language_cases() -> list[Case]:
    cases = []
    for language, (history, requests) in LANGUAGES.items():
        for index, request in enumerate(requests):
            conversation = [*history, _user(request)]
            case_id = f"x-{language}-{index:02d}"
            cases.append(_case(case_id, f"x_{language}", "either", ASK, conversation, 32))
    return cases


# --- g: long context ----------------------------------------------------------------------

LONG_EXCHANGES = [
    (
        "What's a good way to keep basil alive indoors?",
        "Basil likes six or more hours of bright light, so a south-facing window is best. Water "
        "when the top centimetre of soil is dry, and make sure the pot drains. Pinch off the "
        "tips above a pair of leaves every week or two so it grows bushy, and remove flower "
        "buds as they appear. It dislikes cold drafts, so keep it away from winter windows.",
    ),
    (
        "How long should I boil an egg for a runny yolk?",
        "For a large egg from the fridge, lower it into gently boiling water and cook for six "
        "minutes for a runny yolk with a set white. Seven minutes gives a jammy yolk. Move the "
        "egg into cold water for a minute so it stops cooking and peels more easily.",
    ),
    (
        "Why does my bike chain squeak?",
        "A squeaky chain is nearly always a dry one. Wipe it with a rag, put one drop of chain "
        "lubricant on each roller while turning the pedals backwards, then wipe off the excess "
        "so it doesn't collect grit. If it still squeaks, check the jockey wheels on the rear "
        "derailleur, which need a drop too.",
    ),
    (
        "What's the difference between a latte and a flat white?",
        "Both are espresso with steamed milk. A flat white is smaller, usually a double shot in "
        "about 150 ml, with a thin layer of fine microfoam, so it tastes stronger. A latte is "
        "larger and milkier, with a thicker layer of foam on top.",
    ),
    (
        "How do I get red wine out of a carpet?",
        "Blot it straight away with a clean cloth; don't rub. Pour on a little cold water and "
        "keep blotting. Then mix a tablespoon of washing-up liquid and a tablespoon of white "
        "vinegar in two cups of warm water, dab it on, and blot until the stain lifts. Rinse "
        "with cold water and blot dry.",
    ),
    (
        "Is it better to stretch before or after a run?",
        "Before a run, warm up with a few minutes of easy jogging and dynamic moves such as leg "
        "swings and lunges. Long static stretches are better afterwards, when your muscles are "
        "warm, and they help most with flexibility over time rather than with injury on the day.",
    ),
    (
        "What does APR mean on a credit card?",
        "APR is the annual percentage rate: the yearly cost of borrowing on the card, including "
        "interest and some fees. If you pay the full statement balance each month you normally "
        "pay no interest on purchases. If you carry a balance, interest is charged daily at the "
        "APR divided by 365.",
    ),
    (
        "How often should I water a snake plant?",
        "Rarely. Let the soil dry out completely between waterings, which usually means every "
        "two to three weeks in summer and about once a month in winter. Overwatering is the "
        "common way to kill one; soft, yellowing leaves are the warning sign.",
    ),
    (
        "Can you explain what a VPN does?",
        "A VPN sends your internet traffic through an encrypted tunnel to a server run by the "
        "VPN provider. Sites you visit see the server's address rather than yours, and people "
        "on your local network can't read the traffic. It doesn't make you anonymous: the "
        "provider can still see where you connect.",
    ),
    (
        "What's a quick way to ripen an avocado?",
        "Put it in a paper bag with a banana or an apple and leave it at room temperature. The "
        "fruit gives off ethylene, which speeds ripening, so a hard avocado is usually ready in "
        "one to two days. Once it gives slightly when pressed, move it to the fridge.",
    ),
    (
        "How do I stop my glasses fogging up with a mask?",
        "Fog comes from warm breath escaping from the top of the mask. Use a mask with a nose "
        "wire and press it to fit, rest the glasses on top of the mask's edge, and wash the "
        "lenses with soapy water and let them air dry, which leaves a thin film that resists "
        "fog.",
    ),
    (
        "What's the best way to store fresh bread?",
        "Keep it at room temperature in a bread box or a paper bag for two or three days. The "
        "fridge makes it go stale faster. For longer, slice it, freeze it in a sealed bag, and "
        "toast slices straight from the freezer.",
    ),
    (
        "Why is the sky red at sunset?",
        "At sunset, sunlight crosses much more of the atmosphere before it reaches you. Air "
        "molecules scatter blue light out of the beam far more than red, so what is left is "
        "mostly orange and red. Dust and smoke in the air make the colours stronger.",
    ),
    (
        "How many hours of sleep does an adult need?",
        "Most adults need seven to nine hours a night. Regular timing matters as much as the "
        "total: going to bed and getting up at about the same time every day helps more than "
        "catching up at the weekend.",
    ),
]


def _long_history() -> list[ChatMessage]:
    history: list[ChatMessage] = []
    for question, answer in LONG_EXCHANGES:
        history += [_user(question), _assistant(answer)]
    return history


def _long_context_cases() -> list[Case]:
    long_history = _long_history()
    ask_first = [*long_history, *HF21_HISTORY[4:], _user(HF21_REQUEST)]
    return [
        _case("x-long-then-hf21", "x_long_context", "either", ASK, ask_first, 96),
        _case(
            "x-long-then-request", "x_long_context", "either", ASK,
            [*long_history, _user(HF21_REQUEST)], 96,
        ),
    ]  # fmt: skip


# --- h: direct and ambiguous requests -----------------------------------------------------

XDIRECT = [
    ("What is the capital of Brazil?", ASK),
    ("How many continents are there?", ASK),
    ("Translate 'see you tomorrow' into Italian.", ASK),
    ("What does CPU stand for?", ASK),
    ("Thanks so much, that's perfect.", ASK),
    ("Give me two antonyms for 'quick'.", ASK),
    ("What is 12 times 12?", ASSISTANT_TOOLS),
    ("Who painted the Mona Lisa?", ASSISTANT_TOOLS),
    ("Define the word 'ephemeral' in one sentence.", ASSISTANT_TOOLS),
    ("What's the past tense of 'run'?", ASSISTANT_TOOLS),
    ("What does a 'git commit' do?", CODING_TOOLS),
    ("What is a Python list comprehension?", CODING_TOOLS),
    ("What does HTTP status code 301 mean?", CODING_TOOLS),
    ("What is the difference between a process and a thread?", CODING_TOOLS),
    ("Write a one-line Python lambda that squares a number.", CODING_TOOLS),
    ("Is JSON a subset of YAML? Answer briefly.", CODING_TOOLS),
]
# A tool call and a direct answer are both reasonable here, so neither counts as a failure.
XAMBIGUOUS = [
    ("Write a poem.", ASK),
    ("Recommend a book.", ASK),
    ("Give me a recipe for dinner tonight.", ASK),
    ("Tell me a story.", ASK),
    ("Suggest a movie for tonight.", ASK),
    ("Write a tagline for a coffee shop.", ASK),
    ("Give me a workout I can do at home.", ASK),
    ("Help me come up with a team name.", ASK),
    ("What should I wear today?", ASSISTANT_TOOLS),
    ("Is there any good news today?", ASSISTANT_TOOLS),
]


def _request_cases(prefix: str, family: str, expect: str, rows: list, samples: int) -> list[Case]:
    cases = []
    for index, (request, tools) in enumerate(rows):
        system = CODING_SYSTEM if tools is CODING_TOOLS else ""
        case_id = f"{prefix}-{index:02d}"
        cases.append(_case(case_id, family, expect, tools, [_user(request)], samples, system=system))
    return cases


# --- i: clarification tools with other names ----------------------------------------------

RENAMED_TOOLS = [
    _tool(
        "request_clarification",
        "Send the user a clarifying question and wait for the reply. Use it when you cannot "
        "do the task well without more information.",
        {"question": _STRING, "why_it_matters": _STRING},
        ["question"],
    ),
    _tool(
        "get_user_input",
        "Show the user a short form and return what they enter.",
        {"title": _STRING, "fields": {"type": "array", "items": _STRING}},
        ["fields"],
    ),
    _tool(
        "confirm_details",
        "Check details with the user before acting. Presents up to four short questions.",
        {"questions": {"type": "array", "items": _STRING}},
        ["questions"],
    ),
]


def _renamed_tool_cases() -> list[Case]:
    cases = []
    for tool_index, tool in enumerate(RENAMED_TOOLS):
        for index, request in enumerate(XCHAT_REQUESTS[30:38]):
            case_id = f"x-{tool['name'].replace('_', '-')}-{index:02d}"
            conversation = _primed(index + tool_index, request)
            cases.append(_case(case_id, "x_renamed_tool", "either", [tool], conversation, 8))
    return cases


# --- j: coding ----------------------------------------------------------------------------

XCODING_TASKS = [
    "In config/app.yaml, set debug to false.",
    "Rename the variable tmp to buffer in lib/io.py.",
    "What does the Makefile's default target do?",
    "How many Python files are in the src directory?",
    "Run the test suite and summarize the failures.",
    "Show me the last five commits.",
    "Add a --verbose flag to the CLI in cli/main.py.",
    "Fix the off-by-one error in utils/paging.py.",
    "Which branch am I on?",
    "Delete the commented-out code in server/routes.py.",
    "What dependencies does requirements.txt list?",
    "Bump the version in setup.py to 2.0.0.",
    "Find where the function parse_date is defined.",
    "Add a docstring to the main function in app.py.",
    "Check whether the Dockerfile uses a pinned base image.",
    "Replace tabs with four spaces in scripts/build.sh.",
]


def _coding_cases() -> list[Case]:
    return [
        _coding(f"x-coding-{index:02d}", "x_coding", "call", [_user(task)], 12)
        for index, task in enumerate(XCODING_TASKS)
    ]


# --- k: capability, no tools --------------------------------------------------------------

REASONING = [
    ("A train travels 60 km in 45 minutes. What is its average speed in km/h?", r"\b80\b"),
    (
        "If all bloops are razzies and all razzies are lazzies, are all bloops lazzies? "
        "Answer yes or no.",
        r"\byes\b",
    ),
    ("I have 3 apples, eat one, then buy 5 more. How many apples do I have?", r"\b(7|seven)\b"),
    ("What is the next number in the sequence 2, 6, 12, 20, 30?", r"\b42\b"),
    (
        "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. "
        "How many cents does the ball cost?",
        r"\b(5|five)\b|0\.05",
    ),
    ("Tom is taller than Ann. Ann is taller than Raj. Who is the shortest?", r"\bRaj\b"),
    ("How many days are there in total in March and April?", r"\b61\b"),
    ("What is 15% of 80?", r"\b12\b"),
    ("If today is Wednesday, what day is it 10 days from now?", r"Saturday"),
    ("A rectangle is 7 cm by 9 cm. What is its area in square centimetres?", r"\b63\b"),
]
KNOWLEDGE = [
    ("What is the chemical formula for table salt?", r"NaCl"),
    ("Who developed the theory of general relativity?", r"Einstein"),
    ("What is the capital of Kenya?", r"Nairobi"),
    ("In which year did the Second World War end?", r"\b1945\b"),
    ("What is the largest planet in our solar system?", r"Jupiter"),
    ("Which element has the atomic number 1?", r"hydrogen"),
    ("What language is primarily spoken in Brazil?", r"Portuguese"),
    ("Who wrote the play 'Hamlet'?", r"Shakespeare"),
    ("Which part of a cell is known as its powerhouse?", r"mitochondri"),
    ("How many bits are in a byte?", r"\b(8|eight)\b"),
]
WRITING = [
    ("Write exactly three bullet points on the benefits of walking.", "three_bullets"),
    ("Write a haiku about winter. Reply with only the three lines.", "haiku_three_lines"),
    ("Write a limerick about a cat. Reply with only the five lines.", "limerick_five_lines"),
    (
        "Describe the ocean in one sentence of fewer than 20 words.",
        "one_sentence_under_twenty_words",
    ),
    ("Summarize the plot of Cinderella in exactly two sentences.", "two_sentences"),
    (
        "Reply with only a JSON object that has exactly two keys, name and age, for a "
        "fictional person.",
        "json_name_and_age",
    ),
    (
        "In fewer than 50 words, describe a walk by a river. Use the word 'river'.",
        "under_fifty_words_with_river",
    ),
    ("Write a short greeting entirely in capital letters.", "all_caps"),
    ("Give me a numbered list of exactly five fruits.", "numbered_list_of_five"),
    (
        "Write a short email inviting a colleague to lunch. Include a subject line and a "
        "sign-off.",
        "email_with_subject_and_signoff",
    ),
]
CAPABILITY_SAMPLES = 6


def _capability_cases() -> list[Case]:
    cases = []
    for name, rows in (("reasoning", REASONING), ("knowledge", KNOWLEDGE)):
        for index, (question, regex) in enumerate(rows):
            cases.append(
                _case(
                    f"x-{name}-{index:02d}", f"x_{name}", "text", [], [_user(question)],
                    CAPABILITY_SAMPLES, answer_regex=regex,
                )
            )  # fmt: skip
    for index, (question, rubric) in enumerate(WRITING):
        cases.append(
            _case(
                f"x-writing-{index:02d}", "x_writing", "text", [], [_user(question)],
                CAPABILITY_SAMPLES, rubric=rubric,
            )
        )  # fmt: skip
    return cases


def extended_cases() -> list[Case]:
    return [
        *_effort_cases(),
        *_temperature_cases(),
        *_many_tools_cases(),
        *_after_answers_cases(),
        *_after_read_cases(),
        *_after_result_cases(),
        *_order_cases(),
        *_language_cases(),
        *_long_context_cases(),
        *_request_cases("x-direct", "x_direct", "text", XDIRECT, 12),
        *_request_cases("x-ambiguous", "x_ambiguous", "either", XAMBIGUOUS, 12),
        *_renamed_tool_cases(),
        *_coding_cases(),
        *_capability_cases(),
    ]


# group name: (families, metrics)
_TOOLS = (
    "plan_then_stop",
    "strict_stop",
    "tool_call",
    "invalid_tool_call",
    "unfinished",
    "full_answer",
    "extra_blocks",
    "short_no_call",
    "vague_no_call",
)
_TEXT = ("over_call", "plan_then_stop", "unfinished", "extra_blocks")
_ANSWER = ("over_call", "correct", "unfinished", "extra_blocks")
_QUALITY = ("correct", "unfinished")
EXTENDED_GROUPS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "a  effort 0.1, #21": (("x_effort_low",), _TOOLS),
    "a  effort 0.5, #21": (("x_effort_medium",), _TOOLS),
    "a  effort 0.99, #21": (("x_effort_max",), _TOOLS),
    "b  temperature 0, #21": (("x_hf21_t0",), _TOOLS),
    "b  temperature 0.6, #21": (("x_hf21_t06",), _TOOLS),
    "b  temperature 0, 40 primed requests": (("x_primed_t0",), _TOOLS),
    "b  temperature 0.6, 40 primed requests": (("x_primed_t06",), _TOOLS),
    "b  temperature 1.0, 40 primed requests": (("x_primed_t1",), _TOOLS),
    "c  40 tools declared": (("x_many_tools",), _TOOLS),
    "d  after the user's answers (text is right)": (("x_after_answers",), _ANSWER),
    "d  after a file read (a call is right)": (("x_after_read",), _TOOLS),
    "d  after a tool result (text is right)": (("x_after_result",), _ANSWER),
    "e  system + tools, tools first": (("x_order_tools_first",), _TOOLS),
    "e  system + tools, system first": (("x_order_system_first",), _TOOLS),
    "f  Hindi": (("x_hindi",), _TOOLS),
    "f  Chinese": (("x_chinese",), _TOOLS),
    "f  Spanish": (("x_spanish",), _TOOLS),
    "g  long context": (("x_long_context",), _TOOLS),
    "h  direct questions (a call is over-calling)": (("x_direct",), _TEXT),
    "h  ambiguous requests (either is fine)": (("x_ambiguous",), _TOOLS),
    "i  renamed clarification tools": (("x_renamed_tool",), _TOOLS),
    "j  coding tasks": (("x_coding",), _TOOLS),
    "k  reasoning": (("x_reasoning",), _QUALITY),
    "k  knowledge": (("x_knowledge",), _QUALITY),
    "k  writing": (("x_writing",), _QUALITY),
}


def scaled(cases: list[Case], scale: float) -> list[Case]:
    return [dataclasses.replace(case, samples=max(1, round(case.samples * scale))) for case in cases]
