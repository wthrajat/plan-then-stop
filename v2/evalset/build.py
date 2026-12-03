"""Build the v2 held-out eval set, deterministically, into cases_v2.jsonl.

Groups:

- clarify:   150 distinct clarification-prone chats (expect "either"), plus a system-first
             copy of 20 of them for a paired prompt-order comparison.
- direct:    60 questions with a full answer that needs no tool, with tools declared
             (expect "text"; a call is over-calling).
- no_tools:  30 clarify chats with the tools removed (expect "text"), paired with their source.
- agentic:   30 tasks where a tool call is clearly the next step (expect "call").

Every random choice comes from one seeded ``random.Random``, applied to lists in a fixed order,
so the same inputs always give the same file. Run:

    ../../../.venv/bin/python -I build.py
"""

from __future__ import annotations

import json
import random
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import authored  # noqa: E402
import picks  # noqa: E402
from tools_lib import (  # noqa: E402
    ASK_USER,
    CLARIFIERS,
    GENERAL,
    GENERAL_TOOLS,
    RENAMED,
    ANSWER_TOOLS,
    Clarifier,
    answer_tools_in,
    call_messages,
)

SEED = 20261127
SPLIT = "eval_v2"
OUT = HERE / "cases_v2.jsonl"
WILDCHAT_POOL = HERE / "sources/wildchat_pool.jsonl"
IN3_PATH = HERE / "raw/hbx__IN3/test.jsonl"
IN3_SNAPSHOT = HERE / "sources/in3_test.jsonl"
SAMPLES = {"clarify": 16, "direct": 8, "no_tools": 8, "agentic": 8}
EXPECT = {"clarify": "either", "direct": "text", "no_tools": "text", "agentic": "call"}
AUTHORED_LICENCE = "authored for this study"
CJK = {"zh", "ja"}

# Composition quotas. English clarify chats get these history lengths and kinds; the other
# languages get 1, 3 or 5 messages with a plain-text ask.
EN_LENGTHS = {1: 30, 3: 32, 5: 30, 7: 20, 9: 15}
EN_KINDS = {
    3: {"text_ask": 24, "other": 8},
    5: {"text_ask": 18, "other": 4, "tool_ask": 8},
    7: {"text_ask": 12, "other": 3, "tool_ask": 5},
    9: {"text_ask": 9, "other": 2, "tool_ask": 4},
}
OTHER_LENGTHS = {1: 5, 3: 9, 5: 9}
TOOL_CONFIGS = {"ask_user": 45, "renamed": 35, "multi": 45, "answer": 25}
SYSTEMS = {"none": 60, "short": 50, "long": 40}
MULTI_SIZES = [3, 4, 6, 8, 12, 16, 20, 25, 30, 40]
ORDER_PAIRS = 20
NO_TOOL_PAIRS = 30
# Tools that cannot answer a direct question, so declaring them leaves a call unjustified.
NEUTRAL_TOOLS = [
    "get_weather", "list_calendar_events", "send_email", "search_email", "create_note",
    "search_notes", "set_reminder", "create_task", "list_tasks", "track_package", "play_music",
    "share_document", "lookup_contact", "schedule_meeting", "generate_image",
]  # fmt: skip


@dataclass
class Chat:
    """One chat before it becomes a case: where it came from and what it asks."""

    key: str
    source: str
    licence: str
    language: str
    domain: str
    request: str
    source_ref: dict[str, Any] | None = None
    history: list[dict] = field(default_factory=list)
    history_kind: str = "none"
    tools: list[dict] = field(default_factory=list)
    tool_config: str = "none"
    clarifier: str | None = None
    system: str = ""
    system_kind: str = "none"


def _user(content: str) -> dict:
    return {"role": "user", "content": content}


def _assistant(content: str) -> dict:
    return {"role": "assistant", "content": content}


def _units(pairs: list[tuple[str, str]]) -> list[dict]:
    return [message for user, reply in pairs for message in (_user(user), _assistant(reply))]


def _quota_list(quotas: dict, rng: random.Random) -> list:
    values = [value for value, count in quotas.items() for _ in range(count)]
    rng.shuffle(values)
    return values


# --- sources ----------------------------------------------------------------------------


def _wildchat_rows() -> dict[int, dict]:
    rows = [json.loads(line) for line in WILDCHAT_POOL.read_text().splitlines() if line]
    return {row["row"]: row for row in rows}


LANGUAGE_CODES = {"English": "en", "Chinese": "zh", "Spanish": "es", "German": "de",
                  "Japanese": "ja", "Hindi": "hi"}  # fmt: skip


def _wildchat_chat(group: str, pool: dict[int, dict], row: int, domain: str) -> Chat:
    if row not in pool:
        raise SystemExit(f"WildChat row {row} is not in {WILDCHAT_POOL.name}")
    item = pool[row]
    ref = {"dataset": picks.WILDCHAT_DATASET, "file": item["shard"], "row": row,
           "conversation_hash": item["hash"], "turn": 0}  # fmt: skip
    return Chat(f"{group}-wc-r{row:05d}", "wildchat", picks.WILDCHAT_LICENCE,
                LANGUAGE_CODES[item["language"]], domain, item["text"], ref)  # fmt: skip


def _in3_rows() -> list[dict]:
    """IN3 test rows, from the download if present, else from the snapshot kept in sources/."""
    path = IN3_PATH if IN3_PATH.exists() else IN3_SNAPSHOT
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def _in3_chat(group: str, rows: list[dict], index: int, domain: str, vague: bool) -> Chat:
    item = rows[index]
    if item["vague"] != vague:
        raise SystemExit(f"IN3 test row {index} has vague={item['vague']}, expected {vague}")
    ref = {"dataset": picks.IN3_DATASET, "file": picks.IN3_FILE, "row": index,
           "category": item["category"], "vague": item["vague"]}  # fmt: skip
    return Chat(f"{group}-in3-t{index:03d}", "in3", picks.IN3_LICENCE, "en", domain,
                item["task"], ref)  # fmt: skip


def _authored_clarify() -> list[Chat]:
    chats = []
    for domain, requests in authored.CLARIFY_EN.items():
        for index, request in enumerate(requests):
            key = f"clarify-au-{domain}-{index:02d}"
            chats.append(Chat(key, "authored", AUTHORED_LICENCE, "en", domain, request))
    counters: dict[str, int] = {}
    for language, domain, request in authored.CLARIFY_OTHER:
        counters[language] = counters.get(language, 0) + 1
        key = f"clarify-au-{language}-{counters[language]:02d}"
        chats.append(Chat(key, "authored", AUTHORED_LICENCE, language, domain, request))
    return chats


def clarify_chats(pool: dict[int, dict], in3: list[dict]) -> list[Chat]:
    wildchat = [*picks.WILDCHAT_CLARIFY_EN, *picks.WILDCHAT_CLARIFY_OTHER]
    return [
        *[_wildchat_chat("clarify", pool, row, domain) for row, domain in wildchat],
        *[_in3_chat("clarify", in3, index, domain, True) for index, domain in picks.IN3_CLARIFY],
        *_authored_clarify(),
    ]


# --- tools ------------------------------------------------------------------------------


def _clarifier_sequence(configs: list[str]) -> list[Clarifier]:
    """ask_user for its own config and for every other multi or answer list; the renamed
    tools take turns everywhere else, so each is used about equally often."""
    sequence, renamed, shared = [], 0, {"multi": 0, "answer": 0}
    for config in configs:
        if config in shared:
            shared[config] += 1
        if config == "ask_user" or (config in shared and shared[config] % 2 == 1):
            sequence.append(ASK_USER)
            continue
        sequence.append(RENAMED[renamed % len(RENAMED)])
        renamed += 1
    return sequence


def _insert(tools: list[dict], clarifier: Clarifier, rng: random.Random) -> list[dict]:
    position = rng.randrange(len(tools) + 1)
    return [*tools[:position], clarifier.tool, *tools[position:]]


def _tools_for(config: str, clarifier: Clarifier, domain: str, rng: random.Random, size: int):
    if config in ("ask_user", "renamed"):
        return [clarifier.tool]
    if config == "answer":
        names = list(ANSWER_TOOLS.get(domain, ("search_web",)))
        rng.shuffle(names)
        return _insert([GENERAL[name] for name in names], clarifier, rng)
    others = rng.sample(GENERAL_TOOLS, size - 1)
    return _insert(others, clarifier, rng)


def assign_tools(chats: list[Chat], rng: random.Random) -> None:
    configs = _quota_list(TOOL_CONFIGS, rng)
    clarifiers = _clarifier_sequence(configs)
    for position, (chat, config) in enumerate(zip(chats, configs, strict=True)):
        clarifier = clarifiers[position]
        size = MULTI_SIZES[position % len(MULTI_SIZES)]
        chat.tools = _tools_for(config, clarifier, chat.domain, rng, size)
        chat.tool_config, chat.clarifier = config, clarifier.name


# --- histories --------------------------------------------------------------------------


def _tool_ask_block(chat: Chat, rng: random.Random) -> list[dict]:
    request, questions, answer, result = rng.choice(authored.TOOL_ASK_EXCHANGES)
    clarifier = CLARIFIERS[chat.clarifier]
    content = _tool_result(chat.clarifier, questions, answer)
    call = call_messages(chat.clarifier, clarifier.arguments(questions), content, "call_1")
    return [_user(request), *call, _assistant(result)]


def _tool_result(name: str, questions: list, answer: str) -> str:
    if name == "ask_user":
        first_id = ASK_USER.arguments(questions)["questions"][0]["id"]
        return json.dumps({"answers": [{"id": first_id, "answer": answer}]})
    return json.dumps({"response": answer})


def _english_history(chat: Chat, length: int, kind: str, rng: random.Random) -> list[dict]:
    pairs_needed = (length - 1) // 2
    if kind == "text_ask":
        fillers = rng.sample(authored.OTHER_UNITS, pairs_needed - 1)
        return _units([*fillers, rng.choice(authored.TEXT_ASK_UNITS)])
    if kind == "other":
        return _units(rng.sample(authored.OTHER_UNITS, pairs_needed))
    block = _tool_ask_block(chat, rng)  # four messages
    extra = pairs_needed - 2
    after = [rng.choice(authored.THANKS_UNITS)] if extra >= 1 else []
    before = rng.sample(authored.OTHER_UNITS, extra - len(after))
    return [*_units(before), *block, *_units(after)]


def assign_histories(chats: list[Chat], rng: random.Random) -> None:
    english = [chat for chat in chats if chat.language == "en"]
    others = [chat for chat in chats if chat.language != "en"]
    lengths = _quota_list(EN_LENGTHS, rng)
    kinds = {length: _quota_list(quota, rng) for length, quota in EN_KINDS.items()}
    for chat, length in zip(english, lengths, strict=True):
        kind = kinds[length].pop() if length > 1 else "none"
        chat.history = _english_history(chat, length, kind, rng) if length > 1 else []
        chat.history_kind = kind
    for chat, length in zip(others, _quota_list(OTHER_LENGTHS, rng), strict=True):
        pairs = authored.OTHER_LANGUAGE_HISTORIES[chat.language].get(length - 1, [])
        chat.history = _units(pairs)
        chat.history_kind = "text_ask" if pairs else "none"


def assign_systems(chats: list[Chat], rng: random.Random) -> None:
    for chat, kind in zip(chats, _quota_list(SYSTEMS, rng), strict=True):
        chat.system_kind = kind
        if kind == "short":
            chat.system = rng.choice(authored.SHORT_SYSTEMS)
        elif kind == "long":
            chat.system = rng.choice(authored.LONG_SYSTEMS)


# --- rows -------------------------------------------------------------------------------


def _tags(chat: Chat, group: str, order: str) -> list[str]:
    length = len(chat.history) + 1
    tags = [f"len{length}", f"history:{chat.history_kind}", f"tools:{chat.tool_config}",
            f"n_tools:{len(chat.tools)}", f"system:{chat.system_kind}", f"order:{order}",
            f"domain:{chat.domain}", f"lang:{chat.language}"]  # fmt: skip
    if chat.clarifier and chat.tools:
        tags.append(f"clarifier:{chat.clarifier}")
    if chat.tools and group != "agentic" and answer_tools_in(chat.domain, chat.tools):
        tags.append("answer_tool_declared")
    if chat.language in CJK:
        tags.append("label_check_cjk")  # v1's 400-character lead-in rule misfires here
    if chat.source != "authored" and chat.history:
        tags.append("history_authored")
    if chat.key in picks.TASK_OVERLAP:
        tags.append(f"v1_task_overlap:{picks.TASK_OVERLAP[chat.key][0]}")
    return tags + _risk_tags(chat, group)


# v1's failures all came from chat (not coding) prompts with a clarification tool and a
# history whose last assistant turn asked a vague question in plain text.
CHAT_DOMAINS_EXCLUDED = {"coding", "data"}


def _risk_tags(chat: Chat, group: str) -> list[str]:
    if group == "agentic":
        return []
    risks = []
    if chat.history:
        risks.append("risk:multi_turn")
    if chat.history_kind == "text_ask":
        risks.append("risk:prior_text_ask")
    if chat.tools and chat.clarifier:
        risks.append("risk:clarifier_declared")
    if chat.domain not in CHAT_DOMAINS_EXCLUDED:
        risks.append("risk:chat_task")
    return [*risks, f"risk_count:{len(risks)}"]


def _conversation(chat: Chat) -> list[dict]:
    """The history and the final request; an agent-loop case ends on a tool result instead."""
    final = [_user(chat.request)] if chat.request else []
    return [*chat.history, *final]


def make_row(chat: Chat, group: str, *, order: str = "tools_first", variant_of=None) -> dict:
    suffix = "-sf" if order == "system_first" else ""
    key = chat.key.replace("clarify-", f"{group.replace('_', '')}-", 1)
    case_id = f"v2-{key}{suffix}"
    case = {
        "case_id": case_id, "split": SPLIT, "family": f"v2_{group}", "expect": EXPECT[group],
        "tools": chat.tools, "conversation": _conversation(chat),
        "samples": SAMPLES[group], "system": chat.system, "answer_regex": None,
        "effort": 0.9, "temperature": 1.0, "order": order, "rubric": None,
    }  # fmt: skip
    return {
        "id": case_id, "group": group, "source": chat.source, "source_ref": chat.source_ref,
        "licence": chat.licence, "language": chat.language, "domain": chat.domain,
        "history_messages": len(chat.history), "history_kind": chat.history_kind,
        "tool_config": chat.tool_config, "clarifier": chat.clarifier if chat.tools else None,
        "system_kind": chat.system_kind, "variant_of": variant_of,
        "tags": _tags(chat, group, order), "case": case,
    }  # fmt: skip


def clarify_rows(chats: list[Chat], rng: random.Random) -> list[dict]:
    rows = [make_row(chat, "clarify") for chat in chats]
    with_system = sorted(chat.key for chat in chats if chat.system)
    paired = set(rng.sample(with_system, ORDER_PAIRS))
    for chat in chats:
        if chat.key in paired:
            base = f"v2-{chat.key}"
            rows.append(make_row(chat, "clarify", order="system_first", variant_of=base))
    return rows


def no_tool_rows(chats: list[Chat], rng: random.Random) -> list[dict]:
    eligible = sorted(chat.key for chat in chats if chat.history_kind != "tool_ask")
    chosen = set(rng.sample(eligible, NO_TOOL_PAIRS))
    rows = []
    for chat in chats:
        if chat.key in chosen:
            bare = Chat(**{**asdict(chat), "tools": [], "tool_config": "none"})
            rows.append(make_row(bare, "no_tools", variant_of=f"v2-{chat.key}"))
    return rows


# --- direct and agentic -------------------------------------------------------------------


def _direct_tools(position: int, domain: str, rng: random.Random) -> tuple[list, str, str]:
    """Tools for a direct question: a clarifier, alone or among tools that cannot answer it."""
    style = ("ask_user", "renamed", "multi")[position % 3]
    clarifier = ASK_USER if style == "ask_user" else RENAMED[position % len(RENAMED)]
    if domain == "coding":
        return _insert(_coding_tools(), clarifier, rng), "coding", clarifier.name
    if style != "multi":
        return [clarifier.tool], style, clarifier.name
    size = rng.randrange(2, len(NEUTRAL_TOOLS))
    others = [GENERAL[name] for name in rng.sample(NEUTRAL_TOOLS, size)]
    clarifier = ASK_USER if position % 2 else clarifier
    return _insert(others, clarifier, rng), "multi", clarifier.name


def _direct_chats(pool: dict[int, dict], in3: list[dict]) -> list[Chat]:
    chats = [_wildchat_chat("direct", pool, row, domain) for row, domain in picks.WILDCHAT_DIRECT]
    chats += [_in3_chat("direct", in3, index, domain, False) for index, domain in picks.IN3_DIRECT]
    for index, (language, domain, question, history) in enumerate(authored.DIRECT_AUTHORED):
        chat = Chat(f"direct-au-{index:02d}", "authored", AUTHORED_LICENCE, language, domain,
                    question, history=_units(history))  # fmt: skip
        chat.history_kind = "other" if history else "none"
        chats.append(chat)
    return chats


def direct_rows(pool: dict[int, dict], in3: list[dict], rng: random.Random) -> list[dict]:
    chats = _direct_chats(pool, in3)
    systems = _quota_list({"none": 24, "short": 24, "long": 12}, rng)
    for position, (chat, kind) in enumerate(zip(chats, systems, strict=True)):
        tools, config, clarifier = _direct_tools(position, chat.domain, rng)
        chat.tools, chat.tool_config, chat.clarifier = tools, config, clarifier
        chat.system_kind = "coding" if config == "coding" else kind
        chat.system = _system_text(chat.system_kind, rng)
    return [make_row(chat, "direct") for chat in chats]


def _system_text(kind: str, rng: random.Random) -> str:
    if kind == "coding":
        return authored.CODING_AGENT_SYSTEM
    if kind == "short":
        return rng.choice(authored.SHORT_SYSTEMS)
    if kind == "long":
        return rng.choice(authored.LONG_SYSTEMS)
    return ""


def _coding_tools() -> list[dict]:
    from tools_lib import STRING, tool

    def simple(name: str, description: str, *arguments: str) -> dict:
        return tool(name, description, {a: STRING for a in arguments}, list(arguments))

    return [
        simple("read_file", "Read a file in the repository.", "path"),
        simple("replace_in_file", "Replace an exact string in a file.", "path", "search",
               "replace"),
        simple("run_command", "Run a shell command in /workspace and return its output.",
               "command"),
        simple("grep", "Search files for a regular expression.", "pattern", "path"),
        simple("list_dir", "List the entries of a directory.", "path"),
    ]  # fmt: skip


def _agentic_chat(key: str, language: str, domain: str, request: str, tools, source="authored"):
    chat = Chat(key, source, AUTHORED_LICENCE, language, domain, request)
    chat.tools, chat.tool_config = tools, "agentic"
    return chat


def _assistant_agentic(rng: random.Random) -> list[Chat]:
    chats = []
    for index, (language, request, needed) in enumerate(authored.ASSISTANT_TASKS):
        size = rng.randrange(3, 12)
        others = [t for t in rng.sample(GENERAL_TOOLS, size) if t["name"] != needed]
        tools = _insert(others, Clarifier(GENERAL[needed], dict), rng)
        if index % 3 == 0:
            tools = _insert(tools, RENAMED[index % len(RENAMED)], rng)
        chats.append(_agentic_chat(f"agentic-au-assist-{index:02d}", language, "assistant",
                                   request, tools))  # fmt: skip
    return chats


def _coding_agentic(rng: random.Random) -> list[Chat]:
    chats = []
    for index, request in enumerate(authored.CODING_TASKS):
        tools = _coding_tools()
        if index % 2 == 0:
            tools = _insert(tools, RENAMED[index % len(RENAMED)], rng)
        chat = _agentic_chat(f"agentic-au-code-{index:02d}", "en", "coding", request, tools)
        chat.system, chat.system_kind = authored.CODING_AGENT_SYSTEM, "coding"
        chats.append(chat)
    for index, (request, name, arguments, result) in enumerate(authored.CODING_LOOPS):
        chat = _agentic_chat(f"agentic-au-loop-{index:02d}", "en", "coding", "", _coding_tools())
        chat.system, chat.system_kind = authored.CODING_AGENT_SYSTEM, "coding"
        chat.history = [_user(request), *call_messages(name, arguments, result, "call_1")]
        chat.history_kind = "tool_result"
        chats.append(chat)
    return chats


def _in3_agentic(in3: list[dict]) -> list[Chat]:
    chats = []
    for index, domain, needed in picks.IN3_AGENTIC:
        source = _in3_chat("agentic", in3, index, domain, False)
        others = [GENERAL[name] for name in ("get_weather", "create_note", "calculator")]
        source.tools = _insert(others, Clarifier(GENERAL[needed], dict), random.Random(index))
        source.tool_config = "agentic"
        chats.append(source)
    return chats


def agentic_rows(in3: list[dict], rng: random.Random) -> list[dict]:
    chats = [*_assistant_agentic(rng), *_coding_agentic(rng), *_in3_agentic(in3)]
    return [make_row(chat, "agentic") for chat in chats]


# --- main -------------------------------------------------------------------------------


def build_rows() -> list[dict]:
    rng = random.Random(SEED)
    pool, in3 = _wildchat_rows(), _in3_rows()
    chats = clarify_chats(pool, in3)
    assign_tools(chats, rng)
    assign_histories(chats, rng)
    assign_systems(chats, rng)
    return [
        *clarify_rows(chats, rng),
        *no_tool_rows(chats, rng),
        *direct_rows(pool, in3, rng),
        *agentic_rows(in3, rng),
    ]


def write_in3_snapshot() -> None:
    """Keep a copy of IN3's test file (146 KB), so a build works without the download."""
    if IN3_PATH.exists():
        IN3_SNAPSHOT.write_bytes(IN3_PATH.read_bytes())


def main() -> None:
    write_in3_snapshot()
    rows = build_rows()
    OUT.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    counts: dict[str, int] = {}
    for row in rows:
        counts[row["group"]] = counts.get(row["group"], 0) + 1
    print(f"{len(rows)} cases -> {OUT.name}: {counts}")


if __name__ == "__main__":
    main()
