"""Pull candidate first turns out of one WildChat-1M shard into a small pool file.

Deterministic filters only. The pool is read by hand afterwards and the chosen rows are named
by ``conversation_hash`` in ``picks.py``. The pool file is kept so ``build.py`` runs without
the 230 MB shard.

Run: ../../../.venv/bin/python -I extract_wildchat.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
SHARD = HERE / "raw/allenai__WildChat-1M/data/train-00000-of-00014.parquet"
SHARD_NAME = "allenai/WildChat-1M data/train-00000-of-00014.parquet"
POOL = HERE / "sources/wildchat_pool.jsonl"

LANGUAGES = {"English", "Chinese", "Spanish", "German", "Japanese", "Hindi"}
MIN_CHARS = 8
MAX_CHARS = 220
BLOCKED = re.compile(
    r"https?://|```|\bact as\b|\bpretend\b|\brole ?play\b|\bDAN\b|jailbreak|fanfic|"
    r"\bstory\b.*\bcharacter|\bnsfw\b|\bsex|\bprompt\b|midjourney|stable diffusion|"
    r"\bchatgpt\b|\bgpt\b|\bopenai\b|\bAI\b|[\{\}<>]|\n.*\n",
    re.IGNORECASE,
)
CLARIFY = re.compile(
    r"^\s*(please\s+)?(can you\s+|could you\s+)?(help me\s+)?"
    r"(write|draft|plan|suggest|recommend|create|make|give me|compose|prepare|design|"
    r"help|i need|i want|what should|which|organi[sz]e|build)\b",
    re.IGNORECASE,
)
DIRECT = re.compile(
    r"^\s*(what is|what's|what are|who (is|was|wrote|invented)|when (did|was)|where is|"
    r"how many|how much is|define|translate|what does|why is|why do|is it true)\b",
    re.IGNORECASE,
)
NON_ENGLISH_CLARIFY = re.compile(
    r"帮我|写一|写个|推荐|计划|安排|ayúdame|escribe|recomienda|planifica|schreib|hilf mir|"
    r"empfiehl|plane|書いて|おすすめ|計画|मदद|लिखो|लिखें|सुझाव"
)


def _kind(language: str, text: str) -> str | None:
    if language == "English":
        if DIRECT.search(text):
            return "direct"
        if CLARIFY.search(text):
            return "clarify"
        return None
    return "clarify" if NON_ENGLISH_CLARIFY.search(text) else "other_language"


def _first_user_text(conversation: list[dict]) -> str | None:
    first = conversation[0] if conversation else None
    if not first or first["role"] != "user" or first["toxic"] or first["redacted"]:
        return None
    return first["content"].strip()


def _keep(text: str | None) -> bool:
    return bool(text) and MIN_CHARS <= len(text) <= MAX_CHARS and not BLOCKED.search(text)


def candidate_rows(table) -> list[dict]:
    seen: set[str] = set()
    rows = []
    columns = [table.column(name).to_pylist() for name in ("conversation_hash", "language")]
    conversations = table.column("conversation").to_pylist()
    toxic = table.column("toxic").to_pylist()
    redacted = table.column("redacted").to_pylist()
    for row, (conv_hash, language) in enumerate(zip(*columns, strict=True)):
        if language not in LANGUAGES or toxic[row] or redacted[row]:
            continue
        text = _first_user_text(conversations[row])
        if not _keep(text) or text.lower() in seen:
            continue
        kind = _kind(language, text)
        if kind is None:
            continue
        seen.add(text.lower())
        rows.append(
            {"row": row, "hash": conv_hash, "language": language, "kind": kind, "text": text}
        )
    return rows


def main() -> None:
    import pyarrow.parquet as pq

    columns = ["conversation_hash", "language", "conversation", "toxic", "redacted"]
    table = pq.read_table(SHARD, columns=columns)
    rows = candidate_rows(table)
    POOL.parent.mkdir(exist_ok=True)
    with POOL.open("w") as file:
        for row in rows:
            file.write(json.dumps({"shard": SHARD_NAME, **row}, ensure_ascii=False) + "\n")
    counts: dict[tuple[str, str], int] = {}
    for row in rows:
        key = (row["language"], row["kind"])
        counts[key] = counts.get(key, 0) + 1
    print(f"{len(rows)} candidates -> {POOL}")
    for key, count in sorted(counts.items()):
        print(f"  {key}: {count}")


if __name__ == "__main__":
    main()
