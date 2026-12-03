"""Read cases_v2.jsonl as v1 ``Case`` objects, so v1's render, sample and label take them as is.

    from load import load_cases
    cases = load_cases(groups={"clarify"})
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
V1 = HERE.parents[1]
if str(V1) not in sys.path:
    sys.path.insert(0, str(V1))

from cases import Case  # noqa: E402

CASES_PATH = HERE / "cases_v2.jsonl"


def load_rows(path: Path = CASES_PATH) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def to_case(row: dict) -> Case:
    return Case(**row["case"])


def load_cases(path: Path = CASES_PATH, groups: set[str] | None = None) -> list[Case]:
    rows = load_rows(path)
    return [to_case(row) for row in rows if groups is None or row["group"] in groups]
