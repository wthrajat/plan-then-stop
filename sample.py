"""Sampling requests, sent as token ids so no chat template or tool grammar runs on the server.

Rows are appended to a JSONL file one request at a time, so an interrupted run resumes where it
stopped and never pays twice for a finished request.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from budget import EXPECTED_OUTPUT_TOKENS, Usage
from cases import Case
from render import END_SAMPLING, prompt_tokens

SAMPLES_PER_REQUEST = 16
RETRIES = 8
BACKOFF_SECONDS = 10
MAX_BACKOFF_SECONDS = 300


@dataclass(frozen=True)
class Request:
    key: str
    prompt: list[int]
    samples: int
    max_tokens: int
    meta: dict[str, Any] = field(default_factory=dict)
    temperature: float = 1.0


def case_requests(cases: list[Case], max_tokens: int) -> list[Request]:
    """One request per chunk of a case's samples; the prompt is prefilled once per chunk."""
    requests = []
    for case in cases:
        prompt = prompt_tokens(case)
        for first in range(0, case.samples, SAMPLES_PER_REQUEST):
            count = min(SAMPLES_PER_REQUEST, case.samples - first)
            meta = {"case": case.case_id, "first_sample": first}
            key = f"{case.case_id}|{first}"
            requests.append(Request(key, prompt, count, max_tokens, meta, case.temperature))
    return requests


def expected_usage(requests: list[Request]) -> Usage:
    sampled = sum(
        request.samples * min(EXPECTED_OUTPUT_TOKENS, request.max_tokens) for request in requests
    )
    return Usage(prefill=sum(len(request.prompt) for request in requests), sampled=sampled)


def worst_usage(requests: list[Request]) -> Usage:
    sampled = sum(request.samples * request.max_tokens for request in requests)
    return Usage(prefill=sum(len(request.prompt) for request in requests), sampled=sampled)


def read_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def pending(requests: list[Request], out_path: Path) -> list[Request]:
    done = {row["request"] for row in read_rows(out_path)}
    return [request for request in requests if request.key not in done]


async def with_retries(send: Any) -> Any:
    """Await send(), backing off and trying again when the free tier throttles."""
    for attempt in range(RETRIES):
        try:
            return await send()
        except Exception:
            if attempt == RETRIES - 1:
                raise
            await asyncio.sleep(min(BACKOFF_SECONDS * 2**attempt, MAX_BACKOFF_SECONDS))


async def _sample_with_retries(client: Any, request: Request) -> Any:
    import tinker

    params = tinker.SamplingParams(
        max_tokens=request.max_tokens, temperature=request.temperature, stop=[END_SAMPLING]
    )
    model_input = tinker.ModelInput.from_ints(request.prompt)
    return await with_retries(
        lambda: client.sample(
            prompt=model_input, num_samples=request.samples, sampling_params=params
        )
    )


def _rows(request: Request, reply: Any) -> list[dict]:
    first = request.meta.get("first_sample", 0)
    return [
        {
            **request.meta,
            "request": request.key,
            "key": f"{request.key}|{index}",
            "sample": first + index,
            "temperature": request.temperature,
            "prompt_tokens": len(request.prompt),
            "tokens": [int(token) for token in sequence.tokens],
            "stop_type": str(sequence.stop_reason).rsplit(".", 1)[-1].lower(),
        }
        for index, sequence in enumerate(reply.sequences)
    ]


def _append(out_path: Path, rows: list[dict]) -> None:
    with out_path.open("a") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


async def _run(client: Any, requests: list[Request], out_path: Path, parallel: int) -> Usage:
    gate = asyncio.Semaphore(parallel)
    usage = Usage()

    async def work(request: Request) -> Usage:
        async with gate:
            try:
                reply = await _sample_with_retries(client, request)
            except Exception as error:
                print(f"  failed, left for a rerun: {request.key}: {error!r}")
                return Usage()
        rows = _rows(request, reply)
        _append(out_path, rows)
        return Usage(prefill=len(request.prompt), sampled=sum(len(row["tokens"]) for row in rows))

    tasks = [work(request) for request in requests]
    for done, task in enumerate(asyncio.as_completed(tasks), start=1):
        usage += await task
        if done % 20 == 0:
            print(f"  {done}/{len(requests)} requests", flush=True)
    return usage


def run_requests(
    client: Any, requests: list[Request], out_path: Path, *, parallel: int = 4
) -> Usage:
    """Sample every request, append its rows to out_path and return the tokens used."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    return asyncio.run(_run(client, requests, out_path, parallel))
