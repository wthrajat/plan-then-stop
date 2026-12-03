"""Token accounting and the spending cap.

Rates are USD per million tokens from https://tinker-docs.thinkingmachines.ai/tinker/models/
(read 2026-11-27). The same page says forward-only passes from a training client are billed at
the train rate, so a DPO step, which runs a forward pass and then a forward-backward pass, is
counted as two trained passes.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

HARD_CAP_USD = 5.0  # of a $10 credit; the owner asked that at least $5 always remain
PAID_MODEL = "thinkingmachines/Inkling-2-Mini"
FREE_MODEL = f"{PAID_MODEL}:peft:65536:free"
EXPECTED_OUTPUT_TOKENS = 700  # a guess for the printed estimate; the cap uses max_tokens
LEDGER_PATH = Path(__file__).resolve().parent / "ledger.json"


@dataclass(frozen=True)
class Rates:
    prefill: float
    sample: float
    train: float


PAID_RATES = Rates(prefill=0.15, sample=0.50, train=0.75)
FREE_RATES = Rates(prefill=0.0, sample=0.0, train=0.0)


@dataclass(frozen=True)
class Usage:
    prefill: int = 0
    sampled: int = 0
    trained: int = 0

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            self.prefill + other.prefill, self.sampled + other.sampled, self.trained + other.trained
        )

    def usd(self, rates: Rates) -> float:
        weighted = (
            self.prefill * rates.prefill + self.sampled * rates.sample + self.trained * rates.train
        )
        return weighted / 1_000_000


def rates_for(model: str) -> Rates:
    if model == FREE_MODEL:
        return FREE_RATES
    if model == PAID_MODEL:
        return PAID_RATES
    raise SystemExit(f"no known price for {model}; refusing to estimate")


class Ledger:
    """What has been spent so far, kept in one JSON file across runs."""

    def __init__(self, path: Path | None = LEDGER_PATH) -> None:
        self.path = path
        self.entries: list[dict] = []
        if path is not None and path.exists():
            self.entries = json.loads(path.read_text())

    def spent_usd(self) -> float:
        return sum(entry["usd"] for entry in self.entries)

    def record(self, step: str, model: str, usage: Usage) -> None:
        usd = usage.usd(rates_for(model))
        entry = {"step": step, "model": model, **asdict(usage), "usd": round(usd, 6)}
        if self.path is not None and self.path.exists():
            self.entries = json.loads(self.path.read_text())  # another stage may have written
        self.entries.append({**entry, "at": time.strftime("%Y-%m-%d %H:%M:%S")})
        if self.path is not None:
            self.path.write_text(json.dumps(self.entries, indent=1))
        print(f"[{step}] used {_describe(usage)} = ${usd:.4f}; total ${self.spent_usd():.4f}")


def _describe(usage: Usage) -> str:
    return (
        f"{usage.prefill:,} prefill + {usage.sampled:,} sampled + {usage.trained:,} trained tokens"
    )


def approve(
    ledger: Ledger,
    step: str,
    model: str,
    expected: Usage,
    worst: Usage,
    *,
    budget: float,
    assume_yes: bool,
) -> None:
    """Print the estimate, refuse a step that could pass the cap, and ask before spending."""
    budget = min(budget, HARD_CAP_USD)
    rates = rates_for(model)
    worst_usd, spent = worst.usd(rates), ledger.spent_usd()
    print(f"\n[{step}] on {model}")
    print(f"  expected: {_describe(expected)} = ${expected.usd(rates):.4f}")
    print(f"  at most:  {_describe(worst)} = ${worst_usd:.4f}")
    if rates is FREE_RATES:
        print(f"  the same step on the paid model id: at most ${worst.usd(PAID_RATES):.4f}")
    print(f"  spent so far ${spent:.4f} of ${budget:.2f}")
    if spent + worst_usd > budget:
        raise SystemExit(f"[{step}] refused: it could bring the total to ${spent + worst_usd:.2f}")
    if not assume_yes and input("  run it? [y/N] ").strip().lower() != "y":
        raise SystemExit(f"[{step}] not run")
