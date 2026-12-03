"""Prompt-level statistics for binary labels grouped by prompt.

A group is a list of prompts. For one arm, a prompt is (hits, replies). Two arms of the same
group share their prompt order, so index i is the same prompt in both.

Resampling a prompt's 0/1 replies with replacement and counting the hits is the same as drawing
Binomial(replies, hits / replies), so the reply level of the bootstrap uses that draw directly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

Z95 = 1.959963984540054


@dataclass(frozen=True)
class Arm:
    hits: np.ndarray  # one count per prompt
    replies: np.ndarray  # one count per prompt

    @classmethod
    def from_lists(cls, values: list[list[int]]) -> Arm:
        hits = np.array([sum(v) for v in values], dtype=np.int64)
        replies = np.array([len(v) for v in values], dtype=np.int64)
        return cls(hits, replies)

    @property
    def rate(self) -> float:
        total = int(self.replies.sum())
        return float(self.hits.sum()) / total if total else 0.0

    @property
    def prompt_rates(self) -> np.ndarray:
        return self.hits / np.maximum(self.replies, 1)


def _resampled_rates(arm: Arm, drawn: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Pooled rate of each bootstrap draw. ``drawn`` is (draws, prompts) of prompt indices."""
    replies = arm.replies[drawn]
    hits = rng.binomial(replies, arm.prompt_rates[drawn])
    return hits.sum(axis=1) / np.maximum(replies.sum(axis=1), 1)


def _draw_prompts(count: int, draws: int, rng: np.random.Generator) -> np.ndarray:
    if count == 1:
        return np.zeros((draws, 1), dtype=np.int64)
    return rng.integers(0, count, size=(draws, count))


def paired_bootstrap(base: Arm, tuned: Arm, draws: int, seed: int) -> np.ndarray:
    """Differences (tuned minus base) from a two-level bootstrap paired by prompt."""
    rng = np.random.default_rng(seed)
    drawn = _draw_prompts(len(base.hits), draws, rng)
    return _resampled_rates(tuned, drawn, rng) - _resampled_rates(base, drawn, rng)


def seeds_bootstrap(base: Arm, adapters: list[Arm], draws: int, seed: int) -> np.ndarray:
    """Mean adapter-minus-base difference, resampling prompts, then adapters, then replies.

    The base arm is one sample shared by every adapter, as in the real design, so it is
    resampled once per draw.
    """
    rng = np.random.default_rng(seed)
    drawn = _draw_prompts(len(base.hits), draws, rng)
    base_rates = _resampled_rates(base, drawn, rng)
    per_adapter = np.stack([_resampled_rates(arm, drawn, rng) for arm in adapters], axis=1)
    picks = rng.integers(0, len(adapters), size=(draws, len(adapters)))
    tuned_rates = np.take_along_axis(per_adapter, picks, axis=1).mean(axis=1)
    return tuned_rates - base_rates


def percentile_interval(values: np.ndarray) -> tuple[float, float]:
    low, high = np.quantile(values, [0.025, 0.975])
    return float(low), float(high)


def icc_anova(arm: Arm) -> float | None:
    """One-way ANOVA intraclass correlation for 0/1 replies; None when it is undefined."""
    count, total = len(arm.hits), int(arm.replies.sum())
    if count < 2 or total <= count:
        return None
    rates, pooled = arm.prompt_rates, arm.rate
    between = float((arm.replies * (rates - pooled) ** 2).sum()) / (count - 1)
    within = float((arm.replies * rates * (1 - rates)).sum()) / (total - count)
    size = (total - float((arm.replies**2).sum()) / total) / (count - 1)
    denominator = between + (size - 1) * within
    if denominator <= 0:
        return None
    return (between - within) / denominator


def design_effect(arm: Arm, icc: float | None) -> float | None:
    if icc is None:
        return None
    mean_size = float(arm.replies.mean())
    return 1 + (mean_size - 1) * max(icc, 0.0)


def iid_variance(base: Arm, tuned: Arm) -> float:
    """Variance of the difference if every reply were an independent draw."""

    def part(arm: Arm) -> float:
        return arm.rate * (1 - arm.rate) / max(int(arm.replies.sum()), 1)

    return part(base) + part(tuned)


def sign_test(differences: np.ndarray) -> tuple[int, int, float]:
    """Exact two-sided sign test. Returns (positive, negative, p); zero differences drop out."""
    positive, negative = int((differences > 0).sum()), int((differences < 0).sum())
    count = positive + negative
    if count == 0:
        return 0, 0, 1.0
    smaller = min(positive, negative)
    tail = sum(math.comb(count, k) for k in range(smaller + 1)) / 2**count
    return positive, negative, min(1.0, 2 * tail)


def _signed_rank_counts(doubled_ranks: list[int]) -> list[int]:
    """Number of sign patterns giving each sum of positive (doubled) ranks."""
    counts = [1] + [0] * sum(doubled_ranks)
    for rank in doubled_ranks:
        for total in range(len(counts) - 1, rank - 1, -1):
            counts[total] += counts[total - rank]
    return counts


def _midranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(values))
    sorted_values = values[order]
    start = 0
    while start < len(values):
        end = start
        while end + 1 < len(values) and sorted_values[end + 1] == sorted_values[start]:
            end += 1
        ranks[order[start : end + 1]] = (start + end) / 2 + 1
        start = end + 1
    return ranks


def wilcoxon_exact(differences: np.ndarray) -> float:
    """Exact two-sided Wilcoxon signed-rank p, zeros dropped, ties given midranks."""
    nonzero = differences[np.abs(differences) > 1e-12]
    if len(nonzero) == 0:
        return 1.0
    magnitudes = np.round(np.abs(nonzero), 12)
    doubled = [int(round(2 * r)) for r in _midranks(magnitudes)]
    observed = sum(r for r, d in zip(doubled, nonzero) if d > 0)
    counts = _signed_rank_counts(doubled)
    patterns = 2 ** len(doubled)
    lower = sum(counts[: observed + 1]) / patterns
    upper = sum(counts[observed:]) / patterns
    return min(1.0, 2 * min(lower, upper))


def wilson_interval(hits: int, total: int) -> tuple[float, float]:
    if total == 0:
        return 0.0, 1.0
    rate = hits / total
    centre = (rate + Z95**2 / (2 * total)) / (1 + Z95**2 / total)
    spread = Z95 * math.sqrt(rate * (1 - rate) / total + Z95**2 / (4 * total**2))
    spread /= 1 + Z95**2 / total
    return max(0.0, centre - spread), min(1.0, centre + spread)


def newcombe_interval(base: tuple[int, int], tuned: tuple[int, int]) -> tuple[float, float]:
    """Newcombe's hybrid score interval for tuned rate minus base rate (independent replies)."""
    first, second = base[0] / base[1], tuned[0] / tuned[1]
    low1, high1 = wilson_interval(*base)
    low2, high2 = wilson_interval(*tuned)
    difference = second - first
    low = difference - math.sqrt((second - low2) ** 2 + (high1 - first) ** 2)
    high = difference + math.sqrt((high2 - second) ** 2 + (first - low1) ** 2)
    return low, high
