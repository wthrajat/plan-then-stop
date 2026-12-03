"""How many prompts x replies v2 needs, simulated from the per-prompt spread v1 observed.

Each prompt's base rate is drawn from a Beta with the observed mean and ICC (for 0/1 replies the
ANOVA ICC equals the Beta's 1 / (a + b + 1)). The adapter's rate on the same prompt is the base
rate moved by one logit shift, plus prompt-level effect noise ``N(0, sigma^2)`` on the logit
scale. The shift is set so the population mean moves by exactly the target (half the base rate,
zero, or +10 points), whatever sigma is. v1's adapters fit this shape: their plan-then-stop
effect is a near-constant logit shift across prompts (sigma estimate 0). Each arm gets
``replies`` binomial draws per prompt. The analysis is the paired, clustered one: a one-sample
t-test on per-prompt rate differences.

- Halving: two-sided t-test at 0.05, power = share of runs that reject in the right direction.
- Over-calling non-inferiority: true change 0, margin +10 points; reject "at least 10 points
  worse" when the one-sided 95% upper bound of the mean difference is under 0.10.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import clustered as cs
from cluster import REPLICATES, group_cases, prompt_lists

SIMULATIONS = 4000
PROMPTS = (10, 30, 60, 100, 150, 200)
REPLIES = (4, 8, 16, 32)
NI_MARGIN = 0.10
Z = {0.975: 1.959963984540054, 0.95: 1.6448536269514722}


def t_quantile(probability: float, df: int) -> float:
    """Student t quantile from the normal one (Cornish-Fisher; error < 1e-3 for df >= 5)."""
    z = Z[probability]
    terms = (
        z,
        (z**3 + z) / (4 * df),
        (5 * z**5 + 16 * z**3 + 3 * z) / (96 * df**2),
        (3 * z**7 + 19 * z**5 + 17 * z**3 - 15 * z) / (384 * df**3),
    )
    return float(sum(terms))


def beta_parameters(mean: float, icc: float) -> tuple[float, float]:
    icc = min(max(icc, 1e-3), 0.999)
    total = (1 - icc) / icc
    return mean * total, (1 - mean) * total


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _adapter_rates(base: np.ndarray, scenario: dict, rng: np.random.Generator) -> np.ndarray:
    target = _logit(base) + scenario["shift"]
    noise = scenario["sigma"] * rng.standard_normal(base.shape)
    return 1 / (1 + np.exp(-(target + noise)))


def _base_rates(scenario: dict, shape: tuple[int, int], rng: np.random.Generator) -> np.ndarray:
    a, b = beta_parameters(scenario["mean"], scenario["icc"])
    return rng.beta(a, b, size=shape)


def true_change(scenario: dict, seed: int = 0) -> tuple[float, float]:
    """The population base rate and the adapter's, with no reply noise."""
    rng = np.random.default_rng(seed)
    base = _base_rates(scenario, (200_000, 1), rng)
    return float(base.mean()), float(_adapter_rates(base, scenario, rng).mean())


def calibrated(scenario: dict, target_change: float) -> dict:
    """The scenario with the logit shift that makes the true mean change ``target_change``.

    Without it, effect noise on the logit scale would also move the mean rate.
    """
    low, high = -10.0, 10.0
    for _ in range(40):
        middle = (low + high) / 2
        base, tuned = true_change({**scenario, "shift": middle})
        low, high = (middle, high) if tuned - base < target_change else (low, middle)
    return {**scenario, "shift": (low + high) / 2}


def _per_prompt_differences(scenario: dict, prompts: int, replies: int, rng) -> np.ndarray:
    base = _base_rates(scenario, (SIMULATIONS, prompts), rng)
    tuned = _adapter_rates(base, scenario, rng)
    base_hits = rng.binomial(replies, base)
    tuned_hits = rng.binomial(replies, tuned)
    return (tuned_hits - base_hits) / replies


def _mean_and_error(differences: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    prompts = differences.shape[1]
    return differences.mean(axis=1), differences.std(axis=1, ddof=1) / np.sqrt(prompts)


def power_drop(scenario: dict, prompts: int, replies: int, seed: int) -> float:
    rng = np.random.default_rng(seed)
    mean, error = _mean_and_error(_per_prompt_differences(scenario, prompts, replies, rng))
    critical = t_quantile(0.975, prompts - 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        t_values = np.where(error > 0, mean / error, 0.0)
    return float((t_values < -critical).mean())


def power_noninferior(scenario: dict, prompts: int, replies: int, seed: int) -> float:
    rng = np.random.default_rng(seed)
    mean, error = _mean_and_error(_per_prompt_differences(scenario, prompts, replies, rng))
    upper = mean + t_quantile(0.95, prompts - 1) * error
    return float((upper < NI_MARGIN).mean())


# --- scenarios from v1's data -------------------------------------------------------------


def _arm(labels: dict, split: str, families: tuple[str, ...], arm: str, metric: str) -> cs.Arm:
    cases = group_cases(labels, split, families)
    return cs.Arm.from_lists(prompt_lists(labels[split], arm, cases, metric))


def _empirical_logit(hits: int, replies: int) -> float:
    return float(np.log((hits + 0.5) / (replies - hits + 0.5)))


def _logit_noise(hits: int, replies: int) -> float:
    return 1 / (hits + 0.5) + 1 / (replies - hits + 0.5)


def effect_noise(labels: dict, families: tuple[str, ...], metric: str) -> float:
    """Prompt-to-prompt SD of the adapter's logit effect, beyond reply noise.

    For each adapter: the variance over prompts of the empirical logit change, minus the mean
    sampling variance of that change; prompts with no hits in either arm are skipped. The
    estimate is averaged over adapters and floored at zero.
    """
    base = _arm(labels, "primary", families, "base", metric)
    excess = []
    for name in (r for r in REPLICATES if r in labels["primary"]):
        tuned = _arm(labels, "primary", families, name, metric)
        changes, noise = [], []
        for k in range(len(base.hits)):
            b, t, n = int(base.hits[k]), int(tuned.hits[k]), int(base.replies[k])
            if b + t == 0 or n == 0:
                continue
            changes.append(_empirical_logit(t, n) - _empirical_logit(b, n))
            noise.append(_logit_noise(t, n) + _logit_noise(b, n))
        if len(changes) > 1:
            excess.append(np.var(changes, ddof=1) - np.mean(noise))
    return float(np.sqrt(max(np.mean(excess), 0.0))) if excess else 0.0


def observed_scenarios(labels: dict) -> dict[str, dict]:
    """Mean and ICC of the base arm in the groups v2's eval most resembles."""
    sources = {
        "ptS: held-out chat (10 prompts)": ("primary", ("chat",), "plan_then_stop"),
        "ptS: held-out with tools (32)": ("primary", ("chat", "coding", "new_tools"),
                                          "plan_then_stop"),
        "ptS: primed requests T=1 (40)": ("extended", ("x_primed_t1",), "plan_then_stop"),
        "over_call: direct questions (10)": ("primary", ("direct",), "over_call"),
        "over_call: new direct questions (16)": ("extended", ("x_direct",), "over_call"),
    }
    out = {}
    for name, (split, families, metric) in sources.items():
        if not labels.get(split) or "base" not in labels[split]:
            continue
        arm = _arm(labels, split, families, "base", metric)
        if not arm.replies.sum():
            continue
        out[name] = {"mean": arm.rate, "icc": cs.icc_anova(arm) or 0.0, "metric": metric}
    return out


OPTIONS = ((10, 40), (60, 16), (100, 8), (150, 4), (200, 4), (100, 16), (150, 8))
SIGMAS = (0.0, 1.0)


def _cells(scenario: dict, test, seed: int, designs) -> dict[str, float]:
    return {f"{k}x{m}": test(scenario, k, m, seed + 7 * k + m) for k, m in designs}


def _grid() -> list[tuple[int, int]]:
    designs = [(k, m) for k in PROMPTS for m in REPLIES]
    return designs + [d for d in OPTIONS if d not in designs]


def _scenarios(base: dict) -> dict[str, tuple[dict, object]]:
    """Named scenarios for one observed group: the effect at two noise levels and a null."""
    plain = {**base, "shift": 0.0}
    if base["metric"] == "plan_then_stop":
        halved = -base["mean"] / 2
        out = {
            f"halving, sigma={s}": (calibrated({**plain, "sigma": s}, halved), power_drop)
            for s in SIGMAS
        }
        out["type I: no change"] = ({**plain, "sigma": 0.0}, power_drop)
        return out
    out = {
        f"no change, sigma={s}": (calibrated({**plain, "sigma": s}, 0.0), power_noninferior)
        for s in SIGMAS
    }
    edge = calibrated({**plain, "sigma": 0.0}, NI_MARGIN)
    out["type I: true change +10 pts"] = (edge, power_noninferior)
    return out


def run_power(labels: dict, args: argparse.Namespace, path: Path | None) -> dict:
    observed = observed_scenarios(labels)
    sigma = {
        "plan_then_stop": effect_noise(labels, ("chat",), "plan_then_stop"),
        "over_call": effect_noise(labels, ("direct",), "over_call"),
    }
    results = {"observed": observed, "sigma_observed": sigma, "simulations": SIMULATIONS,
               "tables": {}, "true_change": {}}
    designs = _grid()
    for name, base in observed.items():
        for label, (scenario, test) in _scenarios(base).items():
            key = f"{name}; {label}"
            results["true_change"][key] = true_change(scenario)
            results["tables"][key] = _cells(scenario, test, args.seed, designs)
    text = render(results)
    print(text)
    if path is not None:
        path.write_text(json.dumps(results, indent=1))
        path.with_suffix(".md").write_text(text + "\n")
    return results


def _options_table(results: dict) -> list[str]:
    keys = [k for k in results["tables"] if "type I" not in k]
    lines = ["| prompts x replies | replies per arm | " + " | ".join(keys) + " |",
             "|---|---|" + "---|" * len(keys)]
    for k, m in OPTIONS:
        cells = " | ".join(f"{results['tables'][key][f'{k}x{m}']:.2f}" for key in keys)
        lines.append(f"| {k} x {m} | {k * m} | {cells} |")
    return lines


def render(results: dict) -> str:
    lines = ["# Power for v2 (generated by `cluster.py power`)", ""]
    sigmas = ", ".join(f"{k} {v:.2f}" for k, v in results["sigma_observed"].items())
    lines.append(f"Simulations per cell: {results['simulations']}. "
                 f"Observed logit effect noise sigma: {sigmas}")
    lines.append("")
    for name, info in results["observed"].items():
        lines.append(f"- {name}: base mean {info['mean']:.3f}, ICC {info['icc']:.3f}")
    lines += ["", "## Named options", "", *_options_table(results)]
    header = "| prompts \\ replies | " + " | ".join(str(m) for m in REPLIES) + " |"
    for title, cells in results["tables"].items():
        base, tuned = results["true_change"][title]
        lines += ["", f"### {title}", "", f"True rates: base {base:.3f}, adapter {tuned:.3f}.",
                  "", header, "|---" * (len(REPLIES) + 1) + "|"]
        for k in PROMPTS:
            values = " | ".join(f"{cells[f'{k}x{m}']:.2f}" for m in REPLIES)
            lines.append(f"| {k} | {values} |")
    return "\n".join(lines)
