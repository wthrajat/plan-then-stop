# v2/stats: notes

Agent A. Critique A: replies to one prompt are not independent. No Tinker calls, so there is no
ledger. Only v1 raw files were read. Nothing in `..` was changed.

## What is here

- `cluster.py`: the CLI. `label` runs v1's `label.label_rows` over the v1 raw JSONL and keeps
  the 0/1 value of every `evaluate.METRICS` metric, per arm, prompt and reply, in
  `labels.json`. It drops corrupt rows, as v1 does. `report` and `power` read only
  `labels.json`. `--mock` runs either on synthetic labels and writes nothing.
- `clustered.py`: the statistics.
  - A two-level bootstrap paired by prompt. The reply level draws Binomial(n, h/n), which is
    exactly the same as resampling 0/1 replies with replacement.
  - A prompts x seeds bootstrap.
  - The ANOVA ICC and design effect.
  - An exact sign test and an exact Wilcoxon signed-rank test (midranks, zeros dropped).
  - Wilson and Newcombe intervals.
- `tables.py`: every comparison, written to `cluster_tables.md` (generated) and
  `cluster_results.json`.
- `power.py`: the v2 sample-size simulation, written to `power_results.md` and `.json`.
- `cluster_report.md`: the write-up, with a summary, the tables, the claims side by side and
  the recommendation.
- `test_cluster.py`: 17 offline tests.

## How to run

```
cd v2/stats
../../../.venv/bin/python cluster.py label      # needs the cached tokenizer; 4 s
../../../.venv/bin/python cluster.py report     # 10,000 draws, seed 20261127; 20 s
../../../.venv/bin/python cluster.py power      # 4,000 simulations per cell; 15 s
../../../.venv/bin/python cluster.py report --mock --draws 500
../../../.venv/bin/python -m unittest test_cluster -v    # 17 pass, 4 s
```

Arms used: `primary-base`, `primary-lora-both-000005` (seed 0), `-both-s1-000005`,
`-both-s2-000005`, `-both-pub-000005` and `-both-final` (seed 0, step 25), plus
`extended-base` and `extended-lora-both-000005`. `eval-base.raw.jsonl` is the stage 0 pilot.
v1 did not pool it into the registered comparison, so it is not used here either.

## Checks done

- With these labels, v1's own `report.difference_interval` reproduces v1's published intervals
  exactly (each `v1 interval` column). So the labels are v1's labels.
- Wilson matches v1's `reuse.wilson_interval`. Wilcoxon matches brute-force enumeration,
  including ties. Single-prompt bootstrap SD matches the binomial formula.
- Null calibration of the power tests is in `power_results.md`. The halving test is
  conservative (0.02-0.03). The non-inferiority t-bound is a little liberal at the margin
  (0.06-0.09).

## Findings in one paragraph

v1 already used a clustered bootstrap for its intervals, and they stand. Its Fisher p-values on
pooled groups do not. Design effects of the difference run 10-13 for plan_then_stop, and every
"held-out" claim rests on the 8 chat prompts where the base model fails. Prompt-level p-values:
0.008 for held-out chat, 0.02 for held-out with tools. Every headline in §12 and §20 holds in
direction. Seed 2 on held-out prompts with tools (Wilcoxon 0.055) and step 25 against step 5 on
held-out chat (p 0.06) are not shown at the prompt level. HF #21 is one prompt, and its numbers
generalise to nothing.

## Recommended v2 sizes (power argument in cluster_report.md §5)

- **Plan-then-stop**: 150 distinct prompts x 8 replies per arm. The floor is 100 x 8.
  - At 100 x 8, a halving is detected with at least 97% power in every scenario. That includes a
    mix where most prompts rarely fail (base mean 11%, ICC 0.40), with 1 logit of prompt-level effect
    noise.
  - Prompts are the lever. 30 prompts never reach 90%. Replies past 8 per prompt add little.
- **Over-calling non-inferiority, +10 points**: 60 or more direct-question prompts x 8 replies.
  Power is 1.00 there. Use the bootstrap upper bound, or a one-sided 0.025 t-bound, because the
  t-bound runs a little liberal.
- Analyse at the prompt level: the paired clustered bootstrap plus Wilcoxon or sign on
  per-prompt differences. Report the number of failing prompts next to every rate.

## Open questions

- How much of v2's eval will be prompts where the base model fails at all? Power depends on
  that count, not on the total. If the set has fewer than about 30 failing prompts, add some.
- The over_call effect noise (sigma 0.57) comes from 3 or 4 prompts. The sensitivity runs use
  sigma 1.
- The percentile cluster bootstrap is a little narrow with few informative prompts (seed 2:
  the CI excludes 0, the rank tests do not reach 0.05). With 100 or more prompts this goes away.
  For small subgroups, prefer the rank tests or a BCa or studentised bootstrap.
- Seeds: four adapters, two of them from the seed-0 recipe, give a rough seed interval. If v2
  wants a seed-level claim, it needs at least 3 independent seeds per arm on the same prompts.
