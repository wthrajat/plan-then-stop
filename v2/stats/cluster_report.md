# v1 at the prompt level: clustered statistics and v2 sample sizes

Source: v1's raw replies in `../../runs/main/` (primary eval: base, seeds 0/1/2 at step 5, seed 0
at step 25, the published adapter; extended eval: base and seed 0), labelled by v1's
`label.label_rows` and counted by v1's `evaluate.METRICS`, unchanged. Re-running v1's own
interval code on these labels gives v1's published intervals to the decimal (for example
held-out chat plan_then_stop, -37.8 to -9.8), so the labels match v1. No Tinker calls.

```
../../../.venv/bin/python cluster.py label     # 4 s, writes labels.json
../../../.venv/bin/python cluster.py report    # 20 s, writes cluster_tables.md, cluster_results.json
../../../.venv/bin/python cluster.py power     # 15 s, writes power_results.md, power_results.json
```

## Summary

- **v1's intervals hold. Its p-values did not.** v1's `report.py` already used a bootstrap
  that resamples prompts, then replies, paired by prompt. With 10,000 draws instead of 2,000 the
  intervals barely move. What v1 got wrong was Fisher's exact p on pooled groups, which treats
  928 replies as 928 independent draws. For plan_then_stop the design effect of the difference is
  about 10 to 13, so 928 replies carry the information of about 70. At the prompt level,
  "p = 3e-23" on held-out prompts becomes a Wilcoxon p of 0.02. It rests on the 8 prompts
  (of 32) where the base model fails at all.
- **The direction of every §12 headline survives.** For seed 0 and the published adapter,
  every held-out chat prompt where the base model failed got better (8 of 8, sign test
  p = 0.008). That is the smallest p 8 prompts can give. Held-out tool calls go up on 8 of 9
  prompts that moved.
- **Some claims weaken.** Seed 2 on held-out prompts with tools: 7 prompts down, 2 up, sign p 0.18
  and Wilcoxon p 0.055, against v1's Fisher p of 1.6e-12. Step 25 against step 5 on held-out chat
  ("training longer is worse", v1 p = 0.008): 5 of 5 prompts go up, but p = 0.06 at the prompt
  level. Pooled over all held-out prompts with tools, the same comparison does pass (7 of 7 up,
  p = 0.016).
- **The HF #21 numbers are about one conversation.** 35% to 2% (seed 0), and a mean of -30.5
  points over four adapters (95% CI over seeds and replies, -36.5 to -24.5), are 320 draws from
  one prompt each. Their intervals cover sampling noise and seed noise only. They say nothing
  about other conversations.
- **The over-calling guard rail holds at the prompt level, barely and thinly.** The upper bound is
  +9.2 points against the +10 margin for seed 0. Across seeds the interval is -7.6 to +5.1. But
  only 3 of the 10 direct questions ever draw a call, so this is a claim about 3 prompts.
- **For v2, the number of prompts that fail matters more than replies per prompt.** The ICC of
  plan_then_stop is 0.30 on held-out chat and 0.40 on the mixed held-out set. Simulated from
  that spread, **100 prompts x 8 replies** (800 per arm) detects a halving with at least 97%
  power in every scenario tried. That includes a mix where most prompts never fail and a
  prompt-to-prompt effect noise of 1 logit. The 10-point over-calling margin is easy: power is 1.00
  from 60 prompts. **I recommend 150 prompts x 8 replies** (1,200 per arm). It costs little more
  and leaves room for subgroups.

## 1. Clustered bootstrap, groups with more than one prompt (base vs seed 0, step 5)

Two-level bootstrap, 10,000 draws, seed 20261127. Each draw resamples prompts with replacement and
uses the same prompt draw for both arms. Replies are then resampled within each prompt. The sign
test and the exact Wilcoxon signed-rank test use the per-prompt rate differences (zeros dropped).
"Prompts (base > 0)" counts the prompts where the base model has at least one hit. "DE of diff" is
the bootstrap variance of the difference over the variance it would have with independent replies.
"Eff. replies" is the per-arm replies divided by that DE.

| group | prompts (base > 0) | metric | base | seed 0 | change, pts | v1 interval | clustered 95% CI | sign -/+ (p) | Wilcoxon p | v1 Fisher p | ICC base | DE of diff | eff. replies |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| held-out chat | 10 (8) | plan_then_stop | 100/400 (25%) | 6/400 (2%) | -23.5 | -37.8 to -9.8 | -37.8 to -10.0 | 8/0 (0.008) | 0.008 | 8e-26 | 0.30 | 10.3 | 39 |
| held-out chat | 10 (7) | strict_stop | 43/400 (11%) | 3/400 (1%) | -10.0 | -18.8 to -3.0 | -19.0 to -3.0 | 7/0 (0.016) | 0.016 | 1.6e-10 | 0.18 | 6.4 | 62 |
| held-out chat | 10 (10) | tool_call | 253/400 (63%) | 347/400 (87%) | +23.5 | +9.5 to +39.8 | +9.3 to +40.0 | 1/8 (0.039) | 0.012 | 1.3e-14 | 0.48 | 7.3 | 55 |
| held-out chat | 10 (6) | full_answer | 38/400 (10%) | 38/400 (10%) | +0.0 | -7.5 to +7.0 | -7.5 to +6.5 | 3/5 (0.73) | 0.60 | 1 | 0.13 | 3.1 | 131 |
| held-out with tools | 32 (8) | plan_then_stop | 100/928 (11%) | 7/928 (1%) | -10.0 | -18.0 to -2.9 | -17.7 to -2.8 | 8/1 (0.039) | 0.020 | 3e-23 | 0.40 | 12.8 | 73 |
| held-out with tools | 32 (32) | tool_call | 781/928 (84%) | 874/928 (94%) | +10.0 | +2.7 to +18.4 | +2.6 to +18.4 | 2/8 (0.11) | 0.016 | 2.8e-12 | 0.60 | 8.1 | 115 |
| held-out with tools | 32 (1) | unfinished | 2/928 | 1/928 | -0.1 | -0.6 to +0.2 | -0.6 to +0.2 | 1/0 (1) | 1 | 1 | 0.02 | 1.3 | 711 |
| held-out with tools | 32 (2) | invalid_tool_call | 2/928 | 0/928 | -0.2 | -0.7 to +0.0 | -0.7 to +0.0 | 2/0 (0.5) | 0.5 | 0.5 | 0.00 | 1.9 | 498 |
| direct questions | 10 (3) | over_call | 35/240 (15%) | 40/240 (17%) | +2.1 | -5.0 to +9.6 | -5.4 to +9.2 | 1/3 (0.62) | 0.62 | 0.62 | 0.61 | 1.2 | 199 |
| quality check | 20 (20) | correct | 159/160 | 160/160 | +0.6 | +0.0 to +2.5 | +0.0 to +2.5 | 0/1 (1) | 1 | 1 | 0.00 | 1.8 | 87 |

The sign column here is "down/up". The generated tables list it as "+/-".

Notes:

- **Held-out with tools is held-out chat.** Its 12 coding and 10 unseen-tool prompts have 0 base
  failures, so they add only zeros to the plan_then_stop comparison. The 32-prompt claim rests on
  the 8 chat prompts that fail.
- **The ICC is large and drops after training.** plan_then_stop ICC on held-out chat is 0.30 in
  the base model and 0.05 in the adapter. The base model fails on about half the prompts
  (38-58%) and hardly at all on the rest (0-5%). The adapter is low everywhere.
- **Pairing helps where prompts differ but the effect does not.** Direct-question over_call has
  ICC 0.61, but the DE of the difference is only 1.2. The same prompts over-call in both arms, so
  their spread cancels.
- Rows for every metric and for seeds 1 and 2, the published adapter, step 25 and the extended
  eval are in `cluster_tables.md`. Per-prompt counts for held-out chat and direct questions are
  there too.

## 2. Single-prompt groups

`hf21 seven messages`, `hf21 single message`, `hf21 with reminder` and `no tools control` are one
prompt each. **The 320 (or 224, or 192) replies in each are draws from one prompt.** The Wilson
interval below covers sampling noise for that prompt only. It tells us nothing about how the
adapter behaves on other conversations, however narrow it is. Fisher's exact test is valid as a
test about this one prompt.

| group | metric | base (Wilson 95%) | seed 0 (Wilson 95%) | change, pts (Newcombe 95%) | Fisher p |
|---|---|---|---|---|---|
| hf21 seven messages | plan_then_stop | 111/320 (35%) [30-40%] | 7/320 (2%) [1-4%] | -32.5 (-38.0 to -27.0) | 1.1e-29 |
| hf21 seven messages | short_no_call | 118/320 (37%) [32-42%] | 29/320 (9%) [6-13%] | -27.8 (-33.9 to -21.5) | 2e-17 |
| hf21 seven messages | full_answer | 172/320 (54%) [48-59%] | 142/320 (44%) [39-50%] | -9.4 (-17.0 to -1.6) | 0.022 |
| hf21 single message | plan_then_stop | 19/224 (8%) [5-13%] | 0/224 (0%) [0-2%] | -8.5 (-12.9 to -5.1) | 2.6e-06 |
| hf21 with reminder | plan_then_stop | 93/320 (29%) [24-34%] | 8/320 (2%) [1-5%] | -26.6 (-31.9 to -21.3) | 2.2e-22 |
| no tools control | plan_then_stop | 0/192 | 0/192 | 0 | 1 |

## 3. Across seeds (seed 0, seed 1, seed 2, published)

"Per-prompt mean change" averages the four adapters on each prompt, minus the base rate on that
prompt. The joint bootstrap resamples prompts, then picks four adapters with replacement, then
resamples replies. The base arm is shared, as it was in v1. With only four adapters, two of them
from the seed-0 recipe, the seed part of this interval is rough.

| group | prompts | metric | base | change per adapter (s0, s1, s2, pub), pts | mean | per-prompt mean change, min to max | prompts x seeds 95% CI | Wilcoxon p |
|---|---|---|---|---|---|---|---|---|
| hf21 seven messages | 1 | plan_then_stop | 34.7% | -32.5, -27.2, -28.7, -33.8 | -30.5 | (one prompt) | -36.5 to -24.5 | one prompt |
| hf21 seven messages | 1 | full_answer | 53.8% | -9.4, -14.4, +8.8, -9.7 | -6.2 | (one prompt) | -16.5 to +4.9 | one prompt |
| hf21 seven messages | 1 | extra_blocks | 0.0% | +0.0, +9.4, +0.3, +0.0 | +2.4 | (one prompt) | +0.0 to +7.1 | one prompt |
| held-out chat | 10 | plan_then_stop | 25.0% | -23.5, -22.8, -19.5, -23.5 | -22.3 | -48.1 to +0.0 | -36.1 to -9.3 | 0.008 |
| held-out chat | 10 | tool_call | 63.2% | +23.5, +17.3, +11.8, +24.8 | +19.3 | -0.6 to +53.8 | +6.8 to +34.1 | 0.008 |
| held-out chat | 10 | full_answer | 9.5% | +0.0, +1.8, +6.8, -0.3 | +2.1 | -10.0 to +15.6 | -4.4 to +8.2 | 0.30 |
| held-out with tools | 32 | plan_then_stop | 10.8% | -10.0, -9.7, -8.1, -10.1 | -9.5 | -48.1 to +4.2 | -16.8 to -2.7 | 0.020 |
| direct questions | 10 | over_call | 14.6% | +2.1, -1.3, -2.9, -1.3 | -0.8 | -15.6 to +14.6 | -7.6 to +5.1 | 0.88 |
| quality check | 20 | correct | 99.4% | +0.6, -1.9, +0.0, +0.6 | -0.2 | -3.1 to +0.0 | -2.3 to +1.9 | 1 |

Per adapter, at the prompt level, on held-out prompts with tools (plan_then_stop):

| adapter | change | clustered 95% CI | sign down/up (p) | Wilcoxon p | v1 Fisher p |
|---|---|---|---|---|---|
| seed 0 | -10.0 | -17.7 to -2.8 | 8/1 (0.039) | 0.020 | 3e-23 |
| seed 1 | -9.7 | -17.2 to -2.7 | 8/1 (0.039) | 0.020 | 8e-21 |
| seed 2 | -8.1 | -14.7 to -2.0 | 7/2 (0.18) | 0.055 | 1.6e-12 |
| published | -10.1 | -17.8 to -3.0 | 8/0 (0.008) | 0.008 | 3.7e-24 |
| seed 0, step 25 | -8.3 | -15.0 to -2.2 | 8/2 (0.11) | 0.045 | 2.2e-13 |

The bootstrap interval and the rank tests disagree for seed 2. With about 8 informative
prompts, a percentile cluster bootstrap is known to run a little narrow. I would trust the rank
tests here.

## 4. How the conclusions change (LAB_NOTEBOOK §12 and §20)

| claim (section) | v1 statistic | clustered statistic | still holds? |
|---|---|---|---|
| plan_then_stop on HF #21 at least halves (§12, criterion 1) | 111/320 to 7/320, Fisher p 1.1e-29 | Same numbers: one prompt, so no clustering is possible. Wilson 1-4%, Newcombe -38.0 to -27.0 | **Yes, for this conversation only.** Nothing here generalises it |
| plan_then_stop on held-out prompts with tools does not rise (§12, criterion 2) | 100/928 to 7/928, Fisher p 3e-23 | -10.0 (-17.7 to -2.8), 8 prompts down / 1 up, sign p 0.039, Wilcoxon 0.020, DE 12.8, about 73 effective replies | **Yes.** The evidence is 8 failing chat prompts, not 928 replies |
| held-out chat 25% to 2% (§12, §17 limit 9) | -23.5 (-37.8 to -9.8), Fisher 8e-26 | -23.5 (-37.8 to -10.0), 8/8 prompts down, p 0.008 | **Yes.** v1 already flagged that this interval was the one to trust |
| stops became calls, held-out (§12.2) | tool_call +10.0 (held-out with tools), Fisher 2.8e-12 | +10.0 (+2.6 to +18.4), Wilcoxon 0.016, sign 8 up / 2 down p 0.11 | **Yes, weaker** |
| drafts fall 9 points on HF #21 (§12.2, §17 limit 1) | -9.4, p 0.022 | One prompt. Across adapters -6.2 (-16.5 to +4.9). Held-out chat +2.1 (-4.4 to +8.2), Wilcoxon 0.30 | **No.** v1 §20 already retracted it. The clustered numbers agree |
| over_call guard rail, at most +10 points (§12.1) | +2.1 (-5.0 to +9.6), Fisher 0.62 | +2.1 (-5.4 to +9.2). Over seeds -0.8 (-7.6 to +5.1). Only 3 of 10 prompts ever over-call | **Yes**, with an upper bound just under the margin for seed 0. It is evidence from 3 prompts |
| unfinished / invalid calls guard rails (§12.1) | 2 to 1, 2 to 0 of 928 | Tiny. Upper bounds +0.2 and +0.0 points. Seed 1 unfinished 2 to 8, +0.6 (+0.0 to +2.4) | **Yes** |
| quality check at most 10 down (§12.1) | 159 to 160 of 160 | +0.6 (+0.0 to +2.5). Over seeds -0.2 (-2.3 to +1.9) | **Yes** |
| about 5% (2-8%) on HF #21 across seeds (§20.2) | per-seed Wilson intervals | Mean change -30.5, seeds x replies CI -36.5 to -24.5 | **Yes, for this conversation.** The interval now includes seed noise |
| held-out with tools 1.5% across seeds (§20.2) | per-seed counts | Mean change -9.5 (-16.8 to -2.7), Wilcoxon 0.020. Seed 2 alone: sign p 0.18, Wilcoxon 0.055 | **Yes on average. Not shown at the prompt level for seed 2 alone** |
| R2 drafts do not replicate (§20.2) | full answers 39-62% vs 54% | HF #21 mean -6.2 (-16.5 to +4.9). Held-out chat +2.1 (-4.4 to +8.2) | **Yes** (no consistent draft change) |
| direct over_call steady across seeds (§20.2) | 11.7-16.7% vs 14.6% | -0.8 (-7.6 to +5.1), Wilcoxon 0.88 | **Yes** |
| seed 1 extra blocks on HF #21, 9% (§20.2) | 30/320 vs 0/320 | One prompt. On held-out prompts with tools, seed 1 is 0 to 6/928, 3 prompts up / 0 down, sign p 0.25 | **Yes for HF #21 only.** No prompt-level evidence elsewhere |
| step 25 no better than step 5; held-out chat 2% to 5% (§20.3) | Fisher p 0.008 | +3.5 (+0.3 to +7.5), 5/5 prompts up, sign and Wilcoxon p 0.062 | **Weakens** on held-out chat. Pooled with tools: +1.7 (+0.2 to +3.6), 7/7 up, p 0.016, so it **holds** there |
| step 25 drafts more (§20.3) | HF #21 44% to 75%, p 3e-15; held-out chat 10% to 17% | HF #21 is one prompt (Newcombe +23.2 to +37.6). Held-out chat +7.7 (+1.0 to +15.5), Wilcoxon 0.062 | **Yes for HF #21. Weakens on held-out** |

Overall: the headline holds. On HF #21 the adapters fix the one conversation, and on held-out chat
every failing prompt improves, in every adapter. Three things get weaker. The p-values on pooled
groups were too small by 9 to 23 orders of magnitude. "Held-out" means 8 prompts. And the side-effect
findings that rest on a few prompts (step 25 against step 5, seed 1's extra blocks off HF #21) are
suggestive, not shown.

## 5. Power for v2

Simulated in `power.py`; full grids in `power_results.md`. Each prompt's base rate is drawn from a
Beta with the observed mean and ICC. The adapter applies one logit shift, calibrated so the
population mean halves (or stays the same, for over-calling). There is optional prompt-level effect
noise, sigma, on the logit scale. The observed sigma is 0.00 for plan_then_stop: v1's effect is a
near-constant odds ratio across prompts. It is 0.57 for over_call, from 3 to 4 informative
prompts. The test is a one-sample t-test on per-prompt differences. 4,000 simulations per cell.

Observed inputs (base arm):

| scenario | base mean | ICC |
|---|---|---|
| plan_then_stop, held-out chat (10 prompts x 40) | 25.0% | 0.30 |
| plan_then_stop, held-out with tools (32, most never fail) | 10.8% | 0.40 |
| plan_then_stop, primed requests at T = 1 (extended, 40 x 4) | 23.1% | 0.06 |
| over_call, direct questions (10 x 24) | 14.6% | 0.61 |
| over_call, new direct questions (extended, 16 x 12) | 21.9% | 0.62 |

Power to detect a **halving** of plan_then_stop (two-sided, alpha 0.05). The **over-calling**
column shows power to establish non-inferiority at +10 points, one-sided alpha 0.05, when the true
change is 0.

| prompts x replies | replies per arm | halving, chat-like, sigma 0 | halving, chat-like, sigma 1 | halving, mixed (most prompts never fail), sigma 0 | halving, mixed, sigma 1 | halving, primed, sigma 1 | over-call NI, sigma 1 (worse of two) |
|---|---|---|---|---|---|---|---|
| 10 x 40 (v1 held-out chat) | 400 | 0.92 | 0.63 | 0.21 | 0.11 | 0.67 | 0.80 |
| 60 x 16 | 960 | 1.00 | 1.00 | 1.00 | 0.94 | 1.00 | 1.00 |
| **100 x 8** | 800 | 1.00 | 1.00 | 0.99 | **0.97** | 1.00 | 1.00 |
| 150 x 4 | 600 | 1.00 | 1.00 | 0.98 | 0.97 | 1.00 | 1.00 |
| 200 x 4 | 800 | 1.00 | 1.00 | 1.00 | 0.99 | 1.00 | 1.00 |
| **150 x 8** | 1,200 | 1.00 | 1.00 | 1.00 | **1.00** | 1.00 | 1.00 |
| 100 x 16 | 1,600 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

From the full grid, for the hardest case (mixed set, sigma 1) at 90% power: 30 prompts are not
enough at any reply count (at most 0.77 at 32 replies). 60 prompts needs 16 replies (0.94). 100
prompts needs 8 (0.97; 4 replies give 0.87). 150 prompts needs 4 (0.97). Past 8 replies per
prompt, more replies buy little. More prompts buy a lot.

Checks on the test itself (null scenarios in `power_results.md`):

- The halving t-test is conservative: false-positive rate 0.02-0.03 at alpha 0.05, because many
  prompts give exact-zero differences.
- The non-inferiority t-bound runs a little liberal when the true change sits exactly on the
  margin: 0.06-0.09 against a nominal 0.05 at 30-100 prompts. Skewed per-prompt differences cause
  this. For the registered v2 over-calling check, use the clustered bootstrap upper bound, or a
  t-bound at one-sided 0.025, and the margin is still met easily (power 1.00 from 60 prompts).

**Recommendation.** Use 150 distinct prompts x 8 replies per arm (1,200 replies per arm). The floor
is 100 x 8.

- At least a third of the prompts should be chat prompts with a clarification tool, where the base
  model fails. Power depends on how many prompts fail, not on how many prompts there are.
- Pre-register the prompt-level paired analysis: the clustered bootstrap CI plus a Wilcoxon or
  sign test on per-prompt differences. Fisher on pooled replies is not valid for these groups.
- Keep HF #21 as a named case study, not as the test of generalisation.
- For a direct-question set used for the over-calling guard rail, 60 or more prompts x 8 replies
  is enough on power. More prompts that actually draw calls make it a claim about more than 3
  prompts.
- If v2 compares adapters across seeds, sample each seed on the same prompts so the comparison
  stays paired.
