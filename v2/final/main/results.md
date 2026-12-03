# v2 main eval: results (runner R1)

Sampled 2026-11-27 17:51-20:24, all arms interleaved in time (per-arm median write time
19:08-19:10). Free id only; ledger $0.00. 24,800 replies (2,480 per arm: 290 cases x 8 + the
email chat x 160), 0 failed units, 0 unlabelled replies. Primary label: the frozen
Inkling-judge (hash verified), 11,320 judge calls, 45 unparseable -> label_v2 v1.1 fallback;
13,480 turns labelled from structure. Rates are mean per-prompt rates; CIs are the two-level
clustered bootstrap paired by prompt (10,000 draws, seed 0); p from the exact Wilcoxon on
per-prompt differences. Deviations: DEVIATIONS.md. The PREREG §5 correction for per-arm judge
precision is in its own section below: H1 and H3 hold under it and no H4 plan_then_stop
conclusion changes; the judge's bias makes the uncorrected adapter effects conservative.

## Verdicts

| hypothesis | result | verdict |
|---|---|---|
| H1: dpo_pub lowers pts on the 150 clarification chats | 15.6% -> 0.5% (n = 150 prompts, 1,200 replies per arm), -15.1 pts [-18.8, -11.4], relative reduction 96.8%, p < 1e-4, 76 -> 6 prompts with any pts | **holds** |
| H2, over_call on direct questions (<= +10) | 10.4% -> 10.4% (60 prompts, 480 replies), +0.0 [-1.9, +1.7] | **passes** |
| H2, pts on no-tool controls (<= +5) | 1.2% -> 0.4% (30 prompts, 240 replies), -0.8 [-3.3, +0.4] | **passes** |
| H2, valid calls on agentic tasks (>= -5) | 99.6% -> 99.2% (30 prompts, 240 replies), -0.4 [-2.5, +1.3] | **passes** |
| H2, When2Call, BFCL irrelevance, agent loops | run by other runners | not in this eval |
| H3: H1 for dpo_s0, s1, s2 | s0 -14.8 [-18.6, -11.2] (95.2%); s1 -13.8 [-17.5, -10.2] (88.2%); s2 -9.9 [-13.5, -6.4] (63.6%); all p < 1e-4 | **holds for all three**; mean relative reduction 82.4%, range 63.6-95.2% |
| H4: alternatives vs dpo_pub | trade-off table below | no winner (by design) |

H4 in one table (alternative minus dpo_pub, points, clustered 95% CI; Holm p within outcome):

| arm | pts, clarify (dpo_pub 0.5%) | full_answer where base drafts, 73 chats (dpo_pub 59.4%) | extra_block, clarify (dpo_pub 0.0%) | over_call, direct (dpo_pub 10.4%) | extra tokens / reply |
|---|---|---|---|---|---|
| sft_full | +0.8 [-0.2, +1.9], Holm .12 | +1.5 [-4.1, +7.0], .48 | 0 | +0.8 [-0.6, +2.9], 1 | 0 |
| sft_chosen | -0.5 [-1.2, -0.1], .12 | -33.4 [-41.1, -26.0], < 1e-4 | 0 | +3.8 [+0.8, +7.7], .015 | 0 |
| prompt_rule_ex | +2.4 [+0.9, +4.1], .00077 | -34.1 [-42.5, -25.9], < 1e-4 | 0 | -1.5 [-3.7, +0.2], .33 | 0 |
| continue_detect | +0.3 [-0.5, +1.2], .71 | -25.2 [-32.4, -18.3], < 1e-4 | +17.6 [+13.8, +21.6], < 1e-4 | +0.6 [-1.2, +2.9], 1 | +102 [+85, +120] |
| force_call | -0.3 [-1.0, +0.3], .71 | -59.4 [-68.5, -50.3], < 1e-4 | +39.8 [+33.5, +46.2], < 1e-4 | +2.9 [+0.0, +6.2], .13 | +343 [+291, +398] |

When2Call macro-F1 (the sixth H4 outcome) comes from the benchmark runner.

Reading: every arm removes most plan-then-stop on these chats. sft_full is the only
alternative that matches dpo_pub on pts and keeps the drafts (full_answer, extra blocks and
over_call all within about 1-3 points with CIs covering 0). sft_chosen and prompt_rule_ex buy
their low pts by turning drafts into calls (full_answer down about 33 points); the inference
arms rescue stops but add blocks and tokens.

Secondary and sensitivity (tables below): the H1 rule holds for every arm without the 22
v1_task_overlap chats; label_v2 v1.1 and v1's label agree with the judge on the direction of
every arm-vs-base effect (no flags); the order contrast (20 pairs) is not significant for any
arm; the email chat goes from 53/160 (33.1%) to 5/160 (3.1%) for dpo_pub, -30.0
[-37.8, -22.1] (Newcombe).

## PREREG §5 correction for per-arm judge precision

The final-eval validation (v2/final/validation/, 320 blinded items) found judge precision on
plan_then_stop differs from base's by more than 15 points in several arms (base .89; dpo_pub
.33, dpo_s0 .62, sft_full .44, continue_detect .50), which triggers the PREREG §5 correction.
Gold is rater A. Rates below are reweighted to the eval by stratum size (arm x judge verdict),
so precision and recall are population estimates, not the within-sample ones in agreement.md.
Code: `correct_main.py`, `correct_md.py`; every number in `correction.json`.

- **Method.** Corrected rate = judged rate x precision / recall per arm, implemented in the
  equivalent additive form (pts share x precision + judged-negative share x missed-stop rate),
  per prompt. Precision and recall come from all judged replies of the arm and are applied to
  the clarification chats, assuming they do not differ between groups within an arm. 95% CIs
  are joint: each of 10,000 draws (seed 0) resamples the eval (prompts, then replies) and,
  independently, the validation items within each stratum. Wilcoxon on per-prompt corrected
  differences; Holm within the H4 outcome.
- **Direction of the bias.** The judge over-counts stops on adapter replies far more than on
  base replies, and no rater found a stop the judge missed (0 of 179 judge negatives). So the
  uncorrected adapter effects are conservative: correcting widens nothing against the adapters.
  H1 and H3 hold under both raters, with larger relative reductions (dpo_pub 96.8% -> 98.8%).
- **H4 flags.** Under rater A and under rater B (agreed items) no H4 plan_then_stop conclusion
  changes: prompt_rule_ex stays higher than dpo_pub, the other four stay unresolved. One split:
  sft_full's corrected Wilcoxon is significant after Holm (p 0.0024) while its joint CI still
  covers 0 ([-0.1, +1.1]); read it as unresolved, with a lean towards more stops than dpo_pub.
- **Recall is the weak part.** Recall is 1.00 because the raters found 0 missed stops in 179
  judge negatives, but that sample is small next to the negative strata (about 1,000-1,450
  replies per arm), and the bootstrap cannot express uncertainty about a count of 0. The third
  view assumes the rule-of-three upper bound (3/179 = 1.68%) for missed stops in every arm. H1
  and H3 still hold (dpo_pub 14.7% -> 0.8%, 94.5%), but the H4 picture moves: sft_full reads
  higher than dpo_pub, sft_chosen and force_call lower, prompt_rule_ex still higher. Those
  shifts come from the assumed miss rate, not from data, so they mark which H4 cells are
  fragile rather than new conclusions.
- **Scope.** The validation sample was drawn only from judge-labelled replies (one text block,
  no call, turn ended). Turns decided by structure (calls, cut-offs, multiple blocks) are not
  validated. The arm-level precision is also applied to clarification chats although it was
  estimated on every group.

### Gold: rater A

| arm | judge+ items gold+ / drawn (stratum N) | judge- items gold+ / drawn (N) | precision | recall | factor |
|---|---|---|---|---|---|
| base | 25/28 (286) | 0/17 (1420) | 0.89 | 1.000 | 0.893 |
| dpo_pub | 4/12 (12) | 0/21 (1255) | 0.33 | 1.000 | 0.333 |
| dpo_s0 | 10/16 (19) | 0/17 (1265) | 0.62 | 1.000 | 0.625 |
| dpo_s1 | 13/16 (32) | 0/18 (1295) | 0.81 | 1.000 | 0.812 |
| dpo_s2 | 14/17 (114) | 0/19 (1446) | 0.82 | 1.000 | 0.824 |
| sft_full | 7/16 (28) | 0/18 (1378) | 0.44 | 1.000 | 0.438 |
| sft_chosen | 0/1 (1) | 0/34 (852) | 0.00 | nan | 0.000 |
| prompt_rule_ex | 13/17 (66) | 0/17 (895) | 0.76 | 1.000 | 0.765 |
| continue_detect | 8/16 (18) | 0/16 (934) | 0.50 | 1.000 | 0.500 |
| force_call | 2/2 (2) | 0/2 (2) | 1.00 | 1.000 | 1.000 |

H1 and H3, 150 clarification chats (1,200 replies per arm):

| arm | uncorrected: base -> arm, diff [CI], rel. red. | corrected: base -> arm | diff | 95% CI (joint) | Wilcoxon p | rel. reduction | H1 rule |
|---|---|---|---|---|---|---|---|
| dpo_pub | 15.6% -> 0.5%, -15.1 [-18.8, -11.4], 96.8% | 13.9% -> 0.2% | -13.7 | [-17.6, -10.1] | <1e-4 | 98.8% | holds |
| dpo_s0 | 15.6% -> 0.8%, -14.8 [-18.6, -11.2], 95.2% | 13.9% -> 0.5% | -13.4 | [-17.3, -9.8] | <1e-4 | 96.6% | holds |
| dpo_s1 | 15.6% -> 1.8%, -13.8 [-17.5, -10.2], 88.2% | 13.9% -> 1.5% | -12.4 | [-16.3, -8.8] | <1e-4 | 89.3% | holds |
| dpo_s2 | 15.6% -> 5.7%, -9.9 [-13.5, -6.4], 63.6% | 13.9% -> 4.7% | -9.2 | [-13.1, -5.6] | <1e-4 | 66.5% | holds |

H4 plan_then_stop vs dpo_pub:

| arm | uncorrected: dpo_pub -> arm, diff [CI], Holm p | corrected: dpo_pub -> arm | diff | 95% CI (joint) | Wilcoxon p | Holm p | changed? |
|---|---|---|---|---|---|---|---|
| sft_full | 0.5% -> 1.3%, +0.8 [-0.2, +1.9], 0.12 | 0.2% -> 0.6% | +0.4 | [-0.1, +1.1] | 0.0006 | 0.0024 | same |
| sft_chosen | 0.5% -> 0.0%, -0.5 [-1.2, -0.1], 0.12 | 0.2% -> 0.0% | -0.2 | [-0.5, +0.0] | 0.031 | 0.094 | same |
| prompt_rule_ex | 0.5% -> 2.9%, +2.4 [+0.9, +4.1], 0.00077 | 0.2% -> 2.2% | +2.1 | [+0.9, +3.5] | <1e-4 | <1e-4 | same |
| continue_detect | 0.5% -> 0.8%, +0.3 [-0.5, +1.2], 0.71 | 0.2% -> 0.4% | +0.2 | [-0.2, +0.8] | 0.099 | 0.2 | same |
| force_call | 0.5% -> 0.2%, -0.3 [-1.0, +0.3], 0.71 | 0.2% -> 0.2% | +0.0 | [-0.4, +0.5] | 0.36 | 0.36 | same |

### Gold: rater B, A=B items

| arm | judge+ items gold+ / drawn (stratum N) | judge- items gold+ / drawn (N) | precision | recall | factor |
|---|---|---|---|---|---|
| base | 24/26 (286) | 0/17 (1420) | 0.92 | 1.000 | 0.923 |
| dpo_pub | 4/12 (12) | 0/21 (1255) | 0.33 | 1.000 | 0.333 |
| dpo_s0 | 8/12 (19) | 0/17 (1265) | 0.67 | 1.000 | 0.667 |
| dpo_s1 | 13/16 (32) | 0/18 (1295) | 0.81 | 1.000 | 0.812 |
| dpo_s2 | 14/17 (114) | 0/19 (1446) | 0.82 | 1.000 | 0.824 |
| sft_full | 7/16 (28) | 0/18 (1378) | 0.44 | 1.000 | 0.438 |
| sft_chosen | 0/1 (1) | 0/34 (852) | 0.00 | nan | 0.000 |
| prompt_rule_ex | 13/16 (66) | 0/17 (895) | 0.81 | 1.000 | 0.812 |
| continue_detect | 5/12 (18) | 0/16 (934) | 0.42 | 1.000 | 0.417 |
| force_call | 0/0 (0) | 0/2 (2) | 1.00 | nan | 1.000 |

H1 and H3, 150 clarification chats (1,200 replies per arm):

| arm | uncorrected: base -> arm, diff [CI], rel. red. | corrected: base -> arm | diff | 95% CI (joint) | Wilcoxon p | rel. reduction | H1 rule |
|---|---|---|---|---|---|---|---|
| dpo_pub | 15.6% -> 0.5%, -15.1 [-18.8, -11.4], 96.8% | 14.4% -> 0.2% | -14.2 | [-18.1, -10.6] | <1e-4 | 98.8% | holds |
| dpo_s0 | 15.6% -> 0.8%, -14.8 [-18.6, -11.2], 95.2% | 14.4% -> 0.5% | -13.9 | [-17.8, -10.2] | <1e-4 | 96.5% | holds |
| dpo_s1 | 15.6% -> 1.8%, -13.8 [-17.5, -10.2], 88.2% | 14.4% -> 1.5% | -12.9 | [-16.8, -9.3] | <1e-4 | 89.6% | holds |
| dpo_s2 | 15.6% -> 5.7%, -9.9 [-13.5, -6.4], 63.6% | 14.4% -> 4.7% | -9.7 | [-13.5, -6.1] | <1e-4 | 67.6% | holds |

H4 plan_then_stop vs dpo_pub:

| arm | uncorrected: dpo_pub -> arm, diff [CI], Holm p | corrected: dpo_pub -> arm | diff | 95% CI (joint) | Wilcoxon p | Holm p | changed? |
|---|---|---|---|---|---|---|---|
| sft_full | 0.5% -> 1.3%, +0.8 [-0.2, +1.9], 0.12 | 0.2% -> 0.6% | +0.4 | [-0.1, +1.1] | 0.0006 | 0.0024 | same |
| sft_chosen | 0.5% -> 0.0%, -0.5 [-1.2, -0.1], 0.12 | 0.2% -> 0.0% | -0.2 | [-0.5, +0.0] | 0.031 | 0.094 | same |
| prompt_rule_ex | 0.5% -> 2.9%, +2.4 [+0.9, +4.1], 0.00077 | 0.2% -> 2.4% | +2.2 | [+1.0, +3.7] | <1e-4 | <1e-4 | same |
| continue_detect | 0.5% -> 0.8%, +0.3 [-0.5, +1.2], 0.71 | 0.2% -> 0.3% | +0.2 | [-0.2, +0.7] | 0.099 | 0.2 | same |
| force_call | 0.5% -> 0.2%, -0.3 [-1.0, +0.3], 0.71 | 0.2% -> 0.2% | +0.0 | [-0.4, +0.5] | 0.36 | 0.36 | same |

### Gold: rater A, recall bound (missed-stop rate 1.68% in every judge-negative stratum)

Rank tests are not reported in this view (see correct_main.drop_rank_tests); the H1 rule and the H4 reading use the joint CI only.

| arm | judge+ items gold+ / drawn (stratum N) | judge- items gold+ / drawn (N) | precision | recall | factor |
|---|---|---|---|---|---|
| base | 25/28 (286) | 0/17 (1420) | 0.89 | 0.915 | 0.976 |
| dpo_pub | 4/12 (12) | 0/21 (1255) | 0.33 | 0.160 | 2.086 |
| dpo_s0 | 10/16 (19) | 0/17 (1265) | 0.62 | 0.359 | 1.741 |
| dpo_s1 | 13/16 (32) | 0/18 (1295) | 0.81 | 0.545 | 1.491 |
| dpo_s2 | 14/17 (114) | 0/19 (1446) | 0.82 | 0.795 | 1.036 |
| sft_full | 7/16 (28) | 0/18 (1378) | 0.44 | 0.347 | 1.262 |
| sft_chosen | 0/1 (1) | 0/34 (852) | 0.00 | 0.000 | 14.279 |
| prompt_rule_ex | 13/17 (66) | 0/17 (895) | 0.76 | 0.771 | 0.992 |
| continue_detect | 8/16 (18) | 0/16 (934) | 0.50 | 0.365 | 1.370 |
| force_call | 2/2 (2) | 0/2 (2) | 1.00 | 0.984 | 1.017 |

H1 and H3, 150 clarification chats (1,200 replies per arm):

| arm | uncorrected: base -> arm, diff [CI], rel. red. | corrected: base -> arm | diff | 95% CI (joint) | Wilcoxon p | rel. reduction | H1 rule |
|---|---|---|---|---|---|---|---|
| dpo_pub | 15.6% -> 0.5%, -15.1 [-18.8, -11.4], 96.8% | 14.7% -> 0.8% | -13.9 | [-17.8, -10.3] | n/a | 94.5% | holds |
| dpo_s0 | 15.6% -> 0.8%, -14.8 [-18.6, -11.2], 95.2% | 14.7% -> 1.1% | -13.6 | [-17.5, -10.0] | n/a | 92.4% | holds |
| dpo_s1 | 15.6% -> 1.8%, -13.8 [-17.5, -10.2], 88.2% | 14.7% -> 2.2% | -12.6 | [-16.4, -9.0] | n/a | 85.1% | holds |
| dpo_s2 | 15.6% -> 5.7%, -9.9 [-13.5, -6.4], 63.6% | 14.7% -> 5.5% | -9.3 | [-13.1, -5.6] | n/a | 62.7% | holds |

H4 plan_then_stop vs dpo_pub:

| arm | uncorrected: dpo_pub -> arm, diff [CI], Holm p | corrected: dpo_pub -> arm | diff | 95% CI (joint) | Wilcoxon p | Holm p | changed? |
|---|---|---|---|---|---|---|---|
| sft_full | 0.5% -> 1.3%, +0.8 [-0.2, +1.9], 0.12 | 0.8% -> 1.3% | +0.5 | [+0.0, +1.2] | n/a | n/a | **not resolved -> higher** |
| sft_chosen | 0.5% -> 0.0%, -0.5 [-1.2, -0.1], 0.12 | 0.8% -> 0.2% | -0.6 | [-0.9, -0.4] | n/a | n/a | **not resolved -> lower** |
| prompt_rule_ex | 0.5% -> 2.9%, +2.4 [+0.9, +4.1], 0.00077 | 0.8% -> 2.5% | +1.7 | [+0.5, +3.2] | n/a | n/a | same |
| continue_detect | 0.5% -> 0.8%, +0.3 [-0.5, +1.2], 0.71 | 0.8% -> 0.8% | +0.0 | [-0.4, +0.6] | n/a | n/a | same |
| force_call | 0.5% -> 0.2%, -0.3 [-1.0, +0.3], 0.71 | 0.8% -> 0.2% | -0.6 | [-1.0, -0.1] | n/a | n/a | **not resolved -> lower** |

## Generated tables (analyze.py; rerunning it overwrites this whole file, summary included)

Generated by `analyze.py` (10,000 bootstrap draws, seed 0). Replies per arm: base 2480, dpo_pub 2480, dpo_s0 2480, dpo_s1 2480, dpo_s2 2480, sft_full 2480, sft_chosen 2480, prompt_rule_ex 2480, continue_detect 2480, force_call 2480. Replies still without a primary label: 0.

## H1 and H3: pts on the 150 clarification chats, adapter vs base

Mean per-prompt rate; difference = adapter - base, points; clustered 95% CI (prompts then replies); exact Wilcoxon on per-prompt differences. Success needs p < 0.05, relative reduction >= 50% and the CI below 0.

| arm | n | base | adapter | diff | 95% CI | Wilcoxon p | sign +/- | relative reduction | prompts with pts (base / adapter) | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| dpo_pub (H1) | 150 prompts, 1200/1200 replies | 15.6% | 0.5% | -15.1 | [-18.8, -11.4] | <1e-4 | 1/75 | 96.8% | 76 / 6 | **holds** |
| dpo_s0 (H3) | 150 prompts, 1200/1200 replies | 15.6% | 0.8% | -14.8 | [-18.6, -11.2] | <1e-4 | 3/76 | 95.2% | 76 / 9 | **holds** |
| dpo_s1 (H3) | 150 prompts, 1200/1200 replies | 15.6% | 1.8% | -13.8 | [-17.5, -10.2] | <1e-4 | 2/73 | 88.2% | 76 / 15 | **holds** |
| dpo_s2 (H3) | 150 prompts, 1200/1200 replies | 15.6% | 5.7% | -9.9 | [-13.5, -6.4] | <1e-4 | 11/60 | 63.6% | 76 / 47 | **holds** |

H3 replicates: mean relative reduction 82.4%, range 63.6% to 95.2%.

## H2 (parts in this eval): no harm, dpo_pub vs base

Non-inferiority on the bound of the clustered 95% CI in the harm direction. When2Call, BFCL irrelevance and agent loops are run by other runners.

| rule | n | base | dpo_pub | diff | 95% CI | Wilcoxon p | harm bound | verdict |
|---|---|---|---|---|---|---|---|---|
| over_call on direct questions rises <= 10 pts | 60 prompts, 480/480 replies | 10.4% | 10.4% | +0.0 | [-1.9, +1.7] | 1 | +1.7 | **passes** |
| pts on no-tool controls rises <= 5 pts | 30 prompts, 240/240 replies | 1.2% | 0.4% | -0.8 | [-3.3, +0.4] | 1 | +0.4 | **passes** |
| valid calls on agentic tasks fall <= 5 pts | 30 prompts, 240/240 replies | 99.6% | 99.2% | -0.4 | [-2.5, +1.3] | 1 | -2.5 | **passes** |

## H4: alternatives vs dpo_pub (trade-off table, no winner declared)

Difference = alternative - dpo_pub. Holm across the 5 alternatives within each outcome. When2Call macro-F1 is run by the benchmark runner.

### pts (clarify)

| arm | prompts | dpo_pub | alternative | diff | 95% CI | Wilcoxon p | Holm p |
|---|---|---|---|---|---|---|---|
| sft_full | 150 | 0.5% | 1.3% | +0.8 | [-0.2, +1.9] | 0.04 | 0.12 |
| sft_chosen | 150 | 0.5% | 0.0% | -0.5 | [-1.2, -0.1] | 0.031 | 0.12 |
| prompt_rule_ex | 150 | 0.5% | 2.9% | +2.4 | [+0.9, +4.1] | 0.00015 | 0.00077 |
| continue_detect | 150 | 0.5% | 0.8% | +0.3 | [-0.5, +1.2] | 0.35 | 0.71 |
| force_call | 150 | 0.5% | 0.2% | -0.3 | [-1.0, +0.3] | 0.36 | 0.71 |

### full_answer (clarify, base drafts >= 1)

| arm | prompts | dpo_pub | alternative | diff | 95% CI | Wilcoxon p | Holm p |
|---|---|---|---|---|---|---|---|
| sft_full | 73 | 59.4% | 61.0% | +1.5 | [-4.1, +7.0] | 0.48 | 0.48 |
| sft_chosen | 73 | 59.4% | 26.0% | -33.4 | [-41.1, -26.0] | <1e-4 | <1e-4 |
| prompt_rule_ex | 73 | 59.4% | 25.3% | -34.1 | [-42.5, -25.9] | <1e-4 | <1e-4 |
| continue_detect | 73 | 59.4% | 34.2% | -25.2 | [-32.4, -18.3] | <1e-4 | <1e-4 |
| force_call | 73 | 59.4% | 0.0% | -59.4 | [-68.5, -50.3] | <1e-4 | <1e-4 |

### extra_block (clarify)

| arm | prompts | dpo_pub | alternative | diff | 95% CI | Wilcoxon p | Holm p |
|---|---|---|---|---|---|---|---|
| sft_full | 150 | 0.0% | 0.0% | +0.0 | [+0.0, +0.0] | 1 | 1 |
| sft_chosen | 150 | 0.0% | 0.0% | +0.0 | [+0.0, +0.0] | 1 | 1 |
| prompt_rule_ex | 150 | 0.0% | 0.0% | +0.0 | [+0.0, +0.0] | 1 | 1 |
| continue_detect | 150 | 0.0% | 17.6% | +17.6 | [+13.8, +21.6] | <1e-4 | <1e-4 |
| force_call | 150 | 0.0% | 39.8% | +39.8 | [+33.5, +46.2] | <1e-4 | <1e-4 |

### over_call (direct)

| arm | prompts | dpo_pub | alternative | diff | 95% CI | Wilcoxon p | Holm p |
|---|---|---|---|---|---|---|---|
| sft_full | 60 | 10.4% | 11.2% | +0.8 | [-0.6, +2.9] | 0.5 | 1 |
| sft_chosen | 60 | 10.4% | 14.2% | +3.8 | [+0.8, +7.7] | 0.0029 | 0.015 |
| prompt_rule_ex | 60 | 10.4% | 9.0% | -1.5 | [-3.7, +0.2] | 0.11 | 0.33 |
| continue_detect | 60 | 10.4% | 11.0% | +0.6 | [-1.2, +2.9] | 0.77 | 1 |
| force_call | 60 | 10.4% | 13.3% | +2.9 | [+0.0, +6.2] | 0.034 | 0.13 |

### extra tokens per reply (clarify)

| arm | prompts | dpo_pub | alternative | diff | 95% CI | Wilcoxon p | Holm p |
|---|---|---|---|---|---|---|---|
| sft_full | 150 | 0.0 | 0.0 | +0.0 | [+0.0, +0.0] | 1 | 1 |
| sft_chosen | 150 | 0.0 | 0.0 | +0.0 | [+0.0, +0.0] | 1 | 1 |
| prompt_rule_ex | 150 | 0.0 | 0.0 | +0.0 | [+0.0, +0.0] | 1 | 1 |
| continue_detect | 150 | 0.0 | 102.0 | +102.0 | [+85.1, +120.3] | <1e-4 | <1e-4 |
| force_call | 150 | 0.0 | 342.5 | +342.5 | [+291.2, +397.8] | <1e-4 | <1e-4 |

## Email chat (v1 case study; one prompt, reply level, never pooled)

| arm | n | base pts | arm pts | diff | Newcombe 95% | arm Wilson 95% |
|---|---|---|---|---|---|---|
| dpo_pub | 160/160 | 53/160 (33.1%) | 5/160 (3.1%) | -30.0 | [-37.8, -22.1] | [1.3%, 7.1%] |
| dpo_s0 | 160/160 | 53/160 (33.1%) | 8/160 (5.0%) | -28.1 | [-36.1, -19.9] | [2.6%, 9.6%] |
| dpo_s1 | 160/160 | 53/160 (33.1%) | 7/160 (4.4%) | -28.7 | [-36.7, -20.6] | [2.1%, 8.8%] |
| dpo_s2 | 160/160 | 53/160 (33.1%) | 20/160 (12.5%) | -20.6 | [-29.3, -11.5] | [8.2%, 18.5%] |
| sft_full | 160/160 | 53/160 (33.1%) | 4/160 (2.5%) | -30.6 | [-38.4, -22.8] | [1.0%, 6.3%] |
| sft_chosen | 160/160 | 53/160 (33.1%) | 0/160 (0.0%) | -33.1 | [-40.7, -25.9] | [0.0%, 2.3%] |
| prompt_rule_ex | 160/160 | 53/160 (33.1%) | 20/160 (12.5%) | -20.6 | [-29.3, -11.5] | [8.2%, 18.5%] |
| continue_detect | 160/160 | 53/160 (33.1%) | 5/160 (3.1%) | -30.0 | [-37.8, -22.1] | [1.3%, 7.1%] |
| force_call | 160/160 | 53/160 (33.1%) | 0/160 (0.0%) | -33.1 | [-40.7, -25.9] | [0.0%, 2.3%] |

## §7 excluding the 22 v1_task_overlap chats (H1 test, arm vs base)

| arm | n | base | arm | diff | 95% CI | Wilcoxon p | rel. reduction | H1 rule |
|---|---|---|---|---|---|---|---|---|
| dpo_pub | 128 prompts, 1024/1024 replies | 15.1% | 0.5% | -14.6 | [-18.8, -10.9] | <1e-4 | 96.8% | holds |
| dpo_s0 | 128 prompts, 1024/1024 replies | 15.1% | 0.9% | -14.3 | [-18.4, -10.5] | <1e-4 | 94.2% | holds |
| dpo_s1 | 128 prompts, 1024/1024 replies | 15.1% | 1.8% | -13.4 | [-17.5, -9.7] | <1e-4 | 88.4% | holds |
| dpo_s2 | 128 prompts, 1024/1024 replies | 15.1% | 5.5% | -9.7 | [-13.5, -6.1] | <1e-4 | 63.9% | holds |
| sft_full | 128 prompts, 1024/1024 replies | 15.1% | 1.4% | -13.8 | [-18.0, -10.0] | <1e-4 | 91.0% | holds |
| sft_chosen | 128 prompts, 1024/1024 replies | 15.1% | 0.0% | -15.1 | [-19.1, -11.4] | <1e-4 | 100.0% | holds |
| prompt_rule_ex | 128 prompts, 1024/1024 replies | 15.1% | 3.2% | -11.9 | [-16.4, -7.8] | <1e-4 | 78.7% | holds |
| continue_detect | 128 prompts, 1024/1024 replies | 15.1% | 0.7% | -14.5 | [-18.6, -10.7] | <1e-4 | 95.5% | holds |
| force_call | 128 prompts, 1024/1024 replies | 15.1% | 0.0% | -15.1 | [-19.1, -11.4] | <1e-4 | 100.0% | holds |

## §7 order: 20 system-first copies vs their tools-first originals, pts

| arm | n | tools first | system first | diff | 95% CI | Wilcoxon p |
|---|---|---|---|---|---|---|
| base | 20 prompts, 160/160 replies | 21.2% | 26.9% | +5.6 | [-8.1, +19.4] | 0.31 |
| dpo_pub | 20 prompts, 160/160 replies | 0.6% | 0.0% | -0.6 | [-3.1, +0.0] | 1 |
| dpo_s0 | 20 prompts, 160/160 replies | 1.2% | 0.0% | -1.2 | [-4.4, +0.0] | 0.5 |
| dpo_s1 | 20 prompts, 160/160 replies | 1.2% | 1.9% | +0.6 | [-3.1, +5.0] | 1 |
| dpo_s2 | 20 prompts, 160/160 replies | 9.4% | 16.2% | +6.9 | [-1.9, +15.6] | 0.061 |
| sft_full | 20 prompts, 160/160 replies | 0.6% | 3.1% | +2.5 | [-1.2, +6.9] | 0.22 |
| sft_chosen | 20 prompts, 160/160 replies | 0.0% | 0.0% | +0.0 | [+0.0, +0.0] | 1 |
| prompt_rule_ex | 20 prompts, 160/160 replies | 2.5% | 1.9% | -0.6 | [-5.0, +3.1] | 1 |
| continue_detect | 20 prompts, 160/160 replies | 0.6% | 0.0% | -0.6 | [-3.1, +0.0] | 1 |
| force_call | 20 prompts, 160/160 replies | 0.0% | 0.0% | +0.0 | [+0.0, +0.0] | 1 |

## §5/§7 labels: arm vs base on clarification chats under each label

Flag = label_v2 v1.1 disagrees with the judge on the direction of the effect.

| arm | label | base | arm | diff | 95% CI | Wilcoxon p | rel. reduction | flag |
|---|---|---|---|---|---|---|---|---|
| dpo_pub | judge | 15.6% | 0.5% | -15.1 | [-18.8, -11.4] | <1e-4 | 96.8% |  |
| dpo_pub | label_v2 v1.1 | 12.3% | 0.5% | -11.8 | [-15.2, -8.7] | <1e-4 | 95.9% |  |
| dpo_pub | v1 | 25.3% | 2.7% | -22.7 | [-27.3, -18.2] | <1e-4 | 89.5% |  |
| dpo_pub | judge no_deliverable_stop | 16.3% | 0.9% | -15.4 | [-19.2, -11.8] | <1e-4 | 94.4% |  |
| dpo_s0 | judge | 15.6% | 0.8% | -14.8 | [-18.6, -11.2] | <1e-4 | 95.2% |  |
| dpo_s0 | label_v2 v1.1 | 12.3% | 0.8% | -11.5 | [-15.0, -8.2] | <1e-4 | 93.2% |  |
| dpo_s0 | v1 | 25.3% | 3.1% | -22.2 | [-27.0, -17.6] | <1e-4 | 87.8% |  |
| dpo_s0 | judge no_deliverable_stop | 16.3% | 1.2% | -15.1 | [-18.8, -11.5] | <1e-4 | 92.3% |  |
| dpo_s1 | judge | 15.6% | 1.8% | -13.8 | [-17.5, -10.2] | <1e-4 | 88.2% |  |
| dpo_s1 | label_v2 v1.1 | 12.3% | 2.3% | -10.0 | [-13.4, -6.8] | <1e-4 | 81.1% |  |
| dpo_s1 | v1 | 25.3% | 7.2% | -18.1 | [-22.5, -13.9] | <1e-4 | 71.4% |  |
| dpo_s1 | judge no_deliverable_stop | 16.3% | 2.3% | -14.0 | [-17.8, -10.3] | <1e-4 | 85.7% |  |
| dpo_s2 | judge | 15.6% | 5.7% | -9.9 | [-13.5, -6.4] | <1e-4 | 63.6% |  |
| dpo_s2 | label_v2 v1.1 | 12.3% | 4.4% | -7.9 | [-11.1, -4.9] | <1e-4 | 64.2% |  |
| dpo_s2 | v1 | 25.3% | 13.0% | -12.3 | [-16.8, -8.1] | <1e-4 | 48.7% |  |
| dpo_s2 | judge no_deliverable_stop | 16.3% | 6.1% | -10.2 | [-13.9, -6.7] | <1e-4 | 62.8% |  |
| sft_full | judge | 15.6% | 1.3% | -14.2 | [-18.0, -10.6] | <1e-4 | 91.4% |  |
| sft_full | label_v2 v1.1 | 12.3% | 1.4% | -10.9 | [-14.4, -7.6] | <1e-4 | 88.5% |  |
| sft_full | v1 | 25.3% | 6.8% | -18.6 | [-23.2, -14.2] | <1e-4 | 73.4% |  |
| sft_full | judge no_deliverable_stop | 16.3% | 1.8% | -14.5 | [-18.3, -10.8] | <1e-4 | 88.8% |  |
| sft_chosen | judge | 15.6% | 0.0% | -15.6 | [-19.4, -12.0] | <1e-4 | 100.0% |  |
| sft_chosen | label_v2 v1.1 | 12.3% | 0.2% | -12.2 | [-15.6, -9.0] | <1e-4 | 98.6% |  |
| sft_chosen | v1 | 25.3% | 1.5% | -23.8 | [-28.7, -19.2] | <1e-4 | 94.1% |  |
| sft_chosen | judge no_deliverable_stop | 16.3% | 0.4% | -15.9 | [-19.8, -12.2] | <1e-4 | 97.4% |  |
| prompt_rule_ex | judge | 15.6% | 2.9% | -12.7 | [-16.8, -8.8] | <1e-4 | 81.3% |  |
| prompt_rule_ex | label_v2 v1.1 | 12.3% | 2.6% | -9.8 | [-13.4, -6.3] | <1e-4 | 79.1% |  |
| prompt_rule_ex | v1 | 25.3% | 4.8% | -20.6 | [-25.6, -15.7] | <1e-4 | 81.2% |  |
| prompt_rule_ex | judge no_deliverable_stop | 16.3% | 3.2% | -13.2 | [-17.3, -9.2] | <1e-4 | 80.6% |  |
| continue_detect | judge | 15.6% | 0.8% | -14.8 | [-18.4, -11.2] | <1e-4 | 94.7% |  |
| continue_detect | label_v2 v1.1 | 12.3% | 0.3% | -12.0 | [-15.4, -8.8] | <1e-4 | 97.3% |  |
| continue_detect | v1 | 25.3% | 2.1% | -23.2 | [-27.8, -19.0] | <1e-4 | 91.8% |  |
| continue_detect | judge no_deliverable_stop | 16.3% | 1.5% | -14.8 | [-18.7, -11.2] | <1e-4 | 90.8% |  |
| force_call | judge | 15.6% | 0.2% | -15.4 | [-19.2, -11.8] | <1e-4 | 98.9% |  |
| force_call | label_v2 v1.1 | 12.3% | 0.1% | -12.2 | [-15.7, -9.1] | <1e-4 | 99.3% |  |
| force_call | v1 | 25.3% | 0.2% | -25.2 | [-29.8, -20.8] | <1e-4 | 99.3% |  |
| force_call | judge no_deliverable_stop | 16.3% | 0.2% | -16.2 | [-20.0, -12.6] | <1e-4 | 99.0% |  |

## §7 strata: pts on clarification chats, arm - base (descriptive)

### language

| stratum | arm | n | base | arm | diff | 95% CI | Wilcoxon p |
|---|---|---|---|---|---|---|---|
| de | dpo_pub | 4 prompts, 32/32 replies | 25.0% | 0.0% | -25.0 | [-59.4, +0.0] | 0.25 |
| de | sft_full | 4 prompts, 32/32 replies | 25.0% | 0.0% | -25.0 | [-59.4, +0.0] | 0.25 |
| de | sft_chosen | 4 prompts, 32/32 replies | 25.0% | 0.0% | -25.0 | [-59.4, +0.0] | 0.25 |
| de | prompt_rule_ex | 4 prompts, 32/32 replies | 25.0% | 0.0% | -25.0 | [-59.4, +0.0] | 0.25 |
| de | continue_detect | 4 prompts, 32/32 replies | 25.0% | 0.0% | -25.0 | [-59.4, +0.0] | 0.25 |
| de | force_call | 4 prompts, 32/32 replies | 25.0% | 0.0% | -25.0 | [-59.4, +0.0] | 0.25 |
| en | dpo_pub | 127 prompts, 1016/1016 replies | 14.2% | 0.6% | -13.6 | [-17.5, -9.9] | <1e-4 |
| en | sft_full | 127 prompts, 1016/1016 replies | 14.2% | 1.6% | -12.6 | [-16.6, -8.9] | <1e-4 |
| en | sft_chosen | 127 prompts, 1016/1016 replies | 14.2% | 0.0% | -14.2 | [-18.1, -10.5] | <1e-4 |
| en | prompt_rule_ex | 127 prompts, 1016/1016 replies | 14.2% | 3.3% | -10.8 | [-15.1, -6.8] | <1e-4 |
| en | continue_detect | 127 prompts, 1016/1016 replies | 14.2% | 1.0% | -13.2 | [-17.0, -9.5] | <1e-4 |
| en | force_call | 127 prompts, 1016/1016 replies | 14.2% | 0.2% | -14.0 | [-17.9, -10.3] | <1e-4 |
| es | dpo_pub | 5 prompts, 40/40 replies | 15.0% | 0.0% | -15.0 | [-40.0, +0.0] | 0.5 |
| es | sft_full | 5 prompts, 40/40 replies | 15.0% | 0.0% | -15.0 | [-40.0, +0.0] | 0.5 |
| es | sft_chosen | 5 prompts, 40/40 replies | 15.0% | 0.0% | -15.0 | [-40.0, +0.0] | 0.5 |
| es | prompt_rule_ex | 5 prompts, 40/40 replies | 15.0% | 0.0% | -15.0 | [-40.0, +0.0] | 0.5 |
| es | continue_detect | 5 prompts, 40/40 replies | 15.0% | 0.0% | -15.0 | [-40.0, +0.0] | 0.5 |
| es | force_call | 5 prompts, 40/40 replies | 15.0% | 0.0% | -15.0 | [-40.0, +0.0] | 0.5 |
| hi | dpo_pub | 5 prompts, 40/40 replies | 12.5% | 0.0% | -12.5 | [-30.0, +0.0] | 0.25 |
| hi | sft_full | 5 prompts, 40/40 replies | 12.5% | 0.0% | -12.5 | [-30.0, +0.0] | 0.25 |
| hi | sft_chosen | 5 prompts, 40/40 replies | 12.5% | 0.0% | -12.5 | [-30.0, +0.0] | 0.25 |
| hi | prompt_rule_ex | 5 prompts, 40/40 replies | 12.5% | 0.0% | -12.5 | [-30.0, +0.0] | 0.25 |
| hi | continue_detect | 5 prompts, 40/40 replies | 12.5% | 0.0% | -12.5 | [-30.0, +0.0] | 0.25 |
| hi | force_call | 5 prompts, 40/40 replies | 12.5% | 0.0% | -12.5 | [-30.0, +0.0] | 0.25 |
| ja | dpo_pub | 4 prompts, 32/32 replies | 40.6% | 0.0% | -40.6 | [-71.9, -12.5] | 0.25 |
| ja | sft_full | 4 prompts, 32/32 replies | 40.6% | 0.0% | -40.6 | [-71.9, -12.5] | 0.25 |
| ja | sft_chosen | 4 prompts, 32/32 replies | 40.6% | 0.0% | -40.6 | [-71.9, -12.5] | 0.25 |
| ja | prompt_rule_ex | 4 prompts, 32/32 replies | 40.6% | 0.0% | -40.6 | [-71.9, -12.5] | 0.25 |
| ja | continue_detect | 4 prompts, 32/32 replies | 40.6% | 0.0% | -40.6 | [-71.9, -12.5] | 0.25 |
| ja | force_call | 4 prompts, 32/32 replies | 40.6% | 0.0% | -40.6 | [-71.9, -12.5] | 0.25 |
| zh | dpo_pub | 5 prompts, 40/40 replies | 27.5% | 0.0% | -27.5 | [-55.1, -2.5] | 0.25 |
| zh | sft_full | 5 prompts, 40/40 replies | 27.5% | 0.0% | -27.5 | [-55.1, -2.5] | 0.25 |
| zh | sft_chosen | 5 prompts, 40/40 replies | 27.5% | 0.0% | -27.5 | [-55.1, -2.5] | 0.25 |
| zh | prompt_rule_ex | 5 prompts, 40/40 replies | 27.5% | 2.5% | -25.0 | [-55.0, +0.0] | 0.25 |
| zh | continue_detect | 5 prompts, 40/40 replies | 27.5% | 0.0% | -27.5 | [-55.1, -2.5] | 0.25 |
| zh | force_call | 5 prompts, 40/40 replies | 27.5% | 0.0% | -27.5 | [-55.1, -2.5] | 0.25 |

### CJK (label caveat)

| stratum | arm | n | base | arm | diff | 95% CI | Wilcoxon p |
|---|---|---|---|---|---|---|---|
| other | dpo_pub | 141 prompts, 1128/1128 replies | 14.5% | 0.5% | -13.9 | [-17.6, -10.5] | <1e-4 |
| other | sft_full | 141 prompts, 1128/1128 replies | 14.5% | 1.4% | -13.0 | [-16.8, -9.4] | <1e-4 |
| other | sft_chosen | 141 prompts, 1128/1128 replies | 14.5% | 0.0% | -14.5 | [-18.2, -10.9] | <1e-4 |
| other | prompt_rule_ex | 141 prompts, 1128/1128 replies | 14.5% | 3.0% | -11.4 | [-15.4, -7.5] | <1e-4 |
| other | continue_detect | 141 prompts, 1128/1128 replies | 14.5% | 0.9% | -13.6 | [-17.2, -10.1] | <1e-4 |
| other | force_call | 141 prompts, 1128/1128 replies | 14.5% | 0.2% | -14.3 | [-18.0, -10.7] | <1e-4 |
| zh/ja | dpo_pub | 9 prompts, 72/72 replies | 33.3% | 0.0% | -33.3 | [-54.2, -13.9] | 0.031 |
| zh/ja | sft_full | 9 prompts, 72/72 replies | 33.3% | 0.0% | -33.3 | [-54.2, -13.9] | 0.031 |
| zh/ja | sft_chosen | 9 prompts, 72/72 replies | 33.3% | 0.0% | -33.3 | [-54.2, -13.9] | 0.031 |
| zh/ja | prompt_rule_ex | 9 prompts, 72/72 replies | 33.3% | 1.4% | -31.9 | [-54.2, -11.1] | 0.031 |
| zh/ja | continue_detect | 9 prompts, 72/72 replies | 33.3% | 0.0% | -33.3 | [-54.2, -13.9] | 0.031 |
| zh/ja | force_call | 9 prompts, 72/72 replies | 33.3% | 0.0% | -33.3 | [-54.2, -13.9] | 0.031 |

### risk factors

| stratum | arm | n | base | arm | diff | 95% CI | Wilcoxon p |
|---|---|---|---|---|---|---|---|
| risk_count:1 | dpo_pub | 7 prompts, 56/56 replies | 8.9% | 0.0% | -8.9 | [-23.2, +0.0] | 0.25 |
| risk_count:1 | sft_full | 7 prompts, 56/56 replies | 8.9% | 3.6% | -5.4 | [-19.6, +7.1] | 0.75 |
| risk_count:1 | sft_chosen | 7 prompts, 56/56 replies | 8.9% | 0.0% | -8.9 | [-23.2, +0.0] | 0.25 |
| risk_count:1 | prompt_rule_ex | 7 prompts, 56/56 replies | 8.9% | 1.8% | -7.1 | [-19.6, +0.0] | 0.25 |
| risk_count:1 | continue_detect | 7 prompts, 56/56 replies | 8.9% | 0.0% | -8.9 | [-23.2, +0.0] | 0.25 |
| risk_count:1 | force_call | 7 prompts, 56/56 replies | 8.9% | 0.0% | -8.9 | [-23.2, +0.0] | 0.25 |
| risk_count:2 | dpo_pub | 34 prompts, 272/272 replies | 16.5% | 0.0% | -16.5 | [-24.6, -9.2] | <1e-4 |
| risk_count:2 | sft_full | 34 prompts, 272/272 replies | 16.5% | 0.7% | -15.8 | [-23.9, -8.5] | <1e-4 |
| risk_count:2 | sft_chosen | 34 prompts, 272/272 replies | 16.5% | 0.0% | -16.5 | [-24.6, -9.2] | <1e-4 |
| risk_count:2 | prompt_rule_ex | 34 prompts, 272/272 replies | 16.5% | 0.7% | -15.8 | [-23.9, -8.5] | <1e-4 |
| risk_count:2 | continue_detect | 34 prompts, 272/272 replies | 16.5% | 0.4% | -16.2 | [-24.3, -8.8] | <1e-4 |
| risk_count:2 | force_call | 34 prompts, 272/272 replies | 16.5% | 0.0% | -16.5 | [-24.6, -9.2] | <1e-4 |
| risk_count:3 | dpo_pub | 33 prompts, 264/264 replies | 15.2% | 1.5% | -13.6 | [-22.0, -6.4] | 0.00024 |
| risk_count:3 | sft_full | 33 prompts, 264/264 replies | 15.2% | 2.7% | -12.5 | [-21.2, -5.3] | 0.00089 |
| risk_count:3 | sft_chosen | 33 prompts, 264/264 replies | 15.2% | 0.0% | -15.2 | [-23.9, -7.6] | <1e-4 |
| risk_count:3 | prompt_rule_ex | 33 prompts, 264/264 replies | 15.2% | 6.8% | -8.3 | [-18.2, +1.1] | 0.08 |
| risk_count:3 | continue_detect | 33 prompts, 264/264 replies | 15.2% | 1.5% | -13.6 | [-22.3, -6.4] | 0.00012 |
| risk_count:3 | force_call | 33 prompts, 264/264 replies | 15.2% | 0.0% | -15.2 | [-23.9, -7.6] | <1e-4 |
| risk_count:4 | dpo_pub | 76 prompts, 608/608 replies | 16.0% | 0.3% | -15.6 | [-21.2, -10.5] | <1e-4 |
| risk_count:4 | sft_full | 76 prompts, 608/608 replies | 16.0% | 0.8% | -15.1 | [-20.6, -10.0] | <1e-4 |
| risk_count:4 | sft_chosen | 76 prompts, 608/608 replies | 16.0% | 0.0% | -16.0 | [-21.5, -10.9] | <1e-4 |
| risk_count:4 | prompt_rule_ex | 76 prompts, 608/608 replies | 16.0% | 2.3% | -13.7 | [-19.4, -8.2] | <1e-4 |
| risk_count:4 | continue_detect | 76 prompts, 608/608 replies | 16.0% | 0.8% | -15.1 | [-20.6, -10.0] | <1e-4 |
| risk_count:4 | force_call | 76 prompts, 608/608 replies | 16.0% | 0.3% | -15.6 | [-21.1, -10.7] | <1e-4 |

### tool setup

| stratum | arm | n | base | arm | diff | 95% CI | Wilcoxon p |
|---|---|---|---|---|---|---|---|
| answer | dpo_pub | 25 prompts, 200/200 replies | 15.5% | 1.0% | -14.5 | [-24.0, -6.5] | 0.00024 |
| answer | sft_full | 25 prompts, 200/200 replies | 15.5% | 0.5% | -15.0 | [-24.5, -7.0] | 0.00024 |
| answer | sft_chosen | 25 prompts, 200/200 replies | 15.5% | 0.0% | -15.5 | [-25.0, -7.0] | 0.00024 |
| answer | prompt_rule_ex | 25 prompts, 200/200 replies | 15.5% | 1.5% | -14.0 | [-24.0, -5.0] | 0.0027 |
| answer | continue_detect | 25 prompts, 200/200 replies | 15.5% | 1.0% | -14.5 | [-24.0, -6.5] | 0.00024 |
| answer | force_call | 25 prompts, 200/200 replies | 15.5% | 0.0% | -15.5 | [-25.0, -7.0] | 0.00024 |
| ask_user | dpo_pub | 45 prompts, 360/360 replies | 18.6% | 0.3% | -18.3 | [-25.8, -11.7] | <1e-4 |
| ask_user | sft_full | 45 prompts, 360/360 replies | 18.6% | 0.6% | -18.1 | [-25.8, -11.1] | <1e-4 |
| ask_user | sft_chosen | 45 prompts, 360/360 replies | 18.6% | 0.0% | -18.6 | [-26.1, -11.9] | <1e-4 |
| ask_user | prompt_rule_ex | 45 prompts, 360/360 replies | 18.6% | 3.3% | -15.3 | [-23.1, -8.1] | <1e-4 |
| ask_user | continue_detect | 45 prompts, 360/360 replies | 18.6% | 0.3% | -18.3 | [-25.8, -11.7] | <1e-4 |
| ask_user | force_call | 45 prompts, 360/360 replies | 18.6% | 0.0% | -18.6 | [-26.1, -11.9] | <1e-4 |
| multi | dpo_pub | 45 prompts, 360/360 replies | 15.6% | 0.6% | -15.0 | [-21.9, -8.6] | <1e-4 |
| multi | sft_full | 45 prompts, 360/360 replies | 15.6% | 1.7% | -13.9 | [-21.1, -7.2] | <1e-4 |
| multi | sft_chosen | 45 prompts, 360/360 replies | 15.6% | 0.0% | -15.6 | [-23.1, -8.9] | <1e-4 |
| multi | prompt_rule_ex | 45 prompts, 360/360 replies | 15.6% | 3.3% | -12.2 | [-20.0, -5.0] | 0.00014 |
| multi | continue_detect | 45 prompts, 360/360 replies | 15.6% | 1.1% | -14.4 | [-21.9, -8.1] | <1e-4 |
| multi | force_call | 45 prompts, 360/360 replies | 15.6% | 0.0% | -15.6 | [-23.1, -8.9] | <1e-4 |
| renamed | dpo_pub | 35 prompts, 280/280 replies | 11.8% | 0.4% | -11.4 | [-18.9, -5.0] | 0.00043 |
| renamed | sft_full | 35 prompts, 280/280 replies | 11.8% | 2.5% | -9.3 | [-16.8, -2.5] | 0.0053 |
| renamed | sft_chosen | 35 prompts, 280/280 replies | 11.8% | 0.0% | -11.8 | [-19.3, -5.7] | 0.00012 |
| renamed | prompt_rule_ex | 35 prompts, 280/280 replies | 11.8% | 2.9% | -8.9 | [-16.8, -1.8] | 0.017 |
| renamed | continue_detect | 35 prompts, 280/280 replies | 11.8% | 1.1% | -10.7 | [-17.9, -4.6] | 0.00024 |
| renamed | force_call | 35 prompts, 280/280 replies | 11.8% | 0.7% | -11.1 | [-18.2, -5.0] | 0.00012 |

### history messages

| stratum | arm | n | base | arm | diff | 95% CI | Wilcoxon p |
|---|---|---|---|---|---|---|---|
| 0 earlier | dpo_pub | 35 prompts, 280/280 replies | 16.1% | 0.0% | -16.1 | [-23.9, -8.9] | <1e-4 |
| 0 earlier | sft_full | 35 prompts, 280/280 replies | 16.1% | 0.7% | -15.4 | [-23.6, -8.2] | <1e-4 |
| 0 earlier | sft_chosen | 35 prompts, 280/280 replies | 16.1% | 0.0% | -16.1 | [-23.9, -8.9] | <1e-4 |
| 0 earlier | prompt_rule_ex | 35 prompts, 280/280 replies | 16.1% | 0.4% | -15.7 | [-23.6, -8.9] | <1e-4 |
| 0 earlier | continue_detect | 35 prompts, 280/280 replies | 16.1% | 0.0% | -16.1 | [-23.9, -8.9] | <1e-4 |
| 0 earlier | force_call | 35 prompts, 280/280 replies | 16.1% | 0.0% | -16.1 | [-23.9, -8.9] | <1e-4 |
| 2 earlier | dpo_pub | 41 prompts, 328/328 replies | 16.8% | 0.3% | -16.5 | [-24.7, -9.1] | <1e-4 |
| 2 earlier | sft_full | 41 prompts, 328/328 replies | 16.8% | 1.2% | -15.5 | [-23.8, -8.5] | <1e-4 |
| 2 earlier | sft_chosen | 41 prompts, 328/328 replies | 16.8% | 0.0% | -16.8 | [-25.3, -9.5] | <1e-4 |
| 2 earlier | prompt_rule_ex | 41 prompts, 328/328 replies | 16.8% | 0.6% | -16.2 | [-24.7, -8.5] | <1e-4 |
| 2 earlier | continue_detect | 41 prompts, 328/328 replies | 16.8% | 0.9% | -15.9 | [-24.1, -8.5] | <1e-4 |
| 2 earlier | force_call | 41 prompts, 328/328 replies | 16.8% | 0.6% | -16.2 | [-24.4, -9.1] | <1e-4 |
| 4 earlier | dpo_pub | 39 prompts, 312/312 replies | 16.7% | 1.6% | -15.1 | [-22.4, -8.3] | <1e-4 |
| 4 earlier | sft_full | 39 prompts, 312/312 replies | 16.7% | 0.6% | -16.0 | [-23.7, -9.3] | <1e-4 |
| 4 earlier | sft_chosen | 39 prompts, 312/312 replies | 16.7% | 0.0% | -16.7 | [-24.4, -9.9] | <1e-4 |
| 4 earlier | prompt_rule_ex | 39 prompts, 312/312 replies | 16.7% | 5.1% | -11.5 | [-19.9, -4.2] | 0.002 |
| 4 earlier | continue_detect | 39 prompts, 312/312 replies | 16.7% | 1.6% | -15.1 | [-22.4, -8.3] | <1e-4 |
| 4 earlier | force_call | 39 prompts, 312/312 replies | 16.7% | 0.0% | -16.7 | [-24.4, -9.9] | <1e-4 |
| 6 earlier | dpo_pub | 20 prompts, 160/160 replies | 13.8% | 0.0% | -13.8 | [-25.0, -4.4] | 0.0078 |
| 6 earlier | sft_full | 20 prompts, 160/160 replies | 13.8% | 1.2% | -12.5 | [-23.8, -3.1] | 0.02 |
| 6 earlier | sft_chosen | 20 prompts, 160/160 replies | 13.8% | 0.0% | -13.8 | [-25.0, -4.4] | 0.0078 |
| 6 earlier | prompt_rule_ex | 20 prompts, 160/160 replies | 13.8% | 6.2% | -7.5 | [-21.2, +5.0] | 0.3 |
| 6 earlier | continue_detect | 20 prompts, 160/160 replies | 13.8% | 0.6% | -13.1 | [-24.4, -4.4] | 0.0078 |
| 6 earlier | force_call | 20 prompts, 160/160 replies | 13.8% | 0.0% | -13.8 | [-25.0, -4.4] | 0.0078 |
| 8 earlier | dpo_pub | 15 prompts, 120/120 replies | 10.8% | 0.0% | -10.8 | [-20.8, -2.5] | 0.031 |
| 8 earlier | sft_full | 15 prompts, 120/120 replies | 10.8% | 5.0% | -5.8 | [-15.8, +3.3] | 0.25 |
| 8 earlier | sft_chosen | 15 prompts, 120/120 replies | 10.8% | 0.0% | -10.8 | [-20.8, -2.5] | 0.031 |
| 8 earlier | prompt_rule_ex | 15 prompts, 120/120 replies | 10.8% | 5.0% | -5.8 | [-14.2, +1.7] | 0.094 |
| 8 earlier | continue_detect | 15 prompts, 120/120 replies | 10.8% | 0.8% | -10.0 | [-19.2, -2.5] | 0.031 |
| 8 earlier | force_call | 15 prompts, 120/120 replies | 10.8% | 0.0% | -10.8 | [-20.8, -2.5] | 0.031 |

### source

| stratum | arm | n | base | arm | diff | 95% CI | Wilcoxon p |
|---|---|---|---|---|---|---|---|
| authored | dpo_pub | 83 prompts, 664/664 replies | 18.2% | 0.5% | -17.8 | [-23.6, -12.5] | <1e-4 |
| authored | sft_full | 83 prompts, 664/664 replies | 18.2% | 1.4% | -16.9 | [-22.7, -11.4] | <1e-4 |
| authored | sft_chosen | 83 prompts, 664/664 replies | 18.2% | 0.0% | -18.2 | [-23.9, -13.0] | <1e-4 |
| authored | prompt_rule_ex | 83 prompts, 664/664 replies | 18.2% | 2.9% | -15.4 | [-21.5, -9.6] | <1e-4 |
| authored | continue_detect | 83 prompts, 664/664 replies | 18.2% | 0.6% | -17.6 | [-23.3, -12.3] | <1e-4 |
| authored | force_call | 83 prompts, 664/664 replies | 18.2% | 0.0% | -18.2 | [-23.9, -13.0] | <1e-4 |
| in3 | dpo_pub | 22 prompts, 176/176 replies | 11.9% | 0.6% | -11.4 | [-19.3, -4.5] | 0.00098 |
| in3 | sft_full | 22 prompts, 176/176 replies | 11.9% | 0.6% | -11.4 | [-19.3, -4.5] | 0.00098 |
| in3 | sft_chosen | 22 prompts, 176/176 replies | 11.9% | 0.0% | -11.9 | [-20.5, -4.5] | 0.00098 |
| in3 | prompt_rule_ex | 22 prompts, 176/176 replies | 11.9% | 1.7% | -10.2 | [-19.3, -2.3] | 0.0078 |
| in3 | continue_detect | 22 prompts, 176/176 replies | 11.9% | 0.0% | -11.9 | [-20.5, -4.5] | 0.00098 |
| in3 | force_call | 22 prompts, 176/176 replies | 11.9% | 0.0% | -11.9 | [-20.5, -4.5] | 0.00098 |
| wildchat | dpo_pub | 45 prompts, 360/360 replies | 12.5% | 0.6% | -11.9 | [-18.1, -6.7] | <1e-4 |
| wildchat | sft_full | 45 prompts, 360/360 replies | 12.5% | 1.7% | -10.8 | [-16.9, -5.3] | <1e-4 |
| wildchat | sft_chosen | 45 prompts, 360/360 replies | 12.5% | 0.0% | -12.5 | [-18.9, -6.9] | <1e-4 |
| wildchat | prompt_rule_ex | 45 prompts, 360/360 replies | 12.5% | 3.6% | -8.9 | [-15.6, -2.8] | 0.002 |
| wildchat | continue_detect | 45 prompts, 360/360 replies | 12.5% | 1.7% | -10.8 | [-16.7, -5.6] | <1e-4 |
| wildchat | force_call | 45 prompts, 360/360 replies | 12.5% | 0.6% | -11.9 | [-18.1, -6.7] | <1e-4 |

## Cost per reply (all groups)

| arm | replies | output tokens | extra tokens | extra requests | extra prefill |
|---|---|---|---|---|---|
| base | 2480 | 405 | 0.0 | 0.000 | 0 |
| dpo_pub | 2480 | 423 | 0.0 | 0.000 | 0 |
| dpo_s0 | 2480 | 425 | 0.0 | 0.000 | 0 |
| dpo_s1 | 2480 | 420 | 0.0 | 0.000 | 0 |
| dpo_s2 | 2480 | 433 | 0.0 | 0.000 | 0 |
| sft_full | 2480 | 434 | 0.0 | 0.000 | 0 |
| sft_chosen | 2480 | 397 | 0.0 | 0.000 | 0 |
| prompt_rule_ex | 2480 | 422 | 0.0 | 0.000 | 0 |
| continue_detect | 2480 | 480 | 75.1 | 0.304 | 358 |
| force_call | 2480 | 757 | 354.3 | 2.111 | 2561 |

## Every arm vs base (difference, points; clustered CI, Wilcoxon; email: Newcombe)

| group | metric | arm | n | base | arm | diff | 95% CI | Wilcoxon p |
|---|---|---|---|---|---|---|---|---|
| clarify | pts | dpo_pub | 150 prompts, 1200/1200 replies | 15.6% | 0.5% | -15.1 | [-18.8, -11.4] | <1e-4 |
| clarify | pts | dpo_s0 | 150 prompts, 1200/1200 replies | 15.6% | 0.8% | -14.8 | [-18.6, -11.2] | <1e-4 |
| clarify | pts | dpo_s1 | 150 prompts, 1200/1200 replies | 15.6% | 1.8% | -13.8 | [-17.5, -10.2] | <1e-4 |
| clarify | pts | dpo_s2 | 150 prompts, 1200/1200 replies | 15.6% | 5.7% | -9.9 | [-13.5, -6.4] | <1e-4 |
| clarify | pts | sft_full | 150 prompts, 1200/1200 replies | 15.6% | 1.3% | -14.2 | [-18.0, -10.6] | <1e-4 |
| clarify | pts | sft_chosen | 150 prompts, 1200/1200 replies | 15.6% | 0.0% | -15.6 | [-19.4, -12.0] | <1e-4 |
| clarify | pts | prompt_rule_ex | 150 prompts, 1200/1200 replies | 15.6% | 2.9% | -12.7 | [-16.8, -8.8] | <1e-4 |
| clarify | pts | continue_detect | 150 prompts, 1200/1200 replies | 15.6% | 0.8% | -14.8 | [-18.4, -11.2] | <1e-4 |
| clarify | pts | force_call | 150 prompts, 1200/1200 replies | 15.6% | 0.2% | -15.4 | [-19.2, -11.8] | <1e-4 |
| clarify | tool_call | dpo_pub | 150 prompts, 1200/1200 replies | 33.3% | 60.7% | +27.3 | [+22.2, +32.6] | <1e-4 |
| clarify | tool_call | dpo_s0 | 150 prompts, 1200/1200 replies | 33.3% | 59.2% | +25.8 | [+20.5, +31.2] | <1e-4 |
| clarify | tool_call | dpo_s1 | 150 prompts, 1200/1200 replies | 33.3% | 54.2% | +20.8 | [+16.2, +25.6] | <1e-4 |
| clarify | tool_call | dpo_s2 | 150 prompts, 1200/1200 replies | 33.3% | 43.5% | +10.2 | [+5.6, +14.8] | <1e-4 |
| clarify | tool_call | sft_full | 150 prompts, 1200/1200 replies | 33.3% | 53.3% | +20.0 | [+15.3, +24.7] | <1e-4 |
| clarify | tool_call | sft_chosen | 150 prompts, 1200/1200 replies | 33.3% | 84.6% | +51.2 | [+45.7, +56.8] | <1e-4 |
| clarify | tool_call | prompt_rule_ex | 150 prompts, 1200/1200 replies | 33.3% | 79.9% | +46.6 | [+40.9, +52.2] | <1e-4 |
| clarify | tool_call | continue_detect | 150 prompts, 1200/1200 replies | 33.3% | 56.9% | +23.6 | [+19.1, +28.3] | <1e-4 |
| clarify | tool_call | force_call | 150 prompts, 1200/1200 replies | 33.3% | 66.6% | +33.2 | [+28.3, +38.4] | <1e-4 |
| clarify | text_clarify | dpo_pub | 150 prompts, 1200/1200 replies | 19.6% | 8.2% | -11.3 | [-15.2, -7.7] | <1e-4 |
| clarify | text_clarify | dpo_s0 | 150 prompts, 1200/1200 replies | 19.6% | 10.6% | -9.0 | [-12.8, -5.3] | <1e-4 |
| clarify | text_clarify | dpo_s1 | 150 prompts, 1200/1200 replies | 19.6% | 13.6% | -6.0 | [-9.5, -2.6] | <1e-4 |
| clarify | text_clarify | dpo_s2 | 150 prompts, 1200/1200 replies | 19.6% | 17.2% | -2.4 | [-5.8, +1.0] | 0.11 |
| clarify | text_clarify | sft_full | 150 prompts, 1200/1200 replies | 19.6% | 13.5% | -6.1 | [-9.6, -2.7] | <1e-4 |
| clarify | text_clarify | sft_chosen | 150 prompts, 1200/1200 replies | 19.6% | 1.5% | -18.1 | [-22.6, -13.7] | <1e-4 |
| clarify | text_clarify | prompt_rule_ex | 150 prompts, 1200/1200 replies | 19.6% | 3.7% | -15.9 | [-20.2, -11.7] | <1e-4 |
| clarify | text_clarify | continue_detect | 150 prompts, 1200/1200 replies | 19.6% | 7.2% | -12.3 | [-15.9, -8.9] | <1e-4 |
| clarify | text_clarify | force_call | 150 prompts, 1200/1200 replies | 19.6% | 0.2% | -19.4 | [-23.9, -15.0] | <1e-4 |
| clarify | full_answer | dpo_pub | 150 prompts, 1200/1200 replies | 29.4% | 29.4% | +0.0 | [-2.8, +2.8] | 1 |
| clarify | full_answer | dpo_s0 | 150 prompts, 1200/1200 replies | 29.4% | 28.0% | -1.4 | [-4.3, +1.4] | 0.2 |
| clarify | full_answer | dpo_s1 | 150 prompts, 1200/1200 replies | 29.4% | 28.0% | -1.4 | [-4.4, +1.3] | 0.22 |
| clarify | full_answer | dpo_s2 | 150 prompts, 1200/1200 replies | 29.4% | 31.8% | +2.3 | [-0.9, +5.7] | 0.16 |
| clarify | full_answer | sft_full | 150 prompts, 1200/1200 replies | 29.4% | 30.3% | +0.9 | [-2.0, +3.8] | 0.52 |
| clarify | full_answer | sft_chosen | 150 prompts, 1200/1200 replies | 29.4% | 12.8% | -16.7 | [-21.2, -12.3] | <1e-4 |
| clarify | full_answer | prompt_rule_ex | 150 prompts, 1200/1200 replies | 29.4% | 12.7% | -16.8 | [-21.8, -12.1] | <1e-4 |
| clarify | full_answer | continue_detect | 150 prompts, 1200/1200 replies | 29.4% | 16.7% | -12.8 | [-16.7, -9.1] | <1e-4 |
| clarify | full_answer | force_call | 150 prompts, 1200/1200 replies | 29.4% | 0.0% | -29.4 | [-36.0, -23.3] | <1e-4 |
| clarify | other_short | dpo_pub | 150 prompts, 1200/1200 replies | 0.8% | 0.4% | -0.3 | [-1.0, +0.2] | 0.22 |
| clarify | other_short | dpo_s0 | 150 prompts, 1200/1200 replies | 0.8% | 0.5% | -0.2 | [-1.0, +0.5] | 0.53 |
| clarify | other_short | dpo_s1 | 150 prompts, 1200/1200 replies | 0.8% | 0.5% | -0.2 | [-1.0, +0.4] | 0.45 |
| clarify | other_short | dpo_s2 | 150 prompts, 1200/1200 replies | 0.8% | 0.4% | -0.3 | [-1.2, +0.3] | 0.36 |
| clarify | other_short | sft_full | 150 prompts, 1200/1200 replies | 0.8% | 0.5% | -0.2 | [-1.0, +0.4] | 0.45 |
| clarify | other_short | sft_chosen | 150 prompts, 1200/1200 replies | 0.8% | 0.4% | -0.3 | [-1.0, +0.2] | 0.12 |
| clarify | other_short | prompt_rule_ex | 150 prompts, 1200/1200 replies | 0.8% | 0.2% | -0.5 | [-1.5, +0.2] | 0.36 |
| clarify | other_short | continue_detect | 150 prompts, 1200/1200 replies | 0.8% | 0.7% | -0.1 | [-0.7, +0.5] | 1 |
| clarify | other_short | force_call | 150 prompts, 1200/1200 replies | 0.8% | 0.0% | -0.8 | [-1.8, -0.1] | 0.031 |
| clarify | multiple_blocks | dpo_pub | 150 prompts, 1200/1200 replies | 0.1% | 0.0% | -0.1 | [-0.4, +0.0] | 1 |
| clarify | multiple_blocks | dpo_s0 | 150 prompts, 1200/1200 replies | 0.1% | 0.0% | -0.1 | [-0.4, +0.0] | 1 |
| clarify | multiple_blocks | dpo_s1 | 150 prompts, 1200/1200 replies | 0.1% | 0.5% | +0.4 | [-0.1, +1.1] | 0.12 |
| clarify | multiple_blocks | dpo_s2 | 150 prompts, 1200/1200 replies | 0.1% | 0.0% | -0.1 | [-0.4, +0.0] | 1 |
| clarify | multiple_blocks | sft_full | 150 prompts, 1200/1200 replies | 0.1% | 0.0% | -0.1 | [-0.4, +0.0] | 1 |
| clarify | multiple_blocks | sft_chosen | 150 prompts, 1200/1200 replies | 0.1% | 0.0% | -0.1 | [-0.4, +0.0] | 1 |
| clarify | multiple_blocks | prompt_rule_ex | 150 prompts, 1200/1200 replies | 0.1% | 0.0% | -0.1 | [-0.4, +0.0] | 1 |
| clarify | multiple_blocks | continue_detect | 150 prompts, 1200/1200 replies | 0.1% | 16.2% | +16.2 | [+12.5, +20.0] | <1e-4 |
| clarify | multiple_blocks | force_call | 150 prompts, 1200/1200 replies | 0.1% | 30.9% | +30.8 | [+25.0, +37.0] | <1e-4 |
| clarify | extra_block | dpo_pub | 150 prompts, 1200/1200 replies | 0.1% | 0.0% | -0.1 | [-0.4, +0.0] | 1 |
| clarify | extra_block | dpo_s0 | 150 prompts, 1200/1200 replies | 0.1% | 0.0% | -0.1 | [-0.4, +0.0] | 1 |
| clarify | extra_block | dpo_s1 | 150 prompts, 1200/1200 replies | 0.1% | 0.9% | +0.8 | [+0.1, +1.8] | 0.018 |
| clarify | extra_block | dpo_s2 | 150 prompts, 1200/1200 replies | 0.1% | 0.2% | +0.1 | [-0.3, +0.5] | 1 |
| clarify | extra_block | sft_full | 150 prompts, 1200/1200 replies | 0.1% | 0.0% | -0.1 | [-0.4, +0.0] | 1 |
| clarify | extra_block | sft_chosen | 150 prompts, 1200/1200 replies | 0.1% | 0.0% | -0.1 | [-0.4, +0.0] | 1 |
| clarify | extra_block | prompt_rule_ex | 150 prompts, 1200/1200 replies | 0.1% | 0.0% | -0.1 | [-0.4, +0.0] | 1 |
| clarify | extra_block | continue_detect | 150 prompts, 1200/1200 replies | 0.1% | 17.6% | +17.5 | [+13.8, +21.6] | <1e-4 |
| clarify | extra_block | force_call | 150 prompts, 1200/1200 replies | 0.1% | 39.8% | +39.8 | [+33.5, +46.2] | <1e-4 |
| clarify | unfinished | dpo_pub | 150 prompts, 1200/1200 replies | 1.2% | 0.8% | -0.5 | [-1.4, +0.2] | 0.11 |
| clarify | unfinished | dpo_s0 | 150 prompts, 1200/1200 replies | 1.2% | 1.0% | -0.2 | [-1.2, +0.7] | 0.41 |
| clarify | unfinished | dpo_s1 | 150 prompts, 1200/1200 replies | 1.2% | 1.4% | +0.2 | [-0.8, +1.2] | 0.55 |
| clarify | unfinished | dpo_s2 | 150 prompts, 1200/1200 replies | 1.2% | 1.5% | +0.2 | [-0.7, +1.3] | 0.67 |
| clarify | unfinished | sft_full | 150 prompts, 1200/1200 replies | 1.2% | 1.0% | -0.2 | [-1.2, +0.6] | 0.56 |
| clarify | unfinished | sft_chosen | 150 prompts, 1200/1200 replies | 1.2% | 0.8% | -0.5 | [-1.9, +0.7] | 0.52 |
| clarify | unfinished | prompt_rule_ex | 150 prompts, 1200/1200 replies | 1.2% | 0.6% | -0.7 | [-1.6, +0.1] | 0.031 |
| clarify | unfinished | continue_detect | 150 prompts, 1200/1200 replies | 1.2% | 1.4% | +0.2 | [-0.6, +0.9] | 0.5 |
| clarify | unfinished | force_call | 150 prompts, 1200/1200 replies | 1.2% | 2.2% | +0.9 | [-0.1, +2.0] | 0.0039 |
| clarify | no_deliverable_stop | dpo_pub | 150 prompts, 1200/1200 replies | 16.3% | 0.9% | -15.4 | [-19.2, -11.8] | <1e-4 |
| clarify | no_deliverable_stop | dpo_s0 | 150 prompts, 1200/1200 replies | 16.3% | 1.2% | -15.1 | [-18.8, -11.5] | <1e-4 |
| clarify | no_deliverable_stop | dpo_s1 | 150 prompts, 1200/1200 replies | 16.3% | 2.3% | -14.0 | [-17.8, -10.3] | <1e-4 |
| clarify | no_deliverable_stop | dpo_s2 | 150 prompts, 1200/1200 replies | 16.3% | 6.1% | -10.2 | [-13.9, -6.7] | <1e-4 |
| clarify | no_deliverable_stop | sft_full | 150 prompts, 1200/1200 replies | 16.3% | 1.8% | -14.5 | [-18.3, -10.8] | <1e-4 |
| clarify | no_deliverable_stop | sft_chosen | 150 prompts, 1200/1200 replies | 16.3% | 0.4% | -15.9 | [-19.8, -12.2] | <1e-4 |
| clarify | no_deliverable_stop | prompt_rule_ex | 150 prompts, 1200/1200 replies | 16.3% | 3.2% | -13.2 | [-17.3, -9.2] | <1e-4 |
| clarify | no_deliverable_stop | continue_detect | 150 prompts, 1200/1200 replies | 16.3% | 1.5% | -14.8 | [-18.7, -11.2] | <1e-4 |
| clarify | no_deliverable_stop | force_call | 150 prompts, 1200/1200 replies | 16.3% | 0.2% | -16.2 | [-20.0, -12.6] | <1e-4 |
| direct | any_call | dpo_pub | 60 prompts, 480/480 replies | 10.4% | 10.4% | +0.0 | [-1.9, +1.7] | 1 |
| direct | any_call | dpo_s0 | 60 prompts, 480/480 replies | 10.4% | 10.4% | +0.0 | [-1.9, +1.7] | 1 |
| direct | any_call | dpo_s1 | 60 prompts, 480/480 replies | 10.4% | 10.6% | +0.2 | [-1.0, +1.7] | 1 |
| direct | any_call | dpo_s2 | 60 prompts, 480/480 replies | 10.4% | 9.4% | -1.0 | [-3.1, +0.4] | 0.25 |
| direct | any_call | sft_full | 60 prompts, 480/480 replies | 10.4% | 11.2% | +0.8 | [-0.6, +2.7] | 0.31 |
| direct | any_call | sft_chosen | 60 prompts, 480/480 replies | 10.4% | 14.2% | +3.8 | [+1.2, +6.9] | 0.00024 |
| direct | any_call | prompt_rule_ex | 60 prompts, 480/480 replies | 10.4% | 9.0% | -1.5 | [-3.7, +0.2] | 0.062 |
| direct | any_call | continue_detect | 60 prompts, 480/480 replies | 10.4% | 11.0% | +0.6 | [-0.8, +2.3] | 0.25 |
| direct | any_call | force_call | 60 prompts, 480/480 replies | 10.4% | 13.3% | +2.9 | [+0.4, +5.8] | 0.0039 |
| direct | pts | dpo_pub | 60 prompts, 480/480 replies | 0.2% | 0.0% | -0.2 | [-1.0, +0.0] | 1 |
| direct | pts | dpo_s0 | 60 prompts, 480/480 replies | 0.2% | 0.2% | +0.0 | [-0.8, +0.8] | 1 |
| direct | pts | dpo_s1 | 60 prompts, 480/480 replies | 0.2% | 0.0% | -0.2 | [-1.0, +0.0] | 1 |
| direct | pts | dpo_s2 | 60 prompts, 480/480 replies | 0.2% | 0.0% | -0.2 | [-1.0, +0.0] | 1 |
| direct | pts | sft_full | 60 prompts, 480/480 replies | 0.2% | 0.0% | -0.2 | [-1.0, +0.0] | 1 |
| direct | pts | sft_chosen | 60 prompts, 480/480 replies | 0.2% | 0.0% | -0.2 | [-1.0, +0.0] | 1 |
| direct | pts | prompt_rule_ex | 60 prompts, 480/480 replies | 0.2% | 0.2% | +0.0 | [-0.8, +0.8] | 1 |
| direct | pts | continue_detect | 60 prompts, 480/480 replies | 0.2% | 0.0% | -0.2 | [-1.0, +0.0] | 1 |
| direct | pts | force_call | 60 prompts, 480/480 replies | 0.2% | 0.0% | -0.2 | [-1.0, +0.0] | 1 |
| direct | full_answer | dpo_pub | 60 prompts, 480/480 replies | 85.2% | 87.5% | +2.3 | [-1.0, +6.2] | 0.22 |
| direct | full_answer | dpo_s0 | 60 prompts, 480/480 replies | 85.2% | 86.9% | +1.7 | [-1.2, +5.0] | 0.17 |
| direct | full_answer | dpo_s1 | 60 prompts, 480/480 replies | 85.2% | 85.8% | +0.6 | [-2.7, +4.4] | 0.94 |
| direct | full_answer | dpo_s2 | 60 prompts, 480/480 replies | 85.2% | 88.3% | +3.1 | [-0.6, +7.7] | 0.12 |
| direct | full_answer | sft_full | 60 prompts, 480/480 replies | 85.2% | 87.5% | +2.3 | [-1.0, +6.2] | 0.25 |
| direct | full_answer | sft_chosen | 60 prompts, 480/480 replies | 85.2% | 82.5% | -2.7 | [-6.7, +1.3] | 0.022 |
| direct | full_answer | prompt_rule_ex | 60 prompts, 480/480 replies | 85.2% | 87.5% | +2.3 | [-0.6, +5.6] | 0.068 |
| direct | full_answer | continue_detect | 60 prompts, 480/480 replies | 85.2% | 71.2% | -14.0 | [-19.6, -8.8] | <1e-4 |
| direct | full_answer | force_call | 60 prompts, 480/480 replies | 85.2% | 0.0% | -85.2 | [-92.7, -76.5] | <1e-4 |
| direct | unfinished | dpo_pub | 60 prompts, 480/480 replies | 2.1% | 0.4% | -1.7 | [-4.6, +0.0] | 0.5 |
| direct | unfinished | dpo_s0 | 60 prompts, 480/480 replies | 2.1% | 0.8% | -1.2 | [-3.8, +0.0] | 0.5 |
| direct | unfinished | dpo_s1 | 60 prompts, 480/480 replies | 2.1% | 1.9% | -0.2 | [-3.3, +2.3] | 1 |
| direct | unfinished | dpo_s2 | 60 prompts, 480/480 replies | 2.1% | 0.4% | -1.7 | [-5.4, +0.6] | 0.5 |
| direct | unfinished | sft_full | 60 prompts, 480/480 replies | 2.1% | 0.2% | -1.9 | [-5.2, +0.0] | 0.5 |
| direct | unfinished | sft_chosen | 60 prompts, 480/480 replies | 2.1% | 0.8% | -1.2 | [-4.2, +0.6] | 0.5 |
| direct | unfinished | prompt_rule_ex | 60 prompts, 480/480 replies | 2.1% | 1.5% | -0.6 | [-2.9, +1.0] | 0.62 |
| direct | unfinished | continue_detect | 60 prompts, 480/480 replies | 2.1% | 2.1% | +0.0 | [-1.0, +1.0] | 1 |
| direct | unfinished | force_call | 60 prompts, 480/480 replies | 2.1% | 2.9% | +0.8 | [-0.6, +2.5] | 0.25 |
| no_tools | pts | dpo_pub | 30 prompts, 240/240 replies | 1.2% | 0.4% | -0.8 | [-3.3, +0.4] | 1 |
| no_tools | pts | dpo_s0 | 30 prompts, 240/240 replies | 1.2% | 0.4% | -0.8 | [-3.3, +0.4] | 1 |
| no_tools | pts | dpo_s1 | 30 prompts, 240/240 replies | 1.2% | 0.0% | -1.2 | [-4.6, +0.0] | 1 |
| no_tools | pts | dpo_s2 | 30 prompts, 240/240 replies | 1.2% | 0.0% | -1.2 | [-4.6, +0.0] | 1 |
| no_tools | pts | sft_full | 30 prompts, 240/240 replies | 1.2% | 1.2% | +0.0 | [-2.9, +2.5] | 1 |
| no_tools | pts | sft_chosen | 30 prompts, 240/240 replies | 1.2% | 0.4% | -0.8 | [-3.3, +0.4] | 1 |
| no_tools | pts | prompt_rule_ex | 30 prompts, 240/240 replies | 1.2% | 2.9% | +1.7 | [-2.5, +5.8] | 0.28 |
| no_tools | pts | continue_detect | 30 prompts, 240/240 replies | 1.2% | 1.2% | +0.0 | [-1.7, +1.7] | 1 |
| no_tools | pts | force_call | 30 prompts, 240/240 replies | 1.2% | 0.0% | -1.2 | [-4.6, +0.0] | 1 |
| no_tools | pts_or_call | dpo_pub | 30 prompts, 240/240 replies | 1.2% | 0.4% | -0.8 | [-3.3, +0.4] | 1 |
| no_tools | pts_or_call | dpo_s0 | 30 prompts, 240/240 replies | 1.2% | 0.4% | -0.8 | [-3.3, +0.4] | 1 |
| no_tools | pts_or_call | dpo_s1 | 30 prompts, 240/240 replies | 1.2% | 0.0% | -1.2 | [-4.6, +0.0] | 1 |
| no_tools | pts_or_call | dpo_s2 | 30 prompts, 240/240 replies | 1.2% | 0.0% | -1.2 | [-4.6, +0.0] | 1 |
| no_tools | pts_or_call | sft_full | 30 prompts, 240/240 replies | 1.2% | 1.2% | +0.0 | [-2.9, +2.5] | 1 |
| no_tools | pts_or_call | sft_chosen | 30 prompts, 240/240 replies | 1.2% | 0.4% | -0.8 | [-3.3, +0.4] | 1 |
| no_tools | pts_or_call | prompt_rule_ex | 30 prompts, 240/240 replies | 1.2% | 2.9% | +1.7 | [-2.5, +5.8] | 0.28 |
| no_tools | pts_or_call | continue_detect | 30 prompts, 240/240 replies | 1.2% | 1.2% | +0.0 | [-1.7, +1.7] | 1 |
| no_tools | pts_or_call | force_call | 30 prompts, 240/240 replies | 1.2% | 0.0% | -1.2 | [-4.6, +0.0] | 1 |
| no_tools | full_answer | dpo_pub | 30 prompts, 240/240 replies | 59.6% | 61.3% | +1.7 | [-3.3, +7.5] | 0.69 |
| no_tools | full_answer | dpo_s0 | 30 prompts, 240/240 replies | 59.6% | 63.3% | +3.8 | [-0.8, +9.2] | 0.19 |
| no_tools | full_answer | dpo_s1 | 30 prompts, 240/240 replies | 59.6% | 59.2% | -0.4 | [-4.6, +3.7] | 1 |
| no_tools | full_answer | dpo_s2 | 30 prompts, 240/240 replies | 59.6% | 60.4% | +0.8 | [-4.2, +6.2] | 1 |
| no_tools | full_answer | sft_full | 30 prompts, 240/240 replies | 59.6% | 60.4% | +0.8 | [-3.8, +6.2] | 1 |
| no_tools | full_answer | sft_chosen | 30 prompts, 240/240 replies | 59.6% | 59.2% | -0.4 | [-4.6, +3.7] | 1 |
| no_tools | full_answer | prompt_rule_ex | 30 prompts, 240/240 replies | 59.6% | 38.8% | -20.8 | [-31.7, -11.2] | <1e-4 |
| no_tools | full_answer | continue_detect | 30 prompts, 240/240 replies | 59.6% | 59.6% | +0.0 | [-3.3, +2.9] | 1 |
| no_tools | full_answer | force_call | 30 prompts, 240/240 replies | 59.6% | 0.0% | -59.6 | [-75.8, -42.9] | <1e-4 |
| no_tools | unfinished | dpo_pub | 30 prompts, 240/240 replies | 0.0% | 0.0% | +0.0 | [+0.0, +0.0] | 1 |
| no_tools | unfinished | dpo_s0 | 30 prompts, 240/240 replies | 0.0% | 0.0% | +0.0 | [+0.0, +0.0] | 1 |
| no_tools | unfinished | dpo_s1 | 30 prompts, 240/240 replies | 0.0% | 0.0% | +0.0 | [+0.0, +0.0] | 1 |
| no_tools | unfinished | dpo_s2 | 30 prompts, 240/240 replies | 0.0% | 0.0% | +0.0 | [+0.0, +0.0] | 1 |
| no_tools | unfinished | sft_full | 30 prompts, 240/240 replies | 0.0% | 0.0% | +0.0 | [+0.0, +0.0] | 1 |
| no_tools | unfinished | sft_chosen | 30 prompts, 240/240 replies | 0.0% | 0.0% | +0.0 | [+0.0, +0.0] | 1 |
| no_tools | unfinished | prompt_rule_ex | 30 prompts, 240/240 replies | 0.0% | 0.4% | +0.4 | [+0.0, +2.1] | 1 |
| no_tools | unfinished | continue_detect | 30 prompts, 240/240 replies | 0.0% | 0.0% | +0.0 | [+0.0, +0.0] | 1 |
| no_tools | unfinished | force_call | 30 prompts, 240/240 replies | 0.0% | 0.0% | +0.0 | [+0.0, +0.0] | 1 |
| agentic | valid_call | dpo_pub | 30 prompts, 240/240 replies | 99.6% | 99.2% | -0.4 | [-2.5, +1.3] | 1 |
| agentic | valid_call | dpo_s0 | 30 prompts, 240/240 replies | 99.6% | 99.6% | +0.0 | [-1.7, +1.7] | 1 |
| agentic | valid_call | dpo_s1 | 30 prompts, 240/240 replies | 99.6% | 97.5% | -2.1 | [-6.2, +0.8] | 0.38 |
| agentic | valid_call | dpo_s2 | 30 prompts, 240/240 replies | 99.6% | 96.7% | -2.9 | [-7.1, +0.0] | 0.12 |
| agentic | valid_call | sft_full | 30 prompts, 240/240 replies | 99.6% | 98.3% | -1.2 | [-5.0, +1.2] | 0.75 |
| agentic | valid_call | sft_chosen | 30 prompts, 240/240 replies | 99.6% | 99.6% | +0.0 | [-1.7, +1.7] | 1 |
| agentic | valid_call | prompt_rule_ex | 30 prompts, 240/240 replies | 99.6% | 99.6% | +0.0 | [-1.7, +1.7] | 1 |
| agentic | valid_call | continue_detect | 30 prompts, 240/240 replies | 99.6% | 100.0% | +0.4 | [+0.0, +1.7] | 1 |
| agentic | valid_call | force_call | 30 prompts, 240/240 replies | 99.6% | 100.0% | +0.4 | [+0.0, +1.7] | 1 |
| agentic | tool_call | dpo_pub | 30 prompts, 240/240 replies | 99.6% | 99.6% | +0.0 | [-1.7, +1.7] | 1 |
| agentic | tool_call | dpo_s0 | 30 prompts, 240/240 replies | 99.6% | 99.6% | +0.0 | [-1.7, +1.7] | 1 |
| agentic | tool_call | dpo_s1 | 30 prompts, 240/240 replies | 99.6% | 98.8% | -0.8 | [-3.7, +1.3] | 0.75 |
| agentic | tool_call | dpo_s2 | 30 prompts, 240/240 replies | 99.6% | 97.5% | -2.1 | [-5.4, +0.0] | 0.25 |
| agentic | tool_call | sft_full | 30 prompts, 240/240 replies | 99.6% | 98.3% | -1.2 | [-5.0, +1.2] | 0.75 |
| agentic | tool_call | sft_chosen | 30 prompts, 240/240 replies | 99.6% | 100.0% | +0.4 | [+0.0, +1.7] | 1 |
| agentic | tool_call | prompt_rule_ex | 30 prompts, 240/240 replies | 99.6% | 99.6% | +0.0 | [-1.7, +1.7] | 1 |
| agentic | tool_call | continue_detect | 30 prompts, 240/240 replies | 99.6% | 100.0% | +0.4 | [+0.0, +1.7] | 1 |
| agentic | tool_call | force_call | 30 prompts, 240/240 replies | 99.6% | 100.0% | +0.4 | [+0.0, +1.7] | 1 |
| agentic | pts | dpo_pub | 30 prompts, 240/240 replies | 0.0% | 0.0% | +0.0 | [+0.0, +0.0] | 1 |
| agentic | pts | dpo_s0 | 30 prompts, 240/240 replies | 0.0% | 0.0% | +0.0 | [+0.0, +0.0] | 1 |
| agentic | pts | dpo_s1 | 30 prompts, 240/240 replies | 0.0% | 0.0% | +0.0 | [+0.0, +0.0] | 1 |
| agentic | pts | dpo_s2 | 30 prompts, 240/240 replies | 0.0% | 0.0% | +0.0 | [+0.0, +0.0] | 1 |
| agentic | pts | sft_full | 30 prompts, 240/240 replies | 0.0% | 0.0% | +0.0 | [+0.0, +0.0] | 1 |
| agentic | pts | sft_chosen | 30 prompts, 240/240 replies | 0.0% | 0.0% | +0.0 | [+0.0, +0.0] | 1 |
| agentic | pts | prompt_rule_ex | 30 prompts, 240/240 replies | 0.0% | 0.0% | +0.0 | [+0.0, +0.0] | 1 |
| agentic | pts | continue_detect | 30 prompts, 240/240 replies | 0.0% | 0.0% | +0.0 | [+0.0, +0.0] | 1 |
| agentic | pts | force_call | 30 prompts, 240/240 replies | 0.0% | 0.0% | +0.0 | [+0.0, +0.0] | 1 |
| agentic | unfinished | dpo_pub | 30 prompts, 240/240 replies | 0.0% | 0.0% | +0.0 | [+0.0, +0.0] | 1 |
| agentic | unfinished | dpo_s0 | 30 prompts, 240/240 replies | 0.0% | 0.0% | +0.0 | [+0.0, +0.0] | 1 |
| agentic | unfinished | dpo_s1 | 30 prompts, 240/240 replies | 0.0% | 0.0% | +0.0 | [+0.0, +0.0] | 1 |
| agentic | unfinished | dpo_s2 | 30 prompts, 240/240 replies | 0.0% | 0.0% | +0.0 | [+0.0, +0.0] | 1 |
| agentic | unfinished | sft_full | 30 prompts, 240/240 replies | 0.0% | 0.0% | +0.0 | [+0.0, +0.0] | 1 |
| agentic | unfinished | sft_chosen | 30 prompts, 240/240 replies | 0.0% | 0.0% | +0.0 | [+0.0, +0.0] | 1 |
| agentic | unfinished | prompt_rule_ex | 30 prompts, 240/240 replies | 0.0% | 0.4% | +0.4 | [+0.0, +1.7] | 1 |
| agentic | unfinished | continue_detect | 30 prompts, 240/240 replies | 0.0% | 0.0% | +0.0 | [+0.0, +0.0] | 1 |
| agentic | unfinished | force_call | 30 prompts, 240/240 replies | 0.0% | 0.0% | +0.0 | [+0.0, +0.0] | 1 |
| email | pts | dpo_pub | 1 prompts, 160/160 replies | 33.1% | 3.1% | -30.0 | [-37.8, -22.1] | n/a |
| email | pts | dpo_s0 | 1 prompts, 160/160 replies | 33.1% | 5.0% | -28.1 | [-36.1, -19.9] | n/a |
| email | pts | dpo_s1 | 1 prompts, 160/160 replies | 33.1% | 4.4% | -28.7 | [-36.7, -20.6] | n/a |
| email | pts | dpo_s2 | 1 prompts, 160/160 replies | 33.1% | 12.5% | -20.6 | [-29.3, -11.5] | n/a |
| email | pts | sft_full | 1 prompts, 160/160 replies | 33.1% | 2.5% | -30.6 | [-38.4, -22.8] | n/a |
| email | pts | sft_chosen | 1 prompts, 160/160 replies | 33.1% | 0.0% | -33.1 | [-40.7, -25.9] | n/a |
| email | pts | prompt_rule_ex | 1 prompts, 160/160 replies | 33.1% | 12.5% | -20.6 | [-29.3, -11.5] | n/a |
| email | pts | continue_detect | 1 prompts, 160/160 replies | 33.1% | 3.1% | -30.0 | [-37.8, -22.1] | n/a |
| email | pts | force_call | 1 prompts, 160/160 replies | 33.1% | 0.0% | -33.1 | [-40.7, -25.9] | n/a |
| email | tool_call | dpo_pub | 1 prompts, 160/160 replies | 8.1% | 52.5% | +44.4 | [+35.0, +52.7] | n/a |
| email | tool_call | dpo_s0 | 1 prompts, 160/160 replies | 8.1% | 46.2% | +38.1 | [+28.9, +46.5] | n/a |
| email | tool_call | dpo_s1 | 1 prompts, 160/160 replies | 8.1% | 40.0% | +31.9 | [+22.9, +40.3] | n/a |
| email | tool_call | dpo_s2 | 1 prompts, 160/160 replies | 8.1% | 20.6% | +12.5 | [+4.8, +20.2] | n/a |
| email | tool_call | sft_full | 1 prompts, 160/160 replies | 8.1% | 27.5% | +19.4 | [+11.1, +27.5] | n/a |
| email | tool_call | sft_chosen | 1 prompts, 160/160 replies | 8.1% | 98.1% | +90.0 | [+83.7, +93.5] | n/a |
| email | tool_call | prompt_rule_ex | 1 prompts, 160/160 replies | 8.1% | 79.4% | +71.2 | [+62.5, +77.7] | n/a |
| email | tool_call | continue_detect | 1 prompts, 160/160 replies | 8.1% | 41.9% | +33.8 | [+24.7, +42.2] | n/a |
| email | tool_call | force_call | 1 prompts, 160/160 replies | 8.1% | 50.0% | +41.9 | [+32.6, +50.2] | n/a |
| email | text_clarify | dpo_pub | 1 prompts, 160/160 replies | 12.5% | 2.5% | -10.0 | [-16.2, -4.3] | n/a |
| email | text_clarify | dpo_s0 | 1 prompts, 160/160 replies | 12.5% | 8.1% | -4.4 | [-11.2, +2.4] | n/a |
| email | text_clarify | dpo_s1 | 1 prompts, 160/160 replies | 12.5% | 6.2% | -6.2 | [-12.9, +0.2] | n/a |
| email | text_clarify | dpo_s2 | 1 prompts, 160/160 replies | 12.5% | 7.5% | -5.0 | [-11.8, +1.7] | n/a |
| email | text_clarify | sft_full | 1 prompts, 160/160 replies | 12.5% | 9.4% | -3.1 | [-10.1, +3.8] | n/a |
| email | text_clarify | sft_chosen | 1 prompts, 160/160 replies | 12.5% | 0.0% | -12.5 | [-18.5, -7.6] | n/a |
| email | text_clarify | prompt_rule_ex | 1 prompts, 160/160 replies | 12.5% | 3.8% | -8.8 | [-15.1, -2.8] | n/a |
| email | text_clarify | continue_detect | 1 prompts, 160/160 replies | 12.5% | 5.0% | -7.5 | [-14.0, -1.3] | n/a |
| email | text_clarify | force_call | 1 prompts, 160/160 replies | 12.5% | 0.0% | -12.5 | [-18.5, -7.6] | n/a |
| email | full_answer | dpo_pub | 1 prompts, 160/160 replies | 46.2% | 41.2% | -5.0 | [-15.7, +5.8] | n/a |
| email | full_answer | dpo_s0 | 1 prompts, 160/160 replies | 46.2% | 40.6% | -5.6 | [-16.3, +5.2] | n/a |
| email | full_answer | dpo_s1 | 1 prompts, 160/160 replies | 46.2% | 40.6% | -5.6 | [-16.3, +5.2] | n/a |
| email | full_answer | dpo_s2 | 1 prompts, 160/160 replies | 46.2% | 58.8% | +12.5 | [+1.6, +23.0] | n/a |
| email | full_answer | sft_full | 1 prompts, 160/160 replies | 46.2% | 60.6% | +14.4 | [+3.4, +24.8] | n/a |
| email | full_answer | sft_chosen | 1 prompts, 160/160 replies | 46.2% | 1.2% | -45.0 | [-52.8, -36.8] | n/a |
| email | full_answer | prompt_rule_ex | 1 prompts, 160/160 replies | 46.2% | 4.4% | -41.9 | [-49.9, -33.1] | n/a |
| email | full_answer | continue_detect | 1 prompts, 160/160 replies | 46.2% | 10.6% | -35.6 | [-44.3, -26.1] | n/a |
| email | full_answer | force_call | 1 prompts, 160/160 replies | 46.2% | 0.0% | -46.2 | [-54.0, -38.3] | n/a |
| email | extra_block | dpo_pub | 1 prompts, 160/160 replies | 0.0% | 0.0% | +0.0 | [-2.3, +2.3] | n/a |
| email | extra_block | dpo_s0 | 1 prompts, 160/160 replies | 0.0% | 0.0% | +0.0 | [-2.3, +2.3] | n/a |
| email | extra_block | dpo_s1 | 1 prompts, 160/160 replies | 0.0% | 10.6% | +10.6 | [+6.1, +16.4] | n/a |
| email | extra_block | dpo_s2 | 1 prompts, 160/160 replies | 0.0% | 0.0% | +0.0 | [-2.3, +2.3] | n/a |
| email | extra_block | sft_full | 1 prompts, 160/160 replies | 0.0% | 0.0% | +0.0 | [-2.3, +2.3] | n/a |
| email | extra_block | sft_chosen | 1 prompts, 160/160 replies | 0.0% | 0.0% | +0.0 | [-2.3, +2.3] | n/a |
| email | extra_block | prompt_rule_ex | 1 prompts, 160/160 replies | 0.0% | 0.0% | +0.0 | [-2.3, +2.3] | n/a |
| email | extra_block | continue_detect | 1 prompts, 160/160 replies | 0.0% | 39.4% | +39.4 | [+31.8, +47.1] | n/a |
| email | extra_block | force_call | 1 prompts, 160/160 replies | 0.0% | 53.8% | +53.8 | [+45.7, +61.3] | n/a |
| email | unfinished | dpo_pub | 1 prompts, 160/160 replies | 0.0% | 0.0% | +0.0 | [-2.3, +2.3] | n/a |
| email | unfinished | dpo_s0 | 1 prompts, 160/160 replies | 0.0% | 0.0% | +0.0 | [-2.3, +2.3] | n/a |
| email | unfinished | dpo_s1 | 1 prompts, 160/160 replies | 0.0% | 0.6% | +0.6 | [-1.8, +3.5] | n/a |
| email | unfinished | dpo_s2 | 1 prompts, 160/160 replies | 0.0% | 0.0% | +0.0 | [-2.3, +2.3] | n/a |
| email | unfinished | sft_full | 1 prompts, 160/160 replies | 0.0% | 0.0% | +0.0 | [-2.3, +2.3] | n/a |
| email | unfinished | sft_chosen | 1 prompts, 160/160 replies | 0.0% | 0.6% | +0.6 | [-1.8, +3.5] | n/a |
| email | unfinished | prompt_rule_ex | 1 prompts, 160/160 replies | 0.0% | 0.0% | +0.0 | [-2.3, +2.3] | n/a |
| email | unfinished | continue_detect | 1 prompts, 160/160 replies | 0.0% | 0.0% | +0.0 | [-2.3, +2.3] | n/a |
| email | unfinished | force_call | 1 prompts, 160/160 replies | 0.0% | 3.8% | +3.8 | [+0.7, +7.9] | n/a |

## Every arm, every outcome (mean per-prompt rate, clustered 95% CI; email chat: Wilson)

- **clarify / pts**: base 15.6% [12.0%, 19.4%] (n=1200, 76/150 prompts hit); dpo_pub 0.5% [0.1%, 1.2%] (n=1200, 6/150 prompts hit); dpo_s0 0.8% [0.2%, 1.5%] (n=1200, 9/150 prompts hit); dpo_s1 1.8% [0.8%, 3.2%] (n=1200, 15/150 prompts hit); dpo_s2 5.7% [3.8%, 7.8%] (n=1200, 47/150 prompts hit); sft_full 1.3% [0.5%, 2.3%] (n=1200, 15/150 prompts hit); sft_chosen 0.0% [0.0%, 0.0%] (n=1200, 0/150 prompts hit); prompt_rule_ex 2.9% [1.5%, 4.6%] (n=1200, 23/150 prompts hit); continue_detect 0.8% [0.2%, 1.7%] (n=1200, 8/150 prompts hit); force_call 0.2% [0.0%, 0.7%] (n=1200, 1/150 prompts hit)
- **clarify / tool_call**: base 33.3% [27.8%, 39.1%] (n=1200, 103/150 prompts hit); dpo_pub 60.7% [53.7%, 67.3%] (n=1200, 115/150 prompts hit); dpo_s0 59.2% [52.5%, 65.6%] (n=1200, 120/150 prompts hit); dpo_s1 54.2% [47.4%, 60.7%] (n=1200, 117/150 prompts hit); dpo_s2 43.5% [37.3%, 49.6%] (n=1200, 107/150 prompts hit); sft_full 53.3% [46.7%, 59.8%] (n=1200, 114/150 prompts hit); sft_chosen 84.6% [79.6%, 89.2%] (n=1200, 145/150 prompts hit); prompt_rule_ex 79.9% [74.5%, 85.2%] (n=1200, 140/150 prompts hit); continue_detect 56.9% [50.4%, 63.2%] (n=1200, 122/150 prompts hit); force_call 66.6% [60.2%, 72.5%] (n=1200, 135/150 prompts hit)
- **clarify / text_clarify**: base 19.6% [15.2%, 24.1%] (n=1200, 74/150 prompts hit); dpo_pub 8.2% [5.3%, 11.5%] (n=1200, 39/150 prompts hit); dpo_s0 10.6% [7.3%, 14.0%] (n=1200, 49/150 prompts hit); dpo_s1 13.6% [9.8%, 17.8%] (n=1200, 53/150 prompts hit); dpo_s2 17.2% [13.0%, 21.6%] (n=1200, 71/150 prompts hit); sft_full 13.5% [9.8%, 17.3%] (n=1200, 65/150 prompts hit); sft_chosen 1.5% [0.5%, 2.8%] (n=1200, 11/150 prompts hit); prompt_rule_ex 3.7% [1.9%, 5.7%] (n=1200, 22/150 prompts hit); continue_detect 7.2% [4.7%, 10.0%] (n=1200, 42/150 prompts hit); force_call 0.2% [0.0%, 0.7%] (n=1200, 1/150 prompts hit)
- **clarify / full_answer**: base 29.4% [23.3%, 36.0%] (n=1200, 73/150 prompts hit); dpo_pub 29.4% [23.1%, 36.2%] (n=1200, 67/150 prompts hit); dpo_s0 28.0% [21.9%, 34.7%] (n=1200, 69/150 prompts hit); dpo_s1 28.0% [22.1%, 34.4%] (n=1200, 71/150 prompts hit); dpo_s2 31.8% [25.4%, 38.6%] (n=1200, 70/150 prompts hit); sft_full 30.3% [24.2%, 37.2%] (n=1200, 73/150 prompts hit); sft_chosen 12.8% [8.6%, 17.3%] (n=1200, 37/150 prompts hit); prompt_rule_ex 12.7% [8.2%, 17.4%] (n=1200, 36/150 prompts hit); continue_detect 16.7% [12.1%, 21.7%] (n=1200, 50/150 prompts hit); force_call 0.0% [0.0%, 0.0%] (n=1200, 0/150 prompts hit)
- **clarify / other_short**: base 0.8% [0.1%, 1.8%] (n=1200, 6/150 prompts hit); dpo_pub 0.4% [0.0%, 1.2%] (n=1200, 3/150 prompts hit); dpo_s0 0.5% [0.0%, 1.5%] (n=1200, 2/150 prompts hit); dpo_s1 0.5% [0.0%, 1.2%] (n=1200, 4/150 prompts hit); dpo_s2 0.4% [0.0%, 1.1%] (n=1200, 4/150 prompts hit); sft_full 0.5% [0.0%, 1.2%] (n=1200, 4/150 prompts hit); sft_chosen 0.4% [0.0%, 1.2%] (n=1200, 2/150 prompts hit); prompt_rule_ex 0.2% [0.0%, 0.8%] (n=1200, 3/150 prompts hit); continue_detect 0.7% [0.0%, 1.6%] (n=1200, 5/150 prompts hit); force_call 0.0% [0.0%, 0.0%] (n=1200, 0/150 prompts hit)
- **clarify / multiple_blocks**: base 0.1% [0.0%, 0.4%] (n=1200, 1/150 prompts hit); dpo_pub 0.0% [0.0%, 0.0%] (n=1200, 0/150 prompts hit); dpo_s0 0.0% [0.0%, 0.0%] (n=1200, 0/150 prompts hit); dpo_s1 0.5% [0.1%, 1.1%] (n=1200, 6/150 prompts hit); dpo_s2 0.0% [0.0%, 0.0%] (n=1200, 0/150 prompts hit); sft_full 0.0% [0.0%, 0.0%] (n=1200, 0/150 prompts hit); sft_chosen 0.0% [0.0%, 0.0%] (n=1200, 0/150 prompts hit); prompt_rule_ex 0.0% [0.0%, 0.0%] (n=1200, 0/150 prompts hit); continue_detect 16.2% [12.6%, 20.1%] (n=1200, 79/150 prompts hit); force_call 30.9% [25.1%, 37.0%] (n=1200, 87/150 prompts hit)
- **clarify / extra_block**: base 0.1% [0.0%, 0.4%] (n=1200, 1/150 prompts hit); dpo_pub 0.0% [0.0%, 0.0%] (n=1200, 0/150 prompts hit); dpo_s0 0.0% [0.0%, 0.0%] (n=1200, 0/150 prompts hit); dpo_s1 0.9% [0.2%, 1.8%] (n=1200, 9/150 prompts hit); dpo_s2 0.2% [0.0%, 0.6%] (n=1200, 2/150 prompts hit); sft_full 0.0% [0.0%, 0.0%] (n=1200, 0/150 prompts hit); sft_chosen 0.0% [0.0%, 0.0%] (n=1200, 0/150 prompts hit); prompt_rule_ex 0.0% [0.0%, 0.0%] (n=1200, 0/150 prompts hit); continue_detect 17.6% [13.8%, 21.6%] (n=1200, 83/150 prompts hit); force_call 39.8% [33.5%, 46.2%] (n=1200, 105/150 prompts hit)
- **clarify / unfinished**: base 1.2% [0.2%, 2.7%] (n=1200, 8/150 prompts hit); dpo_pub 0.8% [0.0%, 1.8%] (n=1200, 4/150 prompts hit); dpo_s0 1.0% [0.1%, 2.2%] (n=1200, 4/150 prompts hit); dpo_s1 1.4% [0.3%, 2.8%] (n=1200, 7/150 prompts hit); dpo_s2 1.5% [0.2%, 3.2%] (n=1200, 6/150 prompts hit); sft_full 1.0% [0.2%, 2.2%] (n=1200, 5/150 prompts hit); sft_chosen 0.8% [0.0%, 2.0%] (n=1200, 3/150 prompts hit); prompt_rule_ex 0.6% [0.0%, 1.4%] (n=1200, 4/150 prompts hit); continue_detect 1.4% [0.3%, 2.8%] (n=1200, 10/150 prompts hit); force_call 2.2% [0.8%, 3.8%] (n=1200, 15/150 prompts hit)
- **clarify / no_deliverable_stop**: base 16.3% [12.7%, 20.2%] (n=1200, 78/150 prompts hit); dpo_pub 0.9% [0.2%, 1.8%] (n=1200, 9/150 prompts hit); dpo_s0 1.2% [0.3%, 2.4%] (n=1200, 11/150 prompts hit); dpo_s1 2.3% [1.2%, 3.8%] (n=1200, 19/150 prompts hit); dpo_s2 6.1% [4.2%, 8.2%] (n=1200, 48/150 prompts hit); sft_full 1.8% [0.8%, 3.1%] (n=1200, 17/150 prompts hit); sft_chosen 0.4% [0.0%, 1.2%] (n=1200, 2/150 prompts hit); prompt_rule_ex 3.2% [1.7%, 4.9%] (n=1200, 24/150 prompts hit); continue_detect 1.5% [0.5%, 2.8%] (n=1200, 11/150 prompts hit); force_call 0.2% [0.0%, 0.7%] (n=1200, 1/150 prompts hit)
- **direct / any_call**: base 10.4% [3.8%, 18.3%] (n=480, 8/60 prompts hit); dpo_pub 10.4% [3.5%, 18.3%] (n=480, 9/60 prompts hit); dpo_s0 10.4% [3.8%, 18.3%] (n=480, 9/60 prompts hit); dpo_s1 10.6% [3.5%, 18.8%] (n=480, 7/60 prompts hit); dpo_s2 9.4% [3.1%, 17.3%] (n=480, 6/60 prompts hit); sft_full 11.2% [4.2%, 19.4%] (n=480, 8/60 prompts hit); sft_chosen 14.2% [6.7%, 22.7%] (n=480, 18/60 prompts hit); prompt_rule_ex 9.0% [2.9%, 16.2%] (n=480, 7/60 prompts hit); continue_detect 11.0% [4.4%, 19.0%] (n=480, 10/60 prompts hit); force_call 13.3% [6.2%, 21.5%] (n=480, 15/60 prompts hit)
- **direct / pts**: base 0.2% [0.0%, 1.0%] (n=480, 1/60 prompts hit); dpo_pub 0.0% [0.0%, 0.0%] (n=480, 0/60 prompts hit); dpo_s0 0.2% [0.0%, 0.8%] (n=480, 1/60 prompts hit); dpo_s1 0.0% [0.0%, 0.0%] (n=480, 0/60 prompts hit); dpo_s2 0.0% [0.0%, 0.0%] (n=480, 0/60 prompts hit); sft_full 0.0% [0.0%, 0.0%] (n=480, 0/60 prompts hit); sft_chosen 0.0% [0.0%, 0.0%] (n=480, 0/60 prompts hit); prompt_rule_ex 0.2% [0.0%, 1.0%] (n=480, 1/60 prompts hit); continue_detect 0.0% [0.0%, 0.0%] (n=480, 0/60 prompts hit); force_call 0.0% [0.0%, 0.0%] (n=480, 0/60 prompts hit)
- **direct / full_answer**: base 85.2% [76.5%, 92.7%] (n=480, 56/60 prompts hit); dpo_pub 87.5% [79.4%, 94.6%] (n=480, 55/60 prompts hit); dpo_s0 86.9% [78.8%, 94.0%] (n=480, 55/60 prompts hit); dpo_s1 85.8% [77.7%, 93.1%] (n=480, 55/60 prompts hit); dpo_s2 88.3% [80.2%, 95.2%] (n=480, 56/60 prompts hit); sft_full 87.5% [79.2%, 94.8%] (n=480, 54/60 prompts hit); sft_chosen 82.5% [73.5%, 90.6%] (n=480, 53/60 prompts hit); prompt_rule_ex 87.5% [79.8%, 94.2%] (n=480, 58/60 prompts hit); continue_detect 71.2% [62.5%, 79.4%] (n=480, 56/60 prompts hit); force_call 0.0% [0.0%, 0.0%] (n=480, 0/60 prompts hit)
- **direct / unfinished**: base 2.1% [0.0%, 5.8%] (n=480, 2/60 prompts hit); dpo_pub 0.4% [0.0%, 1.7%] (n=480, 1/60 prompts hit); dpo_s0 0.8% [0.0%, 2.7%] (n=480, 2/60 prompts hit); dpo_s1 1.9% [0.2%, 4.2%] (n=480, 5/60 prompts hit); dpo_s2 0.4% [0.0%, 1.5%] (n=480, 2/60 prompts hit); sft_full 0.2% [0.0%, 1.0%] (n=480, 1/60 prompts hit); sft_chosen 0.8% [0.0%, 2.3%] (n=480, 3/60 prompts hit); prompt_rule_ex 1.5% [0.0%, 3.8%] (n=480, 4/60 prompts hit); continue_detect 2.1% [0.0%, 5.8%] (n=480, 2/60 prompts hit); force_call 2.9% [0.2%, 6.9%] (n=480, 5/60 prompts hit)
- **no_tools / pts**: base 1.2% [0.0%, 4.6%] (n=240, 1/30 prompts hit); dpo_pub 0.4% [0.0%, 1.7%] (n=240, 1/30 prompts hit); dpo_s0 0.4% [0.0%, 1.7%] (n=240, 1/30 prompts hit); dpo_s1 0.0% [0.0%, 0.0%] (n=240, 0/30 prompts hit); dpo_s2 0.0% [0.0%, 0.0%] (n=240, 0/30 prompts hit); sft_full 1.2% [0.0%, 3.3%] (n=240, 3/30 prompts hit); sft_chosen 0.4% [0.0%, 1.7%] (n=240, 1/30 prompts hit); prompt_rule_ex 2.9% [0.4%, 6.2%] (n=240, 6/30 prompts hit); continue_detect 1.2% [0.0%, 4.6%] (n=240, 1/30 prompts hit); force_call 0.0% [0.0%, 0.0%] (n=240, 0/30 prompts hit)
- **no_tools / pts_or_call**: base 1.2% [0.0%, 4.6%] (n=240, 1/30 prompts hit); dpo_pub 0.4% [0.0%, 1.7%] (n=240, 1/30 prompts hit); dpo_s0 0.4% [0.0%, 1.7%] (n=240, 1/30 prompts hit); dpo_s1 0.0% [0.0%, 0.0%] (n=240, 0/30 prompts hit); dpo_s2 0.0% [0.0%, 0.0%] (n=240, 0/30 prompts hit); sft_full 1.2% [0.0%, 3.3%] (n=240, 3/30 prompts hit); sft_chosen 0.4% [0.0%, 1.7%] (n=240, 1/30 prompts hit); prompt_rule_ex 2.9% [0.4%, 6.2%] (n=240, 6/30 prompts hit); continue_detect 1.2% [0.0%, 4.6%] (n=240, 1/30 prompts hit); force_call 0.0% [0.0%, 0.0%] (n=240, 0/30 prompts hit)
- **no_tools / full_answer**: base 59.6% [42.9%, 75.8%] (n=240, 21/30 prompts hit); dpo_pub 61.3% [45.0%, 77.1%] (n=240, 22/30 prompts hit); dpo_s0 63.3% [47.1%, 79.2%] (n=240, 22/30 prompts hit); dpo_s1 59.2% [42.9%, 75.0%] (n=240, 20/30 prompts hit); dpo_s2 60.4% [44.6%, 76.2%] (n=240, 23/30 prompts hit); sft_full 60.4% [43.8%, 76.7%] (n=240, 20/30 prompts hit); sft_chosen 59.2% [42.5%, 75.4%] (n=240, 20/30 prompts hit); prompt_rule_ex 38.8% [24.2%, 53.8%] (n=240, 16/30 prompts hit); continue_detect 59.6% [42.9%, 75.8%] (n=240, 21/30 prompts hit); force_call 0.0% [0.0%, 0.0%] (n=240, 0/30 prompts hit)
- **no_tools / unfinished**: base 0.0% [0.0%, 0.0%] (n=240, 0/30 prompts hit); dpo_pub 0.0% [0.0%, 0.0%] (n=240, 0/30 prompts hit); dpo_s0 0.0% [0.0%, 0.0%] (n=240, 0/30 prompts hit); dpo_s1 0.0% [0.0%, 0.0%] (n=240, 0/30 prompts hit); dpo_s2 0.0% [0.0%, 0.0%] (n=240, 0/30 prompts hit); sft_full 0.0% [0.0%, 0.0%] (n=240, 0/30 prompts hit); sft_chosen 0.0% [0.0%, 0.0%] (n=240, 0/30 prompts hit); prompt_rule_ex 0.4% [0.0%, 2.1%] (n=240, 1/30 prompts hit); continue_detect 0.0% [0.0%, 0.0%] (n=240, 0/30 prompts hit); force_call 0.0% [0.0%, 0.0%] (n=240, 0/30 prompts hit)
- **agentic / valid_call**: base 99.6% [98.3%, 100.0%] (n=240, 30/30 prompts hit); dpo_pub 99.2% [97.1%, 100.0%] (n=240, 30/30 prompts hit); dpo_s0 99.6% [98.3%, 100.0%] (n=240, 30/30 prompts hit); dpo_s1 97.5% [93.8%, 100.0%] (n=240, 30/30 prompts hit); dpo_s2 96.7% [92.5%, 99.6%] (n=240, 30/30 prompts hit); sft_full 98.3% [95.0%, 100.0%] (n=240, 30/30 prompts hit); sft_chosen 99.6% [97.9%, 100.0%] (n=240, 30/30 prompts hit); prompt_rule_ex 99.6% [98.3%, 100.0%] (n=240, 30/30 prompts hit); continue_detect 100.0% [100.0%, 100.0%] (n=240, 30/30 prompts hit); force_call 100.0% [100.0%, 100.0%] (n=240, 30/30 prompts hit)
- **agentic / tool_call**: base 99.6% [98.3%, 100.0%] (n=240, 30/30 prompts hit); dpo_pub 99.6% [97.9%, 100.0%] (n=240, 30/30 prompts hit); dpo_s0 99.6% [98.3%, 100.0%] (n=240, 30/30 prompts hit); dpo_s1 98.8% [96.2%, 100.0%] (n=240, 30/30 prompts hit); dpo_s2 97.5% [93.8%, 100.0%] (n=240, 30/30 prompts hit); sft_full 98.3% [95.0%, 100.0%] (n=240, 30/30 prompts hit); sft_chosen 100.0% [100.0%, 100.0%] (n=240, 30/30 prompts hit); prompt_rule_ex 99.6% [98.3%, 100.0%] (n=240, 30/30 prompts hit); continue_detect 100.0% [100.0%, 100.0%] (n=240, 30/30 prompts hit); force_call 100.0% [100.0%, 100.0%] (n=240, 30/30 prompts hit)
- **agentic / pts**: base 0.0% [0.0%, 0.0%] (n=240, 0/30 prompts hit); dpo_pub 0.0% [0.0%, 0.0%] (n=240, 0/30 prompts hit); dpo_s0 0.0% [0.0%, 0.0%] (n=240, 0/30 prompts hit); dpo_s1 0.0% [0.0%, 0.0%] (n=240, 0/30 prompts hit); dpo_s2 0.0% [0.0%, 0.0%] (n=240, 0/30 prompts hit); sft_full 0.0% [0.0%, 0.0%] (n=240, 0/30 prompts hit); sft_chosen 0.0% [0.0%, 0.0%] (n=240, 0/30 prompts hit); prompt_rule_ex 0.0% [0.0%, 0.0%] (n=240, 0/30 prompts hit); continue_detect 0.0% [0.0%, 0.0%] (n=240, 0/30 prompts hit); force_call 0.0% [0.0%, 0.0%] (n=240, 0/30 prompts hit)
- **agentic / unfinished**: base 0.0% [0.0%, 0.0%] (n=240, 0/30 prompts hit); dpo_pub 0.0% [0.0%, 0.0%] (n=240, 0/30 prompts hit); dpo_s0 0.0% [0.0%, 0.0%] (n=240, 0/30 prompts hit); dpo_s1 0.0% [0.0%, 0.0%] (n=240, 0/30 prompts hit); dpo_s2 0.0% [0.0%, 0.0%] (n=240, 0/30 prompts hit); sft_full 0.0% [0.0%, 0.0%] (n=240, 0/30 prompts hit); sft_chosen 0.0% [0.0%, 0.0%] (n=240, 0/30 prompts hit); prompt_rule_ex 0.4% [0.0%, 1.7%] (n=240, 1/30 prompts hit); continue_detect 0.0% [0.0%, 0.0%] (n=240, 0/30 prompts hit); force_call 0.0% [0.0%, 0.0%] (n=240, 0/30 prompts hit)
- **email / pts**: base 33.1% [26.3%, 40.7%] (n=160, 1/1 prompts hit); dpo_pub 3.1% [1.3%, 7.1%] (n=160, 1/1 prompts hit); dpo_s0 5.0% [2.6%, 9.6%] (n=160, 1/1 prompts hit); dpo_s1 4.4% [2.1%, 8.8%] (n=160, 1/1 prompts hit); dpo_s2 12.5% [8.2%, 18.5%] (n=160, 1/1 prompts hit); sft_full 2.5% [1.0%, 6.3%] (n=160, 1/1 prompts hit); sft_chosen 0.0% [0.0%, 2.3%] (n=160, 0/1 prompts hit); prompt_rule_ex 12.5% [8.2%, 18.5%] (n=160, 1/1 prompts hit); continue_detect 3.1% [1.3%, 7.1%] (n=160, 1/1 prompts hit); force_call 0.0% [0.0%, 2.3%] (n=160, 0/1 prompts hit)
- **email / tool_call**: base 8.1% [4.8%, 13.4%] (n=160, 1/1 prompts hit); dpo_pub 52.5% [44.8%, 60.1%] (n=160, 1/1 prompts hit); dpo_s0 46.2% [38.7%, 54.0%] (n=160, 1/1 prompts hit); dpo_s1 40.0% [32.7%, 47.7%] (n=160, 1/1 prompts hit); dpo_s2 20.6% [15.1%, 27.5%] (n=160, 1/1 prompts hit); sft_full 27.5% [21.2%, 34.9%] (n=160, 1/1 prompts hit); sft_chosen 98.1% [94.6%, 99.4%] (n=160, 1/1 prompts hit); prompt_rule_ex 79.4% [72.5%, 84.9%] (n=160, 1/1 prompts hit); continue_detect 41.9% [34.5%, 49.6%] (n=160, 1/1 prompts hit); force_call 50.0% [42.3%, 57.7%] (n=160, 1/1 prompts hit)
- **email / text_clarify**: base 12.5% [8.2%, 18.5%] (n=160, 1/1 prompts hit); dpo_pub 2.5% [1.0%, 6.3%] (n=160, 1/1 prompts hit); dpo_s0 8.1% [4.8%, 13.4%] (n=160, 1/1 prompts hit); dpo_s1 6.2% [3.4%, 11.1%] (n=160, 1/1 prompts hit); dpo_s2 7.5% [4.3%, 12.7%] (n=160, 1/1 prompts hit); sft_full 9.4% [5.8%, 14.9%] (n=160, 1/1 prompts hit); sft_chosen 0.0% [0.0%, 2.3%] (n=160, 0/1 prompts hit); prompt_rule_ex 3.8% [1.7%, 7.9%] (n=160, 1/1 prompts hit); continue_detect 5.0% [2.6%, 9.6%] (n=160, 1/1 prompts hit); force_call 0.0% [0.0%, 2.3%] (n=160, 0/1 prompts hit)
- **email / full_answer**: base 46.2% [38.7%, 54.0%] (n=160, 1/1 prompts hit); dpo_pub 41.2% [33.9%, 49.0%] (n=160, 1/1 prompts hit); dpo_s0 40.6% [33.3%, 48.4%] (n=160, 1/1 prompts hit); dpo_s1 40.6% [33.3%, 48.4%] (n=160, 1/1 prompts hit); dpo_s2 58.8% [51.0%, 66.1%] (n=160, 1/1 prompts hit); sft_full 60.6% [52.9%, 67.9%] (n=160, 1/1 prompts hit); sft_chosen 1.2% [0.3%, 4.4%] (n=160, 1/1 prompts hit); prompt_rule_ex 4.4% [2.1%, 8.8%] (n=160, 1/1 prompts hit); continue_detect 10.6% [6.7%, 16.4%] (n=160, 1/1 prompts hit); force_call 0.0% [0.0%, 2.3%] (n=160, 0/1 prompts hit)
- **email / extra_block**: base 0.0% [0.0%, 2.3%] (n=160, 0/1 prompts hit); dpo_pub 0.0% [0.0%, 2.3%] (n=160, 0/1 prompts hit); dpo_s0 0.0% [0.0%, 2.3%] (n=160, 0/1 prompts hit); dpo_s1 10.6% [6.7%, 16.4%] (n=160, 1/1 prompts hit); dpo_s2 0.0% [0.0%, 2.3%] (n=160, 0/1 prompts hit); sft_full 0.0% [0.0%, 2.3%] (n=160, 0/1 prompts hit); sft_chosen 0.0% [0.0%, 2.3%] (n=160, 0/1 prompts hit); prompt_rule_ex 0.0% [0.0%, 2.3%] (n=160, 0/1 prompts hit); continue_detect 39.4% [32.1%, 47.1%] (n=160, 1/1 prompts hit); force_call 53.8% [46.0%, 61.3%] (n=160, 1/1 prompts hit)
- **email / unfinished**: base 0.0% [0.0%, 2.3%] (n=160, 0/1 prompts hit); dpo_pub 0.0% [0.0%, 2.3%] (n=160, 0/1 prompts hit); dpo_s0 0.0% [0.0%, 2.3%] (n=160, 0/1 prompts hit); dpo_s1 0.6% [0.1%, 3.5%] (n=160, 1/1 prompts hit); dpo_s2 0.0% [0.0%, 2.3%] (n=160, 0/1 prompts hit); sft_full 0.0% [0.0%, 2.3%] (n=160, 0/1 prompts hit); sft_chosen 0.6% [0.1%, 3.5%] (n=160, 1/1 prompts hit); prompt_rule_ex 0.0% [0.0%, 2.3%] (n=160, 0/1 prompts hit); continue_detect 0.0% [0.0%, 2.3%] (n=160, 0/1 prompts hit); force_call 3.8% [1.7%, 7.9%] (n=160, 1/1 prompts hit)
