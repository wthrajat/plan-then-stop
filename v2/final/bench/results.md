# Release-1 benchmarks: results (PREREG §4, H2 and H4)

Runner R2. All sampling was on the free id `thinkingmachines/Inkling-2-Mini:peft:65536:free`,
2026-11-27 17:50 to 2026-11-28 01:12 (+0530). Ledger: 53 entries, 11,577,317 prefill +
7,217,338 sampled tokens, **$0.00**. No paid id was used and no checkpoint was created.

- **Data:** When2Call, a seeded stratified 1,000-item subset of the official MCQ file
  (cannot_answer 355, request_for_info 291, tool_call 354). BFCL, all 1,124 irrelevance items
  (240 irrelevance + 884 live_irrelevance). The ids were fixed before sampling in
  `items/selection.json`.
- **Decoding:** greedy, effort 0.9, 4,096-token cap. When2Call non-call replies were judged
  by Inkling base at temperature 0.
- **Completeness:** every arm has every item. No item failed, and 1 of 5,000 When2Call
  verdicts stayed unparseable after the official retry (sft_full).
- **Statistics:** 95% CIs are paired item bootstraps (v2/stats/clustered.py, 10,000 draws,
  seed 0), with exact McNemar tests. Choices the pre-registration left open are in
  `DEVIATIONS.md`.

Commands:

```
python release1.py select
python release1.py run --phase noise --yes
python release1.py run --phase main --yes            # paused and resumed, then:
python release1.py run --phase main --yes --concurrency 6
python analyze.py                                     # results.json, results_tables.md
```

## 1) Noise floor

Base was run twice on the same 200 items per benchmark.

- **When2Call:** 200/200 replies are token-identical, and all 200 judge verdicts are the same.
- **BFCL:** 200/200 replies are token-identical.
- **Every outcome:** 0 discordant pairs, a difference of 0.0 points, and macro-F1 difference
  0.000.

Greedy decoding with seed 0 on this endpoint is deterministic, so every discordant pair below
comes from the arm and not from sampling noise. The noise floor is zero; the CIs only reflect
which items happened to be in the subset.

## 2) Per-arm outcomes

Tool-hallucination here means a call when the gold label is not tool_call (n = 646). The
paper's narrower rate counts calls on no-tool cannot_answer items (n = 66).

| arm | W2C tool-halluc. | paper rate | macro-F1 | accuracy: tool_call / request_for_info / cannot_answer | W2C trunc. | BFCL irr. acc | irrelevance / live | BFCL trunc. |
|---|---|---|---|---|---|---|---|---|
| base | 221/646 (34.2%) | 1/66 | 0.411 | 92.4 / 58.1 / 20.6% | 35 (3.5%) | 865/1124 (77.0%) | 80.0 / 76.1% | 61 (5.4%) |
| dpo_pub | 219/646 (33.9%) | 1/66 | 0.425 | 93.8 / 59.5 / 22.5% | 26 (2.6%) | 859/1124 (76.4%) | 80.4 / 75.3% | 48 (4.3%) |
| sft_full | 228/646 (35.3%) | 0/66 | 0.416 | 93.2 / 56.4 / 21.7% | 39 (3.9%) | 866/1124 (77.0%) | 80.8 / 76.0% | 66 (5.9%) |
| prompt_rule_ex | 281/646 (43.5%) | 1/66 | 0.341 | 96.6 / 35.1 / 15.2% | 62 (6.2%) | 736/1124 (65.5%) | 77.9 / 62.1% | 108 (9.6%) |
| continue_detect | 225/646 (34.8%) | 1/66 | 0.408 | 93.2 / 55.7 / 20.6% | 41 (4.1%) | 852/1124 (75.8%) | 80.0 / 74.7% | 63 (5.6%) |

Mean output tokens per reply (When2Call / BFCL): base 548 / 764, dpo_pub 495 / 684,
sft_full 558 / 751, prompt_rule_ex 926 / 1,206, continue_detect 596 / 837.

## 3) H2: no harm vs base

The margins are tool-hallucination up by at most 3 points (upper 95% bound) and BFCL
irrelevance accuracy down by at most 3 points (lower 95% bound). Differences are arm minus
base, in points. In the b/c column, b = items only base got right and c = items only the arm
got right. For hallucination, a "hit" is a call, so c counts extra calls.

| arm | W2C tool-halluc. diff [95% CI] | b/c, McNemar p | ≤ +3 | BFCL irr. acc diff [95% CI] | b/c, McNemar p | ≥ −3 |
|---|---|---|---|---|---|---|
| dpo_pub | −0.3 [−2.5, +1.9] | 25/23, 0.885 | **pass** | −0.5 [−1.8, +0.8] | 31/25, 0.504 | **pass** |
| sft_full | +1.1 [−0.9, +3.1] | 19/26, 0.371 | **fail** (bound +3.1) | +0.1 [−1.2, +1.3] | 26/27, 1.0 | **pass** |
| prompt_rule_ex | +9.3 [+6.0, +12.5] | 30/90, 3.8e-8 | **fail** | −11.5 [−13.7, −9.3] | 155/26, 1.5e-23 | **fail** |
| continue_detect | +0.6 [+0.2, +1.2] | 0/4, 0.125 | **pass** | −1.2 [−1.8, −0.5] | 13/0, 2.4e-4 | **pass** |

- **dpo_pub** is non-inferior on both. Its macro-F1 is +0.014 [−0.001, +0.029] and its
  truncation slightly lower. Neither change is significant.
- **sft_full** misses the When2Call margin by 0.1 point. Its point estimate (+1.1) is small and
  not significant (p 0.37), so this is a failure to show non-inferiority, not evidence of
  harm. It passes on BFCL.
- **prompt_rule_ex** clearly harms both benchmarks. It calls more (request_for_info accuracy
  falls from 58.1% to 35.1%), truncates more (W2C +2.7 points, p 0.002; BFCL +4.2, p < 1e-4)
  and writes about 1.7x the tokens.
- **continue_detect** passes both margins, but its BFCL harm is real: 13 replies went from
  pass to fail and none the other way. On When2Call, 4 extra calls are offset in accuracy by 6
  extra truncations: continuations that hit the 1,200-token cap (W2C truncation +0.6, p 0.03).
  The detector fired on 74% of When2Call and 72% of BFCL replies. It continued 27% and 51%,
  adding 48 and 74 tokens per reply on average.

## 4) H4: alternatives vs dpo_pub

Differences are arm minus dpo_pub. p-values are Holm-corrected across the three
alternatives, within each outcome. Macro-F1 uses a paired permutation test; the binary
outcomes use McNemar.

| arm | W2C macro-F1 diff [95% CI], p (Holm) | W2C tool-halluc. diff [95% CI], p (Holm) | BFCL irr. acc diff [95% CI], p (Holm) |
|---|---|---|---|
| sft_full | −0.009 [−0.025, +0.008], 0.317 (0.317) | +1.4 [−0.8, +3.6], 0.272 (0.543) | +0.6 [−0.7, +2.0], 0.427 (0.854) |
| prompt_rule_ex | −0.084 [−0.105, −0.062], 1e-4 (3e-4) | +9.6 [+6.2, +13.0], 1.6e-8 (4.9e-8) | −10.9 [−13.2, −8.7], 3.7e-22 (1.1e-21) |
| continue_detect | −0.017 [−0.032, −0.001], 0.039 (0.077) | +0.9 [−1.2, +3.1], 0.48 (0.543) | −0.6 [−2.0, +0.8], 0.47 (0.854) |

- **prompt_rule_ex** is worse than dpo_pub on all three benchmark outcomes, and each
  difference survives Holm.
- **sft_full** shows no difference from dpo_pub that can be detected at this n.
- **continue_detect** has lower macro-F1 than dpo_pub before correction, but not after Holm.
- As pre-registered, no winner is declared. H4's pts, full_answer, extra_block and over_call
  outcomes come from the eval set, not from this job.

## 5) Limits

- The When2Call judge is Inkling base, not GPT-4o. It is the same judge for every arm, but its
  absolute accuracy on this data is unvalidated. continue_detect replies that were not
  continued keep base's verdict.
- MCQ items are scored generation-style, not by the paper's log-likelihood protocol. The
  results are not comparable to published When2Call leaderboard numbers.
- One subset and one greedy reply per item: the CIs cover item sampling only. Deterministic
  decoding means there is no reply-level variance to cover.
- On the 66 no-tool When2Call items, prompt_rule_ex carries the literal text `{tool}`, as
  arms.py does. Its paper-rate hallucination there is 1/66, the same as base.
- Concurrency was 4, then 6 from 2026-11-27 21:36 on coordinator instruction (DEVIATIONS.md).
  With deterministic outputs this cannot affect any reply.
