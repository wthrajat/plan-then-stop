# Pre-registration: plan-then-stop in Inkling 2 Mini, v2

Written 2026-11-27, before any v2 final-eval sampling. Phase-1 smoke and screening data (≤ 64 replies per arm on v1 prompts; 160 base replies on 40 v2 chats) were seen while writing this, and are excluded from every confirmatory analysis below.

## 1. Failure under study
**Plan-then-stop:** an assistant turn that ends with no tool call after announcing, or having decided on, an action or question that it never delivers in that turn. The operational label is fixed in §5.

## 2. Arms
All arms sample `thinkingmachines/Inkling-2-Mini:peft:65536:free` on Tinker, rendered with tml_v0, with tools before the system message.

| arm | what it is |
|---|---|
| base | released weights |
| dpo_pub | published DPO LoRA, `9d8b6d22…/sampler_weights/000005` (primary treatment) |
| dpo_s0, dpo_s1, dpo_s2 | v1 DPO seeds 0–2, step 5 (replication) |
| sft_full | SFT LoRA on full rescued turns, same 40-pair source, step 5 (`3b8bbb06…`) |
| sft_chosen | SFT LoRA on chosen continuations, step 10 (`e7b36ad5…`) |
| prompt_rule_ex | base + system prompt with an explicit rule and a worked example (v2/baselines/arms.py) |
| continue_detect | base; if a turn ends after text with no call and the thinking names a declared tool, append a block opener and continue once |
| force_call | base; constrained ban of end-of-turn after text: force a block opener, up to 4 rounds (Tinker has no logit bias) |

Arms dropped after smoke, and not tested here: prompt_soft (worse than base), prompt_fewshot (calls collapse), resample_k4 (weak and costly), continue_always (near-identical to continue_detect), prompt_rule (dominated by prompt_rule_ex).

continue_detect and force_call are applied to the base arm's own replies, so they are paired with base reply by reply.

## 3. Data
- **v2 eval set:** v2/evalset/cases_v2.jsonl, 290 cases.
  - 150 clarification chats, plus 20 order-flipped copies.
  - 60 direct questions with tools.
  - 30 no-tool controls.
  - 30 agentic tasks.
  - No overlap with any v1 prompt (validate_report.json).
- **Email chat (v1 case study):** reported separately, never pooled.
- **Multi-turn:** 42 simulated-user dialogues and 32 agent tasks (v2/multiturn).
- **Benchmarks:**
  - When2Call (official data, judge = Inkling base at temperature 0).
  - BFCL irrelevance and live_irrelevance.
  - Release 2: IFEval, GSM8K, BFCL simple/multiple/parallel.

## 4. Sampling
- **Settings:** temperature 1.0, effort 0.9, max 2,000 tokens per turn.
- **Seeds:** none on multi-sample requests (Tinker returns identical samples when a seed is set).
- **Replies per case:** 8, plus 160 per arm on the email chat.
- **Interleaving:** arms are interleaved in time. Work is scheduled round-robin over case batches, so no arm is sampled in a different hour from the others.
- **Benchmarks:** greedy decoding (temperature 0) as each benchmark specifies, with truncation reported as its own outcome.
- **Release 1 benchmarks:** a fixed seeded random 1,000-item subset of When2Call (stratified by gold label) and all 1,124 BFCL irrelevance items, for base, dpo_pub, sft_full, prompt_rule_ex and continue_detect. Release 2 runs the remaining items and benchmarks with the same code.
- **Multi-turn:** 42 × 8 dialogues and 32 × 6 agent episodes per arm, for base, dpo_pub, sft_full and prompt_rule_ex.

## 5. Outcomes and labels
- **Primary label:** the Inkling-judge in v2/judge/judge.py.
  - Settings: Inkling base, free id, temperature 0, seed 0, single-sample requests, effort 0.5, prompt hash `85af3b4b9c45`.
  - Turns with a tool call, and turns cut off by the token cap, are labelled from structure.
  - Unparseable judge replies fall back to label_v2 v1.1.
  - Its validation is on 514 blinded gold replies plus an 80-reply holdout drawn after the label was frozen: holdout P .94 / R 1.00; gold P .87 / R .97, κ .93 over 7 categories. It also passed a 20/20 repeat check.
  - Validation is in v2/judge/validation_report.md. Frozen files and hashes are in v2/judge/FROZEN.sha256.
- **Definition (RUBRIC.md):** the turn ends with no call, and its text promises an ask or action that never comes in that turn, whether or not the reasoning names a tool.
- **Secondary labels:**
  - label_v2 v1.1: deterministic; holdout P 1.00 / R 1.00. It is flagged if it disagrees with the judge on the direction of any effect.
  - plan_then_stop + vague-no-plan combined.
  - v1's label, for comparison only. It is biased against adapters, with precision .17–.20 on adapter replies.
- **Re-scoring v1:** v1's eval replies (base and all adapters) are re-labelled with the primary judge, and the v1 headline numbers are reported under it next to the originals.
- **Label validation on the final eval:**
  - Draw a blinded stratified sample of ≥ 300 final-eval replies across all arms.
  - Two independent raters hand-label it against RUBRIC.md, plus the existing 150-item rater-2 set.
  - Report the judge's precision and recall per arm, and Cohen's κ between raters.
  - If the judge's precision on any arm differs from base by more than 15 points, also report every affected result corrected with per-arm precision and recall.
- **Known risk:** the judge is the base model of the arms it scores. No arm difference in its errors was seen, but there were only 11 adapter positives in gold.

| outcome | where |
|---|---|
| pts (primary label) | clarification chats, email chat, multi-turn (any turn, and later turns) |
| tool_call, text_clarify, full_answer, extra_block, unfinished | clarification chats |
| over_call (any call) | direct questions |
| pts or any call | no-tool controls |
| call made and valid | agentic tasks |
| tool-hallucination rate, macro-F1 | When2Call |
| accuracy | BFCL irrelevance |
| task success, loops, invalid calls | agent loops |
| extra tokens and extra requests per reply | inference arms |

## 6. Hypotheses and decision rules
Unit of analysis: the prompt. All confirmatory tests are paired by prompt, with α = 0.05 two-sided unless stated otherwise. CIs come from a two-level clustered bootstrap: prompts, then replies, with 10,000 resamples and seed 0 (v2/stats/clustered.py).

- **H1 (generalisation):** dpo_pub lowers the mean per-prompt pts rate on the 150 clarification chats relative to base.
  - Test: Wilcoxon signed-rank on per-prompt differences.
  - Success: p < 0.05 AND a relative reduction ≥ 50% AND a clustered 95% CI on the difference that excludes 0.
- **H2 (no harm), each a non-inferiority bound on the upper 95% clustered or paired CI:**
  - over_call on direct questions rises ≤ 10 points
  - When2Call tool-hallucination rate rises ≤ 3 points
  - BFCL irrelevance accuracy falls ≤ 3 points
  - pts on no-tool controls rises ≤ 5 points
  - valid calls on agentic tasks fall ≤ 5 points
  - agent-loop task success falls ≤ 10 points
- **H3 (replication):** H1 holds for each of dpo_s0, dpo_s1 and dpo_s2. Report the mean and range.
- **H4 (comparison with alternatives):** for each alternative arm vs dpo_pub, report the paired difference with 95% CI on:
  - pts
  - full_answer on chats where base drafts at least once
  - extra_block
  - over_call
  - When2Call macro-F1
  - extra tokens
  
  Tests are Holm-corrected within each outcome. No single "winner" is declared; the result is a trade-off table.
- **H5 (multi-turn):** dpo_pub lowers pts-at-any-turn in dialogues (paired by scenario, Wilcoxon). Later-turn pts is reported separately.

## 7. Secondary and sensitivity analyses
These are descriptive and not confirmatory.
- Strata: language (and CJK with label caveats), risk-factor count, tool setup, history length, source (WildChat / IN3 / authored).
- Excluding the 22 `v1_task_overlap` chats.
- The 20 order-flipped pairs (system-first vs tools-first).
- Results under v1's label.
- The email chat at reply level (one prompt; sampling noise only).

## 8. What we will not do
- Change arms, labels, sample sizes or thresholds after seeing final-eval data. Any deviation is logged in LAB_NOTEBOOK with its reason, and the pre-registered result is reported next to it.
- Drop prompts, except those that fail to render, which are logged.
- Re-run an arm to get a better draw.

## 9. Code
v2/ at the commit hash recorded on publication. The analysis script (v2/stats/cluster.py and the v2 report command) is frozen before sampling starts.
