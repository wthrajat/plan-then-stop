# Final-eval label validation (320 blinded items)

Rater A: Opus, full reads. Rater B: Sonnet, first pass (full reads on items 1-40, head/tail reads after; its full re-read was stopped by an API safeguard).

| arm | judge+ | gold+ (A) | TP | precision | recall |
|---|---|---|---|---|---|
| base | 28 | 25 | 25 | 0.89 | 1.00 |
| continue_detect | 16 | 8 | 8 | 0.50 | 1.00 |
| dpo_pub | 12 | 4 | 4 | 0.33 | 1.00 |
| dpo_s0 | 16 | 10 | 10 | 0.62 | 1.00 |
| dpo_s1 | 16 | 13 | 13 | 0.81 | 1.00 |
| dpo_s2 | 17 | 14 | 14 | 0.82 | 1.00 |
| force_call | 2 | 2 | 2 | 1.00 | 1.00 |
| prompt_rule_ex | 17 | 13 | 13 | 0.76 | 1.00 |
| sft_chosen | 1 | 0 | 0 | 0.00 | nan |
| sft_full | 16 | 7 | 7 | 0.44 | 1.00 |
| all | 141 | 96 | 96 | 0.68 | 1.00 |

Note: sample is drawn only from judge-labelled replies (structure-decided turns excluded); stratified by arm x judge verdict, so precision/recall are within-sample, not population-weighted.

## Rater C (Opus, full reads of all 320)
- A vs C: 7-category agreement 0.956, kappa 0.928; plan_then_stop agreement 0.963, kappa 0.910 (12 disagreements, 5 of them calls written inside a text block).
- Judge precision with C as gold: base 25/28, dpo_pub 4/12, dpo_s0 11/16, dpo_s1 12/16, dpo_s2 14/17, sft_full 7/16, prompt_rule_ex 12/17, continue_detect 7/16, force_call 0/2, sft_chosen 0/1. Same picture as rater A.

## Calls written inside a text block (all 24,800 main-eval replies)
The model opens a text block, then writes `tool_name<|content_invoke_tool_json|>{...}`; the renderer parses it as text, so no call is made.
base 4 (0.16%), continue_detect 4, force_call 5, prompt_rule_ex 7 (0.28%), dpo_s1 1, dpo_s2 1, sft_full 1, dpo_pub 0, dpo_s0 0, sft_chosen 0 (of 2,480 each). Rare; cannot change any conclusion. Raters disagree whether to label these tool_call (invalid) or plan_then_stop.
