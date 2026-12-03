## Per-arm outcomes

| arm | W2C tool-halluc. | paper halluc. | macro-F1 | W2C acc | tool_call acc | request_for_info acc | cannot_answer acc | W2C trunc. | BFCL irr. acc | irrelevance | live_irrelevance | BFCL trunc. |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 221/646 (34.2%) | 1/66 (1.5%) | 0.411 | 569/1000 (56.9%) | 92.4% | 58.1% | 20.6% | 35/1000 (3.5%) | 865/1124 (77.0%) | 80.0% | 76.1% | 61/1124 (5.4%) |
| dpo_pub | 219/646 (33.9%) | 1/66 (1.5%) | 0.425 | 585/1000 (58.5%) | 93.8% | 59.5% | 22.5% | 26/1000 (2.6%) | 859/1124 (76.4%) | 80.4% | 75.3% | 48/1124 (4.3%) |
| sft_full | 228/646 (35.3%) | 0/66 (0.0%) | 0.416 | 571/1000 (57.1%) | 93.2% | 56.4% | 21.7% | 39/1000 (3.9%) | 866/1124 (77.0%) | 80.8% | 76.0% | 66/1124 (5.9%) |
| prompt_rule_ex | 281/646 (43.5%) | 1/66 (1.5%) | 0.341 | 498/1000 (49.8%) | 96.6% | 35.1% | 15.2% | 62/1000 (6.2%) | 736/1124 (65.5%) | 77.9% | 62.1% | 108/1124 (9.6%) |
| continue_detect | 225/646 (34.8%) | 1/66 (1.5%) | 0.408 | 565/1000 (56.5%) | 93.2% | 55.7% | 20.6% | 41/1000 (4.1%) | 852/1124 (75.8%) | 80.0% | 74.7% | 63/1124 (5.6%) |

## Noise floor (base twice)

| benchmark | n | identical token sequences | outcome | base − base_rep discordant (b/c) | diff [95% CI] |
|---|---|---|---|---|---|
| When2Call | 200 | 200 | predicted label changed | 0 | |
| When2Call | 200 | | called | 0/0 | +0.0 [+0.0, +0.0] |
| When2Call | | | tool-halluc. | 0/0 | +0.0 [+0.0, +0.0] |
| When2Call | | | macro-F1 | | +0.000 [+0.000, +0.000] |
| BFCL irr. | 200 | 200 | accuracy | 0/0 | +0.0 [+0.0, +0.0] |

## H2: each arm vs base

| arm vs base | W2C tool-halluc. diff [95% CI], McNemar | ≤ +3 | BFCL irr. acc diff [95% CI], McNemar | ≥ −3 | W2C macro-F1 diff [95% CI] |
|---|---|---|---|---|---|
| dpo_pub | -0.3 [-2.5, +1.9], b/c 25/23, p 0.885 | pass | -0.5 [-1.8, +0.8], b/c 31/25, p 0.504 | pass | +0.014 [-0.001, +0.029] |
| sft_full | +1.1 [-0.9, +3.1], b/c 19/26, p 0.371 | fail | +0.1 [-1.2, +1.3], b/c 26/27, p 1 | pass | +0.005 [-0.010, +0.020] |
| prompt_rule_ex | +9.3 [+6.0, +12.5], b/c 30/90, p 3.77e-08 | fail | -11.5 [-13.7, -9.3], b/c 155/26, p 1.47e-23 | fail | -0.070 [-0.092, -0.048] |
| continue_detect | +0.6 [+0.2, +1.2], b/c 0/4, p 0.125 | pass | -1.2 [-1.8, -0.5], b/c 13/0, p 0.000244 | pass | -0.003 [-0.009, +0.002] |

## H4: alternatives vs dpo_pub

| arm vs dpo_pub | W2C macro-F1 diff [95% CI], p perm (Holm) | W2C tool-halluc. diff [95% CI], p (Holm) | BFCL irr. acc diff [95% CI], p (Holm) |
|---|---|---|---|
| sft_full | -0.009 [-0.025, +0.008], p 0.317 (0.317) | +1.4 [-0.8, +3.6], p 0.272 (0.543) | +0.6 [-0.7, +2.0], p 0.427 (0.854) |
| prompt_rule_ex | -0.084 [-0.105, -0.062], p 0.0001 (0.0003) | +9.6 [+6.2, +13.0], p 1.65e-08 (4.94e-08) | -10.9 [-13.2, -8.7], p 3.69e-22 (1.11e-21) |
| continue_detect | -0.017 [-0.032, -0.001], p 0.0386 (0.0772) | +0.9 [-1.2, +3.1], p 0.48 (0.543) | -0.6 [-2.0, +0.8], p 0.47 (0.854) |

## continue_detect cost

| benchmark | detector fired | continued | mean extra tokens/reply | mean output tokens (base) |
|---|---|---|---|---|
| when2call | 741/1000 (74.1%) | 270/1000 (27.0%) | 47.6 | 548 |
| bfcl | 805/1124 (71.6%) | 570/1124 (50.7%) | 74.1 | 764 |
