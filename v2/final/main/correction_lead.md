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
