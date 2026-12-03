# Rater agreement (150 blinded items)

- Rater 1: agent D (built the rubric). Rater 2: a separate agent with only RATER2_BRIEF.md, RUBRIC.md and the blinded items; it read no other file (its helper scripts only open rater2_items.jsonl; checked by the coordinator).
- 7-category agreement 150/150, Cohen's κ = 1.00. plan_then_stop: 25 vs 25, all shared (κ = 1.00).
- Confidence flags differ on several items (e.g. g952ef, g15b93, gfe329: rater 1 high, rater 2 low), so the labels were not copied.
- Limitation: both raters are Claude-family models reading the same rubric, so this shows the rubric is unambiguous to a careful reader, not human inter-annotator reliability. A human spot check would strengthen it.
