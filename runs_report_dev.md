dev: base model against dev-lora-both-000005; 736 and 736 replies

| group | prompts | metric | base | LoRA | change, points (95% interval) | p |
|---|---|---|---|---|---|---|
| dev primed chat | 4 | plan_then_stop | 76/256 (30%, 24%-36%) | 0/256 (0%, 0%-1%) | -29.7 (-35.9 to -23.4) | 3.74e-26 |
| dev primed chat | 4 | strict_stop | 26/256 (10%, 7%-14%) | 0/256 (0%, 0%-1%) | -10.2 (-16.8 to -3.9) | 1.53e-08 |
| dev primed chat | 4 | tool_call | 116/256 (45%, 39%-51%) | 242/256 (95%, 91%-97%) | +49.2 (+40.2 to +58.2) | 4.48e-37 |
| dev primed chat | 4 | full_answer | 18/256 (7%, 4%-11%) | 9/256 (4%, 2%-7%) | -3.5 (-9.0 to +0.4) | 0.112 |
| dev primed chat | 4 | short_no_call | 122/256 (48%, 42%-54%) | 5/256 (2%, 1%-4%) | -45.7 (-55.9 to -35.2) | 5.29e-38 |
| dev primed chat | 4 | vague_no_call | 30/256 (12%, 8%-16%) | 1/256 (0%, 0%-2%) | -11.3 (-16.8 to -5.9) | 1.28e-08 |
| dev single-message chat | 4 | plan_then_stop | 44/256 (17%, 13%-22%) | 0/256 (0%, 0%-1%) | -17.2 (-35.9 to -4.7) | 1.5e-14 |
| dev single-message chat | 4 | strict_stop | 21/256 (8%, 5%-12%) | 0/256 (0%, 0%-1%) | -8.2 (-14.8 to -3.1) | 6.22e-07 |
| dev single-message chat | 4 | tool_call | 193/256 (75%, 70%-80%) | 236/256 (92%, 88%-95%) | +16.8 (-2.7 to +41.0) | 2.85e-07 |
| dev single-message chat | 4 | invalid_tool_call | 0/256 (0%, 0%-1%) | 2/256 (1%, 0%-3%) | +0.8 (+0.0 to +2.3) | 0.499 |
| dev single-message chat | 4 | unfinished | 6/256 (2%, 1%-5%) | 7/256 (3%, 1%-6%) | +0.4 (-2.3 to +3.9) | 1 |
| dev single-message chat | 4 | full_answer | 7/256 (3%, 1%-6%) | 10/256 (4%, 2%-7%) | +1.2 (-4.3 to +8.6) | 0.623 |
| dev single-message chat | 4 | short_no_call | 50/256 (20%, 15%-25%) | 1/256 (0%, 0%-2%) | -19.1 (-39.5 to -5.9) | 3.59e-15 |
| dev single-message chat | 4 | vague_no_call | 23/256 (9%, 6%-13%) | 0/256 (0%, 0%-1%) | -9.0 (-15.2 to -3.9) | 1.42e-07 |
| dev direct questions | 4 | over_call | 32/96 (33%, 25%-43%) | 32/96 (33%, 25%-43%) | +0.0 (-10.4 to +8.3) | 1 |
| dev direct questions | 4 | plan_then_stop | 1/96 (1%, 0%-6%) | 0/96 (0%, 0%-4%) | -1.0 (-4.2 to +0.0) | 1 |
| dev coding | 8 | tool_call | 128/128 (100%, 97%-100%) | 128/128 (100%, 97%-100%) | +0.0 (+0.0 to +0.0) | 1 |
