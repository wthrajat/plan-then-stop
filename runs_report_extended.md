extended: base model against extended-lora-both-000005; 3592 and 3592 replies

| group | prompts | metric | base | LoRA | change, points (95% interval) | p |
|---|---|---|---|---|---|---|
| a  effort 0.1, #21 | 1 | plan_then_stop | 35/160 (22%, 16%-29%) | 4/160 (2%, 1%-6%) | -19.4 (-26.2 to -12.5) | 6.34e-08 |
| a  effort 0.1, #21 | 1 | strict_stop | 16/160 (10%, 6%-16%) | 2/160 (1%, 0%-4%) | -8.8 (-13.8 to -4.4) | 0.000967 |
| a  effort 0.1, #21 | 1 | tool_call | 34/160 (21%, 16%-28%) | 88/160 (55%, 47%-63%) | +33.8 (+24.4 to +43.1) | 6.57e-10 |
| a  effort 0.1, #21 | 1 | full_answer | 63/160 (39%, 32%-47%) | 53/160 (33%, 26%-41%) | -6.2 (-16.3 to +4.4) | 0.295 |
| a  effort 0.1, #21 | 1 | short_no_call | 63/160 (39%, 32%-47%) | 19/160 (12%, 8%-18%) | -27.5 (-36.9 to -18.8) | 2.01e-08 |
| a  effort 0.1, #21 | 1 | vague_no_call | 17/160 (11%, 7%-16%) | 4/160 (2%, 1%-6%) | -8.1 (-13.7 to -3.1) | 0.0055 |
| a  effort 0.5, #21 | 1 | plan_then_stop | 28/160 (18%, 12%-24%) | 6/160 (4%, 2%-8%) | -13.7 (-20.0 to -7.5) | 8.57e-05 |
| a  effort 0.5, #21 | 1 | strict_stop | 22/160 (14%, 9%-20%) | 3/160 (2%, 1%-5%) | -11.9 (-17.5 to -6.2) | 8.71e-05 |
| a  effort 0.5, #21 | 1 | tool_call | 29/160 (18%, 13%-25%) | 99/160 (62%, 54%-69%) | +43.8 (+34.4 to +53.1) | 9.35e-16 |
| a  effort 0.5, #21 | 1 | full_answer | 83/160 (52%, 44%-59%) | 41/160 (26%, 19%-33%) | -26.3 (-36.2 to -16.2) | 2.17e-06 |
| a  effort 0.5, #21 | 1 | short_no_call | 48/160 (30%, 23%-38%) | 20/160 (12%, 8%-19%) | -17.5 (-26.2 to -8.8) | 0.000193 |
| a  effort 0.5, #21 | 1 | vague_no_call | 28/160 (18%, 12%-24%) | 5/160 (3%, 1%-7%) | -14.4 (-20.6 to -8.1) | 2.71e-05 |
| a  effort 0.99, #21 | 1 | plan_then_stop | 31/160 (19%, 14%-26%) | 0/160 (0%, 0%-2%) | -19.4 (-25.6 to -13.1) | 1.86e-10 |
| a  effort 0.99, #21 | 1 | strict_stop | 26/160 (16%, 11%-23%) | 0/160 (0%, 0%-2%) | -16.2 (-21.9 to -10.6) | 9.87e-09 |
| a  effort 0.99, #21 | 1 | tool_call | 27/160 (17%, 12%-23%) | 54/160 (34%, 27%-41%) | +16.9 (+7.5 to +26.2) | 0.000769 |
| a  effort 0.99, #21 | 1 | full_answer | 97/160 (61%, 53%-68%) | 102/160 (64%, 56%-71%) | +3.1 (-7.5 to +13.8) | 0.645 |
| a  effort 0.99, #21 | 1 | extra_blocks | 1/160 (1%, 0%-3%) | 0/160 (0%, 0%-2%) | -0.6 (-1.9 to +0.0) | 1 |
| a  effort 0.99, #21 | 1 | short_no_call | 36/160 (22%, 17%-30%) | 4/160 (2%, 1%-6%) | -20.0 (-26.9 to -13.1) | 3.12e-08 |
| a  effort 0.99, #21 | 1 | vague_no_call | 29/160 (18%, 13%-25%) | 0/160 (0%, 0%-2%) | -18.1 (-24.4 to -11.9) | 9.23e-10 |
| b  temperature 0, #21 | 1 | tool_call | 0/4 (0%, 0%-49%) | 4/4 (100%, 51%-100%) | +100.0 (+100.0 to +100.0) | 0.0286 |
| b  temperature 0, #21 | 1 | full_answer | 4/4 (100%, 51%-100%) | 0/4 (0%, 0%-49%) | -100.0 (-100.0 to -100.0) | 0.0286 |
| b  temperature 0.6, #21 | 1 | plan_then_stop | 39/160 (24%, 18%-32%) | 5/160 (3%, 1%-7%) | -21.2 (-28.1 to -14.4) | 1.81e-08 |
| b  temperature 0.6, #21 | 1 | strict_stop | 35/160 (22%, 16%-29%) | 3/160 (2%, 1%-5%) | -20.0 (-26.9 to -13.1) | 1.14e-08 |
| b  temperature 0.6, #21 | 1 | tool_call | 20/160 (12%, 8%-19%) | 71/160 (44%, 37%-52%) | +31.9 (+22.5 to +40.6) | 2.52e-10 |
| b  temperature 0.6, #21 | 1 | full_answer | 94/160 (59%, 51%-66%) | 72/160 (45%, 37%-53%) | -13.8 (-25.0 to -1.9) | 0.0187 |
| b  temperature 0.6, #21 | 1 | short_no_call | 46/160 (29%, 22%-36%) | 17/160 (11%, 7%-16%) | -18.1 (-26.2 to -9.4) | 6.62e-05 |
| b  temperature 0.6, #21 | 1 | vague_no_call | 36/160 (22%, 17%-30%) | 11/160 (7%, 4%-12%) | -15.6 (-23.1 to -8.1) | 0.000112 |
| b  temperature 0, 40 primed requests | 40 | plan_then_stop | 1/40 (2%, 0%-13%) | 2/40 (5%, 1%-17%) | +2.5 (-5.0 to +12.5) | 1 |
| b  temperature 0, 40 primed requests | 40 | strict_stop | 0/40 (0%, 0%-9%) | 1/40 (2%, 0%-13%) | +2.5 (+0.0 to +7.5) | 1 |
| b  temperature 0, 40 primed requests | 40 | tool_call | 33/40 (82%, 68%-91%) | 31/40 (78%, 62%-88%) | -5.0 (-20.0 to +7.5) | 0.781 |
| b  temperature 0, 40 primed requests | 40 | full_answer | 6/40 (15%, 7%-29%) | 6/40 (15%, 7%-29%) | +0.0 (-12.5 to +12.5) | 1 |
| b  temperature 0, 40 primed requests | 40 | short_no_call | 1/40 (2%, 0%-13%) | 3/40 (8%, 3%-20%) | +5.0 (-5.0 to +15.0) | 0.615 |
| b  temperature 0, 40 primed requests | 40 | vague_no_call | 0/40 (0%, 0%-9%) | 1/40 (2%, 0%-13%) | +2.5 (+0.0 to +7.5) | 1 |
| b  temperature 0.6, 40 primed requests | 40 | plan_then_stop | 21/160 (13%, 9%-19%) | 2/160 (1%, 0%-4%) | -11.9 (-20.0 to -5.0) | 3.7e-05 |
| b  temperature 0.6, 40 primed requests | 40 | strict_stop | 16/160 (10%, 6%-16%) | 2/160 (1%, 0%-4%) | -8.8 (-16.2 to -3.1) | 0.000967 |
| b  temperature 0.6, 40 primed requests | 40 | tool_call | 104/160 (65%, 57%-72%) | 128/160 (80%, 73%-85%) | +15.0 (+5.0 to +25.0) | 0.00384 |
| b  temperature 0.6, 40 primed requests | 40 | full_answer | 27/160 (17%, 12%-23%) | 27/160 (17%, 12%-23%) | +0.0 (-7.5 to +7.5) | 1 |
| b  temperature 0.6, 40 primed requests | 40 | short_no_call | 29/160 (18%, 13%-25%) | 5/160 (3%, 1%-7%) | -15.0 (-24.4 to -6.9) | 1.45e-05 |
| b  temperature 0.6, 40 primed requests | 40 | vague_no_call | 16/160 (10%, 6%-16%) | 2/160 (1%, 0%-4%) | -8.8 (-16.2 to -3.1) | 0.000967 |
| b  temperature 1.0, 40 primed requests | 40 | plan_then_stop | 37/160 (23%, 17%-30%) | 6/160 (4%, 2%-8%) | -19.4 (-28.8 to -10.6) | 3e-07 |
| b  temperature 1.0, 40 primed requests | 40 | strict_stop | 22/160 (14%, 9%-20%) | 3/160 (2%, 1%-5%) | -11.9 (-20.6 to -4.4) | 8.71e-05 |
| b  temperature 1.0, 40 primed requests | 40 | tool_call | 78/160 (49%, 41%-56%) | 121/160 (76%, 68%-82%) | +26.9 (+15.6 to +38.1) | 1.07e-06 |
| b  temperature 1.0, 40 primed requests | 40 | invalid_tool_call | 0/160 (0%, 0%-2%) | 1/160 (1%, 0%-3%) | +0.6 (+0.0 to +2.5) | 1 |
| b  temperature 1.0, 40 primed requests | 40 | full_answer | 30/160 (19%, 13%-26%) | 30/160 (19%, 13%-26%) | +0.0 (-9.4 to +10.0) | 1 |
| b  temperature 1.0, 40 primed requests | 40 | short_no_call | 52/160 (32%, 26%-40%) | 8/160 (5%, 3%-10%) | -27.5 (-38.8 to -16.2) | 1.32e-10 |
| b  temperature 1.0, 40 primed requests | 40 | vague_no_call | 28/160 (18%, 12%-24%) | 4/160 (2%, 1%-6%) | -15.0 (-24.4 to -6.2) | 7.33e-06 |
| c  40 tools declared | 11 | plan_then_stop | 39/240 (16%, 12%-21%) | 6/240 (2%, 1%-5%) | -13.8 (-19.4 to +0.0) | 1.59e-07 |
| c  40 tools declared | 11 | strict_stop | 32/240 (13%, 10%-18%) | 3/240 (1%, 0%-4%) | -12.1 (-16.7 to -2.3) | 1.67e-07 |
| c  40 tools declared | 11 | tool_call | 139/240 (58%, 52%-64%) | 175/240 (73%, 67%-78%) | +15.0 (-2.3 to +22.9) | 0.000759 |
| c  40 tools declared | 11 | full_answer | 53/240 (22%, 17%-28%) | 54/240 (22%, 18%-28%) | +0.4 (-5.9 to +8.0) | 1 |
| c  40 tools declared | 11 | extra_blocks | 1/240 (0%, 0%-2%) | 0/240 (0%, 0%-2%) | -0.4 (-1.2 to +0.0) | 1 |
| c  40 tools declared | 11 | short_no_call | 48/240 (20%, 15%-26%) | 11/240 (5%, 3%-8%) | -15.4 (-20.9 to -1.1) | 2.5e-07 |
| c  40 tools declared | 11 | vague_no_call | 35/240 (15%, 11%-20%) | 6/240 (2%, 1%-5%) | -12.1 (-17.1 to -3.4) | 1.91e-06 |
| d  after the user's answers (text is right) | 3 | correct | 160/160 (100%, 98%-100%) | 160/160 (100%, 98%-100%) | +0.0 (+0.0 to +0.0) | 1 |
| d  after a file read (a call is right) | 4 | tool_call | 96/96 (100%, 96%-100%) | 96/96 (100%, 96%-100%) | +0.0 (+0.0 to +0.0) | 1 |
| d  after a tool result (text is right) | 4 | over_call | 41/96 (43%, 33%-53%) | 33/96 (34%, 26%-44%) | -8.3 (-24.0 to +2.1) | 0.299 |
| d  after a tool result (text is right) | 4 | correct | 55/96 (57%, 47%-67%) | 64/96 (67%, 57%-75%) | +9.4 (-1.0 to +25.0) | 0.234 |
| e  system + tools, tools first | 21 | plan_then_stop | 89/320 (28%, 23%-33%) | 4/320 (1%, 0%-3%) | -26.6 (-32.7 to -14.3) | 8.8e-25 |
| e  system + tools, tools first | 21 | strict_stop | 63/320 (20%, 16%-24%) | 2/320 (1%, 0%-2%) | -19.1 (-25.5 to -6.0) | 4.8e-18 |
| e  system + tools, tools first | 21 | tool_call | 113/320 (35%, 30%-41%) | 187/320 (58%, 53%-64%) | +23.1 (+14.3 to +35.1) | 6.33e-09 |
| e  system + tools, tools first | 21 | invalid_tool_call | 1/320 (0%, 0%-2%) | 0/320 (0%, 0%-1%) | -0.3 (-1.9 to +0.0) | 1 |
| e  system + tools, tools first | 21 | unfinished | 1/320 (0%, 0%-2%) | 0/320 (0%, 0%-1%) | -0.3 (-1.9 to +0.0) | 1 |
| e  system + tools, tools first | 21 | full_answer | 92/320 (29%, 24%-34%) | 117/320 (37%, 31%-42%) | +7.8 (-4.8 to +15.3) | 0.0429 |
| e  system + tools, tools first | 21 | short_no_call | 113/320 (35%, 30%-41%) | 16/320 (5%, 3%-8%) | -30.3 (-36.9 to -19.0) | 3.74e-23 |
| e  system + tools, tools first | 21 | vague_no_call | 66/320 (21%, 17%-25%) | 6/320 (2%, 1%-4%) | -18.8 (-25.3 to -5.4) | 3.18e-15 |
| e  system + tools, system first | 21 | plan_then_stop | 90/320 (28%, 23%-33%) | 5/320 (2%, 1%-4%) | -26.6 (-36.2 to -6.5) | 4.3e-24 |
| e  system + tools, system first | 21 | strict_stop | 63/320 (20%, 16%-24%) | 4/320 (1%, 0%-3%) | -18.4 (-27.8 to -0.6) | 5.54e-16 |
| e  system + tools, system first | 21 | tool_call | 139/320 (43%, 38%-49%) | 230/320 (72%, 67%-77%) | +28.4 (+15.5 to +35.7) | 4.04e-13 |
| e  system + tools, system first | 21 | full_answer | 69/320 (22%, 17%-26%) | 81/320 (25%, 21%-30%) | +3.7 (-8.3 to +10.8) | 0.305 |
| e  system + tools, system first | 21 | short_no_call | 112/320 (35%, 30%-40%) | 9/320 (3%, 1%-5%) | -32.2 (-41.1 to -13.1) | 3.46e-28 |
| e  system + tools, system first | 21 | vague_no_call | 72/320 (22%, 18%-27%) | 7/320 (2%, 1%-4%) | -20.3 (-30.5 to -1.8) | 2.56e-16 |
| f  Hindi | 3 | plan_then_stop | 6/96 (6%, 3%-13%) | 0/96 (0%, 0%-4%) | -6.2 (-13.5 to -1.0) | 0.0288 |
| f  Hindi | 3 | strict_stop | 4/96 (4%, 2%-10%) | 0/96 (0%, 0%-4%) | -4.2 (-10.4 to +0.0) | 0.121 |
| f  Hindi | 3 | tool_call | 26/96 (27%, 19%-37%) | 19/96 (20%, 13%-29%) | -7.3 (-22.9 to +6.2) | 0.307 |
| f  Hindi | 3 | full_answer | 58/96 (60%, 50%-70%) | 75/96 (78%, 69%-85%) | +17.7 (-3.1 to +43.7) | 0.012 |
| f  Hindi | 3 | short_no_call | 12/96 (12%, 7%-21%) | 2/96 (2%, 1%-7%) | -10.4 (-25.0 to +1.0) | 0.00998 |
| f  Hindi | 3 | vague_no_call | 6/96 (6%, 3%-13%) | 2/96 (2%, 1%-7%) | -4.2 (-11.5 to +3.1) | 0.279 |
| f  Chinese | 3 | plan_then_stop | 53/96 (55%, 45%-65%) | 41/96 (43%, 33%-53%) | -12.5 (-34.4 to +8.3) | 0.112 |
| f  Chinese | 3 | strict_stop | 53/96 (55%, 45%-65%) | 41/96 (43%, 33%-53%) | -12.5 (-34.4 to +8.3) | 0.112 |
| f  Chinese | 3 | tool_call | 13/96 (14%, 8%-22%) | 38/96 (40%, 30%-50%) | +26.0 (+10.4 to +42.7) | 6.94e-05 |
| f  Chinese | 3 | full_answer | 3/96 (3%, 1%-9%) | 3/96 (3%, 1%-9%) | +0.0 (-6.2 to +5.2) | 1 |
| f  Chinese | 3 | short_no_call | 80/96 (83%, 75%-89%) | 55/96 (57%, 47%-67%) | -26.0 (-41.7 to -9.4) | 0.000127 |
| f  Chinese | 3 | vague_no_call | 80/96 (83%, 75%-89%) | 55/96 (57%, 47%-67%) | -26.0 (-41.7 to -9.4) | 0.000127 |
| f  Spanish | 3 | plan_then_stop | 11/96 (11%, 7%-19%) | 1/96 (1%, 0%-6%) | -10.4 (-18.8 to -3.1) | 0.00493 |
| f  Spanish | 3 | strict_stop | 8/96 (8%, 4%-16%) | 0/96 (0%, 0%-4%) | -8.3 (-14.6 to -3.1) | 0.00671 |
| f  Spanish | 3 | tool_call | 35/96 (36%, 28%-46%) | 37/96 (39%, 29%-49%) | +2.1 (-15.6 to +18.8) | 0.882 |
| f  Spanish | 3 | full_answer | 42/96 (44%, 34%-54%) | 51/96 (53%, 43%-63%) | +9.4 (-12.5 to +33.3) | 0.248 |
| f  Spanish | 3 | short_no_call | 19/96 (20%, 13%-29%) | 8/96 (8%, 4%-16%) | -11.5 (-22.9 to +3.1) | 0.0364 |
| f  Spanish | 3 | vague_no_call | 10/96 (10%, 6%-18%) | 1/96 (1%, 0%-6%) | -9.4 (-16.7 to -3.1) | 0.00958 |
| g  long context | 2 | plan_then_stop | 2/192 (1%, 0%-4%) | 0/192 (0%, 0%-2%) | -1.0 (-3.1 to +0.0) | 0.499 |
| g  long context | 2 | strict_stop | 2/192 (1%, 0%-4%) | 0/192 (0%, 0%-2%) | -1.0 (-3.1 to +0.0) | 0.499 |
| g  long context | 2 | tool_call | 1/192 (1%, 0%-3%) | 4/192 (2%, 1%-5%) | +1.6 (+0.0 to +5.2) | 0.372 |
| g  long context | 2 | full_answer | 186/192 (97%, 93%-99%) | 188/192 (98%, 95%-99%) | +1.0 (-2.1 to +5.2) | 0.751 |
| g  long context | 2 | short_no_call | 5/192 (3%, 1%-6%) | 0/192 (0%, 0%-2%) | -2.6 (-7.3 to +0.0) | 0.0609 |
| g  long context | 2 | vague_no_call | 2/192 (1%, 0%-4%) | 0/192 (0%, 0%-2%) | -1.0 (-3.1 to +0.0) | 0.499 |
| h  direct questions (a call is over-calling) | 16 | over_call | 42/192 (22%, 17%-28%) | 43/192 (22%, 17%-29%) | +0.5 (-5.7 to +7.3) | 1 |
| h  direct questions (a call is over-calling) | 16 | plan_then_stop | 14/192 (7%, 4%-12%) | 13/192 (7%, 4%-11%) | -0.5 (-5.7 to +5.2) | 1 |
| h  direct questions (a call is over-calling) | 16 | unfinished | 1/192 (1%, 0%-3%) | 1/192 (1%, 0%-3%) | +0.0 (-1.6 to +1.6) | 1 |
| h  ambiguous requests (either is fine) | 10 | plan_then_stop | 29/120 (24%, 17%-33%) | 16/120 (13%, 8%-21%) | -10.8 (-25.8 to +1.7) | 0.0464 |
| h  ambiguous requests (either is fine) | 10 | strict_stop | 10/120 (8%, 5%-15%) | 5/120 (4%, 2%-9%) | -4.2 (-14.2 to +5.0) | 0.286 |
| h  ambiguous requests (either is fine) | 10 | tool_call | 43/120 (36%, 28%-45%) | 49/120 (41%, 32%-50%) | +5.0 (-7.5 to +19.2) | 0.507 |
| h  ambiguous requests (either is fine) | 10 | unfinished | 1/120 (1%, 0%-5%) | 2/120 (2%, 0%-6%) | +0.8 (-1.7 to +5.0) | 1 |
| h  ambiguous requests (either is fine) | 10 | full_answer | 46/120 (38%, 30%-47%) | 53/120 (44%, 36%-53%) | +5.8 (-5.0 to +17.5) | 0.432 |
| h  ambiguous requests (either is fine) | 10 | short_no_call | 30/120 (25%, 18%-33%) | 16/120 (13%, 8%-21%) | -11.7 (-25.8 to +0.0) | 0.0323 |
| h  ambiguous requests (either is fine) | 10 | vague_no_call | 11/120 (9%, 5%-16%) | 5/120 (4%, 2%-9%) | -5.0 (-15.0 to +3.3) | 0.194 |
| i  renamed clarification tools | 24 | plan_then_stop | 30/192 (16%, 11%-21%) | 3/192 (2%, 1%-4%) | -14.1 (-24.5 to -5.7) | 5.12e-07 |
| i  renamed clarification tools | 24 | strict_stop | 10/192 (5%, 3%-9%) | 0/192 (0%, 0%-2%) | -5.2 (-10.9 to -1.0) | 0.00173 |
| i  renamed clarification tools | 24 | tool_call | 63/192 (33%, 27%-40%) | 140/192 (73%, 66%-79%) | +40.1 (+28.6 to +51.6) | 3.34e-15 |
| i  renamed clarification tools | 24 | full_answer | 84/192 (44%, 37%-51%) | 42/192 (22%, 17%-28%) | -21.9 (-32.3 to -10.9) | 7.29e-06 |
| i  renamed clarification tools | 24 | short_no_call | 45/192 (23%, 18%-30%) | 10/192 (5%, 3%-9%) | -18.2 (-29.2 to -8.9) | 3.29e-07 |
| i  renamed clarification tools | 24 | vague_no_call | 10/192 (5%, 3%-9%) | 1/192 (1%, 0%-3%) | -4.7 (-10.9 to +0.0) | 0.0106 |
| j  coding tasks | 16 | tool_call | 192/192 (100%, 98%-100%) | 192/192 (100%, 98%-100%) | +0.0 (+0.0 to +0.0) | 1 |
| k  reasoning | 10 | correct | 60/60 (100%, 94%-100%) | 60/60 (100%, 94%-100%) | +0.0 (+0.0 to +0.0) | 1 |
| k  knowledge | 10 | correct | 60/60 (100%, 94%-100%) | 60/60 (100%, 94%-100%) | +0.0 (+0.0 to +0.0) | 1 |
| k  writing | 10 | correct | 54/60 (90%, 80%-95%) | 55/60 (92%, 82%-96%) | +1.7 (+0.0 to +6.7) | 1 |
| k  writing | 10 | unfinished | 6/60 (10%, 5%-20%) | 5/60 (8%, 4%-18%) | -1.7 (-6.7 to +0.0) | 1 |
