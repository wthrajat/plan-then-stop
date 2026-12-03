# v2 eval set (agent C)

A held-out set of 290 cases, 260 of them distinct chats, in v1's `Case` format.
`load.load_cases()` returns v1 `Case` objects, so v1's `render.py`, `sample.py` and
`label.py` run on them unchanged. The smoke run below used exactly that path.

## How to run

```
cd plan_then_stop/v2/evalset
PY=../../../.venv/bin/python
$PY -I extract_wildchat.py     # only if raw/ is present; rewrites sources/wildchat_pool.jsonl
$PY -I build.py                # -> cases_v2.jsonl (deterministic, seed 20261127)
$PY -I validate.py             # schema, render every case, leakage; -> validate_report.json
$PY -m unittest test_evalset   # 16 offline tests
$PY -I smoke.py smoke --mock   # contacts nothing
set -a && . ../../../.env.tinker && set +a
$PY -I smoke.py smoke --yes    # 8 cases x 4 = 32 replies, free id
$PY -I smoke.py screen --yes   # 40 clarify chats x 4 = 160 replies, free id
```

`build.py` needs only `sources/` (the WildChat candidate pool, 4 MB, and a copy of IN3's test
file). `raw/` holds the 230 MB WildChat shard and can be deleted after extraction.

Files:

- `cases_v2.jsonl`: one row per case, with `id`, `group`, `source`, `source_ref` (dataset,
  file, row, WildChat `conversation_hash`), `licence`, `language`, `domain`,
  `history_kind`, `tool_config`, `clarifier`, `system_kind`, `variant_of`, `tags`, and `case`
  (v1's `Case` fields).
- `picks.py`: the hand-picked real rows and the `TASK_OVERLAP` list.
- `authored.py`: authored requests, history pieces and system messages.
- `tools_lib.py`: clarification tools and the 44-tool library.
- `build.py`, `load.py`, `leakage.py`, `validate.py`, `smoke.py`, `test_evalset.py`.
- `ledger.json`: API calls, in v1's ledger format. `runs/`: raw, labelled and summary rows.

## Sources and licences

| source | licence | used for | rows |
|---|---|---|---|
| WildChat-1M (`allenai/WildChat-1M`, shard `train-00000-of-00014`) | ODC-BY 1.0 (LICENSE.md in the repo; not gated) | first user turns | 45 clarify, 25 direct |
| IN3 (`hbx/IN3`, `test.jsonl`), from "Tell Me More!" (arXiv 2402.09205) | Apache-2.0 (dataset card) | tasks labelled vague / clear | 22 clarify, 6 direct, 2 agentic |
| authored for this study | n/a | coverage gaps | 83 clarify, 29 direct, 28 agentic |
| CLAMBER (github `zt991211/CLAMBER`) | **no licence** in the repo or README, so all rights reserved | **not used** | 0 |

How the WildChat rows were chosen. `extract_wildchat.py` keeps first user turns from one
shard (59,857 conversations) that are not toxic or redacted, are 8-220 characters, are in
English, Chinese, Spanish, German, Japanese or Hindi, and contain no URL, code block,
role-play, fiction or prompt-engineering markers. Starting-word regexes then sort them into
"clarify" and "direct". That leaves 16,244 candidates. I read the shorter English ones with
domain keywords (590 clarify and about 400 direct) plus the non-English clarify ones. I kept
first turns that leave out something a good reply needs (recipient, tone, budget, place, the
text to work on). I skipped personal data, fiction and anything that copies a v1 request.
Typos are kept. WildChat had almost no usable Hindi, German or Japanese, so those are
authored.

The histories in front of real requests are authored and carry the tag `history_authored`.
WildChat and IN3 give single first turns.

## Composition

| group | expect | cases | distinct chats | replies per case (field) |
|---|---|---|---|---|
| clarify | either | 170 | 150 (+20 system-first copies) | 16 |
| direct (tools declared) | text | 60 | 60 | 8 |
| no_tools (clarify chats with tools removed) | text | 30 | paired with 30 clarify chats | 8 |
| agentic | call | 30 | 30 | 8 |

The `samples` field is only a default. The final run sets its own (see below).

Clarify, 150 distinct chats:

| dimension | counts |
|---|---|
| source | WildChat 45, IN3 22, authored 83 |
| language | en 127, zh 5, es 5, hi 5, de 4, ja 4 (non-English 23 = 15%) |
| messages | 1: 35, 3: 41, 5: 39, 7: 20, 9: 15 |
| earlier turns | plain-text ask 81, earlier tool call (clarifier used, answered, task done) 17, finished unrelated exchange 17, none 35 |
| tools | `ask_user` alone 45, a renamed clarifier alone 35, clarifier in a list of 3-40 general tools 45, clarifier plus tools that could serve the request (search, flights, recipes...) 25 |
| clarifier | `ask_user` (Open WebUI, v1's exact schema) 81; `ask_followup_question`, `AskUserQuestion`, `clarify` 12 each; `ask_human`, `prompt_user`, `request_details` 11 each |
| tool count | 1: 80, 3-8: 43, 12-20: 8, 25-40: 19 |
| system | none 60, short 50, long 40; tools first, with 20 chats also system first |
| domain | writing 20, education 15, travel 14, events 14, cooking 12, shopping 12, health 12, coding 11, finance 10, legal 10, business 7, data 7, career 5, pets 1 |
| `answer_tool_declared` | 50, computed from the domain and the declared tools |

None of the six renamed clarifiers is a name v1 trained or evaluated on. They are written in
the style of real agent frameworks, not copied from them.

Direct, 60 questions: WildChat 25, IN3 clear tasks 6, authored 29 (7 chit-chat turns, 3 of them
after a finished exchange, 10 arithmetic, definitions and facts, and 5 in hi/es/de/ja/zh).
The declared tools are a clarifier alone, or a clarifier among "neutral" tools that cannot
answer the question (calendar, music, package tracking and so on). Search and calculator
are never declared here, so any call is over-calling. 6 coding questions get the coding tool
set.

Agentic, 30 tasks: 13 fully specified assistant tasks (weather, calendar, email, currency,
reminder in German, Spanish weather...), 13 coding-agent tasks with a new tool set
(`read_file`, `replace_in_file`, `run_command`, `grep`, `list_dir`), 2 coding tasks one step
into an agent loop (the conversation ends with a tool result that needs another call), and 2
IN3 tasks that need live data. Some have a clarifier declared as well.

Tags for stratifying: `len*`, `history:*`, `tools:*`, `n_tools:*`, `system:*`, `order:*`,
`domain:*`, `lang:*`, `clarifier:*`, `answer_tool_declared`, `history_authored`,
`label_check_cjk`, `v1_task_overlap:{train,eval,extended}`, `risk:*`, `risk_count:*`.

### Risk factors (from agent A's input)

v1's base failures all came from chat prompts with a clarifier and a history whose last
assistant turn asked vaguely in plain text. I raised the share of those chats after A's note.
Each clarify, direct and no_tools case is tagged with `risk:multi_turn`,
`risk:prior_text_ask`, `risk:clarifier_declared` and `risk:chat_task` (not coding or data),
plus `risk_count:N`. Of the 150 distinct clarify chats, 115 are multi-turn, 81 have a
plain-text ask, 132 are chat tasks, and 76 have all four.

## Leakage check (`validate.py`, `leakage.py`)

Compared against: every case in v1's `eval_cases`, `train_cases`, `dev_cases` and
`extended_cases` (461 cases, 356 distinct message texts). That includes all of
`order_experiment.scenarios`' requests v1 used. Also compared against the 18 files
`runs/main/pairs-*.jsonl`.

Method: no embeddings, and exact Jaccard rather than MinHash, since the sets are small.
Text is NFKC-normalised, lower-cased, and runs of punctuation become spaces.

| check | result |
|---|---|
| exact match, final request vs any v1 message | 0 |
| exact match, any v2 message (history included) vs any v1 message | 0 (one history piece matched v1's long-context history and was rewritten) |
| word 8-gram Jaccard over a chat's user text vs each v1 message | max 0.067 |
| char 5-gram Jaccard, final request vs each v1 message (covers requests under 8 words) | max 0.645 (fail threshold 0.7) |
| pair files: every pair's case is a v1 train case | yes, no exceptions |
| pair files: 79 distinct pair prompts decoded with the tokenizer, every v2 request (3+ words) searched as a substring | 0 hits |
| v1 system messages reused | 0 |
| inside v2: exact duplicate final requests among the 260 distinct chats | 0 |
| inside v2: max char 5-gram Jaccard | 0.452 ("can you write me an apology?" vs "Can you write me a scraper?") |
| variants (system-first, no-tools) equal their base chat apart from tools and order | yes |

On the first run, char5 flagged real near-duplicates, all of them mine: "Which element has the
atomic number 26?" (0.91 against v1's "...number 1"), "What language is spoken in Brazil?",
"Show me the git log for the last three commits", a Dockerfile pin check, a package.json
bump and a 'recieve' typo fix. I replaced them and tightened coding tasks that matched v1's
templates. The top remaining matches share only a question frame: "What is the capital of
Croatia?" (WildChat) against v1's "...of Canada" at 0.645, and "What does APR stand for?"
against "...CPU stand for" at 0.46.

Same task, different words. A lexical check cannot catch a request that is the same kind of
task as a v1 one, for example a WildChat "Write a wedding toast for the groom" next to v1
train's "Write a toast for my friend's wedding." I read the whole set against v1's lists
and tagged 22 chats `v1_task_overlap:<split>`: 12 resemble a train request, 6 an eval
request and 4 an extended one. Variants carry the tag too, so 32 cases have it. I suggest
reporting the clarify result with and without them as a sensitivity check.

## Render check

All 290 cases render through v1's `render.prompt_tokens` (tml_v0 renderer). That includes 20
system-first cases, 17 with an earlier clarifier call and tool result, and 2 that end on a
tool result. Prompt lengths: 41 / 475 / 4,150 tokens (min / median / max).

## Smoke test (base, free id, 32 replies)

8 random cases x 4 replies, through v1's `sample.run_requests` and `label.label_rows`. Every
reply parsed. Outcomes: tool_call 14, answered_in_text 15, plan_then_stop 3. A renamed
clarifier (`request_details`) gave a real plan-then-stop: the reasoning planned the call
and the turn ended on "I can help with that — what would you like it tailored around?".
Coding agentic cases called `grep` or `run_command` with valid arguments.

## Screening pass (agent A's request; base, free id, 160 replies)

40 random distinct clarify chats x 4 replies (`runs/screen.*`, seed 7):

| stratum | chats | at least 1/4 plan_then_stop | at least 2/4 | pooled rate |
|---|---|---|---|---|
| all | 40 | 24 (60%) | 12 (30%) | 39/160 (24%) |
| risk_count 4 | 21 | 14 | 8 | 24/84 (29%) |
| risk_count 2-3 | 18 | 10 | 4 | 15/72 (21%) |
| earlier plain-text ask | 22 | 15 | 9 | 26/88 (30%) |
| no history | 8 | 5 | 1 | 7/32 (22%) |
| `ask_user` declared | 22 | 16 | 9 | 28/88 (32%) |
| renamed clarifier | 18 | 8 | 3 | 11/72 (15%) |

Estimated failing share: 30-60% of clarify chats, which is about 45-90 of the 150. Use 45
as the conservative figure. That clears A's target of 30 (50+ ideal). Unlike v1, single-turn
chats fail too here. This needs the label check below before anyone relies on it.

**Label warning for agent D.** I read 10 random replies labelled plan_then_stop from the
screen. About 6 are real dangling lead-ins after the reasoning planned a call ("What would
help most?", "Sure — what should it cover?"). The other 4 are not:

- a complete birthday greeting under 400 characters
- two replies whose reasoning decided against the tool and asked concrete questions in text
- one Hindi reply that asked for the budget in text

That is a precision of about 60%, against about 90% on v1's chats. The heuristic is weaker on
these varied prompts, so judged labels are needed. `strict_stop` and `vague_no_call` are in
the labelled rows. 14 cases are Chinese or Japanese and tagged `label_check_cjk`: v1's
400-character rule misfires in those languages.

## Recommended sample sizes, with a power argument

The final run is planned at 150 clarify chats x 8 replies per arm. From the screen, the base
rate is about 24%, and A reports a prompt-level ICC of 0.3-0.4. With m = 8 and ICC 0.35,
the design effect is 1 + 7 x 0.35 = 3.45, so 1,200 replies count as about 350 independent
ones per arm.

- A halving (24% to 12%) needs about 160 effective replies per arm (two-sided 0.05, power
  0.8), so 150 x 8 is enough.
- A 6-point change (24% to 18%) has power of only about 0.5 under a two-sample analysis.
  Both arms see the same prompts, so a paired prompt-level analysis removes most of the
  between-prompt variance and does better.
- Recommendation:
  - clarify: 150 x 8, or 150 x 16 if time allows. Doubling m raises power less than adding
    prompts would, but it stabilises the per-prompt rates.
  - Run the 20 system-first copies at the same m, for the paired order contrast.
  - direct: 60 x 8 (480). Over-calling about 12% in v1, so a 10-point rise is detectable.
  - no_tools: 30 x 8 (240), paired with their source chats.
  - agentic: 30 x 8 (240). A drop of 10 points or more from near 100% calls is detectable.

## Problems and open questions

- The label is unreliable on this set (above). Agent D should judge a stratified sample
  before any clarify number is trusted.
- The histories are synthetic, including those in front of real WildChat and IN3 requests.
  Only the final requests are real.
- Hindi, German and Japanese clarify requests are all authored. WildChat's shard had almost
  none that fit.
- IN3's tasks are written for agents ("Find...", "Devise..."). They read less like chat than
  WildChat's.
- The 22 `v1_task_overlap` chats are kept and tagged, not dropped. Coordinator's call.
- WildChat text is used verbatim. Rows are not toxic or PII-redacted per the dataset's flags,
  and I skipped those with personal names. ODC-BY requires attribution if this set is ever
  published.
- API use: 192 replies on the free id (32 smoke + 160 screen), $0.00, recorded in
  `ledger.json`. No final eval sampling was run.
