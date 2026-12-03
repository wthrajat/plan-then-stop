# v2 / bench: standard benchmarks on Inkling 2 Mini (agent E, phase 1)

## What is here

| file | what it does |
|---|---|
| `bench_common.py` | rendering (v1 `tml_v0` renderer, tools before system), parsing of the model's blocks, Tinker sampling (free id, max 4 concurrent, v1 back-off), item selection, ledger and budget guard, paired McNemar, sample-size formula, the shared CLI |
| `bfcl.py` | BFCL v4: simple_python, multiple, parallel (+ parallel_multiple optional), irrelevance, live_irrelevance |
| `when2call.py` | When2Call, generation-style with the official judge prompt |
| `ifeval.py` | IFEval, strict and loose, prompt- and instruction-level |
| `gsm8k.py` | GSM8K test, fixed random slice, lm-eval `gsm8k-cot-llama` prompt and filters |
| `test_bench.py` | 23 offline tests (mock sampling; nothing contacts Tinker) |
| `vendor/` | the official checkers (see Sources) |
| `data/` | the official data files, pinned (see Sources) |
| `_deps/` | pure-Python deps for IFEval (langdetect 1.0.9, nltk 3.10.4 + punkt_tab, immutabledict, absl-py), installed with `uv pip install --target`, appended to `sys.path` so the shared venv is untouched |
| `runs/live/<bench>/` | `<arm>.raw.jsonl` (one row per reply: item id, arm, sample, raw tokens, decoded text, parsed blocks, stop reason, timestamps), `<arm>.scored.jsonl`, `<arm>.summary.json` |
| `ledger.json` | this folder's Tinker usage, v1 format |

## How to run

```bash
cd plan_then_stop/v2/bench
set -a && . ../../../.env.tinker && set +a
PY=../../../.venv/bin/python
$PY -m unittest test_bench                       # offline, ~3 s
$PY bfcl.py run --arm base --per-category 3 --yes  # smoke
$PY bfcl.py run --arm both-pub --per-category 3 --yes \
    --model-path tinker://9d8b6d22-a083-59df-8b3a-946d849481f2:train:0/sampler_weights/000005
$PY bfcl.py compare --base base --arm both-pub     # paired McNemar per metric
```

Same flags for `when2call.py` / `ifeval.py` / `gsm8k.py` (`--n N` instead of `--per-category`).
`--mock` runs everything against a local stub. Runs resume: finished items are never re-sampled.
Same `--seed` and `--n` give the same items for every arm (paired design). Every arm is sampled
on the free id; a LoRA is passed as its sampler path.

## Sampling settings (same for every arm)

- **Effort 0.9.** It is the renderer's default and the effort every v1 adapter was trained and
  evaluated at, so the benchmarks measure the model as v1 used it. A lower effort would shorten
  runs but test a setting the adapter never saw; a higher one changes nothing we need.
- **Temperature 0 (greedy), seed 0, one reply per item.** IFEval (lm-eval `do_sample: false`),
  GSM8K (lm-eval) and BFCL (leaderboard runs at temperature 0.001) all expect greedy decoding.
- **max_tokens:** 4096 for BFCL and When2Call, 8192 for IFEval and GSM8K. Thinking counts
  against it; only the visible text block is scored.
- Prompts are token ids rendered locally, so no server chat template or tool grammar is involved.

## Sources, versions, licences

| benchmark | data | checker / scoring | licence |
|---|---|---|---|
| BFCL v4 | `bfcl-eval` 2026.3.23 wheel from PyPI (sha256 `3bb6dfa5…`), = gorilla commit `6ea5797` (2026-03-23); spot-checked byte-identical to GitHub at that commit | `ast_checker.py` vendored; only imports and the model-name lookup in `convert_func_name` replaced (`vendor/bfcl/ast_checker_upstream.py` is the untouched original). `_cast_to_openai_type`, `GORILLA_TO_OPENAPI`, the language hint, `is_empty_output`, `is_function_calling_format_output` copied verbatim into `vendor/bfcl/bfcl_utils.py` | Apache-2.0 |
| When2Call | `NVIDIA/When2Call` commit `ecc8d42` (2025-04-29): `when2call_test_llm_judge.jsonl` (300) and `when2call_test_mcq.jsonl` (3,652); identical to HF `nvidia/When2Call` rev `0582f77` | `JUDGE_PROMPT`, retry message, tool conversion and aggregation ported from `evaluation/llm_as_a_judge/*.py` at that commit | code Apache-2.0, data CC-BY-4.0 (HF card) |
| IFEval | HF `google/IFEval` rev `966cd89` (541 prompts, 834 instructions), the file lm-eval reads | lm-eval-harness `lm_eval/tasks/ifeval` at commit `d6de816` (`instructions*.py`, `utils.py`), only import paths changed | Google code Apache-2.0, data Apache-2.0, lm-eval MIT |
| GSM8K | HF `openai/gsm8k` rev `740312a`, `main/test` (1,319), converted to JSONL | lm-eval `gsm8k-cot-llama.yaml` at `d6de816`: prompt text, both regex filters, `regexes_to_ignore`, `ignore_case` | MIT |

Checker validation:

- **IFEval:** the official GPT-4 responses shipped with Google's code
  (`input_response_data_gpt4_20231107_145030.jsonl`) score 77.08 / 83.69 / 79.48 / 85.49
  (prompt strict, inst strict, prompt loose, inst loose) with the vendored checker; the paper's
  Table 3 says 76.89 / 83.57 / 79.30 / 85.37. The gap is 1 prompt and 1 instruction out of
  541 / 834. A likely cause: one prompt (key 2785) was edited after the paper ("at least 3
  placeholders" became "at least one placeholder"); the GPT-4 file and the HF file have the new
  wording, the GitHub `input_data.jsonl` the old. Tested in `test_bench`.
- **BFCL:** no official checker unit tests exist to replay, so the vendored checker is run on the
  official possible answers: the first allowed value of every parameter passes on 984 of the 988 AST
  items without nested-dict answers (the 4 misses are artefacts of that crude answer builder); wrong values, wrong names, text replies and
  reordered parallel calls behave as the checker intends (tests).
- **When2Call judge:** in the smoke run all 8 judge verdicts parsed on the first try, and all 8
  match my own reading of the replies. That is a sanity check, not a validation (see open
  questions).
- **GSM8K:** extraction and matching unit-tested on `$1,234.`, `#### 18`-style targets, and
  no-match cases.

## Smoke results (base model, phase 1)

All on the free id, base model, effort 0.9, temperature 0, item seed 0. 63 replies + 8 judge
calls. Billed $0.00 (`ledger.json`).

| benchmark | n | score | truncated (hit the cap) | wall time |
|---|---|---|---|---|
| BFCL simple_python | 3 | 2/3 (one wrong value: progression `[C,F,G,C]` for "C, F and G") | | |
| BFCL multiple | 3 | 3/3 | | |
| BFCL parallel | 3 | 3/3 | | |
| BFCL irrelevance | 3 | 3/3 (no call attempted) | 1 (looped; no call, so a pass) | |
| BFCL live_irrelevance | 3 | 3/3 (no call attempted) | | |
| BFCL, all 15 | 15 | 14/15; unweighted category mean 93% | 1/15 | 24 s |
| When2Call (judge subset) | 16 | 12/16 = 75%; tool_call 5/5, request_for_info 4/6, cannot_answer 3/5; macro-F1 0.60 | 1/16 | 52 s |
| When2Call over-call (call when gold is not a call) | 11 | 2/11 | | |
| When2Call judge calls | 8 | 8/8 verdicts parsed first time, 0 retries | | |
| IFEval prompt strict / loose | 16 | 13/16 = 81% / 14/16 = 88% | 0/16 | 60 s |
| IFEval instruction strict / loose | 26 instr. | 23/26 = 88% / 24/26 = 92% | | |
| GSM8K strict-match / flexible-extract | 16 | 16/16 / 16/16 | 0/16 | 22 s |

Median reply length (tokens, thinking included): BFCL 328, When2Call 496, GSM8K 326, IFEval
956. The three IFEval misses are real misses on reading the replies (an upper-case "P.S." in an
all-lowercase answer, commas in a no-comma answer, a highlight split over two lines).

Commands (in `logs/smoke_*_base.log`):

```bash
$PY bfcl.py run --arm base --per-category 3 --yes
$PY when2call.py run --arm base --n 16 --yes
$PY gsm8k.py run --arm base --n 16 --yes
$PY ifeval.py run --arm base --n 16 --yes
```

What the smoke run shows, beyond "parsing and scoring work end to end":

- **Greedy decoding loops.** 1/15 BFCL and 1/16 When2Call replies hit the 4096-token cap inside
  a repeating thought (`"1764-65 MVP was Jerry West. 1763-64 MVP was Jerry West. ..."`,
  `"Also "Le musée de la Chasse"? Not needed."` over and over). A bigger cap would not end these
  loops. Truncation is reported per benchmark and counts as a failure where the benchmark would
  (no call on an AST item, no answer on When2Call); on irrelevance a looping reply makes no call
  and so passes by the official rule. Truncation rate is itself worth comparing between arms.
- When2Call: tool_call items 5/5; 2 over-calls in 11 non-call items (a `list_servers` call where
  the gold is request_for_info, and a call where the gold is cannot_answer). This is the metric
  most relevant to the adapter.

## Recommended sizes for the final run

The paired McNemar test needs `n ≈ (1.96·√d + 0.84·√(d − δ²))² / δ²` items to detect a drop of
δ with 80% power at two-sided 0.05, where d is the share of items on which base and adapter
disagree (Connor 1987, `bench_common.mcnemar_items_needed`). Simulated with the exact McNemar
test the formula gives 0.76-0.78 power, so add ~10%.

Items needed for δ = 3 points:

| discordance d | 3% | 4% | 6% | 8% | 10% | 15% | 20% |
|---|---|---|---|---|---|---|---|
| items | 260 | 347 | 521 | 696 | 870 | 1,306 | 1,742 |

d is unknown until the adapter is run; greedy replies of a 5-step LoRA should differ on a
minority of items, but When2Call and IFEval are more fragile than GSM8K. Smallest drop detectable
(80% power) if each benchmark is run in full:

| benchmark | full n | d = 4% | 6% | 10% | 15% | 20% |
|---|---|---|---|---|---|---|
| BFCL AST (simple 400 + multiple 200 + parallel 200) | 800 | 2.0 | 2.4 | 3.1 | 3.8 | 4.4 |
| BFCL irrelevance (240 + live 884) | 1,124 | 1.7 | 2.0 | 2.6 | 3.2 | 3.7 |
| When2Call, official judge subset | 300 | 3.2 | 3.9 | 5.1 | 6.2 | 7.2 |
| When2Call, generation on the MCQ file | 3,652 | 0.9 | 1.1 | 1.5 | 1.8 | 2.1 |
| IFEval (prompt level) | 541 | 2.4 | 2.9 | 3.8 | 4.7 | 5.4 |
| GSM8K test | 1,319 | 1.5 | 1.9 | 2.4 | 3.0 | 3.4 |

Recommendation: **run every benchmark in full.** Sampling is free and the harness resumes, so
the only cost is wall time (at 4 concurrent the smoke run took 1.4-1.6 s per item for BFCL and GSM8K,
3-4 s for When2Call and IFEval: a full arm of all four is roughly 5-6 hours, most of it
When2Call). Concretely:

- BFCL: all 400 simple_python, 200 multiple, 200 parallel, 240 irrelevance, 884
  live_irrelevance (1,924 replies per arm). Primary over-calling metric: irrelevance +
  live_irrelevance pooled.
- When2Call: generation-style on all 3,652 MCQ-file items (the 300 judge items are a subset and
  are reported separately); half the smoke replies (8/16) needed a judge call.
- IFEval: all 541. A 3-point regression is only detectable if d ≤ ~6%; say so if it is not.
- GSM8K: all 1,319 (near ceiling: 16/16 in the smoke run, so d should be small).
- Before the adapter arm, run **base twice** on a 200-item slice of each benchmark: greedy
  decoding on a shared server may not be bit-identical, and the base-vs-base discordance is the
  noise floor any adapter difference has to clear.

## Known deviations from the official protocols

- **All:** prompts carry Inkling's effort line (`Thinking effort level: 0.9`) from the renderer,
  and the model thinks before answering; only the visible text block (or the tool-call blocks)
  is scored. max_tokens is far above lm-eval's IFEval default (1280), because thinking counts.
- **BFCL:** native function calling through Inkling's own tool declaration, with no system
  prompt, the same as the leaderboard's FC mode. Tool names keep their dots (the official OSS/OAI
  FC conversion swaps "." for "_" and maps back); here they are declared unchanged so no mapping
  is needed. Single-turn categories only; no Java/JavaScript, multi-turn, live AST or web/memory
  categories. The official FC handler takes the first `question` turn; so does this one.
- **When2Call:** the judge is Inkling 2 Mini base (free id, temperature 0, effort 0.9), not GPT-4o:
  no OpenAI key is available and none was requested. It is the same judge for every arm, so the
  paired comparison stays fair, but its absolute accuracy is unvalidated. Replies with a tool-call
  block are labelled tool_call from their structure, without the judge (the official script turns
  the call into JSON text and asks the judge). The verdict parser also accepts a verdict wrapped
  in a code fence (official: `json.loads` only, then one retry; the retry is implemented).
  Truncated replies are labelled `truncated` without a judge call (official would send the empty
  content). Optional `--split mcq` runs the generation protocol on the MCQ file, which the paper
  scores by log-likelihood instead; the log-likelihood MCQ protocol itself is not implemented.
- **IFEval:** uses the HF prompt file (lm-eval's), which differs from Google's GitHub file in one
  prompt (key 2785). Responses are the visible text only.
- **GSM8K:** zero-shot; the `gsm8k-cot-llama` task is 8-shot by default. lm-eval's stop strings
  are replaced by the model's end-of-turn token.

## Open questions for the coordinator

1. When2Call judge: is Inkling-as-judge acceptable, or should the judge agent (D) validate it on a
   blinded sample (e.g. 100 replies hand-labelled), or should a stronger judge be approved?
2. Greedy loops: keep greedy (official), or switch all arms to the model's usual sampling
   (temperature 1.0) with k replies per item and a clustered test? Greedy is what the benchmarks
   specify; loops then show up as truncation, which the summaries report.
3. Which adapters to run (published `9d8b6d22…/sampler_weights/000005`, the seed replicas, the
   v2 baselines), and whether the base-twice noise-floor run is wanted.
