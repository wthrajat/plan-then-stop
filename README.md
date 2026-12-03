# plan-then-stop

Code and data for "Cutting a Tool-Calling Failure from 15.6% to 0.5% in Inkling 2 Mini".

Inkling 2 Mini sometimes decides in its reasoning to call a tool, writes a short lead-in, and ends its turn with no call. This repo has the study that measures that failure, the DPO LoRA that fixes it, and the pre-registered evaluation of the fix against five alternatives.

- Paper: https://www.wthrajat.com/papers/plan-then-stop.pdf
- Post: https://www.wthrajat.com/blogs/plan-then-stop/
- Adapter: https://huggingface.co/wthrajat/Inkling-2-Mini-plan-then-stop-LoRA
- Pre-registration with file hashes: https://gist.github.com/wthrajat/0f33dfe5d737ffc0ad3413f7dffaf0aa

## Layout

| path | what |
|---|---|
| `pts.py` | entry point for the v1 study (sample, fork, swap, data, train, eval) |
| `sample.py`, `fork.py`, `swap.py`, `label.py`, `pairs.py`, `dpo_data.py`, `train.py`, `evaluate.py`, `extended.py` | the v1 pipeline: find the two decision tokens, build pairs, train, evaluate |
| `LAB_NOTEBOOK.md` | the full experiment history, including dead ends |
| `data/pairs-both-pub.train.jsonl` | the training pairs behind the published adapter |
| `data/dpo-both-run/` | config, metrics and checkpoints of that DPO run |
| `v2/PREREG.md` | the pre-registration: arms, data, labels, hypotheses, margins, statistics |
| `v2/evalset/` | the 290-case evaluation set (`cases_v2.jsonl`) and how it was built |
| `v2/judge/` | the frozen judge, the label rule, gold and holdout items |
| `v2/baselines/` | the alternative fixes and the two SFT baselines |
| `v2/multiturn/` | simulated dialogues and agent loops |
| `v2/bench/` | When2Call, BFCL, IFEval and GSM8K harnesses |
| `v2/stats/` | clustered bootstrap and power analysis |
| `v2/final/` | results of every registered run, each with `results.md` and `DEVIATIONS.md` |

Raw model replies are left out to keep the repo small. Every table in the paper traces to a `results.md` or `results.json` under `v2/final/`.

## Running it

Everything samples and trains through [Tinker](https://thinkingmachines.ai/tinker/), so you need a Tinker API key.

```sh
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env.tinker   # add your key
set -a && . ./.env.tinker && set +a
python -m unittest test_offline
```

The model is `thinkingmachines/Inkling-2-Mini`, rendered with `tml_v0`, with tool declarations before the system message. Commands for each stage are in `LAB_NOTEBOOK.md` and the `NOTES.md` file in each `v2/` folder. Some scripts still assume they run from inside this folder.

## Data sources

- WildChat-1M (`allenai/WildChat-1M`), ODC-BY: first turns used in the evaluation set.
- IN3 (`hbx/IN3`, from "Tell Me More!", arXiv 2402.09205), Apache-2.0: vague and clear tasks.
- `v2/bench/vendor/` holds adapted checker code from BFCL (Gorilla) and IFEval (Google Research), both Apache-2.0. Benchmark data is not included; download it from the original sources.

## License

Apache-2.0.


## Citation

```bibtex
@misc{khanduri2026planthenstop,
  title  = {Cutting a Tool-Calling Failure from 15.6\% to 0.5\% in Inkling 2 Mini through DPO at Two Decision Tokens},
  author = {Khanduri, Rajat},
  year   = {2026},
  url    = {https://www.wthrajat.com/papers/plan-then-stop.pdf}
}
```
