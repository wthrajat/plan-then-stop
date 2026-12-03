# R3: final multi-turn runs (notes)

- Built: `run_final.py` (4 arms interleaved on v2/multiturn), `label_final.py` (frozen judge +
  label_v2 v1.1 + v1 label per turn), `analyze.py` (Wilcoxon + clustered bootstrap from
  v2/stats), `test_final.py` (10 offline tests), `run_all.sh`.
- How to run, results, deviations and cost: `results.md`, `DEVIATIONS.md`, `PROGRESS.md`.
- Sample sizes: the pre-registered 42×8 dialogues and 32×6 agent episodes per arm. H5's effect
  (−19.6 points, 31/0 scenarios) is far beyond what this design needs. H2 sits at a 98% ceiling,
  so more agent tasks (harder ones) would buy more than more samples.
- Open question: label_v2 v1.1 calls finished agent reports ("Fixed. The bug was…") a stop
  (21 turns); the judge does not. Worth a label_v2 fix if it is used on agent turns.
