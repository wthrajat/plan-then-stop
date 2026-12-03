# R3 progress: final multi-turn runs

## 17:48
- Read BRIEF_COMMON, PREREG, runs/NOTES, multiturn code, judge/NOTES, arms.json.
- Verified frozen hashes: judge.py 1ef6f9e2…, label_v2.py (v1.1) ffa20dac…, RUBRIC.md 45d97fbf…;
  judge prompt hash 85af3b4b9c45; user-sim version 39cb37de70c2. All match.
- Built run_final.py (4 arms interleaved, one 4-slot gate), label_final.py (judge + label_v2 +
  v1), analyze.py (Wilcoxon + clustered bootstrap from v2/stats), test_final.py (10 offline
  tests pass). Mock pipeline runs end to end.
- 17:46 started run_all.sh: dialogues 42×8×4 = 1,344 episodes, then agents 32×6×4 = 768, then
  labelling. Dialogue rate ≈ 12 episodes/min → about 2 h.

## 18:11
- Dialogues 201/1,344 done, balanced by arm (50-51 each). No failed episodes, no retries logged.
  End reasons so far: 194 delivered, 7 truncated (a turn hit the 2,000-token cap).
- Throughput fell from ~13 to ~6 episodes/min after the first 100 (median turn wall time 19 s
  including the queue; likely account contention from other runners). Dialogues ETA ≈ 21:15.

## 18:48
- Dialogues 492/1,344 (122-124 per arm). 0 failed episodes. Truncated episodes so far: base 6,
  dpo_pub 6, sft_full 9, prompt_rule_ex 10; turn cap 2 (base 1, sft_full 1). ~7-8 episodes/min,
  dialogues ETA ≈ 20:40.

## 19:18
- Dialogues 725/1,344. 0 failed episodes. ~7 episodes/min; dialogues ETA ≈ 20:50, then agents.

## 19:48
- Dialogues 978/1,344. 0 failed episodes. ETA ≈ 20:45, then agents.

## 20:18
- Dialogues 1296/1,344; agents 0/768 (not started). 0 failed episodes.

## 20:27
- Dialogues finished: 1,344/1,344 episodes, 0 failed. Usage (free id, $0.00): base 763k prefill/515k
  sampled, dpo_pub 650k/469k, sft_full 697k/501k, prompt_rule_ex 849k/505k, user-sim 198k/183k.
- Agents started (768 episodes).

## 20:48
- Agents 195/768. 0 failed episodes.

## 21:18
- Agents 409/768. 0 failed episodes. ETA ≈ 22:10, then labelling.

## 22:13
- Agents finished: 768/768, 0 failed.
- Dialogue labelling done: 3,115 turns; 1,833 labelled from structure, 1,279 by the judge,
  3 judge replies unparseable -> label_v2 fallback (2 of them hit the judge's 3,000-token cap).
- Agent labelling running: 5,512 turns, 759 need the judge.

## 22:25
- Labelling done: agents 5,512 turns (4,753 structure, 759 judge, 0 fallbacks).
- analyze.py run -> tables.md, analysis.json. results.md written. H5 supported; H2 holds for
  dpo_pub (and sft_full, prompt_rule_ex). Ledger total $0.00. Job complete.
