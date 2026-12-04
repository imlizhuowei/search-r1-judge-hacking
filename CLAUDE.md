# Handoff for Claude Code sessions on this repo

Reply to the user (李琢玮) in **Chinese**. She is a 2nd-year CS undergrad aiming for an LLM evaluation / agent
internship in Beijing; this project is her main resume item. Read LOG.md (newest rows on top) before acting.

## What this project is

A faithful reproduction of Search-R1 (Jin et al. 2025, arXiv 2503.09516) on verl: Qwen2.5-3B-Instruct learns,
with GRPO and an exact-match (EM) reward, to call a search tool (E5 + Wikipedia-2018 retriever) over multiple
turns. Then evaluation-oriented improvements (her target roles are LLM evaluation).

## Where things stand (2026-12-04)

- Retriever: fixed. Exact search on the GPU (`retriever/gpu_flat.py`), ~800 q/s, 0 errors under load.
- Base-model eval done (1000 fixed questions per test set, 6125 total, 0 search errors):
  avg EM 0.133 (paper: direct inference 0.134, RAG 0.270, Search-R1 GRPO 0.336).
  `results/eval_table.md`, `results/badcase_base_s1000.md`, `results/fabrication_base_s1000.md` on the server.
- Finding: the base model writes its own fake `<tool_response>` blocks in >=5.7% of outputs; EM does not
  penalise it (EM 0.172 with vs 0.142 without; confounded by 2wiki's two-choice questions). Known hole,
  `tests/test_verifier_qc.py` (xfail). Re-run `scripts/fabrication_check.py` after training to compare.
- Training does NOT fit on one A800: GPU peak 81.1/81.9 GB and Ray kills update_actor at 95% of the 120 GB
  container RAM (gpu_check6). Plan: **2 GPUs, FSDP over both** (`train.sh` now uses every visible GPU;
  the index stays on GPU 0). GPUs are scarce on this host; the user rents them in the console.

## Next steps

1. On a 2-GPU boot: `SKIP_BENCH=1 SECONDS_RUN=30 VLLM_MEM=0.25 RAY_OBJ_GB=6 SHUTDOWN=0 setsid nohup bash
   scripts/gpu_retriever_check.sh > /root/autodl-tmp/gpu_check7.log 2>&1 < /dev/null &` (3 training steps;
   gives step time -> estimate the 300-step cost from the measurement, not a guess).
2. If it passes: GRPO 300 steps (`scripts/on_boot.sh train`, EXP=grpo_em_s1 — move the old invalid
   `/root/autodl-fs/runs/grpo_em_s1` aside first), then `EVAL_TAG=grpo_em_s1 SAMPLE=1000 bash scripts/eval.sh`,
   badcase + fabrication_check on it, compare with base and the paper.
3. Improvements only after that; **she chooses which** (candidates in LOG/NEXT: EM vs LLM-judge, fixing the
   fabrication hole, eval stability/bootstrap/aggregation, trajectory analysis).

## Rules (from the user — follow them)

- **Never `git pull` / clone from GitHub on the server** (AutoDL's GitHub access hangs). Move code with
  `git bundle` + `scp` from this machine, then `git pull <bundle> main` on the server.
- **Secrets:** never read, print or copy `C:\Users\34560\.autodl_token` or any instance password. SSH with a key.
- **Money:** powering instances on/off and renting GPUs is done by the user in the AutoDL console. Ask before
  starting anything that burns GPU hours beyond the step she agreed to. Long chained runs are fine once agreed.
- She decides directions (which improvement, resume content). Give information and honest analysis, not
  reassurance; say plainly when an estimate is uncertain and what it rests on. Log predicted vs actual
  durations in LOG.md.
- After each stage, explain in plain Chinese what was done and why (she needs to answer interview questions
  about every part). No "Altman 第几条" reminder paragraphs.
- Record every run in LOG.md (date, config, result, conclusion). Commit with clear messages.

## Server facts / pitfalls

- Repo `/root/autodl-tmp/search-r1-judge-hacking`; data, index, runs on `/root/autodl-fs` (persistent, shared
  in the region); verl venv `/root/autodl-tmp/verl/.venv/bin/python`; retriever venv `/root/autodl-tmp/envs/retriever`.
- `free` inside the container shows the whole ~1 TB host; read `/sys/fs/cgroup/memory.current` instead.
- AutoDL's `/usr/bin/shutdown` greps `ps -ef` and fails when lines are cut narrow; use `scripts/poweroff.sh`
  (pgrep-based). Its narrow-width test (`COLUMNS=56 bash scripts/poweroff.sh narrow-test`) is still pending.
- Ray + vLLM + FSDP error messages often point away from the real cause; check memory (GPU and cgroup) and the
  rollouts (`/root/autodl-fs/runs/<exp>/rollouts`) before changing hyperparameters.
- Paper numbers and our differences (batch 64 x 300 steps vs 512 x 500, hermes tool format, 2048 tokens) are in
  `scripts/summarize_eval.py`; expect lower than the paper and explain the gap, don't hide it.
