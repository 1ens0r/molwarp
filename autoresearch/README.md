# `autoresearch/` — Two-Track Autonomous Optimization Harness

Karpathy-style hypothesis -> edit -> commit -> fixed-budget eval -> keep/revert loops.

## Contents
- `program_track_a.md` — Track A spec: CPU tokenizer & linearization distortion search (`MAX_ITERS=12` direct or `20` per DeepSeek worker). **Single mutable target:** `src/molwarp/candidate_tokenizer.py`.
- `program_track_b.md` — Track B spec: Single-GPU 300s fixed-budget model search at logged iso-FLOPs. **Single mutable target:** `autoresearch/train_candidate.py`.
- `eval_track_a.py` — **Immutable** CPU evaluator (verifies `tests/invariants/`, 100% `InChIKey` bijection, determinism, `< 2.0 ms/mol`, emits grep-able metrics).
- `eval_track_b.py` — **Immutable** GPU evaluator (verifies zero train/val leakage, `tests/invariants/`, 2× hard timeout, VRAM ceiling, exact FLOPs logging).
- `train_candidate.py` — **Single mutable target for Track B** (baseline PyTorch runner matching `eval_track_b.py` CLI).
- `audit_branch.py` — Anti-reward-hacking branch auditor (verifies single-file scope, invariant immutability, and fresh reproducibility).
- `splits/` — Frozen Bemis-Murcko scaffold validation/training splits (`track_a_val.smi`, `track_b_train.jsonl`, `track_b_val.jsonl`, `split_manifest.json`). **Never add or read held-out test splits here.**

## Rules for LLM Agents
1. NEVER edit `eval_track_a.py`, `eval_track_b.py`, `audit_branch.py`, `splits/`, or `tests/invariants/`.
2. Redirect eval output to `> autoresearch/run.log 2>&1` and inspect only grep-able metric lines.
3. Log every iteration to untracked `autoresearch/results_<tag>.tsv` and revert non-improving commits with `git reset --hard HEAD~1`.
