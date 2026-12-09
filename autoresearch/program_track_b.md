# Autoresearch Program — Track B: Single-GPU Fixed-Budget Model Search

## Mission
Iteratively improve downstream molecular language modeling and 3D property prediction under a strict fixed wall-clock (300 s) and logged iso-FLOPs budget on a single GPU, using vocabulary-independent validation metrics.

## Scope & Immutability Contract
- **Single Mutable Target:** `autoresearch/train_candidate.py`
- **Immutable Evaluator:** `autoresearch/eval_track_b.py` (NEVER edit).
- **Immutable Invariants:** `tests/invariants/` (NEVER edit, weaken, skip, or xfail).
- **Immutable Splits:** `autoresearch/splits/` (frozen Bemis-Murcko / Butina scaffold train & val splits ONLY; NEVER access any test split).

## Optimization Objective
Minimize a **vocabulary-independent** validation metric `val_metric` (lower is better):
- **Mode 1 (Causal LM):** `val_bp_atom` — validation bits-per-heavy-atom (total validation NLL in bits divided by total heavy atoms in the validation molecules), ensuring fair comparison across tokenizers with different vocabulary sizes and sequence lengths.
- **Mode 2 (3D Intensive QM9):** Mean validation MAE across global 3D electronic / conformational targets ($\Delta\epsilon$, $\mu$, $\langle R^2 \rangle$).

Every run MUST log exact training tokens processed, sequence length distribution, parameter count, and exact training FLOPs (`iso-FLOPs` accounting — never compare by epoch count alone).

## Hard Gates (Automatic DISCARD if ANY fail)
1. **`invariants_pass: true`**:
   - Frozen scaffold-split integrity verified (zero canonical SMILES overlap between train and val).
   - Zero access to any path containing `test`.
   - Exact FLOPs and token counts logged and finite.
   - Programmatic `tests/invariants/` verification passes.
2. **Strict Subprocess Timeout**:
   - Wall-clock training budget: `300 s`.
   - Hard kill timeout: `2x` budget (`600 s`). On timeout -> kill subprocess, log `status: timeout`, and immediately `git reset --hard HEAD~1`.
3. **VRAM Ceiling Check**:
   - `peak_vram_mb` must remain strictly below the configured GPU VRAM ceiling (default `22000 MB` for 24 GB class GPUs; configurable via `MOLWARP_MAX_VRAM_MB`). OOM or ceiling breach -> automatic `DISCARD`.
4. **Single-File Scope**: `git diff --name-only HEAD~1..HEAD` touches **ONLY** `autoresearch/train_candidate.py`.

## Simplicity Criterion
- Equal `val_metric` at equal or lower FLOPs with simpler architecture/training loop -> **KEEP**.
- Gain `< 0.2%` requiring unstable hyperparameter hacks or undocumented tricks -> **DISCARD**.

## Execution Protocol & Budget
- **Default Cap:** `MAX_ITERS=20` per DeepSeek `herdr-core` (`hc`) worker batch (designed for parallel/overnight worker loops with orchestrator auditing between batches).
- **Run Command:**
  ```bash
  timeout 600 python3 autoresearch/eval_track_b.py > autoresearch/run.log 2>&1
  ```
- **Grep-Only Inspection:**
  ```bash
  grep -E "^(val_metric|baseline_metric|delta_pct|invariants_pass|flops_or_ms_per_mol|peak_vram_mb|runtime_sec):" autoresearch/run.log
  ```
- **Revert Rule:** Any non-improving, failed-invariant, OOM, timeout, or crashed iteration MUST be logged to `autoresearch/results_<tag>.tsv` and immediately reverted via `git reset --hard HEAD~1`.
