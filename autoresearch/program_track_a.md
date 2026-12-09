# Autoresearch Program — Track A: CPU Tokenizer & Linearization Search

## Mission
Iteratively minimize spatial distortion in molecular tokenization/linearization on CPU (~10–30 s/iteration) while preserving 100% bijective round-trip losslessness and strict determinism.

## Scope & Immutability Contract
- **Single Mutable Target:** `src/molwarp/candidate_tokenizer.py`
  - Must expose `CandidateTokenizer` (or module-level `encode(mol)` / `decode(tokens)` plus a HuggingFace-compatible tokenizer interface: `tokenize`, `encode`, `decode`, `convert_tokens_to_ids`, `convert_ids_to_tokens`, `vocab_size`).
- **Immutable Evaluator:** `autoresearch/eval_track_a.py` (NEVER edit).
- **Immutable Invariants:** `tests/invariants/` (NEVER edit, weaken, skip, or xfail).
- **Immutable Splits:** `autoresearch/splits/` (frozen Bemis-Murcko validation split only; NEVER access any test split).

## Optimization Objective
Minimize the composite validation distortion metric `val_metric` computed on the frozen Bemis-Murcko validation subset (which explicitly includes macrocycles and bridged polycycles):

$$\text{val\_metric} = w_{\text{span}} \cdot \bar{D}_{\text{2D,span}} + w_{\text{bw}} \cdot \bar{D}_{\text{2D,bw}} + w_{\text{3D}} \cdot \bar{D}_{\text{3D,Boltzmann}}$$

where:
1. $\bar{D}_{\text{2D,span}}$: Mean normalized 2D topological edge span across bonded atom pairs under deterministic atom-to-token alignment.
2. $\bar{D}_{\text{2D,bw}}$: Mean normalized maximum graph bandwidth (MinLA / ring-closure span).
3. $\bar{D}_{\text{3D,Boltzmann}}$: Mean Boltzmann-averaged 3D non-bonded through-space contact distortion.

Target: Beat all frozen baselines (**Canonical SMILES**, **SPE**, **SAFE**, **SELFIES**) on `val_metric` (`delta_pct < 0`).

## Hard Gates (Automatic DISCARD if ANY fail)
1. **`invariants_pass: true`**:
   - 100% `InChIKey(decode(encode(mol))) == InChIKey(mol)` round-trip bijection.
   - Strict preservation of stereochemistry (`@`/`@@`, `/`/`\`), formal charges, isotopes, and aromaticity.
   - All `tests/invariants/` tests pass programmatically.
2. **Determinism**: Identical `encode(mol)` output across repeated invocations and across randomized input atom orderings (when canonicalization is required).
3. **Throughput Ceiling**: Mean `encode + decode` latency `< 2.0 ms/mol` on CPU (`flops_or_ms_per_mol < 2.0`).
4. **Single-File Scope**: `git diff --name-only HEAD~1..HEAD` touches **ONLY** `src/molwarp/candidate_tokenizer.py`.

## Simplicity Criterion
- Equal `val_metric` (within noise) with shorter, cleaner, or faster code -> **KEEP**.
- Marginal gain (`< 0.2%` improvement) requiring brittle regexes, molecule-specific special cases, or unreadable complexity -> **DISCARD**.

## Execution Protocol & Budget
- **Default Cap:** `MAX_ITERS=12` per direct Gemini 4 Neon `/goal` batch (or `MAX_ITERS=20` per parallel `herdr-core` (`hc`) DeepSeek worker batch).
- **Subprocess Timeout:** `timeout 600 python3 autoresearch/eval_track_a.py > autoresearch/run.log 2>&1`
- **Grep-Only Inspection:**
  ```bash
  grep -E "^(val_metric|baseline_metric|delta_pct|invariants_pass|flops_or_ms_per_mol|peak_vram_mb|runtime_sec):" autoresearch/run.log
  ```
- **Revert Rule:** Any non-improving, failed-invariant, timeout, or crashed iteration MUST be logged to `autoresearch/results_<tag>.tsv` and immediately reverted via `git reset --hard HEAD~1`.
