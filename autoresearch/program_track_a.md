# Autoresearch Program — Track A: CPU Tokenizer & Linearization Search

## Mission
Iteratively minimize spatial distortion in molecular tokenization/linearization on CPU (~10–30 s/iteration) while preserving 100% bijective round-trip losslessness and strict determinism.

## Scope & Immutability Contract
- **Single Mutable Target:** `src/molwarp/candidate_tokenizer.py`
  - Must expose `CandidateTokenizer` (or module-level `encode(mol)` / `decode(tokens)` plus a HuggingFace-compatible tokenizer interface: `tokenize`, `encode`, `decode`, `convert_tokens_to_ids`, `convert_ids_to_tokens`, `vocab_size`).
- **Immutable Evaluator:** `autoresearch/eval_track_a.py` (NEVER edit).
- **Immutable Invariants:** `tests/invariants/` (NEVER edit, weaken, skip, or xfail).
- **Immutable Splits:** `autoresearch/splits/` (frozen Bemis-Murcko validation split only; NEVER access any test split).

## Optimization Objective (Stage 4)
Minimize the mean **frozen Stage 3 MolWarp Spatial Distortion Functional** $\mathcal{W}^*$ (`molwarp_distortion_W`, `docs/MATH_SPEC.md` Section 5) on the frozen Bemis-Murcko validation subset (which explicitly includes macrocycles and bridged polycycles):

$$\text{val\_metric} = \frac{1}{N}\sum_{m \in \text{val}} \mathcal{W}^*(G_m, C_{\text{3D},m}, p_m) \qquad (\text{LOWER IS BETTER})$$

For diagnostics the evaluator still prints `legacy_composite:` ($0.45\bar{D}_{\text{2D,span}} + 0.25\bar{D}_{\text{2D,bw}} + 0.30\bar{D}_{\text{3D,Boltzmann}}$) and all sub-metrics:

- `norm_edge_span:` $\bar{D}_{\text{2D,span}}$ (deterministic atom-to-token edge span).
- `norm_bandwidth:` $\bar{D}_{\text{2D,bw}}$ (MinLA / ring-closure bandwidth).
- `boltzmann_3d_distortion:` $\bar{D}_{\text{3D,Boltzmann}}$ (3D through-space contact distortion).
- `molwarp_w_2d:` $\bar{\mathcal{E}}_{\text{2D}}/(1+\bar{\mathcal{E}}_{\text{2D}})$ (2D covalent free-energy component).
- `molwarp_w_3d:` $\bar{\mathcal{E}}_{\text{3D}}/(1+\bar{\mathcal{E}}_{\text{3D}})$ (3D conformational folding component).
- `mean_fertility:` mean $L / \max(n, 1)$.

Target: Beat all frozen baselines (**Canonical SMILES**, **SPE**, **SAFE**, **SELFIES**) on `val_metric` (`delta_pct < 0`).

The primary metric is `molwarp.measure.molwarp_distortion_W`, quantified-parity with `autoresearch/candidate_metric.py` (`a8a7d26`) to `< 1e-10`.

## Conformer Cache & Timing Contract
- Boltzmann 3D distances are shared through a deterministic conformer cache persisted at `autoresearch/artifacts/track_a_conformer_cache.pkl` (read-only fallback: `/home/raghav/molwarp/autoresearch/artifacts/track_a_conformer_cache.pkl`). A warm evaluation runs in ~1–3 s.
- `flops_or_ms_per_mol` measures **strictly** `encode(mol) + decode(tokens)` latency (`< 2.0 ms/mol` on CPU); conformer generation and distortion scoring are excluded from that timing.

## Hard Gates (Automatic DISCARD if ANY fail)
1. **`invariants_pass: true`**:
   - 100% `InChIKey(decode(encode(mol))) == InChIKey(mol)` **and** canonical isomeric SMILES round-trip match.
   - Strict preservation of stereochemistry (`@`/`@@`, `/`/`\`), formal charges, isotopes, and aromaticity.
   - 0% `[UNK]` tokens.
   - HuggingFace interface present (`tokenize`, `encode`, `decode`, `convert_tokens_to_ids`, `convert_ids_to_tokens`, `vocab_size`) with token↔id round-trip.
   - All frozen tests pass programmatically: `tests/invariants/test_*.py` when present, otherwise `tests/test_measure.py` + `tests/test_tokenizers.py` (fail-closed).
2. **Determinism**: Identical `encode(mol)` output across repeated invocations and for `Chem.RenumberAtoms(mol, reversed_order)` (atom-order invariance).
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
