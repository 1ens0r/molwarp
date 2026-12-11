# `molwarp` Scientific Status & Google Colab One-Shot Handoff (`HANDOFF.md`)

**Repo:** `https://github.com/1ens0r/molwarp` (`research/rigorous-v3`)  
**Status:** Local CPU Stages 0–4 **COMPLETE AND VERIFIED** — ready for the single, pre-registered, one-shot Google Colab GPU run (`notebooks/molwarp_oneshot.ipynb` + `experiments/manifest.json`).  
**Non-Negotiable Guardrails:**
1. Frozen v1 files (`src/molwarp/measure.py`, `src/molwarp/tokenizer.py`, `formal/MolWarpMetric.lean`, `formal/lean-toolchain`), `tests/invariants/`, and `data/locked_test/` are **0 bytes modified**.
2. **NEVER** read, tune on, or evaluate on `data/locked_test/` or `data/processed/moleculenet/*/test_locked.parquet` until all validation runs complete and the repo is tagged (`--mode locked_test_final --confirm-frozen-tag`, single-shot lockfile enforced).
3. All numbers below are generated deterministically from raw JSON/CSV result files; literature numbers (Table A in `docs/SOTA_AND_NOVELTY.md`) are strictly separated from protocol-matched reproductions (Table B).

---

## 1. Verified Audit & Stage-by-Stage Ledger (Including Negative Results)

### Prior Rounds (Verified Constraints — Corrected from Earlier Inflated Summaries)
- **Frozen $W^*$ (v1, `src/molwarp/measure.py`):** Correlated `+0.965` with fertility, failed syntax-inflation and unit-scale invariance, achieved negative partial Spearman controlling `fertility + seq_len` (`-0.220` Wave-1, `-0.091` Phase 4, `-0.332` Stage 1 clean), and frozen `MolWarpTokenizer` v1 failed bijection on `9/2,000` ZINC250k and `14/2,000` Macrocycles (`Cl -> C[UNK]`).
- **Heuristic $W_{\text{v2}}$ (v2, `src/molwarp/measure_v2.py`):** **FAILED KC3** across all three panels in `experiments/results/phase4/phase4_metric_validity.md` (negative leave-one-tokenizer-out $R^2 = -0.486$ on fresh Phase 4 runs, `-0.720` on Wave-1), relied on hardcoded grammar-specific ring penalties violating vocabulary-relabeling invariance, and confounded `molwarp_v2_glyph` with atomic bracket tokens.
- **Earlier v2 Pilots:** Used 1 seed on `tiny` (`~100k` params, `~200–380` steps), omitted DeepSMILES and true Ucak Atom-in-SMILES, lacked vocab-size sweeps for BPE baselines, and exhibited LR rank flips (Kendall $\tau$ down to `-0.1636` on QM9).

### Rigorous v3 Rebuild (Branch `research/rigorous-v3`)

1. **Stage 0 — Literature, SOTA Separation & Gate 0 (`docs/SOTA_AND_NOVELTY.md`):**
   - Cataloged 21 prior-art tokenization/serialization/foundation-LM families through 2026; strictly separated Table A (literature-reported MOSES, GuacaMol, MoleculeNet, QM9) from Table B (protocol-matched reproductions).
   - **Gate 0:** Passed causal working-memory + excess-entropy theory, LIFO ring-stack vs. DeepSMILES (requiring direct DeepSMILES baselines and unconfounded 2×2 ablations), and theory-guided subword merging (requiring full vocab sweeps for all BPE baselines). Dropped pure graph reordering and standalone atomic brackets as novelty claims.
2. **Stage 1 — First-Principles Theory & Gate 1 (`docs/THEORY.md`, `src/molwarp/measure_v3.py`, `src/molwarp/baselines_v3.py`):**
   - Derived two zero-fitted-parameter, dimensionless (bits/heavy-atom) functionals: Level 1 Structural Causal Working Memory ($\mathcal{M}_{\text{mem}}, \mathcal{M}_{\text{cut}}$ with pathwidth/cutwidth/MinLA sandwich bounds) and Level 2 Atom-Horizon Causal Serialization Complexity ($\mathcal{S}_w$, exact Witten-Bell atom-step backoff, proven relabeling/unit/asymptotic-syntax invariance and Shannon-Rissanen decomposition).
   - **Initial Gate 1 Run (`S_2`, `experiments/results/stage1_v3/`): FAIL** (`LOTO solo R^2 = -0.012`, LODO `1/3`), traced to (a) `qm9/val.parquet` being scaffold-sorted with 99% acyclic head rows (`0.01` rings/mol vs `1.64` in tail) and (b) $w=2$ scaffold-prefix overfitting under Bemis-Murcko shift.
   - **Selection-Split Redesign to 1-Bond Horizon $\mathcal{S}_1$ (`experiments/results/stage1_v3_clean/`): PASS (6/6 criteria)** across `22` tokenizers × `3` datasets × `3` seeds (`198` iso-FLOPs runs, `0.00000` val UNK):
     - Raw Spearman `+0.882`; tokenizer-clustered partial Spearman controlling `fertility + seq_len` = **`+0.796 [0.464, 0.895]`** (dataset-controlled **`+0.696 [0.366, 0.858]`**); 22-fold LOTO $R^2$ = **`+0.708`** solo / **`+0.782`** with controls (`+0.397` over controls alone); positive LODO on ZINC250k (`R^2=+0.446, rho=+0.772`) and Macrocycles (`R^2=+0.409, rho=+0.842`), while QM9 LODO $R^2$ remains `-2.602` due to QM9's different intrinsic entropy intercept $R^*(G)$.
     - Level 1 `M_mem` alone does not predict across shared-order tokenizers (`partial = -0.146`) and is strictly a structural ordering diagnostic.
3. **Stage 2 — `MolWarpV3Tokenizer`, 266k Bijection Audit & 10-Seed CPU Pilot (`src/molwarp/tokenizer_v3.py`, `experiments/results/stage2_v3/`):**
   - Derived `MolWarpV3Tokenizer` from Theorems 2 & 5: canonical DFS + bijective LIFO ring-stack (`<RO>/<RC:k>`) + atomic brackets with OpenSMILES fallback + zero-constant **Mutual-Information (`C * PMI`) glyph-safe merging**.
   - **266k Bijection Audit (`bijection_100k_report.json`):** Caught and guarded RDKit `2026.09.3`'s period-2 non-idempotent canonicalization bug on 26 bridged QM9 cages; achieved **`266,511 / 266,511` (`100.0000%`)** exact InChIKey bijection and **`0` UNK** across QM9 (`112,745`), ZINC250k (`124,777`), and Macrocycles (`28,989`).
   - **Selection-Split Fair Tuning (`stage2_selection_frozen.json`, `555` runs, never touching `val.parquet`):** Swept $V \in \{256..4096\}$ for ALL 9 learned-vocab families + 6-point `(lr, batch_tokens)` grid for ALL 22 arms on `1.23M` body params; selected `molwarp_v3_mi_uncap` strictly on the selection split.
   - **10-Seed `1.23M`-Param CPU Pilot (`stage2_pilot_report.md`, `990` runs): Gate 2 PASS (`3/3` datasets):**
     - **Iso-FLOPs (`6.0e11`, 10 seeds):** `molwarp_v3_mi_uncap` beat the single best-tuned external baseline on all 3 datasets:
       - QM9: `3.6827 ± 0.0423` vs `bpe_canon_length_matched` `4.0664 ± 0.0507` (`+0.3838 bpa`, `+8.22` seed-std, Holm $p = 3.68\times 10^{-8}$)
       - ZINC250k: `2.7314 ± 0.0242` vs `spe` `2.9804 ± 0.0661` (`+0.2490 bpa`, `+5.00` seed-std, Holm $p = 1.04\times 10^{-5}$; beats vocab+length-matched `bpe_canon` `3.2186` by `+0.4872 bpa`)
       - Macrocycles: `2.5747 ± 0.0100` vs `bpe_canon` `3.0480 ± 0.0609` (`+0.4733 bpa`, `+10.85` seed-std, Holm $p = 6.28\times 10^{-9}$; beats vocab-matched `bpe_canon` `3.1149` by `+0.5402 bpa`)
     - **Unconfounded 2×2 Ablation (0 merges, identical fertility):** Pure LIFO (`lifo_pure` vs `canonical`) improves by `-0.553` (QM9), `-0.430` (ZINC250k), and `-0.449` (Macrocycles) bpa; `lifo_atomic` vs `smiles_regex` improves by `-0.484`, `-0.378`, and `-0.434` bpa. DeepSMILES (`rings`, `full`, `bpe`) trails LIFO on all 3 datasets.
     - **Iso-Data (`4,000` mols, 10 seeds):** All LIFO arms beat every non-LIFO arm on all 3 datasets (`lifo_pure`/`lifo_atomic` lead raw iso-data accuracy; `molwarp_v3_mi_uncap` beats every non-LIFO baseline using `2×`–`5×` fewer FLOPs).
     - **Power Analysis (90% power, Holm $\alpha=0.05/10$):** Fixes Colab one-shot primary seed count at **`6` seeds**.

---

## 2. Exact Google Colab One-Shot Execution Steps

1. Open [`notebooks/molwarp_oneshot.ipynb`](notebooks/molwarp_oneshot.ipynb) in Google Colab (select **A100 40 GB** for full `410`-run Tier 1 matrix `~8.7 h`, **L4 24 GB** for 2 resumed sessions `~17.5 h`, or **T4 16 GB** with `RUN_MODE='fallback_t4'` for the `135`-run priority subset `~7.8 h`).
2. Run **Cell 1** (mount Google Drive, set `BUDGET_HOURS` and `RUN_MODE`) and **Cell 2** (clone repo, install deps, verify dataset SHA-256 hashes & zero leakage).
3. Run **Cell 3 (Gate 3 — Mandatory 5-Minute Smoke Test):** Executes 10 steps of every arm in `experiments/manifest.json` and writes `GATE3_SMOKE_SUMMARY.json`. Automatically halts (`exit code 2`) if any arm fails or projected wall-clock hours exceed `BUDGET_HOURS`.
4. Run **Cell 4** (`scripts/colab_oneshot.py --mode full` or `fallback_t4`). If Colab disconnects, simply re-run Cell 4—completed `run_id`s are skipped and any in-progress run resumes from `checkpoint_latest.pt` on Drive with exact RNG/dataloader state.
5. Run **Cell 5** (`scripts/generate_paper_tables.py --colab-dir <DRIVE_OUT_DIR>`) to generate Table B deterministically.
6. After tagging the final frozen commit, uncomment and run **Cell 6** (`--mode locked_test_final --confirm-frozen-tag`) **exactly once**.
