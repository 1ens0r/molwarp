# Pre-Registered Google Colab One-Shot Execution Plan (`docs/PRERUN_PLAN.md`)

**Branch:** `research/rigorous-v3`  
**Manifest:** [`experiments/manifest.json`](../experiments/manifest.json) (`410` total Tier 1 runs; `135` T4-fallback runs)  
**Entrypoint:** [`notebooks/molwarp_oneshot.ipynb`](../notebooks/molwarp_oneshot.ipynb) -> [`scripts/colab_oneshot.py`](../scripts/colab_oneshot.py)  
**Selection-Split Freeze:** [`experiments/results/stage2_v3/stage2_selection_frozen.json`](../experiments/results/stage2_v3/stage2_selection_frozen.json)  
**Stage 2 Pilot & Power Analysis:** [`experiments/results/stage2_v3/stage2_pilot_report.json`](../experiments/results/stage2_v3/stage2_pilot_report.json)  
**Zero-Leakage Datasets:** [`data/processed/manifest.json`](../data/processed/manifest.json) & [`data/processed/moleculenet/manifest.json`](../data/processed/moleculenet/manifest.json)

> **ZERO-TUNING & LOCKED-TEST QUARANTINE RULE:** No hyperparameter, vocabulary size, or tokenizer design choice may be altered after `experiments/manifest.json` is committed and tagged. `data/locked_test/` and `data/processed/moleculenet/*/test_locked.parquet` are strictly unreachable during `smoke`, `full`, and `fallback_t4` modes and may be evaluated **exactly once** via `--mode locked_test_final --confirm-frozen-tag`.

---

## 1. Priority-Ordered Manifest Summary Table (Google Colab GPU Hours)

Execution proceeds strictly in queue order (`queue_order = 1..410`), so even an early Colab compute cutoff yields a complete, publishable head-to-head comparison first.

| Priority | Group | Task & Parity | Scale (`non-emb body`) | Tokenizers × Seeds | Total Runs | T4 Fallback Runs | Peak VRAM | Est. A100 40GB (`bf16`) | Est. L4 24GB (`bf16`) | Est. T4 16GB Fallback (`fp16`) |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **1** | `T1_ZINC250k_10M_IsoFLOPs_MOSES` | Causal LM (`5e13` FLOPs) + 10k MOSES/FCD/Strain | `Small 10M` (`9.86M`) | `10 × 6` | `60` | `30` (`6 × 5`) | `1.8 GB` | `2.00 h` | `4.00 h` | `3.25 h` |
| **2** | `T1_Macrocycles_10M_IsoFLOPs` | Causal LM (`3e13` FLOPs, OOD stress) | `Small 10M` (`9.86M`) | `8 × 6` | `48` | `30` (`6 × 5`) | `1.8 GB` | `0.96 h` | `1.92 h` | `2.00 h` |
| **3** | `T1_zinc250k_10M_IsoData` | Causal LM (`3.0` epochs exact iso-data) | `Small 10M` (`9.86M`) | `6 × 5` | `30` | `0` | `1.8 GB` | `1.10 h` | `2.20 h` | `0.00 h` |
| **4** | `T1_macrocycles_10M_IsoData` | Causal LM (`8.0` epochs exact iso-data) | `Small 10M` (`9.86M`) | `6 × 5` | `30` | `0` | `1.8 GB` | `0.60 h` | `1.20 h` | `0.00 h` |
| **5** | `T1_qm9_10M_Regression` | QM9 Scaffold 12-target (6 int. vs 6 ext.) | `Small 10M` (`9.86M`) | `5 × 5` | `25` | `15` (`5 × 3`) | `1.6 GB` | `0.75 h` | `1.50 h` | `1.37 h` |
| **6** | `T1_qm9_c7h10o2_10M_Regression` | QM9 $C_7H_{10}O_2$ constant-formula control | `Small 10M` (`9.86M`) | `5 × 5` | `25` | `15` (`5 × 3`) | `1.6 GB` | `0.17 h` | `0.33 h` | `0.30 h` |
| **7** | `T1_MoleculeNet_6Task_Finetune` | Fine-tune ZINC250k ckpts (`BBBP/BACE/ClinTox/ESOL/FreeSolv/Lipo`) | `Small 10M` (`9.86M`) | `6 × 5 × 5` | `150` | `45` (`3 × 5 × 3`) | `1.4 GB` | `1.00 h` | `2.00 h` | `0.90 h` |
| **8** | `T1_Medium_30M_Scaling_Check` | ZINC250k + Macrocycles (`1.5e14` FLOPs) | `Medium 30M` (`31.52M`) | `2 × 4 × 3` | `24` | `0` | `4.6 GB` | `1.80 h` | `3.60 h` | `0.00 h` |
| **9** | `T1_Mechanistic_PE_Probe` | Macrocycles `{ALiBi, NoPE}` vs `RoPE` | `Small 10M` (`9.86M`) | `2 × 3 × 3` | `18` | `0` | `1.8 GB` | `0.36 h` | `0.72 h` | `0.00 h` |
| — | **TOTAL** | **Complete Tier 1 Matrix** | **`10M` + `30M`** | — | **`410`** | **`135`** | **`<= 4.6 GB`** | **`8.74 h`** | **`17.47 h`** | **`7.83 h`** |

Every run entry in `experiments/manifest.json` pins: `run_id`, `priority_tier`, `queue_order`, `in_t4_fallback`, `tokenizer_arm`, `tokenizer_family`, `tokenizer_version_hash`, `vocab_limit`, `param_count_total`, `param_count_non_embed`, `dataset`, `dataset_sha256`, `task`, `parity_regime`, FLOPs/epoch budget, frozen `lr`/`batch_tokens`/`micro_batch_size`/`warmup_frac`/`weight_decay`/`dropout`, `seed`, `precision`, expected VRAM, expected A100/L4/T4 wall minutes, `checkpoint_interval_steps`, and `evaluation_target`.

---

## 2. Colab Resilience, Gate 3 Smoke Test, and Gate 4 Freeze/Tag Procedure

1. **Google Drive Persistence & Idempotent Resume:** `scripts/colab_oneshot.py` writes directly to `<DRIVE_OUT_DIR>/<git_hash_8>_<manifest_sha_8>/<run_id>/`. Every `250` optimizer steps it atomically replaces `checkpoint_latest.pt` containing model, optimizer, `GradScaler`, dataloader `order`/`cursor`/`rng`, Python/NumPy/PyTorch/CUDA RNG states, and `FLOPsAccountant` counters. On Colab disconnect/restart, re-running Cell 4 automatically skips runs with valid `DONE.json` matching `manifest_sha256` and resumes any mid-run checkpoint seamlessly.
2. **Per-Arm Stop Rules:** Any `NaN`/`Inf` loss, post-warmup loss `> 20.0`, truncation rate `> 0.5%`, or `CUDA OutOfMemoryError` writes `FAILED.json` with traceback, clears GPU cache, and advances to the next queued `run_id` without aborting the campaign.
3. **Gate 3 — Mandatory 5-Minute Colab Smoke Test (BEFORE Full Run):**
   ```bash
   python3 scripts/colab_oneshot.py \
     --manifest experiments/manifest.json \
     --out-dir /content/drive/MyDrive/molwarp_oneshot_v3 \
     --mode smoke --smoke-steps 10 --budget-hours 12.0
   ```
   Measures live peak VRAM, real tokens/s, achieved TFLOPs/s, and projected full wall-clock hours across every arm, emitting `GATE3_SMOKE_SUMMARY.json`. Exits with code `2` (hard halt) if `failed > 0` or `projected_total_gpu_hours > budget_hours`. If projected A100/L4 hours exceed available quota, switch to `--mode fallback_t4` (`135` priority runs, `~7.8 h` on T4 16GB).
4. **Gate 4 — Freeze, Tag, Execute & Single-Shot Locked Test:**
   - Commit final `experiments/manifest.json` cleanly on `research/rigorous-v3` and create an annotated git tag (e.g., `git tag -a v3.0-colab-frozen -m "Frozen pre-registered Colab manifest"`).
   - Run Cell 4 (`--mode full` or `--mode fallback_t4`), then Cell 5 (`scripts/generate_paper_tables.py --colab-dir <DRIVE_OUT_DIR>`).
   - Run Cell 6 (`--mode locked_test_final --confirm-frozen-tag`) **exactly once**; writes `LOCKED_TEST_COMPLETE.json` lockfile refusing any duplicate execution.

---

## 3. One-Page Honest Scientific Assessment

### What Is Proven (Mathematical Theorems & Exact Unit-Verified Properties)
1. **Structural & Information-Theoretic Bounds (`docs/THEORY.md` Theorems 1–5):**
   - Exact graph-layout sandwich bounds relating causal working memory $\mathcal{M}_{\text{mem}}$ and $\mathcal{M}_{\text{cut}}$ to pathwidth $\text{pw}(G)$, cutwidth $\text{cw}(G)$, and $\text{MinLA}(G)$ (Theorem 1).
   - Exact Shannon-Rissanen decomposition of atom-horizon serialization complexity $\mathcal{S}_w(\Phi)$ into invariant graph entropy $R^*(G)$ + stochastic ambiguity $\mathcal{D}_{\text{amb}}$ + long-range conditional mutual information $\mathcal{D}_{\text{nonloc}}^{(w)}$ + finite-sample vocabulary fragmentation $\mathcal{D}_{\text{est}}^{(w)}$ (Theorem 2).
   - Exact working-memory / excess-entropy lower bound connecting active frontier cardinality $f_G(c;\pi)$ to cut mutual information $I(T_{\le c}; T_{>c})$ (Theorem 3).
   - Exact vocabulary-relabeling invariance (`0.00e+00` drift), unit-scale invariance, asymptotic deterministic syntax-inflation invariance (`<0.01` bpa finite-sample drift), and anti-trivial-compression behavior (Theorem 4, unit-tested in `tests/test_stage1_v3.py`).
2. **100% Bijective Losslessness & Zero-UNK Coverage (`experiments/results/stage2_v3/bijection_100k_report.json`):**
   - `MolWarpV3Tokenizer` achieves **`266,511 / 266,511` (`100.0000%`)** exact RDKit InChIKey + canonical isomeric SMILES round-trip bijection and **`0` UNK** across QM9 (`112,745`), ZINC250k (`124,777`), and Macrocycles (`28,989`), including an explicit guard for RDKit `2026.09.3`'s period-2 non-idempotent canonicalization bug discovered on 26 bridged QM9 cage stereocenters.

### What Is Empirically Supported (Local CPU Evidence, Recorded Git Hashes)
1. **Stage 1 Metric Validity (`S_1`, `experiments/results/stage1_v3_clean/stage1_gate1_report.md`):**
   - Across `22` diverse tokenizers × `3` datasets × `3` seeds (`198` iso-FLOPs runs, `0.00000` val UNK), our zero-parameter 1-bond causal complexity `S_1` **PASSED Gate 1** on all 6 criteria: raw Spearman `+0.882`, tokenizer-clustered partial Spearman controlling `fertility + seq_len` = **`+0.796 [0.464, 0.895]`** (dataset-controlled **`+0.696 [0.366, 0.858]`**), solo 22-fold LOTO $R^2 = \mathbf{+0.708}$ (`+0.782` with controls, `+0.397` over controls alone), and positive LODO on ZINC250k (`R^2=+0.446, rho=+0.772`) and Macrocycles (`R^2=+0.409, rho=+0.842`), vastly outperforming frozen $W^*$ v1 (partial `-0.332`) and heuristic $W_{\text{v2}}$ (partial `-0.194`).
   - *Honest negative nuance:* Initial `S_2` ($w=2$) **FAILED** Gate 1 (`LOTO R^2 = -0.012`) due to a scaffold-sorted QM9 head-slicing bug and $w=2$ scaffold-prefix overfitting; `S_1` still has negative LODO $R^2$ (`-2.602`) when predicting 9-atom QM9 from 24-atom ZINC/Macrocycles due to QM9's different intrinsic entropy intercept $R^*(G)$. Level 1 `M_mem` alone does not predict cross-tokenizer differences when tokenizers share canonical DFS order (`partial = -0.146`) and is strictly a structural ordering diagnostic.
2. **Stage 2 10-Seed `1.23M`-Param CPU Pilot (`experiments/results/stage2_v3/stage2_pilot_report.md`, `990` runs):**
   - **Gate 2 PASSED on `3/3` datasets:** Pre-selected `molwarp_v3_mi_uncap` (LIFO + atomic brackets + MI-guided `C*PMI` merging) beat the single best-tuned external baseline on **every** dataset under iso-FLOPs (`6.0e11`): QM9 **`+0.3838 bpa`** (`+8.22` seed-std, Holm $p = 3.68\times 10^{-8}$), ZINC250k **`+0.2490 bpa`** (`+5.00` seed-std, $p = 1.04\times 10^{-5}$), Macrocycles **`+0.4733 bpa`** (`+10.85` seed-std, $p = 6.28\times 10^{-9}$), beating vocab-matched and length-matched BPE controls (`+0.487` to `+0.540 bpa`), DeepSMILES (`rings`, `full`, `bpe`), SPE, APE, Smirk-GPE, Unigram, SELFIES, SAFE, true Ucak AIS, and compute-matched randomized SMILES.
   - **Unconfounded 2×2 Ablation:** Pure LIFO alone (zero compression, identical fertility) cuts `val_bp_atom` by `-0.430` to `-0.553 bpa` on char-brackets (`lifo_pure` vs `canonical`) and `-0.378` to `-0.484 bpa` on atomic brackets (`lifo_atomic` vs `smiles_regex`).
   - **Iso-Data Parity (`4,000` mol presentations, 10 seeds):** All LIFO arms beat every non-LIFO arm on all 3 datasets; zero-merge `lifo_pure`/`lifo_atomic` lead raw iso-data accuracy, while `molwarp_v3_mi_uncap` beats every non-LIFO baseline using `2×`–`5×` fewer FLOPs.

### What Is NOT Yet Established
- **GPU Scaling (`10M` / `30M`) & Downstream Transfer:** All empirical results so far are at `tiny` (`100k`) and `1.23M` scale on CPU causal LM `val_bp_atom`. Neither `10M`/`30M` scaling, `10k`-sample MOSES/FCD/strain generation, QM9 12-target regression, MoleculeNet 6-task fine-tuning, nor `data/locked_test/` has been executed yet—that is the exact purpose of the pre-registered one-shot Colab GPU run.
- **No Claim Against Literature Table A SOTA:** We have not pretrained on 100M–1.1B SMILES (MoLFormer/ChemBERTa-2) or 3D conformers (Uni-Mol/EquiformerV2); all claims remain strictly within controlled Table B protocol parity.

### Single Biggest Remaining Risk
- **Capacity Absorption at Larger Scale (`10M`/`30M`) & Downstream Property Saturation:** A `10M`–`30M` Transformer trained for `5e13`–`1.5e14` FLOPs has far more attention capacity to track SMILES global ring registers than a `1.23M` model at `6e11` FLOPs, and fine-tuned MoleculeNet/QM9 property heads may saturate identically across tokenizers even if causal LM likelihood and FCD improve. Our manifest directly tests both failure modes (30M scaling check + 6 MoleculeNet + QM9 intensive/extensive).

### Calibrated Venue Estimate Given Current Evidence
- **Given CPU Pilot Evidence Alone (Today):** Strong **NeurIPS / ICML Workshop** paper (AI4Science / ML4Molecules) or solid **J. Cheminformatics / JCIM** methods submission once GPU generation/property numbers are added.
- **If One-Shot Colab GPU Run Confirms Claim Tier 1 or Tier 2 (`10M` + `30M` + FCD + MoleculeNet/QM9):** Competitive **NeurIPS / ICML Main Track** (or **Datasets & Benchmarks** track if the primary contribution centers on the 22-tokenizer `S_1` validity benchmark, fair-tuning/LR-rank-flip audit, and zero-leakage suite).
- **If One-Shot Colab GPU Run Yields Claim Tier 3 (Capacity Absorbs Gains at 30M):** Publishable **TMLR / NeurIPS Workshop / JCIM** negative-scaling & methodology paper anchored on the validated `S_1` theory and forensic benchmark audit.
