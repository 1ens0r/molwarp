# Apples-to-Apples Google Colab Benchmark Protocol (`docs/PROTOCOL.md`)

**Branch:** `research/rigorous-v3`  
**Status:** Stage 3 Frozen Protocol (governs the single, pre-registered, one-shot Google Colab execution in `experiments/manifest.json`).  
**Non-Negotiable Rule:** Every comparative claim MUST come strictly from **Table B** (reproduced by us under this exact protocol). Literature numbers (**Table A** in `docs/SOTA_AND_NOVELTY.md`) are never mixed with Table B due to differences in pretraining corpora (up to 1.1B SMILES), model sizes, 3D coordinate inputs, and split definitions.

---

## 1. Strict Apples-to-Apples Invariants (Identical Across All Arms)

| Axis | Frozen Specification | Enforcement Mechanism |
|---|---|---|
| **Datasets & Splits** | Hash-pinned Bemis-Murcko scaffold splits (`data/processed/manifest.json` & `data/processed/moleculenet/manifest.json`), deduplicated by canonical SMILES AND full InChIKey prior to splitting (`leakage = 0`). | Verified by `download_datasets.py --verify-only` & `prepare_moleculenet.py` before every run; `data/locked_test/` quarantined until single-shot final evaluation. |
| **Tokenizer Fitting** | All learned-vocab tokenizers (`molwarp_v3_mi_uncap`, `molwarp_v3_freq`, `bpe_canon`, `spe`, `ape`, `smirk_gpe`, `deepsmiles_bpe`, `unigram_canon`) fitted **strictly on the active dataset's `train.parquet`** (`fit_train_limit = 50,000`). | Programmatic zero-leakage fit inside `scripts/colab_oneshot.py`; base OpenSMILES/LIFO/DeepSMILES/SELFIES alphabets pre-registered so `val_unk_rate == 0.00000`. |
| **Architecture & Non-Embedding Params** | Identical decoder-only `MolWarpTransformer` (`RoPE` primary; `ALiBi`/`NoPE` mechanistic subset) with **vocab-invariant Transformer block RNG initialization** (`blocks` + `final_norm` initialized before `embedding`/`lm_head`). Identical non-embedding body parameter count across all tokenizers: **Small (`10m`) = `9,864,320` body params** (`d=320, L=8, H=8, d_ff=1280`); **Medium (`30m`) = `31,524,864` body params** (`d=512, L=10, H=8, d_ff=2048`). | `src/molwarp/models/transformer.py` verified by `tests/test_phase1_flops_bpatom.py`. |
| **Optimizer & Schedule** | `AdamW` (`beta=(0.9, 0.999)`, `wd=0.01`, `grad_clip=1.0`), linear warmup (`5%`) + cosine decay to `10%` floor stepped strictly on `optimizer_step`. Each tokenizer uses its **selection-split frozen `(V*, lr*, batch_tokens*)`** from Stage 2A (`stage2_selection_frozen.json`, scaled conservatively for `10M`/`30M`). | Zero hyperparameter hunting on Colab GPU or `val.parquet`. |
| **Compute Accounting** | Exact `src/molwarp/flops.py`: $\text{FLOPs} = 6\,P_{\text{token}}\,N_{\text{tok}} + 12\,L\,d\sum_b B_b S_{\text{eff},b}^2$ where sparse `nn.Embedding` lookup is excluded and `lm_head` is counted once. Wall-clock never preempts `--iso-flops`. | Verified to `<1e-9` vs. hand formula; logged in every `DONE.json`. |
| **Dual Parity Reporting** | **BOTH** `iso_flops` (exact equal FLOPs) **AND** `iso_data` (exact equal molecule presentations) are run and reported, alongside per-molecule inference token length (`mean_seq_len`) and wall-clock throughput. | Eliminates compression-buys-epochs vs. compression-starves-steps confounds. |
| **Primary Metric (`val_bp_atom`)** | Exact cross-entropy in $\log_2$ bits summed over ALL non-pad target tokens (including `<EOS>`) divided by total heavy atoms in the evaluation split. | `bits_per_heavy_atom` invariance verified to `<1e-12`. |
| **Truncation Policy** | `max_seq_len = 512`; hard `RuntimeError` if `> 0.5%` of validation molecules truncate. | Enforced inside `_run_causal_lm_arm`. |
| **Seeds (Power-Analysis Fixed)** | Fixed by Stage 2B 10-seed power analysis (`stage2_pilot_report.json`: 90% power at Holm $\alpha = 0.05/10$ requires `4` QM9 / `6` ZINC250k / `5` Macrocycles seeds): **`6` seeds (`42..47`)** for Tier 1 primary LM benchmarks, **`5` seeds (`42..46`)** for QM9 & MoleculeNet downstream tasks, **`3` seeds (`42..44`)** for `30M` scaling & PE probes. | Exact noncentral-t power calculation recorded in `stage2_pilot_report.json`. |

---

## 2. Benchmark Suite Scoped for One-Shot Colab Execution

### Tier 1 — Mandatory in the Single One-Shot Run

1. **ZINC250k Causal LM + MOSES/GuacaMol Distribution Learning (`Small 10M`, 6 seeds, Dual Parity):**
   - **Split:** Frozen Bemis-Murcko scaffold split (`198,213` train / `24,777` val / `24,776` locked test; `train` SHA-256 `bd64c894...`).
   - **Arms (9 core arms):** `molwarp_v3_mi_uncap` (candidate, `V=384`), `lifo_atomic` (zero-merge pure LIFO, `m_max=1`), `lifo_pure` (unconfounded char LIFO), `bpe_canon` (best selection `V=256`), `bpe_canon_vocab_matched` (`V=384`, matches candidate vocab & fertility), `deepsmiles_bpe` (best `V=256`), `spe` (best `V=256`), `selfies`, `canonical`, plus `randomized` (compute-matched augmentation) on iso-FLOPs.
   - **Budgets:** `iso_flops = 5.0e13` FLOPs/arm; `iso_data = 3.0` full epochs (`~595k` molecule presentations) on the top 6 arms.
   - **Generation Evaluation:** `10,000` temperature-1.0 autoregressive samples per seed per iso-FLOPs arm -> `Validity`, `Uniqueness@10k`, `Novelty` (disjoint train InChIKeys), `FCD` (`fcd_torch`), `SNN`, `IntDiv1`, `IntDiv2`, `Frag`, `Scaf`, `KL_div`, and `MMFF94` conformer strain energy (`src/molwarp/eval_generation.py`).
2. **Macrocycles & Bridged Rings OOD Stress Set (`Small 10M`, 6 seeds, Dual Parity):**
   - **Split:** Parent-scaffold-disjoint (`24,106` train / `4,883` val / `4,773` locked test; `train` SHA-256 `e34dd074...`).
   - **Budgets:** `iso_flops = 3.0e13` FLOPs/arm (8 core arms); `iso_data = 8.0` epochs on top 5 arms.
   - *Framing safeguard:* Explicitly designated as a structural OOD stress test—never the sole evidence for any claim.
3. **QM9 Quantum Property Regression (`Small 10M`, 5 seeds):**
   - **Splits:** (a) **QM9 Bemis-Murcko Scaffold Split** (`100,218 / 12,527 / 12,527`), (b) **Constant-Formula $C_7H_{10}O_2$ Isomer Control** (`4,635 / 579 / 579`, fixed `n=9` heavy atoms).
   - **Targets:** All 12 DFT targets trained jointly (z-scored strictly on train), stratified explicitly into **6 Intensive 3D Electronic** (`mu`, `alpha`, `homo`, `lumo`, `gap`, `r2` — primary) vs. **6 Extensive Local Additive** (`u0`, `u298`, `h298`, `g298`, `cv`, `zpve` — control), reporting per-target native-unit MAE and group mean z-MAE.
   - **Arms (5):** `molwarp_v3_mi_uncap`, `lifo_atomic`, `bpe_canon`, `deepsmiles_bpe`, `canonical`.
4. **MoleculeNet 6 Core Scaffold-Split Fine-Tuning Benchmarks (`Small 10M`, 5 seeds):**
   - **Datasets (hash-pinned 80/10/10 Bemis-Murcko splits, `data/processed/moleculenet/manifest.json`, `leak=0`):**
     - Classification (ROC-AUC $\uparrow$): `BBBP` (`1576/197/198`), `BACE` (`1210/151/152`), `ClinTox` (`1164/145/146`).
     - Regression (RMSE $\downarrow$): `ESOL` (`893/112/112`), `FreeSolv` (`513/64/65`), `Lipophilicity` (`3360/420/420`).
   - **Protocol:** Initialize each `(arm, seed)` from its exact common ZINC250k pretrained checkpoint (`model_final.pt`), attach identical `LayerNorm + Linear` head, fine-tune for `20` epochs (`lr=3e-4`, `batch_size=32`, `dropout=0.1`).
   - **Arms (5):** `molwarp_v3_mi_uncap`, `lifo_atomic`, `bpe_canon`, `deepsmiles_bpe`, `canonical`.
5. **2-Point Scaling Check (`Medium ~30M` = `31.52M` body params, 3 seeds):**
   - ZINC250k + Macrocycles at `iso_flops = 1.5e14` FLOPs for top 4 arms (`molwarp_v3_mi_uncap`, `lifo_atomic`, `bpe_canon`, `canonical`) to test whether `10M` rankings persist at `30M`.
6. **Mechanistic Positional-Encoding Probe (`Small 10M`, 3 seeds):**
   - Macrocycles `iso_flops = 3.0e13` crossing `{RoPE, ALiBi, NoPE}` × `{molwarp_v3_mi_uncap, lifo_atomic, canonical}` to diagnose why LIFO de-aliasing interacts with positional decay.

### Tier 2 — Execute Only If Colab Compute Remains After Tier 1
- MoleculeNet `Tox21`, `SIDER`, `HIV`; QM9 standard random split (`train_standard.parquet`); GuacaMol ChEMBL distribution learning.

---

## 3. Colab Hardware Sizing & Precision Policy

| Target Colab GPU | Precision | `10M` Micro-Batch / Peak VRAM | `30M` Micro-Batch / Peak VRAM | Est. Full Tier 1 Wall Time | Est. `fallback_t4` Wall Time |
|---|---|---|---|---:|---:|
| **Colab Pro A100 40 GB** | `bf16` | `32` / `~1.8 GB` | `16` / `~4.6 GB` | **`~9.5 h`** (single session) | `~2.3 h` |
| **Colab Pro L4 24 GB** | `bf16` | `32` / `~1.8 GB` | `16` / `~4.6 GB` | `~18.0 h` (2 resumed sessions) | `~4.5 h` |
| **Colab T4 16 GB** | `fp16` + `GradScaler` | `16` / `~1.4 GB` | `8` / `~3.8 GB` (skipped in fallback) | `~28 h` (not recommended) | **`~6.8 h`** (fits 1 session) |

*Mandatory Gate 3 Check:* Every wall-time estimate above MUST be replaced by live on-Colab measurements during the **5-minute Gate 3 smoke test** (`--mode smoke --smoke-steps 10 --budget-hours <N>`). If projected wall time exceeds available Colab compute, halt automatically (`exit code 2`) and switch to `--mode fallback_t4`.

---

## 4. Pre-Registered Statistical Analysis & Success Criteria

1. **Reporting:** Mean $\pm$ sample std over seeds, 95% t-CI, paired two-sided t-test & Wilcoxon signed-rank on matched seeds, **Holm-Bonferroni step-down $p_{\text{adj}}$** across all baseline comparisons within each `(task, dataset, scale, parity_regime)` family, Cohen's $d_z$, and seed-std margin.
2. **Pre-Registered Numerical Decision Tiers (Zero Post-Hoc Goalpost Moving):**
   - **Claim Tier 1 (Full SOTA under Protocol Table B):** `molwarp_v3_mi_uncap` beats ALL reproduced baselines (including `bpe_canon`, `bpe_canon_vocab_matched`, `deepsmiles_bpe`, `spe`, `selfies`, `canonical`, `randomized`) by **`> 2.0` seed-std** AND **Holm $p_{\text{adj}} < 0.05$** on ZINC250k (`val_bp_atom` + `FCD`) AND Macrocycles (`val_bp_atom`), holds at BOTH `10M` and `30M`, AND is statistically superior or non-inferior (no loss $> 1.0$ seed-std) across QM9 intensive MAE and MoleculeNet 6-task mean.
   - **Claim Tier 2 (Generative / Causal-LM Positive, Property-Neutral):** Meets the `> 2.0` seed-std + $p_{\text{adj}} < 0.05$ bar on causal LM & molecular generation (`val_bp_atom`, `FCD`, Macrocycles OOD) at `10M` & `30M`, while tying baselines on MoleculeNet / QM9 fine-tuning -> framed strictly as a causal-modeling & generative serialization advance.
   - **Claim Tier 3 (Honest Negative Scaling):** Fails to beat `bpe_canon` / `bpe_canon_vocab_matched` at `10M`/`30M` ($p_{\text{adj}} \ge 0.05$) -> reported honestly as a scale-crossing negative result showing larger Transformers absorb ring-register aliasing, centering the paper on the validated Stage 1 theory (`S_1`), the 1.23M small-model regime boundary, and the fair-tuning/LR-rank-flip methodology.
3. **Locked Test Rule:** `data/locked_test/` is touched **EXACTLY ONCE** via `--mode locked_test_final --confirm-frozen-tag` after all validation runs complete and the repo is tagged.
