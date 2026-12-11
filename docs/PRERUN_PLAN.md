# Pre-Registered Big-Run Experimental Plan (`docs/PRERUN_PLAN.md`)

**Campaign:** `molwarp` — *Measuring and Mitigating Causal Working-Memory & Ring-Register Distortion in Molecular Language Models* (NeurIPS 2027 / ICML)  
**Branch:** `research/break-and-rebuild`  
**Pre-Registration Code Commit (v2.1):** `202173e` (`MolWarpV2.1`: LIFO Ring-Stack + Atomic Bracket Glyphs + Theorem-5 Anti-Collapse $m_{\max} \le 2$; Lean 4.36.0 `formal/V2CausalMemory.lean` 16 constructive theorems, 0 `sorryAx`, 0 `Classical.choice`)  
**Frozen Pilot Hyperparameters:**
- QM9: [`experiments/frozen_hparams.json`](../experiments/frozen_hparams.json) (`train.parquet` SHA-256 `1c9328f1860b1c84872bdee610ed2693ca72ccb46ef4ac058d6314841a254446`)
- ZINC250k: [`experiments/results/hparam_search/frozen_hparams_zinc250k.json`](../experiments/results/hparam_search/frozen_hparams_zinc250k.json) (`train.parquet` SHA-256 `bd64c8944684ff3dd29b3b74bc6b099fc905c219435d7cba9a3d5c8a5bf7e64c`)
- Macrocycles: [`experiments/results/hparam_search/frozen_hparams_macrocycles.json`](../experiments/results/hparam_search/frozen_hparams_macrocycles.json) (`train.parquet` SHA-256 `e34dd0748a9ec62a682c8fe2ec7cf90bb30e1a08f2d0ce5632226c2c3cb9d548`)

> **ZERO-TUNING & LOCKED-TEST QUARANTINE RULE:** Once GPU Phase 5 (`10m @ 1e13 FLOPs`, train-carved Bemis-Murcko tuning split only) freezes `experiments/frozen_hparams.json` on the RTX 4050 6 GB host, **zero further hyperparameter, vocabulary, or architectural edits are permitted**. `data/locked_test/` (5 parquet files, SHA-256 hashes frozen in [`data/processed/manifest.json`](../data/processed/manifest.json)) is strictly quarantined and evaluated **exactly once** after all validation runs complete and the repo is tagged.

---

## 1. Empirical & Theoretical Grounding (From Acts I–II & CPU Phase 5 Pilot)

Every design choice in this plan is forced by verified empirical findings from Acts I–II and our 264-run CPU `tiny` Phase 5 pilot (`experiments/results/hparam_search/`):

1. **LR & Batch-Tokens Rank Flips Are First-Order Confounds:** Across all 3 datasets, sweeping `lr ∈ {1e-4, 3e-4, 1e-3, 3e-3}` and `batch_tokens ∈ {512, 1024}` caused **`rank_flip_lr = True` AND `rank_flip_bt = True` on 3/3 datasets**:
   - QM9: Kendall $\tau(\text{1e-4}, \text{3e-3}) = -0.1636$ (`123` rank-swap pairs; `v2.0` was `-0.4909`); `bt` $\tau = 0.9273$ (`2` swaps).
   - ZINC250k: Kendall $\tau(\text{1e-4}, \text{3e-3}) = +0.3818$ (`62` swaps); `bt` $\tau = 0.8182$ (`5` swaps).
   - Macrocycles: Kendall $\tau(\text{1e-4}, \text{3e-3}) = +0.6000$ (`39` swaps); `bt` $\tau = 0.8909$ (`3` swaps).
   - **Mandate:** Single-LR comparisons (e.g., fixed `3e-4`) are invalid. Every tokenizer MUST use its own fairly tuned configuration from an identical coarse-to-fine grid on the train-carved tuning split.
2. **Theorem-5 Anti-Collapse Alignment (`v2.0 -> v2.1`):** Enforcing `max_heavy_atoms_per_token = 2` ($\Psi_{\text{collapse}} \equiv 0$, `formal/V2CausalMemory.lean`) + atomic bracket glyphs (`0` UNK, `100.000%` bijection across all `6,000` val molecules) improved `molwarp_v2` on QM9 from `4.1828 -> 3.3100` (`-0.873 bp/atom`) and on Macrocycles from `2.7740 -> 2.7325` (`#1/11` overall).
3. **Observed Ring-Complexity Scaling Law (Primary Hypothesis for `10M`/`30M`):**
   - **Macrocycles** (high ring-cutwidth / bridged / macrocyclic): `molwarp_v2` (`2.7325`) beats `length_matched_control` (`3.0093`, `-0.277 bp/atom`), `spe` (`3.4107`, `-0.678`), `molwarp_v1` (`3.4304`, `-0.698`), `canonical` (`4.2959`, `-1.563`), and every other baseline by a landslide; `molwarp_v2_glyph` (`3.6491`) beats fertility-matched `atom_in_smiles` (`3.9754`, `-0.326`).
   - **QM9** (high ring density per atom): `molwarp_v2` (`3.3100`) beats `length_matched_control` (`3.5850`, `-0.275`), `canonical` (`3.5749`, `-0.265`), `molwarp_v1` (`3.9575`, `-0.648`), and ties `atom_in_smiles` (`3.3088`).
   - **ZINC250k** (mostly unbridged drug-like chains, `92.3%` trivial `<RC:0>`): `molwarp_v2` (`3.3437` at `1e11`; `3.3874` at `1.5e11`) beats every published SOTA baseline (`molwarp_v1` `3.5946`, `smirk_gpe` `3.7835`, `ape` `3.7879`, `atom_in_smiles` `3.8068`, `spe` `3.8316`, `canonical` `3.9562`, `selfies` `3.9967`, `safe` `4.9364`), and sits within `±0.03 bp/atom` of `length_matched_control` (`3.3161` at `1e11` with `V=257` vs `V=378`; `3.4214` at `1.5e11` where `molwarp_v2` wins by `-0.034`). Testing whether `10M`/`30M` with matched vocabulary size resolves ZINC250k cleanly is a primary pre-registered test below.

---

## 2. Standard, Universally Recognized Benchmark Suite

All datasets are deduplicated by canonical SMILES and InChIKey prior to splitting, with programmatic zero-leakage verification (`experiments/audit_dataset_and_leakage.py`).

### 2.1 Generative / Causal Language Modeling — **ZINC250k**
- **Split:** Frozen Bemis-Murcko scaffold split (`198,213` train / `24,777` val / `24,776` locked test; `train.parquet` SHA-256 `bd64c894...`, `val.parquet` SHA-256 `f9a7f1a9...`).
- **Primary Likelihood Metric:** Exact `val_bp_atom` (bits per heavy atom, all predicted non-pad tokens including EOS, exact $\log_2$ conversion, pre-registered base vocabs ensuring zero `<unk>` bias).
- **Standard Generative Quality Metrics (`10,000` temperature-1.0 samples per seed, MOSES / GuacaMol protocol):**
  - `Validity` (RDKit strict sanitization after exact `detokenize` — never treated as sufficient alone because SELFIES trivializes it to `100%`),
  - `Uniqueness@10k` and `Novelty` (disjoint from ZINC250k train InChIKeys),
  - **FCD** (Fréchet ChemNet Distance via `fcd_torch` against val/test reference distribution),
  - `IntDiv1`, `IntDiv2`, `SNN`, `Frag`, `Scaf` (standard MOSES distribution metrics),
  - **3D Physical Realism:** ETKDGv3 + MMFF94 conformer strain energy ($\Delta E_{\text{strain}}$ in kcal/mol) and **PoseBusters** chemical/geometric sanity checks on `1,000` random valid generated molecules per seed.

### 2.2 Quantum / 3D Molecular Property Prediction — **QM9** (Scaffold + Standard + Constant-Formula)
- **Splits:**
  1. **QM9 Bemis-Murcko Scaffold Split** (`100,218 / 12,527 / 12,527`; `train.parquet` SHA-256 `1c9328f1...`) — primary OOD generalization test.
  2. **QM9 Standard Random Split** (`105,999 / 9,636 / 9,637`; `train_standard.parquet` SHA-256 `d9dd67f1...`) — direct comparability with published QM9 literature.
  3. **QM9 $C_7H_{10}O_2$ Isomer Control** (`4,635 / 579 / 579`; generic-scaffold split; `train.parquet` SHA-256 `aef46e64...`) — constant heavy-atom count (`n = 9`) and constant molecular formula, eliminating size confounds.
- **Targets & Units (strictly verified in `data/processed/manifest.json`):**
  - **Intensive Global 3D Electronic Targets** (primary test of spatial/topological representation): `homo` (eV), `lumo` (eV), `gap` (eV), `mu` (Debye), `alpha` ($\text{Bohr}^3$), `r2` ($\text{Bohr}^2$).
  - **Extensive Local Additive Targets** (control group where bag-of-fragments can score well): `u0`, `u298`, `h298`, `g298`, `zpve` (reported in both Hartree and eV via exact `27.211386245988 eV/Ha`), `cv` ($\text{cal/(mol}\cdot\text{K)}$).
- **Metric:** Regression MAE per target + standardized mean relative MAE across the 6 intensive vs 6 extensive targets.

### 2.3 Downstream Property Prediction — **MoleculeNet Standard Scaffold Splits**
Evaluated via pre-train (ZINC250k causal LM) + fine-tune (identical fine-tuning head, seed, and iso-FLOPs/iso-epoch protocol) on 6 universally recognized MoleculeNet benchmarks using canonical **DeepChem / OGB 80/10/10 Bemis-Murcko scaffold splits** (deduplicated by canonical SMILES/InChIKey before splitting):
- **Classification (ROC-AUC $\uparrow$):** `BBBP` (~2,039 mols), `BACE` (~1,513 mols), `ClinTox` (~1,478 mols).
- **Regression (RMSE $\downarrow$):** `ESOL` (~1,128 mols), `FreeSolv` (~642 mols), `Lipophilicity` (~4,200 mols).

### 2.4 Structural Out-of-Distribution Stress Test — **Macrocycles & Bridged Rings**
- **Split:** Frozen parent-scaffold-disjoint Macrocycles / Bridged / Top-Decile-Span split (`24,106 / 4,883 / 4,773`; `train.parquet` SHA-256 `e34dd074...`).
- **Metrics:** Causal LM `val_bp_atom`, generative Validity/FCD, and **ring-cutwidth stratified `bp_atom`** across peak active ring-cutwidth strata $k \in \{0, 1, 2, \ge 3\}$ to directly test Theorem 2 ($\Omega(s \log s)$ KV-cache communication scaling) and Theorem 3 (LIFO stack-depth bound).

---

## 3. Non-Strawman Baselines & Causal Controls (12 Tokenizers + Graph Reference)

Every corpus-dependent tokenizer is fitted **strictly on the active benchmark's `train.parquet`** (`--fit-train-limit 50000` for `10M`/`30M` full runs; zero val/test access).

| # | Arm Name | Category | Vocab / Fitting | Specific Control Role |
|---|---|---|---|---|
| 1 | **`molwarp_v2`** | **Proposed (v2.1)** | LIFO Ring-Stack + Atomic Brackets + Theorem-5 cap ($m_{\max} \le 2$, `max_merges=128`), train-fitted | Primary candidate (`psi_collapse == 0`, 100% bijective, 0 UNK) |
| 2 | **`molwarp_v2_glyph`** | **Proposed Pure-Atom (v2.1)** | Atomic-Bracket LIFO ($m_{\max} = 1$), fixed vocab | Pure causal isolation vs `canonical` & `atom_in_smiles` (zero subword merges!) |
| 3 | **`molwarp_v1`** | Historical Baseline (Frozen) | Frozen `src/molwarp/tokenizer.py` (512 vocab) | Proves genuine advance over broken v1 |
| 4 | **`canonical`** | Standard Baseline | RDKit canonical SMILES glyphs | Universal 1D baseline |
| 5 | **`randomized`** | Augmentation Baseline | Seeded randomized SMILES (10x/epoch) | Tests whether data augmentation replaces LIFO de-aliasing |
| 6 | **`length_matched_control`** | **Primary Compression Control** | Generic canonical BPE matched to `molwarp_v2` mean fertility ($\pm 2\%$) **AND** vocab-matched variant (`V_lmc == V_v2`) | Isolates exact LIFO Ring-Stack gain beyond compression & vocab size |
| 7 | **`atom_in_smiles`** | Modern SOTA Baseline | Ucak et al. (2023) atom-environment tokens | Strongest fixed-atom-level baseline (beat `v2.0` on QM9!) |
| 8 | **`selfies`** | Modern SOTA Baseline | Krenn et al. (2020) | 100% syntactic validity baseline |
| 9 | **`safe`** | Modern SOTA Baseline | Noutahi et al. (2024) fragment-linked SMILES | Modern fragment-order baseline |
| 10 | **`spe`** | Modern SOTA Baseline | Li & Fourches (2021) SMILES Pair Encoding (train-only) | High-compression subword SOTA (beat v1 on $W^*$!) |
| 11 | **`ape`** | Modern SOTA Baseline | Atom Pair Encoding (train-only) | High-compression pair-encoding baseline |
| 12 | **`smirk_gpe`** | Modern SOTA Baseline | Smirk General Pair Encoding (train-only) | Modern chemistry-aware GPE baseline |
| Ref | **2D/3D Graph Transformer (GPS / Graphormer)** | Architectural Upper Bound | Evaluated on identical QM9 & MoleculeNet splits | Contextualizes 1D LM gap vs native 2D/3D graph models |

---

## 4. Scale, Positional Encodings & Dual-Parity Protocol

### 4.1 Model Scales & Positional Encodings
- **`10M` Scale (`preset=10m`):** `n_layers=6, d_model=384, n_heads=6, d_ff=1536` (`~10.7M` non-embedding parameters), **5 seeds** (`42, 43, 44, 45, 46`).
- **`30M` Scale (`preset=30m`):** `n_layers=8, d_model=512, n_heads=8, d_ff=2048` (`~25.2M` non-embedding / `~30M` total parameters), **3 seeds** (`42, 43, 44`).
- **Positional Encodings (Pillar 3 Mechanistic Diagnosis):**
  - Primary matrix: **RoPE**.
  - Mechanistic ablation subset (`molwarp_v2`, `molwarp_v2_glyph`, `canonical`, `length_matched_control`, `atom_in_smiles` at `10M`, 3 seeds on Macrocycles & ZINC250k): **RoPE vs ALiBi vs NoPE**, plus attention-head alignment probes measuring attention mass placed on active LIFO ring-stack open tokens `<RO>` at closure steps `<RC:k>`!

### 4.2 Dual-Parity Compute Accounting (BOTH Required!)
Every benchmark arm at `10M` and `30M` is evaluated under **BOTH** regimes to eliminate the classic "compression buys extra epochs" vs "compression starves gradient steps" tradeoff:
1. **Strict Iso-FLOPs Parity:**
   - `10M`: **`1.0e14` non-embedding FLOPs** per arm (computed via verified `src/molwarp/flops.py`, counting `6*P_non_emb*N_tok` + $O(S^2 d)$ attention + `lm_head` once; sparse `nn.Embedding` lookup excluded).
   - `30M`: **`3.0e14` non-embedding FLOPs** per arm.
   - Stopping rule: Hard `iso_flops` boundary; wall-clock preemption raises `RuntimeError` and never writes `.DONE.json`.
   - Batch size: Matched via `--batch-tokens` (`2048` at `10M`, `4096` at `30M`, microbatch gradient accumulation) using each tokenizer's frozen hyperparameters from GPU Phase 5.
2. **Strict Iso-Data Parity:**
   - Identical molecule pass count across all tokenizers: **10 full passes (epochs)** on ZINC250k (`1.98M` molecule presentations), **15 epochs** on QM9 (`1.50M` presentations), **20 epochs** on Macrocycles (`482k` presentations), **50 epochs** on MoleculeNet fine-tuning.
   - Exact total FLOPs and wall-clock time logged alongside `val_bp_atom` / MAE / ROC-AUC so Pareto frontiers (accuracy vs FLOPs AND accuracy vs data) are plotted explicitly.

---

## 5. Pre-Registered Statistical Analysis & SOTA-Beating Criteria

### 5.1 Statistical Testing Protocol
- Report **mean $\pm$ sample std** across seeds ($n=5$ at `10M`, $n=3$ at `30M`).
- **Hypothesis tests:**
  1. **Paired two-sided t-test** across matched seeds (`seed 42..46`), AND
  2. **Paired stratified bootstrap** (`10,000` resamples over held-out molecules, averaged across seeds) for 95% confidence intervals on $\Delta = \text{metric}(\text{MolWarpV2}) - \text{metric}(\text{baseline})$.
- **Multiple-Comparison Control:** **Holm-Bonferroni** step-down adjustment ($p_{\text{adj}}$) applied across all `11` pairwise baseline comparisons within each `(benchmark, scale, parity_regime)` family.

### 5.2 Pre-Committed Decision Criteria (Zero Post-Hoc Goalpost Moving)
- **Full SOTA Victory (`Claim Tier 1`):** `molwarp_v2` (and/or `molwarp_v2_glyph` in the pure-atom regime) achieves:
  1. Strictly lower error (or higher ROC-AUC / lower FCD) than `canonical`, `molwarp_v1`, `length_matched_control`, AND every SOTA baseline (`atom_in_smiles`, `selfies`, `safe`, `spe`, `ape`, `smirk_gpe`, `randomized`),
  2. Margin **`> 2.0` seed-std** AND **Holm-Bonferroni $p_{\text{adj}} < 0.05$**,
  3. Holding at **BOTH `10M` and `30M`**, across **$\ge 2$ standard benchmark families** (from ZINC250k LM/FCD, QM9 intensive eV MAE, MoleculeNet scaffold mean, Macrocycles OOD), under **BOTH iso-FLOPs AND iso-data**.
- **Topology-Conditional SOTA (`Claim Tier 2` — explicitly predicted by Phase 4/5 pilots):** If `molwarp_v2` meets the `> 2` seed-std + $p_{\text{adj}} < 0.05$ bar against **all baselines including `length_matched_control`** on ring-dense / high-cutwidth benchmarks (**Macrocycles** + **QM9** / bridged MoleculeNet) and beats all published SOTA on ZINC250k, while tying or marginally trailing `length_matched_control` on low-ring-cutwidth ZINC250k chains, we **explicitly frame the paper as a topology-conditional theorem + algorithm** (LIFO Ring-Stack de-aliasing wins proportionally to active ring-cutwidth $k$, verified by our pre-registered $k \in \{0,1,2,\ge 3\}$ stratification!).
- **Honest Falsification (`Claim Tier 3`):** If `molwarp_v2` fails to beat `length_matched_control` (at matched fertility AND vocab size) at `10M`/`30M` on both Macrocycles and QM9 ($p_{\text{adj}} \ge 0.05$), we **do not rationalize or cherry-pick**—we report the honest negative scaling result and center the paper on (i) the Lean-4-verified working-memory theory, (ii) the forensic demolition of $W^*$ v1 and LR rank-flip confounds, and (iii) why scaling Transformer capacity absorbs ring-register aliasing.

---

## 6. Hostile ICML / NeurIPS Reviewer Stress-Test (Top 5 Lethal Rejection Reasons)

| # | Lethal Hostile-Reviewer Objection | Exact Experimental Control / Formal Proof Neutralizing It |
|---|---|---|
| **R1** | *"Your gains are just subword compression / shorter sequence length / smaller vocabulary, not LIFO ring-stack de-aliasing."* | **Three-layered neutralization:** (a) `length_matched_control` matches `molwarp_v2` fertility within $\pm 2\%$ using generic canonical BPE (zero LIFO), PLUS a vocab-size-matched control (`V_lmc == V_v2`) so LM-head FLOPs and softmax size are identical; (b) `molwarp_v2_glyph` vs `canonical` & `atom_in_smiles` tests pure LIFO with **zero subword merges** (`m_max = 1`); (c) dual **iso-FLOPs AND iso-data** parity eliminates hidden epoch advantages. |
| **R2** | *"Your own Phase 5 audit showed massive LR rank flips ($\tau = -0.16$ on QM9); your `10M`/`30M` leaderboard might still be an optimizer/LR artifact."* | Run the exact identical coarse-to-fine grid (`experiments/phase5_hparam_search.py`: `lr × warmup × wd × dropout × batch_tokens`) for **every single tokenizer** at `10M @ 1e13 FLOPs` on the train-carved tuning split BEFORE touching final `val` or `locked_test`, freeze `experiments/frozen_hparams.json`, and include full LR-sensitivity curves in the appendix. |
| **R3** | *"Your new metric $\mathcal{W}_{\text{v2}}$ failed strict per-dataset KC1 on ZINC250k ($r=-0.749$) and pooled KC3 crossed zero (`-0.005`), so your theory doesn't predict LM error."* | Do not hide this. Report the exact component validity breakdown: **`C_ring` (`partial Spearman = +0.469 [+0.158, +0.722]`, dataset-controlled `+0.419 [+0.133, +0.744]`)** and **Pillar C `M_info` (`+0.479 [+0.176, +0.715]`)** are the ONLY predictors with 95% CIs strictly $> 0$ across tokenizers (vs frozen $W^*$ `-0.091`), while `F_2d` governs within-tokenizer ordering difficulty (`formal/V2CausalMemory.lean` 16 constructive theorems, 0 `sorryAx`). Pre-register a fixed-vocab ordering + ring-cutwidth $k \in \{0,1,2,\ge 3\}$ ablation at `10M` to test `F_2d` and `C_ring` orthogonally. |
| **R4** | *"Lower `val_bp_atom` is a proxy; it doesn't prove better generated molecules, valid 3D conformers, or better QM9/MoleculeNet accuracy."* | Evaluate full **MOSES/GuacaMol** (`FCD`, `Validity`, `Uniqueness@10k`, `Novelty`, `IntDiv`), **MMFF94 conformer strain energy + PoseBusters** on generated samples, **QM9 12-target eV MAE** (extensive vs intensive), and **6 MoleculeNet scaffold splits** (`BBBP, BACE, ClinTox, ESOL, FreeSolv, Lipophilicity`) alongside a Graph Transformer reference bound. |
| **R5** | *"Hidden data leakage in train-fitted subword tokenizers (`spe`, `ape`, `smirk_gpe`, `molwarp_v2`) or accidental validation/test peeking."* | Enforce programmatic zero-leakage assertions (`experiments/audit_dataset_and_leakage.py`: `0` InChIKey and `0` Bemis-Murcko scaffold overlap across splits), strict `train.parquet`-only tokenizer fitting, `data/processed/manifest.json` SHA-256 verification before every run, and single-shot `data/locked_test/` evaluation after git-tagging the frozen code and hyperparameters. |

---

## 7. RTX 4050 6 GB Compute Plan, Pilot Calibration & Fallback Matrix

### 7.1 Hardware Disclosure & Mandatory 10-Minute GPU Calibration
- **Current Build/Audit Host:** 16-core Linux CPU, 30 GiB RAM, **no CUDA GPU** (`torch.cuda.is_available() == False`). Measured CPU pilot speeds:
  - `tiny` CPU (`1e11` FLOPs, `--batch-tokens 512`): `~6.8 s/run` (verified over `264` Phase 5 runs in `10m 19s` across 3 parallel processes).
  - `10m` CPU (`1e13` FLOPs): measured `3.153e+09 FLOPs/s` (`~52.9 min/arm` on CPU — infeasible for multi-seed big runs).
- **Target Execution Host:** **NVIDIA RTX 4050 Laptop GPU (6 GB VRAM, Ada Lovelace, BF16/FP16 Tensor Cores)**.
- **Conservative Throughput Estimate (to be replaced by Step 0 on-GPU measurement):** Assuming conservative `~12–18 TFLOPs/s` effective training throughput (~15–22% MFU on 6 GB laptop RTX 4050 with BF16 autocast and `torch.compile` / Flash SDPA):
  - `10M @ 1e13` FLOPs (Phase 5 GPU tuning arm): `~10–15 s` compute + `~15 s` data/eval overhead $\approx$ **`0.5–1.0 min/arm`**.
  - `10M @ 1e14` FLOPs (Tier 1 full arm): **`~3–6 min/arm`**.
  - `30M @ 3e14` FLOPs (Tier 2 full arm): **`~12–20 min/arm`**.
- **Step 0 (Mandatory 10-Minute On-GPU Pilot Calibration):** Before launching any sweep, run one `10M @ 1e13` and one `30M @ 3e13` arm on the RTX 4050 to record exact `achieved_tflops`, peak `torch.cuda.max_memory_allocated()`, and steady-state GPU temperature, and lock the exact `micro_batch_size` keeping peak VRAM **`< 4.8 GB`** (safe headroom below 6.0 GB).

### 7.2 VRAM, Thermal & Checkpoint/Resume Safeguards
- **Precision & Memory:** `torch.amp.autocast("cuda", dtype=torch.bfloat16)` + gradient checkpointing enabled automatically at `30M` (`micro_batch_size=16` at `10M`, `micro_batch_size=8` at `30M`, accumulated to exact `--batch-tokens 2048` / `4096`).
- **Thermal Guard:** Wrapper polls `nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader` between arms; if `temp >= 82 C`, pauses `60s` until `< 75 C` to prevent thermal throttling or laptop shutdown.
- **Atomic Checkpoint & Resume:** Save optimizer + model + RNG + `FLOPsAccountant` state every `500` optimizer steps (`checkpoint_latest.pt`); write `.DONE.json` **strictly after** exact `iso_flops` completion and validation evaluation. Completed `.DONE.json` arms are skipped idempotently on restart; any wall-clock timeout raises `RuntimeError` and deletes incomplete markers.

### 7.3 Highest-Information-First Execution Order (Estimated RTX 4050 Hours)

| Stage | Scope | Arms | Est. Wall-Time (RTX 4050 6 GB) | Decision Gate |
|---|---|---:|---:|---|
| **Stage 0 (Calibration + GPU Phase 5 Freeze)** | 10-min calibration + `phase5_hparam_search.py` (`10m @ 1e13`, 11 tokenizers × 8 configs × 2 datasets: ZINC250k & Macrocycles) -> freeze `experiments/frozen_hparams.json` | 176 | `~2.0–3.0 h` | Confirm GPU LR/bt rank flips & commit frozen `frozen_hparams.json` |
| **Stage 1 (Tier 1 — Core `10M` Causal LM SOTA Matrix)** | 12 tokenizers × 3 datasets (`ZINC250k`, `Macrocycles`, `QM9`) × 5 seeds × **dual parity** (`1e14` iso-FLOPs + iso-data) + `10k` MOSES/GuacaMol/FCD/PoseBusters sampling | 360 | `~24–36 h` | Primary SOTA & topology-scaling verdict; run Holm-Bonferroni tests |
| **Stage 2 (Tier 2 — `10M` QM9 12-Target Regression & MoleculeNet 6-Task Scaffold Splits)** | Top 8 tokenizers (`molwarp_v2`, `molwarp_v2_glyph`, `length_matched_control`, `molwarp_v1`, `canonical`, `atom_in_smiles`, `selfies`, `spe`) × 5 seeds on QM9 (scaffold + standard + `C7H10O2`) & 6 MoleculeNet tasks | ~280 | `~14–20 h` | Verifies downstream 3D electronic & medicinal-chemistry transfer |
| **Stage 3 (Tier 3 — `30M` Scaling + RoPE/ALiBi/NoPE Mechanistic Probes)** | Top 6 tokenizers × 3 seeds × dual parity at `30M @ 3e14` on ZINC250k & Macrocycles + RoPE/ALiBi/NoPE attention-to-`<RO>` probes at `10M` | 90 | `~20–30 h` | Confirms scale stability (`10M -> 30M`) & Pillar 3 mechanism |
| **Stage 4 (Single-Shot Locked Test & Deterministic Figures)** | Evaluate final frozen checkpoints ONCE on `data/locked_test/` + run deterministic figure/table build scripts | 1 pass | `~1.0 h` | Camera-ready paper tables & figures (zero hand-edited numbers) |
| **Total Full Campaign** | Complete NeurIPS/ICML camera-ready matrix | ~906 | **`~61–90 h`** (~3–4 nights) | |

### 7.4 Reduced 24-Hour Fallback Matrix (If GPU Budget Is Severely Constrained)
If total RTX 4050 runtime must fit inside **$\le 24$ hours**:
1. **Stage 0 (`2.0 h`):** Full GPU Phase 5 freeze (`10m @ 1e13`) on ZINC250k & Macrocycles (never cut fair tuning!).
2. **Core `10M` Dual-Parity Matrix (`10.0 h`):** 8 key tokenizers (`molwarp_v2`, `molwarp_v2_glyph`, `length_matched_control`, `molwarp_v1`, `canonical`, `atom_in_smiles`, `selfies`, `spe`) × 3 seeds × 2 datasets (`ZINC250k` + `Macrocycles`) under BOTH iso-FLOPs (`1e14`) and iso-data + MOSES/FCD sampling.
3. **Downstream `10M` (`6.0 h`):** Top 6 tokenizers × 3 seeds on QM9 scaffold (6 intensive + 2 extensive targets) + 3 MoleculeNet tasks (`BBBP`, `BACE`, `Lipophilicity`).
4. **Scale & Mechanism (`6.0 h`):** Top 4 tokenizers (`molwarp_v2`, `length_matched_control`, `canonical`, `atom_in_smiles`) × 3 seeds at `30M @ 3e14` on Macrocycles + ZINC250k, plus RoPE/ALiBi/NoPE probe on Macrocycles.

---

## 8. Zero Hand-Edited Numbers & Exact Turnkey Commands

**Strict Provenance Policy:** Every table, metric, CI, p-value, and plot in the manuscript MUST be generated deterministically by version-controlled Python scripts (`experiments/generate_paper_tables.py` / `experiments/phase4_v2_killtests.py` / `experiments/phase5_hparam_search.py`) directly from raw `.DONE.json` and `.csv` logs. Zero numbers may be copied or typed manually into LaTeX tables.

### Turnkey RTX 4050 6 GB Commands (Ready to Execute After Checkout of `research/break-and-rebuild`)
```bash
# 0. Verify environment, Lean 4 proofs, dataset SHA-256 manifest, and zero leakage
uv run --no-sync python experiments/preflight_check.py
uv run --no-sync python experiments/download_datasets.py --verify-only
PATH="$HOME/.elan/bin:$PATH" lean formal/MolWarpMetric.lean formal/V2CausalMemory.lean

# 1. GPU Phase 5 Fair Coarse-to-Fine Tuning & Freeze (10M @ 1e13 FLOPs, train-carved split ONLY)
uv run --no-sync python experiments/phase5_hparam_search.py \
  --dataset zinc250k --preset 10m --device cuda --iso-flops 1e13 \
  --batch-tokens-grid 1024,2048 --fit-train-limit 50000 --seed 42 \
  --out-dir experiments/results/hparam_search_10m_gpu \
  --frozen-out experiments/frozen_hparams.json

uv run --no-sync python experiments/phase5_hparam_search.py \
  --dataset macrocycles --preset 10m --device cuda --iso-flops 1e13 \
  --batch-tokens-grid 1024,2048 --fit-train-limit 50000 --seed 42 \
  --out-dir experiments/results/hparam_search_10m_gpu \
  --frozen-out experiments/results/hparam_search_10m_gpu/frozen_hparams_macrocycles.json

# 2. GPU Phase 4 Head-to-Head 10M @ 1e13 Kill-Test (ZINC250k, Macrocycles, QM9)
uv run --no-sync python experiments/phase4_v2_killtests.py \
  --mode lm_killtest --datasets qm9,zinc250k,macrocycles \
  --preset 10m --device cuda --iso-flops 1e13 --batch-tokens 2048 \
  --micro-batch-size 16 --max-train-mols 50000 --max-val-mols 2000 \
  --fit-train-limit 50000 --seed 42 \
  --out-dir experiments/results/phase4_10m_gpu
```
