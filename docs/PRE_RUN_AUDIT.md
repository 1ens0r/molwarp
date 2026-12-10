# Pre-Run Forensic Audit (`molwarp` — Act I, Phases 0–1)

> **Audit Branch:** `research/break-and-rebuild`
> **Pulled Upstream `main` HEAD:** `d5131844ec2f9f90d66142f9354515abf51e19a2` (`Merge pull request #7 from 1ens0r/docs/fix-readme-latex-rendering`)
> **Pre-Fix Results Archive Commit:** `67e50fd` (`experiments/results/` moved intact to `experiments/results_archive_prefix/`)
> **Audit Rule:** Every discrepancy is logged below with exact file paths, raw command evidence, root cause, fix plan, and impact on prior claims **before** any Phase 1 fix is merged onto `research/break-and-rebuild`.

---

## 1. Phase 0 — Environment, Sync & Rebuilt Dataset Verification

### 1.1 Environment & Baseline Verification Outputs

| Check | Exact Command | Exit Code | Raw Verified Result |
|---|---|---:|---|
| Git Sync | `git fetch origin && git checkout main && git pull --ff-only origin main` | `0` | `HEAD = d5131844ec2f9f90d66142f9354515abf51e19a2` (`Already up to date.`) |
| Unit Tests | `uv run --no-sync pytest -q tests/` | `0` | `450 passed in 29.24s` |
| Lean 4 Local Check | `lean formal/MolWarpMetric.lean` | `1` | `lean` binary not installed on this local host (`find / -name lean` empty). Previously verified in GitHub CI (`.github/workflows/ci.yml`) on pinned `leanprover/lean4:v4.36.0`. |
| Preflight (Pre-Rebuild) | `uv run --no-sync python experiments/preflight_check.py` | `1` | `FAIL (14 checks)`: `dataset:auto: found processed datasets: none`; `cuda_available: False` (`torch 2.15.0+cu132`, `rdkit 2026.09.3`, Python `3.14.3`). |
| Dataset Rebuild | `uv run --no-sync python experiments/download_datasets.py` | `0` | `mode=online smoke=False seed=42`; wrote 18 files (`locked_test=5`) in 11m10s. |
| Dataset Integrity | `uv run --no-sync python experiments/download_datasets.py --verify-only` | `0` | `[download_datasets] verified 18 files; locked=5; leakage=0` |
| Preflight (Post-Rebuild) | `uv run --no-sync python experiments/preflight_check.py` | `0` | `PASS (14 checks)` (`dataset:auto: ['macrocycles', 'qm9', 'qm9_c7h10o2', 'zinc250k']`; `[WARN] cuda_available: optional for this device`). |
| Hardware & CPU Throughput | `nvidia-smi` / `nproc` / `free -h` / 5-step `10m` CPU benchmark | `0` | **No CUDA GPU on this host** (`nvidia-smi` absent, `torch.cuda.is_available() == False`). 16 CPU cores, 30 GiB RAM. `10m` Transformer CPU speed: `5 steps in 50.45s` (`3.153e+09 FLOPs/s`, est. **52.9 min per `1e13` FLOPs arm on CPU**). |

### 1.2 Rebuilt `data/processed/` Split Sizes, SHA-256 Digests, eV Units & Leakage Verification

Source manifest: `data/processed/manifest.json` (`seed=42`, `offline=False`, `is_synthetic_targets=False`). `data/locked_test/` was **never read**; its boundary integrity was checked exclusively via `experiments/download_datasets.py --verify-only`.

| Dataset / Split | Train | Val | Locked Test | `train` SHA-256 (prefix 16) | `val` SHA-256 (prefix 16) |
|---|---:|---:|---:|---|---|
| `qm9:scaffold` | 100,218 | 12,527 | 12,527 | `1c9328f1860b1c84` | `c783dcdd53af2d16` |
| `qm9:standard` | 105,999 | 9,636 | 9,637 | `d9dd67f199db7e34` | `494742f05e648bd1` |
| `qm9_c7h10o2:scaffold` | 4,635 | 579 | 579 | `aef46e643020932d` | `ccdd14159645ef33` |
| `zinc250k:scaffold` | 198,213 | 24,777 | 24,776 | `bd64c8944684ff3d` | `f9a7f1a91f81bc65` |
| `macrocycles:parent` | 24,106 | 4,883 | 4,773 | `e34dd0748a9ec62a` | `c9cbc116a0299c91` |

Full SHA-256 digests for all 18 files (including `coords_3d.npz` and `macrocycles/all.parquet`) are recorded verbatim in `data/processed/manifest.json`.

**Programmatic Verification Findings (`data/processed/`):**
1. **eV Unit Calibration (PASS):** Across all 6 QM9 / `qm9_c7h10o2` train/val parquet files: `is_synthetic_targets == 0` everywhere, `0` NaNs in `homo`, `lumo`, `gap`, `homo_ha`, `lumo_ha`, `gap_ha`, and `max |col / col_ha - 27.211386245988| == 3.55e-15` (exact IEEE-754 float64 precision).
2. **Cross-Split Leakage (PASS with Acyclic Note):**
   - `qm9_scaffold`: `0` canonical SMILES overlap, `0` InChIKey overlap, `0` **non-empty** Bemis-Murcko scaffold overlap. Acyclic molecules (`scaffold == ""`) appear in both train (`4,345`) and val (`4,342`) because acyclic graphs have no ring scaffold and are partitioned via Butina/fallback rather than collapsed into one split.
   - `qm9_c7h10o2`: `0` SMILES overlap, `0` InChIKey overlap, `0` non-empty generic scaffold overlap (`""` acyclic count: train `106`, val `105`).
   - `zinc250k`: `0` SMILES overlap, `0` InChIKey overlap, `0` non-empty scaffold overlap (`""` acyclic count: train `978`, val `62`).
   - `macrocycles`: `0` SMILES overlap, `0` InChIKey overlap, `0` scaffold overlap (all macrocycles/bridged/spiro have non-empty scaffolds).
   - `qm9_standard`: standard random split (`0` SMILES overlap, `0` InChIKey overlap, `1,627` shared scaffolds by design).
3. **Stereoisomer Preservation (PASS):**
   - `qm9_scaffold` (train+val): `84,472` molecules with tetrahedral `@`/`@@`, `1,232` with E/Z `/` or `\`, and `256` distinct stereoisomers sharing a 14-character InChIKey connectivity layer (proving stereoisomers were NOT collapsed during deduplication).
   - `zinc250k` (train+val): `130,096` chiral `@`/`@@`, `15,011` E/Z `/` or `\`.
   - `macrocycles` (train+val): `16,602` chiral `@`/`@@`, `3,793` E/Z `/` or `\`.
4. **Pre-Fix Archive & Stale-Path Grep (PASS):** All 182 pre-fix entries (`194` tracked files) archived via `git mv experiments/results experiments/results_archive_prefix` (`67e50fd`). `experiments/results/` now contains only `README.md`. `grep -rn "results_archive_prefix" src/ experiments/ scripts/ autoresearch/ tests/` returned zero hits.

---

## 2. Phase 1 — Forensic Harness & Leakage Discrepancies (Logged Prior to Fix)

### Discrepancy 1(a): Wall-Clock / `max_steps` Can Silently Pre-Empt `--iso-flops`
- **Where:** `experiments/train_baselines.py:1103, 1172-1177, 1284, 1331-1336` and `scripts/run_stage1_2_gpu.{sh,ps1}` (`BUDGET_SEC=360`).
- **Evidence:** Both `train_language_model` and `train_qm9_regression` exit the loop with `stop_reason = "wall_clock"` (or `"max_steps"`) when `time.time() >= deadline` even if `--iso-flops > 0` was specified, and still write `<run>.DONE.json` with `"status": "complete"`.
- **Archived Run Audit:** Inspection of all 137 top-level JSONs in `experiments/results_archive_prefix/` found **93 neural runs** with `stop_reason == "iso_flops"` (`0` `wall_clock`, `0` `max_steps`) and **7 classical XGBoost runs** (`stop_reason` N/A). However, raising `ISO_FLOPS` 10x to `5e13` with `BUDGET_SEC=360` creates an immediate silent-truncation hazard on slow/throttled GPUs or CPU runs.
- **Root Cause:** Wall-clock timeout was treated as a normal completion trigger rather than an abort condition when an explicit iso-FLOPs budget is active.
- **Fix Plan (`w-p1-train-harness`):** Raise hard `RuntimeError` (and write no `.DONE.json`) if `wall_clock` or `max_steps` terminates training before reaching `--iso-flops` (unless `--smoke-test` or `--allow-incomplete-flops` is explicitly passed). Raise driver default `BUDGET_SEC` to `3600`.
- **Impact on Prior Claims:** Archived `5e12` runs were not pre-empted by wall-clock, so this fix protects all upcoming `1e13` / `5e13` runs from silent FLOPs inequality.

### Discrepancy 1(b): FLOPs Accounting Charges Dense Matmul FLOPs for Sparse Embedding Lookups and Per-Token Regression Heads
- **Where:** `src/molwarp/flops.py:104-106, 182-186` and `src/molwarp/models/transformer.py:384, 412, 424-435`.
- **Evidence:** `MolWarpTransformer` defaults to `tie_embeddings=False`, so `self.parameters()` contains BOTH `embedding.weight` ($V \cdot d$) and `lm_head.weight` ($V \cdot d$). `FLOPsAccountant.from_model` passes total `count_parameters(model)` into `6 * P * N_tok`.
  1. For `causal_lm` / `mlm` with untied embeddings, `6 * P * N_tok` charges **$6 V d N_{\text{tok}}$ for the sparse table lookup `nn.Embedding`**, double-counting vocab-dependent FLOPs (2x penalty on larger-vocab tokenizers like `smirk_gpe`/`spe`/`ape` with $V \approx 2048$ vs `canonical` $V \approx 165$).
  2. For `qm9_intensive` regression (no `lm_head`), `6 * P * N_tok` STILL charges $6 V d N_{\text{tok}}$ phantom FLOPs for `embedding.weight` AND charges $6 P_{\text{reg}} N_{\text{tok}}$ for `regression_head` even though `regression_head` runs **once per molecule ($B$)** after mean-pooling, not once per token ($N_{\text{tok}}$).
  3. Archived Wave 1 evidence (`experiments/results_archive_prefix/causal_lm__*__rope__causal__10m.json`): `canonical` reported `param_count = 9,884,160` while `smirk_gpe` reported `param_count = 9,910,400` (+26,240 from untied vocab growth on the small Track B corpus; on full ZINC250k with $V=2048$, the untied embedding distortion grows to $+1.2\text{M}$ phantom params, >12% FLOPs bias!).
- **Root Cause:** `count_parameters(model)` was passed monolithically instead of separating dense per-token linear parameters (Transformer blocks + final norm + `lm_head` once) from sparse `embedding` lookups and per-sequence `regression_head` layers.
- **Fix Plan (`w-p1-flops-bpatom`):** Exclude sparse `nn.Embedding` lookup from `6 * P_linear * N_tok`, count `lm_head` once for LM tasks (whether tied or untied), count `regression_head` per sequence ($6 P_{\text{reg}} B$) for regression tasks, keep exact $12 L d \sum_b B_b S_{\text{eff}}^2$ attention FLOPs with causal $S-1$ shifting, and expose full parameter breakdown in `accountant.summary()`. Verify against hand-derived exact formula across 2 vocab sizes and 2 sequence lengths.
- **Impact on Prior Claims:** Archived 10M runs with larger vocabularies (`smirk_gpe`, `selfies`) received systematically biased FLOPs budgets relative to `canonical`; on full ZINC250k ($V=2048$) this would create a >10% compute confound.

### Discrepancy 1(c): Spurious `<unk>` Tokenization on Val Corrupts Lossless `val_bp_atom`; MLM `val_bp_atom` Not Comparable
- **Where:** `experiments/train_baselines.py:443-456, 927-976, 1854-1855`.
- **Evidence:**
  1. `codec.build_vocab(train_s)` registers ONLY tokens observed in `train_s`. Even for strictly lossless, closed-vocab or universal-glyph tokenizers (`MolWarpTokenizer` 512 static tokens, OpenSMILES `BASE_GLYPHS`), any rare valid atom/isotope/stereo glyph in `val_s` absent from `train_s` collapses to `<unk>`. `cross_entropy_bits` then scores predicting `<unk>` rather than the true lossless atom, artificially lowering bits-per-atom (lossy compression masquerading as lossless LM likelihood!).
  2. For `arch == "mlm"`, `_evaluate_lm` sums cross-entropy over only ~15% randomly masked positions and divides by total heavy atoms, yielding a number ~6.7x smaller than causal LM that is NOT a valid sequence log-likelihood.
- **Root Cause:** `TokenCodec` discarded closed/base vocabulary tables during `build_vocab`, and `_evaluate_lm` did not track validation `<unk>` counts.
- **Fix Plan (`w-p1-train-harness`, `w-p1-flops-bpatom`):** Pre-register deterministic closed/base vocabularies in `TokenCodec.build_vocab` (zero val leakage), log `val_unk_token_count` / `val_unk_rate` in metrics, and add exact unit tests proving `bits_per_heavy_atom` invariance under trivial lossless syntax splitting (`|bp_1 - bp_2| < 1e-12`).
- **Impact on Prior Claims:** Any prior validation arm with non-zero unseen val glyphs could have received artificially deflated `val_bp_atom` on rare-element/isotope molecules.

### Discrepancy 1(d): Cross-Tokenizer Transformer Init Drift, Permissive Truncation Guard, and Frozen `RandomizedSmilesTokenizer`
- **Where:** `src/molwarp/models/transformer.py:412-452`, `experiments/train_baselines.py:242-251, 359, 415-417`.
- **Evidence:**
  1. **Init RNG Drift:** `MolWarpTransformer.__init__` initializes `self.embedding` ($V \times d$) before `self.blocks`. Because different tokenizers have different $V$, PyTorch's RNG advances by a different number of draws before initializing `self.blocks`, causing different initial Transformer layer weights across tokenizers even at identical `--seed`.
  2. **Permissive Truncation Guard:** `check_truncation` sets `strict = False` when `--iso-flops` is passed without `--save-predictions`/`--require-real-data`/`--run-name`, silently allowing >0.5% truncation.
  3. **Frozen Randomized SMILES:** `_load_external_tokenizer("randomized")` instantiates `RandomizedSmilesTokenizer()` with hardcoded `seed=0, fold=0` (ignoring `--seed`), AND `TokenCodec._token_cache[smiles]` permanently caches the first call so every epoch and every `--seed` emits the exact same single permutation.
- **Root Cause:** Coupling `embedding` RNG consumption before `blocks`, conditional strictness in `check_truncation`, and static default construction + unconditional SMILES caching in `TokenCodec`.
- **Fix Plan (`w-p1-flops-bpatom`, `w-p1-train-harness`):** Initialize `self.blocks` and `self.final_norm` before `self.embedding`/`lm_head`/`regression_head`; make truncation strict whenever `--iso-flops` is set; propagate `--seed` into `RandomizedSmilesTokenizer` and bypass static caching when randomized.
- **Impact on Prior Claims:** Prior `randomized` baseline runs across seeds/epochs actually evaluated a single fixed `seed=0, fold=0` static permutation rather than multi-seed / epoch-varied randomized SMILES, and prior multi-vocab comparisons did not share identical block initialization.

### Discrepancy 1(e): Proven Vocab & Merge Leakage in `MolWarpTokenizer` v1 and Default `spe`/`ape`/`smirk_gpe`
- **Where:** `src/molwarp/tokenizer.py:76-100` (`_MIXED_FRAGMENTS` mined from `autoresearch/splits/track_b_train.jsonl`) and `src/molwarp/baselines.py:33-167` (`_DEFAULT_BPE_CORPUS` + `track_b_train.jsonl` used by `SpeTokenizer`, `ApeTokenizer`, `SmirkGpeTokenizer`).
- **Evidence (Exact Overlap Against Rebuilt `data/processed/` Val Splits):**
  - `autoresearch/splits/track_b_train.jsonl`: 204 molecules (134 non-empty scaffolds).
  - `_DEFAULT_BPE_CORPUS`: 80 strings, of which **1 is an invalid unkekulizable SMILES** (`c1ccc2ccc3cccc4ccc(c1)c2c34`, RDKit `Can't kekulize mol`), leaving 79 valid molecules (26 non-empty scaffolds).
  - **Leaked into `qm9_scaffold:val` (`n=12,527`):**
    - `track_b_train` (`MolWarpTokenizer` v1): **8 exact SMILES / 7 InChIKeys / 5 Bemis-Murcko scaffolds** (`C1CC2CCC1CC2`, `C1CCC2(C1)CCC2`, `C1CCC2(C1)COC2`, `C1CNCCN1`, `c1ccc2c(c1)CCC2`).
    - Combined (`spe`/`ape`/`smirk_gpe`): **11 exact SMILES / 10 InChIKeys / 5 scaffolds**.
  - **Leaked into `qm9_standard:val` (`n=9,636`):**
    - `track_b_train`: **2 SMILES / 3 InChIKeys / 29 scaffolds**.
    - Combined: **3 SMILES / 4 InChIKeys / 31 scaffolds**.
  - **Leaked into `zinc250k:val` (`n=24,777`):**
    - `track_b_train` & Combined: **1 scaffold** (`c1cc2ccc3cccc4ccc(c1)c2c34`, pyrene).
  - `qm9_c7h10o2:val` (`n=579`) and `macrocycles:val` (`n=4,883`): **0** overlap.
  - `SafeTokenizer` (`src/molwarp/baselines.py:521-638`): verified purely rule-based/stateless (**0** learned corpus).
- **Root Cause:** `track_b_train.jsonl` (204 molecules) was constructed independently of the Stage 1 QM9/ZINC250k Bemis-Murcko splits and hardcoded into `MolWarpTokenizer` and `_default_bpe_corpus()`.
- **Fix Plan (`w-p1-leakage-v1`):** Keep frozen v1 `MolWarpTokenizer` untouched as historical baseline; add zero-leakage per-dataset `corpus=train_smiles` fitting to `SpeTokenizer`, `ApeTokenizer`, `SmirkGpeTokenizer`, and `TrainFittedMolWarpTokenizer`, and log the exact leaked-vs-clean delta via `experiments/audit_dataset_and_leakage.py`.
- **Impact on Prior Claims:** Default v1 `MolWarpTokenizer` and default `spe`/`ape`/`smirk_gpe` vocabularies had minor but real scaffold/InChIKey leakage into `qm9_scaffold:val`, `qm9_standard:val`, and `zinc250k:val`, violating strict zero-leakage protocol. All Act II/III benchmarks MUST fit merges strictly on dataset `TRAIN`.

### Discrepancy 1(f): Severe Optimization Confound — 2.0x Tokens/Step & Optimizer-Step Mismatch Across Tokenizers
- **Where:** `experiments/train_baselines.py:1020-1042, 1105, 1132, 1159, 1509`.
- **Evidence (Raw Archived Wave 1 `causal_lm__*__rope__causal__10m.json`):**
  - `bfs`: `mean_seq_len = 24.78`, **`389.08` tokens/step**, **`213` steps** (`val_bp_atom = 3.664`)
  - `canonical`: `mean_seq_len = 23.40`, **`367.36` tokens/step**, **`226` steps** (`val_bp_atom = 3.505`)
  - `selfies`: `mean_seq_len = 20.89`, **`328.00` tokens/step**, **`253` steps** (`val_bp_atom = 4.183`)
  - `smirk_gpe`: `mean_seq_len = 12.56`, **`197.11` tokens/step**, **`423` steps** (`val_bp_atom = 4.238`)
  - Furthermore, `_apply_lr` stepped on raw microbatch counter `step` instead of `optimizer_step`, `_estimate_total_steps` sampled only the first unshuffled `examples[:batch_size]`, and `weight_decay=0.01` was hardcoded with no CLI override.
- **Root Cause:** Sequence-count batching (`--batch-size 16`) at fixed iso-FLOPs gives low-fertility tokenizers ~2x fewer tokens per optimizer step (higher gradient noise scale) and ~2x more optimizer steps, all sharing a fixed `lr=3e-4`.
- **Fix Plan (`w-p1-train-harness`):** Implement `--batch-tokens` (dynamic microbatch accumulation to match non-padding tokens per optimizer step across tokenizers), add `--weight-decay` and `--dropout`, step LR scheduler on `optimizer_step`, estimate total steps over a 256-example sample, and log `optimizer_steps`, `microbatch_steps`, `mean_tokens_per_optimizer_step`, and `std_tokens_per_optimizer_step`.
- **Impact on Prior Claims:** Every prior cross-fertility tokenizer comparison (`canonical` vs `smirk_gpe` vs `selfies` vs `molwarp`) confounded tokenizer representation with a 2x shift in batch token budget, gradient noise scale, and number of AdamW updates.

### Discrepancy 1(g): Incomplete Determinism Controls
- **Where:** `experiments/train_baselines.py:1068-1071, 1243-1246`.
- **Evidence:** Only `torch.manual_seed(seed)` and `torch.cuda.manual_seed_all(seed)` were set; Python `random.seed(seed)`, `np.random.seed(seed)`, `torch.backends.cudnn.deterministic`, `torch.backends.cudnn.benchmark = False`, and `torch.use_deterministic_algorithms` were not configured.
- **Root Cause:** Partial seeding omission.
- **Fix Plan (`w-p1-train-harness`):** Add `_set_deterministic(seed, device)` and verify bit-for-bit identity across back-to-back 50-step runs for both `canonical` and `randomized` in `tests/test_phase1_harness_audit.py`.
- **Impact on Prior Claims:** Prevents non-reproducible drift in multi-seed CUDA runs and randomized tokenizers.

### Bonus Discrepancy 1(h): Stale 66-Molecule `stage4_tokenizer_benchmark.csv` & Archived Stage 2 Row-Count Asymmetry
- **Where:** `experiments/results_archive_prefix/stage4_tokenizer_benchmark.csv` and `experiments/results_archive_prefix/stage2/causal_isolation_report.csv`.
- **Evidence:**
  1. The previously committed `stage4_tokenizer_benchmark.csv` evaluated only **66** molecules (`track_b_val.jsonl`), predated `w-pr5-baselines` (so `spe == ape == smirk_gpe` identically at `W* = 0.284575` and `safe == canonical` at `0.436812`), and ALREADY showed **`spe`/`ape`/`smirk_gpe` beating `molwarp` (`0.284575 < 0.286421`) on $W^*$ itself**, while `molwarp` scored **WORSE than `canonical`** on every length-normalized spatial metric (`norm_edge_span`: `0.1971` vs `0.1805`; `norm_bandwidth`: `0.7999` vs `0.6978`; `ring_closure_stretch`: `0.2269` vs `0.1949`; `boltzmann_3d_distortion`: `0.5032` vs `0.4912`; `spearman_2d`: `0.5638` vs `0.6072`).
  2. In archived `stage2/causal_isolation_report.csv`, `canonical` has `n = 59,268` rows while `adversarial`, `randomized`, and `rcm` each have `n = 52,320` rows (`+6,948` asymmetry).
- **Root Cause:** Stale pre-PR#5 CSV was never regenerated after baseline upgrades, and archived Stage 2 included extra canonical rows.
- **Fix Plan (`w-p2-autopsy-cpu`):** Regenerate `stage4_tokenizer_benchmark.csv` at scale ($\ge 2,000$ molecules per dataset across QM9 val, ZINC250k val, and macrocycles val with 1,000-resample bootstrap 95% CIs and zero-leakage train-only fitting).

---

## 3. Post-Fix Regression Verification & Additional Phase 2 Discrepancies Exposed

### 3.1 Phase 1 Fixes Merged & Verified on `research/break-and-rebuild`

| Discrepancy | Fixing Commit | Regression Tests | Verified Result |
|---|---|---|---|
| 1(a) Stopping rule (`wall_clock`/`max_steps` preemption) | `6047017` (`w-p1-train-harness`) | `tests/test_phase1_harness_audit.py` | Raises hard `RuntimeError` & writes NO `.DONE.json` when `--iso-flops` is pre-empted; driver `BUDGET_SEC` raised to `3600`. |
| 1(b) Non-embedding FLOPs + per-sequence regression head | `d57e392` (`w-p1-flops-bpatom`) | `tests/test_phase1_flops_bpatom.py` | Hand-derived FLOPs exact to `<1e-9` across `V={165, 2048}`, `S={16, 64}` for `causal_lm` & `qm9_intensive`; sparse embedding lookup excluded. |
| 1(c) Lossless `val_bp_atom` exactness & zero `<unk>` | `d57e392` + `6047017` | `tests/test_phase1_flops_bpatom.py`, `tests/test_phase1_harness_audit.py` | Syntax-splitting invariance `<1e-12`; closed/base vocabs pre-registered (`val_unk_token_count == 0`). |
| 1(d) Vocab-invariant block init, strict truncation, seeded `randomized` | `d57e392` + `6047017` | `tests/test_phase1_flops_bpatom.py`, `tests/test_phase1_harness_audit.py` | Bit-identical `blocks`/`final_norm` across `V=165` vs `V=2048`; strict truncation guard active under `--iso-flops`; `--seed` propagated to `RandomizedSmilesTokenizer`. |
| 1(e) Train-only zero-leakage fitting + fast inverted-index BPE | `e8deaa3` + `8af16b0` | `tests/test_phase1_leakage_audit.py` | `SpeTokenizer`/`ApeTokenizer`/`SmirkGpeTokenizer` accept `corpus=train_smiles` (bit-identical inverted-index merges); `TrainFittedMolWarpTokenizer` mines strictly from train. |
| 1(f) `--batch-tokens`, LR step-on-optimizer, `--weight-decay`, `--dropout` | `6047017` (`w-p1-train-harness`) | `tests/test_phase1_harness_audit.py` | Matches `mean_tokens_per_optimizer_step` across 3x fertility gaps (`~494–506` tokens/step across all 10 decomposition arms). |
| 1(g) End-to-end determinism | `6047017` (`w-p1-train-harness`) | `tests/test_phase1_harness_audit.py` | Back-to-back 50-step runs bit-for-bit identical in weights, `val_bp_atom`, `total_flops`, `tokens_processed` for both `canonical` and `randomized`. |

### 3.2 Two Additional Lethal Bugs Exposed by the Scaled 6,000-Molecule Benchmark

1. **Frozen `MolWarpTokenizer` v1 Violates 100% Bijection on Real Chlorinated Drug-Like Molecules (`src/molwarp/tokenizer.py:148-171`):**
   - **Evidence:** On `zinc250k/val.parquet` (`N=2,000`), `MolWarpTokenizer` v1 fails bijection on **9/2,000 molecules (`bijection_rate = 0.9955`, `unk_rate = 0.000270`)** and on `macrocycles/val.parquet` (`N=2,000`) fails on **14/2,000 molecules (`bijection_rate = 0.9930`, `unk_rate = 0.000383`)**. Example: `COc1cc(C/N=C(\C)C2C(=O)NC(=O)N(c3cc(Cl)ccc3Cl)C2=O)cc(OC)c1OC` decodes to `...c2cc(Cl)ccc2C[UNK])C1=O` (RDKit parse failure).
   - **Root Cause:** `_optimal_lex` runs character-level DP iterating `_LENGTHS` longest-first. Because `"c2C"` is in `STATIC_VOCAB` while `"l"` is not, `["c2C", "l", ")"]` (cost 3, using raw-char fallback `"l"` -> `"[UNK]"`) ties `["c2", "Cl", ")"]` (cost 3) and wins the tie-break, destroying `Cl` into `C[UNK]`.
   - **Action:** Frozen v1 `src/molwarp/tokenizer.py` is kept untouched per Hard Rule #3. `MolWarpV2` will lex strictly over pre-tokenized OpenSMILES glyphs (`Cl`, `Br`, `Si`, `Se`, `@@`, `%NN`) so multi-character element glyphs can NEVER be split.
2. **QM9 `RenumberAtoms` Rare Chiral Edge Cases & Benchmark 3D-InChIKey Fix:**
   - **Evidence:** During initial benchmarking, attaching heavy-atom-only 3D coords from `coords_3d.npz` without explicit Hs caused RDKit `MolToInchiKey(mol_3d)` to lose tetrahedral stereochemistry on `56.85%` of QM9 molecules (fixed in `8af16b0` by computing `expected_inchikey` from 2D `Chem.MolFromSmiles(canonical_smiles)` before attaching 3D coords). After that fix, `canonical`, `spe`, `ape`, `smirk_gpe`, `atom_in_smiles`, `selfies`, `safe`, and `randomized` all hit `1.0000` bijection on QM9 (`N=2,000`), while `rcm` (`0.9975`), `adversarial` (`0.9990`), `bfs` (`0.9995`), `spectral` (`0.9995`), and `molwarp` (`0.9995`) still exhibit `1–5/2,000` rare RDKit `RenumberAtoms -> MolToSmiles(canonical=False)` stereochemistry edge-case drops on QM9. `MolWarpV2` must verify exact InChIKey round-trip on every candidate ordering before emission (fail-safe fallback).

