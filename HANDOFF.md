# `molwarp` Progress & RTX 4050 GPU Training Handoff (`HANDOFF.md`)

**Repo:** `https://github.com/1ens0r/molwarp` (`main`)  
**Status:** Acts I, II, and III **COMPLETE, VERIFIED, AND MERGED TO `main`** — ready for RTX 4050 6 GB GPU training (`10M`/`30M`).  
**Verification Gate (CPU Audit Host, `cuda=False`):**
- `uv run --no-sync pytest -q tests/` -> **`655 passed in 32.20s`** (0 failures, 0 skipped)
- `lean formal/MolWarpMetric.lean formal/V2CausalMemory.lean` (Lean `v4.36.0`) -> **exit `0`**, 16 constructive V2 theorems, **zero `sorryAx`**, **zero `Classical.choice`**
- `uv run --no-sync python experiments/download_datasets.py --verify-only` -> **`verified 18 files; locked=5; leakage=0`**
- `uv run --no-sync python experiments/preflight_check.py` -> **`PASS (14 checks)`**
- Frozen v1 files (`src/molwarp/measure.py`, `src/molwarp/tokenizer.py`, `formal/MolWarpMetric.lean`, `formal/lean-toolchain`, `tests/invariants/`) -> **`0` bytes modified**

> **NON-NEGOTIABLE GUARDRAILS:**
> 1. Always run Python via **`uv run --no-sync ...`** on the GPU box so your CUDA PyTorch wheel is never overwritten.
> 2. **NEVER read, tune on, or evaluate on `data/locked_test/`** until all hyperparameters are frozen on GPU and the repository is tagged for final camera-ready evaluation.
> 3. **NEVER mutate frozen v1 baselines** (`src/molwarp/measure.py`, `src/molwarp/tokenizer.py`, `formal/MolWarpMetric.lean`).

---

## 1. Where We Are (Acts I–III Summary)

### Act I — Forensic Audit & Falsification of v1 (`docs/PRE_RUN_AUDIT.md`)
- Rebuilt leak-free eV-calibrated datasets (`qm9` scaffold + standard, `qm9_c7h10o2`, `zinc250k`, `macrocycles`; zero InChIKey and zero Bemis-Murcko scaffold overlap) and archived pre-fix runs in `experiments/results_archive_prefix/`.
- Fixed every harness confound: excluded sparse `nn.Embedding` lookup from FLOPs (`src/molwarp/flops.py`), enforced vocab-invariant Transformer block init (`src/molwarp/models/transformer.py`), turned `--iso-flops` wall-clock preemption into a hard `RuntimeError`, added `--batch-tokens` gradient accumulation and zero-leakage train-only fitting (`spe`, `ape`, `smirk_gpe`), and verified full determinism.
- **Falsified frozen v1 (`experiments/results/phase2/`):**
  - Frozen `MolWarpTokenizer` v1 fails bijection on `9/2,000` ZINC250k (`0.9955`) and `14/2,000` Macrocycles (`0.9930`) via `Cl -> C[UNK]` splitting.
  - Frozen $\mathcal{W}^*$ v1 correlates `+0.965` (Pearson) / `+0.989` (Spearman) with fertility, has negative/zero partial Spearman controlling for `fertility + seq_len` (`-0.220` Wave-1, `-0.091` fresh Phase 4), and `+120.4%` of v1's LM gain came from compression while its ordering *hurt* (`-19.2%`).

### Act II — First-Principles Math, Lean 4 Formalization & `MolWarpV2.1` (`docs/MATH_AUTOPSY_AND_REDESIGN.md`)
- **Invented `MolWarpV2.1` (`src/molwarp/tokenizer_v2.py`, `src/molwarp/measure_v2.py`):**
  1. **LIFO Ring-Stack Transducer (`<RO>` / `<RC:k>`):** Replaces arbitrary absolute SMILES ring digits (`1..9, %10+`) with canonical push `<RO>` and LIFO stack-depth pop `<RC:k>`, eliminating ring-opening register entropy and $R$-way motif aliasing.
  2. **Atomic Bracket Glyphs (`m_max = 1`) + Deterministic Char Fallback:** Treats bracketed heavy atoms (`[C@H]`, `[nH]`, `[O-]`, etc.) as single atomic units while decomposing unseen exotic brackets to char glyphs (`0.000%` UNK, `100.000%` bijection).
  3. **Theorem-5 Anti-Collapse Cap (`max_heavy_atoms_per_token = 2`, `max_merges = 128`):** Enforces $\Psi_{\text{collapse}} \equiv 0$ by construction (`formal/V2CausalMemory.lean` Theorem `psiCollapse_eq_zero_iff`).
- **Verified Phase 4 Kill-Tests (`experiments/results/phase4/`):**
  - **KC4 Bijection & Stereo:** **`6,000/6,000` (`100.000%`)** exact InChIKey match & `0.000%` UNK for `molwarp_v2` and `molwarp_v2_glyph` across QM9, ZINC250k, and Macrocycles.
  - **KC2 Counterexamples:** **`9/9 PASS`** (exact `0.00e+00` drift on syntax inflation and $\text{\AA}\to\text{nm}$ rescaling).
  - **KC3 Metric Validity (`n=33` fresh LM runs, controlling for `fertility + seq_len`):** Pillar C `M_info = +0.479 [+0.176, +0.715]` and `C_ring = +0.469 [+0.158, +0.722]` (dataset-controlled `+0.419 [+0.133, +0.744]`) are strictly $> 0$, vs frozen $W^*$ `-0.091 [-0.441, +0.237]`.
  - **KC1 Fertility Orthogonality:** Pooled **PASS** (`Pearson = -0.6305`, `Spearman = -0.5778`, vs $W^*$ `+0.8926` FAIL); per-dataset ZINC250k (`-0.749`) / Macrocycles (`-0.745`) slightly cross `-0.70` negatively due to $\Psi_{\text{collapse}}$ penalizing over-compressed canonical-order baselines.

### Act III — Fair Tuning, Rank-Flip Discovery & Pre-Registered Plan (`docs/PRERUN_PLAN.md`)
- **264-Run CPU `tiny` Phase 5 Pilot (`experiments/results/hparam_search/`):**
  - **Severe LR & Batch-Tokens Rank Flips on 3/3 Datasets:** `rank_flip_lr=True` and `rank_flip_bt=True` across QM9 ($\tau(\text{1e-4},\text{3e-3}) = -0.1636$, `123` swaps), ZINC250k ($\tau = +0.3818$, `62` swaps), and Macrocycles ($\tau = +0.6000$, `39` swaps). Single-LR comparisons are invalid.
  - **Fair-Tuned Pilot Leaderboards (`1e11` FLOPs, train-carved Bemis-Murcko splits):**
    - **Macrocycles:** **`#1 molwarp_v2` `2.7325`** vs `#2 length_matched_control` `3.0093` (`-0.277`), `#3 spe` `3.4107`, `#4 molwarp_v1` `3.4304`, `#10 canonical` `4.2959`.
    - **QM9:** `#1 atom_in_smiles` `3.3088`, **`#2 molwarp_v2` `3.3100`** (tied within `0.0012`; beats `length_matched_control` `3.5850` by `-0.275`, `canonical` `3.5749`, `molwarp_v1` `3.9575` by `-0.648`).
    - **ZINC250k:** `#1 length_matched_control` `3.3161` (`V=257`), **`#2 molwarp_v2` `3.3437`** (`V=378`, beats ALL published SOTA: `molwarp_v1` `3.5946`, `smirk_gpe` `3.7835`, `ape` `3.7879`, `atom_in_smiles` `3.8068`, `spe` `3.8316`, `canonical` `3.9562`, `selfies` `3.9967`, `safe` `4.9364`), `#3 molwarp_v2_glyph` `3.4993` (beats fertility-matched `atom_in_smiles` `3.8068` by `-0.308`). At `1.5e11` FLOPs (`phase4_lm_killtest`), `molwarp_v2` (`3.3874`) beats `length_matched_control` (`3.4214`) as well.

---

## 2. RTX 4050 6 GB GPU Operator Runbook (Exact Next Steps)

### Step 0 — Pull `main`, Verify CUDA & Datasets (2–5 min)

**Linux / WSL2:**
```bash
git checkout main
git pull --ff-only origin main
uv run --no-sync python -c "import torch, molwarp; print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
uv run --no-sync python experiments/download_datasets.py --verify-only
# If data/processed/ does not exist yet on this GPU box, build it once:
# uv run --no-sync python experiments/download_datasets.py
uv run --no-sync python experiments/preflight_check.py
```

**Windows PowerShell:**
```powershell
git checkout main
git pull --ff-only origin main
uv run --no-sync python -c "import torch, molwarp; print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
uv run --no-sync python experiments/download_datasets.py --verify-only
# If data/processed/ does not exist yet on this GPU box, build it once:
# uv run --no-sync python experiments/download_datasets.py
uv run --no-sync python experiments/preflight_check.py
```

Expected: `cuda: True NVIDIA GeForce RTX 4050 ...`, `[download_datasets] verified 18 files; locked=5; leakage=0`, `[preflight] PASS (14 checks)`.

---

### Step 1 — GPU Phase 5 Fair Coarse-to-Fine Tuning & Freeze (`10m @ 1e13` FLOPs, ~2–3 hours)

Runs the identical coarse-to-fine grid across all 11 tokenizers on **train-carved Bemis-Murcko splits only** (never touches `val.parquet` or `locked_test/`), logs LR/batch-tokens rank flips, and freezes GPU hyperparameters in `experiments/frozen_hparams.json`.

**Linux / WSL2:**
```bash
uv run --no-sync python experiments/phase5_hparam_search.py \
  --dataset zinc250k --preset 10m --device cuda --iso-flops 1e13 \
  --batch-tokens-grid 1024,2048 --micro-batch-size 16 \
  --max-train-mols 50000 --max-val-mols 2000 --fit-train-limit 50000 --seed 42 \
  --out-dir experiments/results/hparam_search_10m_gpu \
  --frozen-out experiments/frozen_hparams.json

uv run --no-sync python experiments/phase5_hparam_search.py \
  --dataset macrocycles --preset 10m --device cuda --iso-flops 1e13 \
  --batch-tokens-grid 1024,2048 --micro-batch-size 16 \
  --max-train-mols 20000 --max-val-mols 2000 --fit-train-limit 20000 --seed 42 \
  --out-dir experiments/results/hparam_search_10m_gpu \
  --frozen-out experiments/results/hparam_search_10m_gpu/frozen_hparams_macrocycles.json
```

**Windows PowerShell:**
```powershell
uv run --no-sync python experiments/phase5_hparam_search.py `
  --dataset zinc250k --preset 10m --device cuda --iso-flops 1e13 `
  --batch-tokens-grid 1024,2048 --micro-batch-size 16 `
  --max-train-mols 50000 --max-val-mols 2000 --fit-train-limit 50000 --seed 42 `
  --out-dir experiments/results/hparam_search_10m_gpu `
  --frozen-out experiments/frozen_hparams.json

uv run --no-sync python experiments/phase5_hparam_search.py `
  --dataset macrocycles --preset 10m --device cuda --iso-flops 1e13 `
  --batch-tokens-grid 1024,2048 --micro-batch-size 16 `
  --max-train-mols 20000 --max-val-mols 2000 --fit-train-limit 20000 --seed 42 `
  --out-dir experiments/results/hparam_search_10m_gpu `
  --frozen-out experiments/results/hparam_search_10m_gpu/frozen_hparams_macrocycles.json
```

---

### Step 2 — GPU Phase 4 Head-to-Head Kill-Test (`10m @ 1e13` FLOPs, ~25–35 min)

Pits `molwarp_v2`, `molwarp_v2_glyph`, `molwarp_v1`, `canonical`, `length_matched_control`, `atom_in_smiles`, `selfies`, `safe`, `smirk_gpe`, `spe`, and `ape` head-to-head across QM9, ZINC250k, and Macrocycles at `10M` scale.

```bash
uv run --no-sync python experiments/phase4_v2_killtests.py \
  --mode lm_killtest --datasets qm9,zinc250k,macrocycles \
  --preset 10m --device cuda --iso-flops 1e13 --batch-tokens 2048 \
  --micro-batch-size 16 --max-train-mols 50000 --max-val-mols 2000 \
  --fit-train-limit 50000 --seed 42 \
  --out-dir experiments/results/phase4_10m_gpu
```
*(In PowerShell, replace `\` line continuations with `` ` ``.)*

---

### Step 3 — Full Pre-Registered Big-Run Campaign (`docs/PRERUN_PLAN.md`)
Follow the highest-information-first schedule in [`docs/PRERUN_PLAN.md`](docs/PRERUN_PLAN.md) (Section 7.3 full 61–90h matrix or Section 7.4 reduced 24h fallback matrix):
1. **Tier 1 (`10M`, 5 seeds, dual iso-FLOPs `1e14` + iso-data):** ZINC250k (+ 10k MOSES/GuacaMol/FCD/PoseBusters), Macrocycles OOD, QM9.
2. **Tier 2 (`10M`, 5 seeds):** QM9 12-target eV MAE (scaffold + standard + `C7H10O2`, intensive vs extensive) & 6 MoleculeNet scaffold splits (`BBBP`, `BACE`, `ClinTox`, `ESOL`, `FreeSolv`, `Lipophilicity`).
3. **Tier 3 (`30M @ 3e14`, 3 seeds + RoPE/ALiBi/NoPE probes):** Scale verification and attention-to-`<RO>` mechanistic diagnosis.
4. **Stage 4 (Single-Shot Locked Test):** Evaluate final frozen checkpoints **once** on `data/locked_test/` after tagging the repo.

**VRAM / Thermal Safeguards (RTX 4050 6 GB):**
- If you hit OOM at `10m`, lower `--micro-batch-size` from `16` to `8` (keep `--batch-tokens` fixed so optimizer steps and gradient-noise scale stay identical!).
- At `30m`, use `--micro-batch-size 8` (or `4`) with BF16 autocast and keep GPU temp `< 82 C`.

---

### Step 4 — Push GPU Results Back to GitHub
After Step 1 & Step 2 finish, commit and push the raw CSV/JSON/MD logs (never commit `data/` parquets or large `.pt` checkpoints):
```bash
git add experiments/frozen_hparams.json experiments/results/hparam_search_10m_gpu/ experiments/results/phase4_10m_gpu/
git commit -m "results(gpu-10m): add RTX 4050 Phase 5 frozen hparams and Phase 4 10M kill-tests"
git push origin main
```

---

## 3. Key File Index & Open Maintainer Action

| File | Purpose |
|---|---|
| [`docs/PRE_RUN_AUDIT.md`](docs/PRE_RUN_AUDIT.md) | Act I forensic harness/leakage audit and dataset SHA-256 ledger |
| [`docs/MATH_AUTOPSY_AND_REDESIGN.md`](docs/MATH_AUTOPSY_AND_REDESIGN.md) | Act II full proofs, 3 pillars, LIFO ring-stack theorems, `v2.0 -> v2.1` post-mortem, Phase 4 kill-criteria ledger |
| [`docs/PRERUN_PLAN.md`](docs/PRERUN_PLAN.md) | Act III pre-registered `10M`/`30M` big-run plan, Holm-Bonferroni criteria, hostile reviewer stress-test, RTX 4050 compute & 24h fallback plan |
| [`formal/V2CausalMemory.lean`](formal/V2CausalMemory.lean) | 16 constructive Lean 4.36.0 theorems (0 `sorryAx`, 0 `Classical.choice`) |
| [`src/molwarp/tokenizer_v2.py`](src/molwarp/tokenizer_v2.py) | `MolWarpV2Tokenizer` & `MolWarpV2GlyphTokenizer` (`v2.1`, LIFO + atomic brackets + $m_{\max} \le 2$) |
| [`src/molwarp/measure_v2.py`](src/molwarp/measure_v2.py) | $\mathcal{W}_{\text{v2}}$ + 3-pillar evaluator & LIFO-aware atom-to-token aligner |
| [`experiments/phase5_hparam_search.py`](experiments/phase5_hparam_search.py) | Fair coarse-to-fine hparam search + LR/batch-tokens rank-flip detector + `frozen_hparams.json` stamper |
| [`experiments/phase4_v2_killtests.py`](experiments/phase4_v2_killtests.py) | 6,000-mol CPU benchmark + 9 adversarial counterexamples + 3-dataset LM kill-test + LOTO/partial-correlation validity |
| [`experiments/frozen_hparams.json`](experiments/frozen_hparams.json) | Stamped CPU `tiny` pilot frozen hparams (to be replaced by Step 1 GPU `10m @ 1e13` freeze) |

- **Open Human Maintainer Action:** Commit the proposed `tests/invariants/test_v2_invariants.py` (agents are forbidden from writing to `tests/invariants/` directly).
