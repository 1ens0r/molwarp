# `molwarp` Stage 5 GPU Handoff — Head-to-Head Benchmark (`MolWarpTokenizer` vs. Current SOTA)

**For:** GPU Operator (RTX 4050 Laptop 6 GB — Windows PowerShell & Linux/WSL2 copy-paste ready)  
**Repo:** `https://github.com/1ens0r/molwarp` (`main`)  
**Goal:** Train identical **10M-parameter Transformers** at strict **`5e12` iso-FLOPs** comparing our newly invented **`MolWarpTokenizer` (`--tokenizer molwarp`)** head-to-head against current SOTA molecular tokenizers (`canonical`, `smirk_gpe`, `atom_in_smiles`, `selfies`, `spe`, `safe`, plus our existing Stage 2 `rcm`/`randomized`/`adversarial` runs) on:
1. **QM9 Constitutional Isomers (`qm9_c7h10o2`, targets `gap,mu,r2,u0`)** — identical formula $\text{C}_7\text{H}_{10}\text{O}_2$, pure 2D/3D spatial-topology test.
2. **QM9 Bemis-Murcko Scaffold Split (`qm9_scaffold`, targets `gap,mu,r2,u0`)** — unseen molecular scaffolds, intensive 3D electronic + thermodynamic targets.
3. **ZINC250k Generative Language Modeling (`zinc250k`, `causal_lm`, bits-per-atom `val_bp_atom`)** — strict iso-FLOPs generative likelihood comparison where unconstrained BPE (`smirk_gpe`) previously degraded (`4.238` vs. `canonical` `3.505`).

> **Zero-Leakage Rule:** Do **NOT** touch or evaluate on `data/locked_test/`. Every command below trains on `train` and evaluates strictly on `val` splits.

---

## 0. Pull Latest `main` & Verify `MolWarpTokenizer` (2 minutes)

Run from the repository root (`molwarp/`). Use `uv run --no-sync` everywhere so your `torch==2.6.0+cu124` CUDA wheel is never overwritten!

**Windows PowerShell**
```powershell
git checkout main
git pull origin main
uv run --no-sync python -c "import torch, molwarp; print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available(), torch.cuda.get_device_name(0)); t = molwarp.MolWarpTokenizer(); print('MolWarpTokenizer vocab:', t.vocab_size, 'sample:', t.encode('C[C@H](N)C(=O)O'))"
uv run --no-sync pytest -q tests/test_molwarp_tokenizer.py
```

**Linux / WSL2**
```bash
git checkout main
git pull origin main
uv run --no-sync python -c "import torch, molwarp; print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available(), torch.cuda.get_device_name(0)); t = molwarp.MolWarpTokenizer(); print('MolWarpTokenizer vocab:', t.vocab_size, 'sample:', t.encode('C[C@H](N)C(=O)O'))"
uv run --no-sync pytest -q tests/test_molwarp_tokenizer.py
```

Expected:
- `torch: 2.6.0+cu124 cuda: True NVIDIA GeForce RTX 4050 ...`
- `MolWarpTokenizer vocab: 512`
- `tests/test_molwarp_tokenizer.py`: all tests pass (~5–10 seconds).

*(If `data/processed/qm9_c7h10o2`, `data/processed/qm9_scaffold`, or `data/processed/zinc250k` are missing on your machine, download them first with `uv run --no-sync python experiments/download_datasets.py --datasets qm9 zinc250k`.)*

---

## 1. Quick 2-Minute GPU Smoke Test for `molwarp` (Recommended First)

Verifies VRAM (< 4.5 GB), AMP, `preds_*.parquet`, and `--tokenizer molwarp` end-to-end before launching the main sweep.

**Windows PowerShell**
```powershell
New-Item -ItemType Directory -Force -Path experiments\results\stage5_smoke | Out-Null
uv run --no-sync python experiments\train_baselines.py `
    --task qm9_intensive --dataset-name qm9_c7h10o2 --data-dir data `
    --tokenizer molwarp --pos-encoding rope --arch causal --targets gap,mu,r2,u0 `
    --preset 10m --iso-flops 2e10 --budget-sec 45 --batch-size 16 --max-seq-len 192 `
    --amp auto --device cuda --seed 0 --require-real-data --save-predictions `
    --output-dir experiments\results\stage5_smoke --run-name smoke_s5_molwarp
```

**Linux / WSL2**
```bash
mkdir -p experiments/results/stage5_smoke
uv run --no-sync python experiments/train_baselines.py \
    --task qm9_intensive --dataset-name qm9_c7h10o2 --data-dir data \
    --tokenizer molwarp --pos-encoding rope --arch causal --targets gap,mu,r2,u0 \
    --preset 10m --iso-flops 2e10 --budget-sec 45 --batch-size 16 --max-seq-len 192 \
    --amp auto --device cuda --seed 0 --require-real-data --save-predictions \
    --output-dir experiments/results/stage5_smoke --run-name smoke_s5_molwarp
```

*(Delete `experiments/results/stage5_smoke` after it passes so smoke files never mix into real results!)*

---

## 2. Main Stage 5 Head-to-Head GPU Sweep (Resumable & Idempotent)

All runs write to `experiments/results/stage5/` and automatically **skip** any arm that already has a `.DONE.json` file, so if your laptop sleeps or you stop early, just re-run the exact same script to resume.

### What Gets Trained (Strict `5e12` Iso-FLOPs, `10m` Preset, `batch_size=16`, `max_seq_len=192`)

| Priority Block | Arms | Benchmarks | Tokenizers | Est. Time (RTX 4050) |
|---|---:|---|---|---|
| **Block A (Highest Priority)** | 8 arms | `qm9_c7h10o2` & `qm9_scaffold` (`gap,mu,r2,u0`) | **`molwarp`** $\times$ `rope`/`nope` $\times$ `causal`/`mlm` *(matches existing 32 Stage 2 arms for `canonical`/`rcm`/`randomized`/`adversarial`!)* | ~25–35 min |
| **Block B (SOTA External Head-to-Head)** | 20 arms | `qm9_c7h10o2` & `qm9_scaffold` (`gap,mu,r2,u0`) | **`smirk_gpe`**, **`atom_in_smiles`**, **`selfies`**, **`spe`**, **`safe`** $\times$ `rope` $\times$ `causal`/`mlm` | ~60–80 min |
| **Block C (ZINC250k Generative `val_bp_atom`)** | 8 arms | `zinc250k` (`causal_lm`, `rope` + `causal`) | **`molwarp`** vs. **`canonical`**, **`rcm`**, **`smirk_gpe`**, **`atom_in_smiles`**, **`selfies`**, **`spe`**, **`safe`** | ~25–35 min |
| **Total (Blocks A+B+C)** | **36 arms** | All 3 core benchmarks | `molwarp` + all SOTA baselines | **~2–2.5 hours** |

> **VRAM Safety:** Peak VRAM on `10m` (`batch_size=16`, `max_seq_len=192`, `amp=auto`) was `<= 281 MiB` on `qm9` and `~2.5–3.5 GiB` on `zinc250k`. If any arm ever OOMs, set `$BatchSize = 8` / `BATCH_SIZE=8` and add `--effective-batch-size 16` to keep gradient dynamics identical.

### 2A. Windows PowerShell (Copy-Paste Full Blocks A + B + C)

```powershell
$ErrorActionPreference = "Continue"
$OutDir = "experiments\results\stage5"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

function Run-Stage5Arm {
    param([string]$RunName, [string[]]$ExtraArgs)
    $DoneFile = Join-Path $OutDir "$RunName.DONE.json"
    if (Test-Path $DoneFile) {
        Write-Host "[SKIP] $RunName (already DONE)" -ForegroundColor DarkGray
        return
    }
    Write-Host "=== [RUN] $RunName ===" -ForegroundColor Cyan
    uv run --no-sync python experiments\train_baselines.py `
        --data-dir data --preset 10m --iso-flops 5e12 --budget-sec 180 `
        --batch-size 16 --max-seq-len 192 --amp auto --device cuda `
        --require-real-data --output-dir $OutDir --run-name $RunName @ExtraArgs
    if ($LASTEXITCODE -ne 0) {
        Write-Warning "[FAIL] $RunName exited with code $LASTEXITCODE"
    }
}

# --- BLOCK A: MolWarpTokenizer across all 4 PE x Mask architectures (matches Stage 2) ---
foreach ($Dataset in @("qm9_c7h10o2", "qm9_scaffold")) {
    foreach ($Pe in @("rope", "nope")) {
        foreach ($Arch in @("causal", "mlm")) {
            $Name = "s5__${Dataset}__qm9_intensive__molwarp__${Pe}__${Arch}__10m__s0"
            Run-Stage5Arm $Name @(
                "--task", "qm9_intensive", "--dataset-name", $Dataset,
                "--tokenizer", "molwarp", "--pos-encoding", $Pe, "--arch", $Arch,
                "--targets", "gap,mu,r2,u0", "--seed", "0", "--save-predictions"
            )
        }
    }
}

# --- BLOCK B: Current SOTA External Tokenizers Head-to-Head on QM9 ---
foreach ($Dataset in @("qm9_c7h10o2", "qm9_scaffold")) {
    foreach ($Tok in @("smirk_gpe", "atom_in_smiles", "selfies", "spe", "safe")) {
        foreach ($Arch in @("causal", "mlm")) {
            $Name = "s5__${Dataset}__qm9_intensive__${Tok}__rope__${Arch}__10m__s0"
            Run-Stage5Arm $Name @(
                "--task", "qm9_intensive", "--dataset-name", $Dataset,
                "--tokenizer", $Tok, "--pos-encoding", "rope", "--arch", $Arch,
                "--targets", "gap,mu,r2,u0", "--seed", "0", "--save-predictions"
            )
        }
    }
}

# --- BLOCK C: ZINC250k Generative Causal LM (val_bp_atom at strict 5e12 iso-FLOPs) ---
foreach ($Tok in @("molwarp", "canonical", "rcm", "smirk_gpe", "atom_in_smiles", "selfies", "spe", "safe")) {
    $Name = "s5__zinc250k__causal_lm__${Tok}__rope__causal__10m__s0"
    Run-Stage5Arm $Name @(
        "--task", "causal_lm", "--dataset-name", "zinc250k",
        "--tokenizer", $Tok, "--pos-encoding", "rope", "--arch", "causal",
        "--seed", "0"
    )
}

# --- Aggregate Stage 5 Summary CSV ---
uv run --no-sync python experiments\aggregate_results.py --results-dir $OutDir
Write-Host "=== STAGE 5 BLOCKS A+B+C COMPLETE ===" -ForegroundColor Green
```

### 2B. Linux / WSL2 Bash (Exact Mirror of Blocks A + B + C)

```bash
#!/usr/bin/env bash
set -uo pipefail

PYTHON="uv run --no-sync python"
OUT_DIR="experiments/results/stage5"
mkdir -p "$OUT_DIR"

run_arm() {
  local run_name="$1"; shift
  if [[ -f "$OUT_DIR/${run_name}.DONE.json" ]]; then
    echo "[SKIP] $run_name (already DONE)"
    return 0
  fi
  echo "=== [RUN] $run_name ==="
  $PYTHON experiments/train_baselines.py \
    --data-dir data --preset 10m --iso-flops 5e12 --budget-sec 180 \
    --batch-size 16 --max-seq-len 192 --amp auto --device cuda \
    --require-real-data --output-dir "$OUT_DIR" --run-name "$run_name" "$@" \
    || echo "[FAIL] $run_name"
}

# --- BLOCK A: MolWarpTokenizer across all 4 PE x Mask architectures (matches Stage 2) ---
for DATASET in qm9_c7h10o2 qm9_scaffold; do
  for PE in rope nope; do
    for ARCH in causal mlm; do
      run_arm "s5__${DATASET}__qm9_intensive__molwarp__${PE}__${ARCH}__10m__s0" \
        --task qm9_intensive --dataset-name "$DATASET" \
        --tokenizer molwarp --pos-encoding "$PE" --arch "$ARCH" \
        --targets gap,mu,r2,u0 --seed 0 --save-predictions
    done
  done
done

# --- BLOCK B: Current SOTA External Tokenizers Head-to-Head on QM9 ---
for DATASET in qm9_c7h10o2 qm9_scaffold; do
  for TOK in smirk_gpe atom_in_smiles selfies spe safe; do
    for ARCH in causal mlm; do
      run_arm "s5__${DATASET}__qm9_intensive__${TOK}__rope__${ARCH}__10m__s0" \
        --task qm9_intensive --dataset-name "$DATASET" \
        --tokenizer "$TOK" --pos-encoding rope --arch "$ARCH" \
        --targets gap,mu,r2,u0 --seed 0 --save-predictions
    done
  done
done

# --- BLOCK C: ZINC250k Generative Causal LM (val_bp_atom at strict 5e12 iso-FLOPs) ---
for TOK in molwarp canonical rcm smirk_gpe atom_in_smiles selfies spe safe; do
  run_arm "s5__zinc250k__causal_lm__${TOK}__rope__causal__10m__s0" \
    --task causal_lm --dataset-name zinc250k \
    --tokenizer "$TOK" --pos-encoding rope --arch causal --seed 0
done

# --- Aggregate Stage 5 Summary CSV ---
$PYTHON experiments/aggregate_results.py --results-dir "$OUT_DIR"
echo "=== STAGE 5 BLOCKS A+B+C COMPLETE ==="
```

---

## 3. Optional Bonus (If You Have an Extra ~1 Hour): Multi-Seed Error Bars (`seeds 1 & 2`)

Adding seeds `1` and `2` for the top 4 contenders (`molwarp`, `canonical`, `smirk_gpe`, `selfies`) on `rope + causal` and `rope + mlm` gives NeurIPS-grade 3-seed mean ± std error bars!

**Windows PowerShell**
```powershell
foreach ($Seed in @(1, 2)) {
    foreach ($Dataset in @("qm9_c7h10o2", "qm9_scaffold")) {
        foreach ($Tok in @("molwarp", "canonical", "smirk_gpe", "selfies")) {
            foreach ($Arch in @("causal", "mlm")) {
                $Name = "s5__${Dataset}__qm9_intensive__${Tok}__rope__${Arch}__10m__s${Seed}"
                Run-Stage5Arm $Name @(
                    "--task", "qm9_intensive", "--dataset-name", $Dataset,
                    "--tokenizer", $Tok, "--pos-encoding", "rope", "--arch", $Arch,
                    "--targets", "gap,mu,r2,u0", "--seed", "$Seed", "--save-predictions"
                )
            }
        }
    }
}
uv run --no-sync python experiments\aggregate_results.py --results-dir experiments\results\stage5
```

*(Same loop works in Bash by changing `for SEED in 1 2; do ... done` with `run_arm`.)*

---

## 4. Quick Sanity Check Before Sending Results Back

Run this 5-second printout to verify zero synthetic fallbacks, exact `~5e12` iso-FLOPs, and preview the head-to-head scoreboard!

**Windows PowerShell / Linux**
```bash
uv run --no-sync python -c "
import glob, json, pathlib
rows = []
for p in sorted(glob.glob('experiments/results/stage5/metrics_*.json')):
    d = json.loads(pathlib.Path(p).read_text())
    rows.append((
        pathlib.Path(p).stem.replace('metrics_', ''),
        d.get('data_is_synthetic'),
        d.get('total_flops', 0.0),
        d.get('val_mae', d.get('val_bp_atom')),
        d.get('peak_vram_mb', 0.0),
    ))
print(f'Total completed Stage 5 arms: {len(rows)}')
for name, syn, fl, metric, vram in rows:
    print(f'{name:62s} syn={str(syn):5s} flops={fl:8.2e} metric={metric:.4f} vram={vram:6.1f}MiB')
"
```

Check:
- `syn=False` for every single row.
- `flops` is `~5.00e+12` for every arm.
- No `smoke` files inside `experiments/results/stage5/`.

---

## 5. Send Results Back (Pick Either Option)

### Option A (Preferred): Push a PR Branch to GitHub
```bash
git checkout -b results/stage5-gpu
git add experiments/results/stage5/
git commit -m "results: add Stage 5 RTX 4050 head-to-head GPU benchmark (molwarp vs SOTA)"
git push -u origin results/stage5-gpu
```
Then open a Pull Request to `main` (just like PR #2 and PR #3!).

### Option B: Send a Single Zip / Tarball
**Windows PowerShell**
```powershell
New-Item -ItemType Directory -Force -Path results | Out-Null
$ts = Get-Date -Format "yyyyMMdd_HHmmss"
Compress-Archive -Path experiments\results\stage5 -DestinationPath "results\stage5_bundle_$ts.zip" -Force
Get-ChildItem results\stage5_bundle_*.zip
```

**Linux / WSL2**
```bash
mkdir -p results
tar -czf "results/stage5_bundle_$(date +%Y%m%d_%H%M%S).tar.gz" experiments/results/stage5
ls -lh results/stage5_bundle_*.tar.gz
```
