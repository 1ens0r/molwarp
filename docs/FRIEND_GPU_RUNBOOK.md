# molwarp GPU Runbook (friend / operator, RTX 4050 6 GB)

Exact copy-paste commands for Windows PowerShell and Linux/WSL2. Run every
command from the repository root. The Linux (`scripts/run_stage1_2_gpu.sh`) and
Windows (`scripts/run_stage1_2_gpu.ps1`) drivers are exact mirrors.

If an arm OOMs on the 6 GB RTX 4050, set `MOLWARP_MICRO_BATCH` (alias for
`BATCH_SIZE`) to a smaller micro-batch. Keep `EFFECTIVE_BATCH_SIZE` fixed so the
scientific comparison stays apples-to-apples.

---

## 0. Get the code

**Linux / WSL2**

```bash
git pull
# or: git clone https://github.com/1ens0r/molwarp.git && cd molwarp
```

**Windows PowerShell**

```powershell
git pull
# or: git clone https://github.com/1ens0r/molwarp.git; cd molwarp
```

---

## 1. Environment + CUDA check

> **RTX 4050 / CUDA 12.4 wheel pin.** For maximum stability on the 6 GB RTX
> 4050, install the exact CUDA 12.4 wheel below
> (`torch==2.6.0+cu124` from `--index-url https://download.pytorch.org/whl/cu124`).
> Pinning avoids a resolver upgrading to a newer/different CUDA build that may
> not match the installed NVIDIA driver.

**Linux / WSL2**

```bash
uv sync
uv pip install "torch==2.6.0+cu124" --index-url https://download.pytorch.org/whl/cu124
uv run --no-sync python -c "import torch; print(torch.__version__); assert torch.cuda.is_available(), 'CUDA not available'; print(torch.cuda.get_device_name(0)); print(round(torch.cuda.get_device_properties(0).total_memory/1024**2), 'MiB')"
```

**Windows PowerShell**

```powershell
uv sync
uv pip install "torch==2.6.0+cu124" --index-url https://download.pytorch.org/whl/cu124
uv run --no-sync python -c "import torch; print(torch.__version__); assert torch.cuda.is_available(), 'CUDA not available'; print(torch.cuda.get_device_name(0)); print(round(torch.cuda.get_device_properties(0).total_memory/1024**2), 'MiB')"
```

Expected: `2.6.0+cu124`, `True`, and the RTX 4050 device name with ~6000 MiB.
If not, update the NVIDIA driver / reboot before continuing.

Optional safety check (runs a 2-step worst-case VRAM stress test and must stay
under 4.5 GB):

```bash
uv run --no-sync python experiments/preflight_check.py --device cuda --preset 10m --batch-size 16 --max-seq-len 192 --amp auto
```

```powershell
uv run --no-sync python experiments/preflight_check.py --device cuda --preset 10m --batch-size 16 --max-seq-len 192 --amp auto
```

---

## 2. Smoke run (`--mode smoke`)

Fast end-to-end validation (preflight + 3 representative arms + diagnose/plot),
about 5–15 minutes. Data is prepared/downloaded first (`--smoke`, plus
`--offline` when `OFFLINE=1`).

**Linux / WSL2**

```bash
bash scripts/run_stage1_2_gpu.sh --mode smoke
```

**Windows PowerShell**

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_stage1_2_gpu.ps1 --mode smoke
```

Expected log tail: `=== stage1_2 complete: mode=smoke failures=0 ===` and new
`experiments/results/*.DONE.json`, `preds_*.parquet`, `metrics_*.json` files.

---

## 3. Priority Stage 2 run (`--mode causal_priority`, default)

Highest-signal arms first (targets `gap,mu,r2,u0` across canonical/rcm/
randomized/adversarial × rope/nope × causal/mlm on `qm9_c7h10o2` and
`qm9_scaffold`, plus the XGBoost floor over seeds 0/1/2). About 2–4 hours.

**Linux / WSL2**

```bash
bash scripts/run_stage1_2_gpu.sh --mode causal_priority
```

**Windows PowerShell**

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_stage1_2_gpu.ps1 --mode causal_priority
```

---

## 4. Full baseline run (`--mode full_baselines`)

All 12 baseline tokenizers + ZINC250k `val_bp_atom` & macrocycle stress arms at
strict iso-FLOPs, then figures and a bundle. About 6–12 hours.

**Linux / WSL2**

```bash
bash scripts/run_stage1_2_gpu.sh --mode full_baselines
```

**Windows PowerShell**

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_stage1_2_gpu.ps1 --mode full_baselines
```

---

## 5. Expected VRAM & runtime

| Mode | Peak VRAM (bs=16, seq=192, preset=10m) | Runtime (RTX 4050 6 GB) |
| --- | --- | --- |
| preflight stress | must be `< 4500 MiB` | ~10–30 s |
| `smoke` | ~2.5–3.5 GB | ~5–15 min |
| `causal_priority` | ~2.5–3.5 GB | ~2–4 h |
| `full_baselines` | ~2.5–4.0 GB | ~6–12 h |

If VRAM approaches the limit, set a smaller micro-batch:

```bash
MOLWARP_MICRO_BATCH=8 EFFECTIVE_BATCH_SIZE=16 bash scripts/run_stage1_2_gpu.sh --mode causal_priority
```

```powershell
$env:MOLWARP_MICRO_BATCH="8"; $env:EFFECTIVE_BATCH_SIZE="16"
powershell -ExecutionPolicy Bypass -File scripts\run_stage1_2_gpu.ps1 --mode causal_priority
```

`MOLWARP_MICRO_BATCH` is an alias for `BATCH_SIZE` and wins when both are set.
`EFFECTIVE_BATCH_SIZE` keeps `grad_accum_steps = ceil(effective / micro)` so
tokenizers with different sequence lengths still see the same effective batch.

---

## 6. Resume / idempotency

All modes are safe to re-run. Before each arm the driver checks for a
non-empty `preds_<run>.parquet` **and** `<run>.DONE.json`. If both exist the arm
is skipped. Force a recompute with `FORCE=1` (`$env:FORCE="1"`).

---

## 7. Send back results

Artifacts live under:

```text
experiments/results/<run>.DONE.json
experiments/results/metrics_<run>.json
experiments/results/preds_<run>.parquet
experiments/results/logs/*.log
experiments/figures/*.png
results/stage2_bundle_<timestamp>.tar.gz|.zip
```

### 7a. Preferred: upload the bundle

`full_baselines` creates `results/stage2_bundle_<timestamp>.{tar.gz,zip}`. Send
that single file back (email/Slack/Drive) plus `experiments/results/logs/` if
any arm failed.

If the bundle is missing, create it manually:

**Linux / WSL2**

```bash
mkdir -p results
TS=$(date +%Y%m%d_%H%M%S)
tar -czf "results/stage2_bundle_${TS}.tar.gz" \
    experiments/results experiments/figures
ls -lh results/
```

**Windows PowerShell**

```powershell
New-Item -ItemType Directory -Force -Path results | Out-Null
$ts = Get-Date -Format "yyyyMMdd_HHmmss"
Compress-Archive -Path experiments\results, experiments\figures `
    -DestinationPath "results\stage2_bundle_$ts.zip" -Force
Get-ChildItem results
```

### 7b. Or copy the raw artifacts (no bundling)

**Linux / WSL2** — copy to a USB drive mounted at `/media/$USER/DRIVE`:

```bash
mkdir -p "/media/$USER/DRIVE/molwarp_stage2"
cp -r experiments/results experiments/figures "/media/$USER/DRIVE/molwarp_stage2/"
```

**Windows PowerShell** — copy to `D:\molwarp_stage2`:

```powershell
New-Item -ItemType Directory -Force -Path "D:\molwarp_stage2" | Out-Null
Copy-Item -Recurse experiments\results, experiments\figures "D:\molwarp_stage2\"
```

### 7c. Optional S3 upload

If you were given a bucket (replace `BUCKET`):

**Linux / WSL2**

```bash
aws s3 cp results/stage2_bundle_*.tar.gz "s3://BUCKET/molwarp/"
```

**Windows PowerShell**

```powershell
aws s3 cp (Get-ChildItem results\stage2_bundle_*.zip | Select-Object -Last 1).FullName "s3://BUCKET/molwarp/"
```

Report back the exact bundle filename / upload path.

---

## 8. Troubleshooting

- **CUDA not visible** — reinstall the CUDA torch wheel, update the driver,
  reboot. Re-run the Step 1 check.
- **CUDA out of memory** — `MOLWARP_MICRO_BATCH=8` (and
  `EFFECTIVE_BATCH_SIZE=16`), or `MAX_SEQ_LEN=128`, or `PRESET=tiny`.
- **Preflight `vram_stress_2step` FAIL** — copy the printed `peak_vram_mb` and
  reduce micro-batch/seq-len; do not start training until it passes.
- **Truncation guard tripped** — increase `MAX_SEQ_LEN` (default 192) or filter
  long molecules; only use `--allow-truncation` for exploratory runs.
- **Dataset not found** — place splits at
  `data/processed/<dataset>/{train,val}.{parquet,jsonl,csv,smi}` or set
  `DATA_PATH`/`VAL_PATH`/`DATA_DIR`.
- **Stale IDE `PYTHON` path** — the script ignores non-executable values and
  falls back to `uv run --no-sync python`; unset it to silence the warning.
- **No figures** — run
  `uv run --no-sync python experiments/plot_results.py --results-dir experiments/results`.
