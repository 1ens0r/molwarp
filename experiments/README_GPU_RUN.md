# Running the `molwarp` Stage 1-2 GPU suite (RTX 4050 Laptop, 6 GB)

This guide takes a fresh Linux/WSL2 **or** Windows machine from `git clone` to
the Stage 1-2 baseline matrix, per-molecule predictions, metrics tables and
publication figures. Defaults are tuned for an **NVIDIA RTX 4050 Laptop GPU
(6 GB)**; everything below is copy-paste friendly. See
[`docs/FRIEND_GPU_RUNBOOK.md`](../docs/FRIEND_GPU_RUNBOOK.md) for a condensed
hand-off runbook.

The driver scripts are exact mirrors of each other:

| Linux / WSL2 | Windows PowerShell |
| --- | --- |
| `scripts/run_stage1_2_gpu.sh` | `scripts/run_stage1_2_gpu.ps1` |

## Prerequisites

- Python **3.11+** and [`uv`](https://docs.astral.sh/uv/).
  - Linux/WSL2: `curl -LsSf https://astral.sh/uv/install.sh | sh`
  - Windows: `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`
- NVIDIA driver new enough for CUDA 12.4 (R550+ recommended).
- ~10 GB free disk (environment + datasets + figures + bundles).

```bash
uv sync
uv pip install torch --index-url https://download.pytorch.org/whl/cu124
uv run --no-sync python -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
```

```powershell
uv sync
uv pip install torch --index-url https://download.pytorch.org/whl/cu124
uv run --no-sync python -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
```

> Use `uv run --no-sync` after installing the CUDA wheel (a plain `uv run` may
> re-lock the default CPU build). On a CPU-only box set `DEVICE=cpu`
> (`$env:DEVICE="cpu"`); it is much slower.

## Data layout

The trainer reads any of `.parquet` / `.jsonl` / `.csv` / `.smi`. By default a
dataset name `<name>` resolves to:

```text
data/processed/<name>/train.parquet
data/processed/<name>/val.parquet
```

(or `.jsonl` / `.csv` / `.smi`). You can always override the two files with
`--data-path` / `--val-path`, or point `DATA_DIR` at a different root. Prepare
downloads/splits with `experiments/download_datasets.py` (if present) or
`experiments/prepare_splits.py` before the first run.

## Preflight (recommended before every session)

```bash
uv run --no-sync python experiments/preflight_check.py \
    --device cuda --preset 10m --batch-size 16 --max-seq-len 192 --amp auto
```

The preflight checks Python >= 3.11, all required packages, CUDA visibility,
GPU VRAM (–1.0 GB guard), dataset integrity (`--skip-data-check` to bypass) and
runs a **2-step worst-case VRAM stress test** (`MolWarpTransformer` at
`preset=10m`, `batch_size=16`, `max_seq_len=192`). On CUDA it **fails** if
`peak_vram_mb >= 4500`. It exits `0` on PASS and `1` on FAIL. The suite scripts
call it automatically and abort if it fails.

## Run the suite

**Linux / WSL2**

```bash
bash scripts/run_stage1_2_gpu.sh --mode smoke
bash scripts/run_stage1_2_gpu.sh --mode causal_priority
bash scripts/run_stage1_2_gpu.sh --mode full_baselines
```

**Windows PowerShell**

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_stage1_2_gpu.ps1 --mode smoke
powershell -ExecutionPolicy Bypass -File scripts\run_stage1_2_gpu.ps1 --mode causal_priority
powershell -ExecutionPolicy Bypass -File scripts\run_stage1_2_gpu.ps1 --mode full_baselines
```

### Modes

| Mode | What runs | Typical RTX 4050 time |
| --- | --- | --- |
| `smoke` | prepares/downloads `--smoke` (and `--offline` if `OFFLINE=1`) datasets, preflight VRAM check, 3 compact representative arms (`qm9_c7h10o2`, `qm9_scaffold`, `zinc250k` + XGBoost floor) with `--save-predictions --require-real-data`, then `diagnose_failures.py` + `plot_results.py`. | ~5–15 min |
| `causal_priority` (default) | Highest-signal Stage 2 arms first: `qm9_c7h10o2` + `qm9_scaffold`, targets `gap,mu,r2,u0`, fixed-vocab traversals `canonical rcm randomized adversarial` × (`rope`,`nope`) × (`causal`,`mlm`), plus the XGBoost floor over seeds `0,1,2`, then diagnose + plot. | ~2–4 h |
| `full_baselines` | All 12 baseline tokenizers (`canonical rcm spectral bfs randomized adversarial smirk_gpe spe ape atom_in_smiles selfies safe`) for `causal_lm` + `qm9_intensive`, ZINC250k `val_bp_atom` and macrocycle stress arms at strict iso-FLOPs, then diagnose + plot and bundles `results/stage2_bundle_<timestamp>.tar.gz` (`.zip` on Windows). | ~6–12 h |

### Environment overrides (both scripts)

| Variable | Default | Notes |
| --- | --- | --- |
| `DEVICE` | `cuda` | `cpu` for slow CPU fallback. |
| `PRESET` | `10m` | ~10M-param Transformer; fits 6 GB. |
| `BATCH_SIZE` | `16` | **Alias:** `MOLWARP_MICRO_BATCH` overrides it. |
| `MOLWARP_MICRO_BATCH` | unset | Micro-batch override; wins over `BATCH_SIZE`. |
| `EFFECTIVE_BATCH_SIZE` | unset | If set, `grad_accum_steps = ceil(effective / batch)`, giving tokenizer-independent effective batches. |
| `MAX_SEQ_LEN` | `192` | Caps VRAM and truncation. |
| `ISO_FLOPS` | `5e12` | Matched compute budget across arms. |
| `BUDGET_SEC` | `180` | Per-run wall-clock cap. |
| `DATA_DIR` | `<repo>/data` | Root containing `processed/<dataset>/`. |
| `OUT_DIR` | `<repo>/experiments/results` | Metrics + predictions + logs. |
| `FIGURES_DIR` | `<repo>/experiments/figures` | Set for scratch runs to protect committed figures. |
| `FORCE` | `0` | `1` re-runs arms even when DONE + preds exist. |
| `OFFLINE` | `0` | `1` passes `--offline` to the downloader. |
| `AMP` | `auto` | `auto` -> bf16 if supported else fp16 + GradScaler; `none` on CPU. |
| `SEED` | `0` | Training seed. |
| `SKIP_DATA_CHECK` | `0` | `1` skips the preflight dataset check. |

Example (smaller micro-batch to dodge a transient OOM):

```bash
MOLWARP_MICRO_BATCH=8 EFFECTIVE_BATCH_SIZE=16 BUDGET_SEC=300 \
  bash scripts/run_stage1_2_gpu.sh --mode causal_priority
```

```powershell
$env:MOLWARP_MICRO_BATCH="8"; $env:EFFECTIVE_BATCH_SIZE="16"; $env:BUDGET_SEC="300"
powershell -ExecutionPolicy Bypass -File scripts\run_stage1_2_gpu.ps1 --mode causal_priority
```

## Resume guarantees & idempotency

Before each arm the scripts check for **both**:

```text
$OUT_DIR/<run_name>.DONE.json
$OUT_DIR/preds_<run_name>.parquet   (non-empty)
```

If both exist the arm is skipped automatically. Re-running any mode is safe and
resumes where it left off; set `FORCE=1` to deliberately recompute arms. Each
training run atomically writes:

| Output | Contents |
| --- | --- |
| `<OUT_DIR>/<run_name>.json` | Backward-compatible metrics. |
| `<OUT_DIR>/metrics_<run_name>.json` | Identical metrics payload (new name). |
| `<OUT_DIR>/preds_<run_name>.parquet` | Per-molecule predictions (exact 20-column Deliverable 2 schema). |
| `<OUT_DIR>/<run_name>.DONE.json` | Completion marker: `status`, `preds_file`, `metrics_file`, `total_train_flops`, `tokens_seen`, `peak_vram_mb`, `wall_sec`. |

Metrics include `amp_dtype`, `grad_accum_steps`, `truncated_count`,
`truncated_frac`, `val_std_mae`, `dataset_name`, `target_names`, exact
`tokens_processed` / `total_flops` (per-microbatch) and `peak_vram_mb`.

## VRAM budget (6 GB RTX 4050)

| Knob | Default | If you hit OOM |
| --- | --- | --- |
| `MOLWARP_MICRO_BATCH` / `BATCH_SIZE` | `16` | lower to `8` (keep `EFFECTIVE_BATCH_SIZE`) |
| `MAX_SEQ_LEN` | `192` | lower to `128` |
| `PRESET` | `10m` | `tiny` |
| `AMP` | `auto` | bf16 on Ada; fp16 + GradScaler otherwise |

`train_baselines.py` prints an actionable CUDA-OOM message and calls
`torch.cuda.empty_cache()` after each run. The preflight stress test must stay
under **4.5 GB** peak.

## Truncation guard

Sequences longer than `--max-seq-len` are counted. If
`truncated_frac > --max-truncation-frac` (default `0.005` = 0.5%) the run fails
loudly unless `--allow-truncation` is passed. Increase `MAX_SEQ_LEN` rather than
silently truncating.

## Bundle & upload

`full_baselines` writes a timestamped archive under `results/`:

```text
results/stage2_bundle_<timestamp>.tar.gz   # bash
results/stage2_bundle_<timestamp>.zip      # PowerShell
```

Upload it (plus any logs) back to the project owner; see the runbook for exact
commands.

## Troubleshooting

- **`torch.cuda.is_available()` is `False`** — reinstall the CUDA wheel
  (`uv pip install torch --index-url https://download.pytorch.org/whl/cu124`),
  update the driver, reboot.
- **CUDA OOM** — set `MOLWARP_MICRO_BATCH=8` (optionally
  `EFFECTIVE_BATCH_SIZE=16`) or lower `MAX_SEQ_LEN=128`.
- **Preflight fails `vram_stress_2step`** — reduce the micro-batch/seq-len or
  report the measured `peak_vram_mb`; the arm would OOM too.
- **`Validation split not found`** — check `data/processed/<dataset>/{train,val}.*`
  or pass `DATA_PATH` / `VAL_PATH`.
- **No figures** — run `experiments/plot_results.py --results-dir $OUT_DIR`
  after the suite; figures are skipped when inputs are missing.
