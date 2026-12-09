# Running the `molwarp` GPU suite (RTX 4050 Laptop, 6 GB)

This guide takes a fresh Linux **or** Windows machine from `git clone` to the
full Phase 1–2 baseline matrix, metrics tables and publication figures. The
script defaults are tuned for an **NVIDIA RTX 4050 Laptop GPU (6 GB)**, and
everything below is copy-paste friendly.

## Prerequisites

- Python **3.11+** and [`uv`](https://docs.astral.sh/uv/).
  - Linux: `curl -LsSf https://astral.sh/uv/install.sh | sh`
  - Windows: `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`
- An NVIDIA driver new enough for CUDA 12.4 (R550+ recommended). Update it from
  the NVIDIA site or GeForce Experience before installing PyTorch.
- ~10 GB free disk (environment + datasets + figures).
- The frozen splits in `autoresearch/splits/` are already committed; no GPU is
  required to regenerate them.

---

## Step 1 — Clone and enter the repo

```bash
git clone https://github.com/1ens0r/molwarp.git
cd molwarp
```

## Step 2 — Create the environment and install the CUDA PyTorch wheel

`uv sync` installs the pinned Python deps (including a CPU/default `torch`).
Then force the **CUDA 12.4** build so the RTX 4050 is actually used:

```bash
uv sync
uv pip install torch --index-url https://download.pytorch.org/whl/cu124
```

The same two commands work on Windows PowerShell:

```powershell
uv sync
uv pip install torch --index-url https://download.pytorch.org/whl/cu124
```

> If `uv sync` complains about an existing environment, re-run it; the CUDA wheel
> install always comes **after** `uv sync` so it overrides the default build.
> After the CUDA wheel is installed, run Python/pytest with `uv run --no-sync`
> (as the suite does) — a plain `uv run` would re-sync and could replace the CUDA
> build with the locked default. On a CPU-only box, skip the index-url line and
> run the suite with `DEVICE=cpu` (`$env:DEVICE="cpu"` on Windows) — it is
> much slower.

### Verify CUDA is visible (do this before running the suite)

```bash
uv run --no-sync python -c "import torch; print(torch.__version__); assert torch.cuda.is_available(), 'CUDA not available'; print(torch.cuda.get_device_name(0))"
```

Windows PowerShell equivalent:

```powershell
uv run --no-sync python -c "import torch; print(torch.__version__); assert torch.cuda.is_available(), 'CUDA not available'; print(torch.cuda.get_device_name(0))"
```

You must see `torch.cuda.is_available() == True` and the RTX 4050 device name.
If not, see Troubleshooting.

## Step 3 — Frozen splits (already committed)

`autoresearch/splits/track_b_train.jsonl` and
`autoresearch/splits/track_b_val.jsonl` ship with the repo, with zero
`canonical_smiles` / `inchikey` / `scaffold` / `group` overlap (see
`autoresearch/splits/split_manifest.json`). The GPU suite loads these two files
**directly** (`--data-path` + `--val-path`) — no random re-split, no leakage.

To regenerate or extend them (CPU, optional):

```bash
uv run python experiments/prepare_splits.py
# scale up with raw datasets, appended to the built-in corpus:
uv run python experiments/prepare_splits.py \
    --input-smi data/extra.smi \
    --qm9-csv  data/qm9.csv \
    --method scaffold --val-fraction 0.2
```

Never point this at a held-out test file.

## Step 4 — Run the GPU suite

**Linux:**

```bash
bash experiments/run_gpu_suite.sh
```

**Windows PowerShell:**

```powershell
powershell -ExecutionPolicy Bypass -File experiments\run_gpu_suite.ps1
```

Both scripts are mirrors of each other and share the same defaults:

| Variable | Default | Why |
| --- | --- | --- |
| `OUT_DIR` | `<repo>/experiments/results` | Where JSON metrics + figures go. |
| `FIGURES_DIR` | `<repo>/experiments/figures` | Where rendered plots go; set it for scratch runs so they cannot overwrite the committed figures. |
| `DATA_PATH` / `VAL_PATH` | `autoresearch/splits/track_b_{train,val}.jsonl` | Frozen, leakage-free splits. |
| `DEVICE` | `cuda` | RTX 4050 (use `cpu` to fall back). |
| `PRESET` | `10m` | ~10M-param Transformer; fits 6 GB. |
| `BATCH_SIZE` | `16` | Safe for 6 GB at 192 tokens. |
| `MAX_SEQ_LEN` | `192` | Covers the curated corpus; caps VRAM. |
| `ISO_FLOPS` | `5e12` | Matched compute budget across arms. |
| `BUDGET_SEC` | `180` | Per-run wall-clock cap (~3 min). |
| `SEED` | `0` | Deterministic shuffling / masking. |

The suite runs, in order:

1. **Phase 1 — causal control arm** (`rope`/`causal` at matched iso-FLOPs):
   `causal_lm` **and** `qm9_intensive` for the six fixed-vocab tokenizers
   `canonical rcm spectral bfs randomized adversarial`, plus the external
   baselines `smirk_gpe selfies atom_in_smiles`.
2. **Phase 2 — mechanistic ablation** (`rope`/`alibi`/`nope` × `causal`/`mlm`
   at matched iso-FLOPs) on `canonical` and `rcm`.
3. **Classical control** — ECFP4 + RDKit 2D descriptors + XGBoost.
4. **Random-encoder control** — `--freeze-encoder` (frozen embedding + blocks,
   trainable LM head only).
5. **Mechanistic probe (Fig 3)** — `mechanistic_probe.py` retrains each PE × mask
   arm at the same budget and measures the share of attention mass on atom-tokens
   at graph distance 1, 2, 3, 4, ≥5. Disable with `RUN_MECHANISTIC_PROBE=0`.
6. `experiments/aggregate_results.py --results-dir $OUT_DIR` — folds the per-arm
   JSONs into `causal_isolation.csv`, `pe_mask_ablation.csv`, `suite_summary.csv`.
7. `experiments/plot_results.py --results-dir $OUT_DIR` — regenerate figures.

Every run reports `stop_reason` (`iso_flops`, `max_steps`, or `wall_clock`). The
`--iso-flops` budget is a hard cap: no step is started if it would push
`total_flops` past the budget, so matched arms really are matched (expect
`total_flops` slightly *under* `ISO_FLOPS`, never over).

Override anything from the environment, e.g. a longer run:

```bash
BUDGET_SEC=300 ISO_FLOPS=2e13 bash experiments/run_gpu_suite.sh
```

```powershell
$env:BUDGET_SEC="300"; $env:ISO_FLOPS="2e13"; .\experiments\run_gpu_suite.ps1
```

Logs are written to `$OUT_DIR/logs/<run_name>.log`; metrics to
`$OUT_DIR/<run_name>.json`.

## Step 5 — Inspect metrics and figures

| Output | What it contains |
| --- | --- |
| `experiments/results/<task>__<tokenizer>__<pe>__<arch>__<preset>.json` | Exact tokens, params, seq-length stats, FLOPs, peak VRAM, `val_metric`, `stop_reason`, `data_is_synthetic`. |
| `experiments/results/suite_summary.csv` | Every run in one table (provenance / audit). |
| `experiments/results/causal_isolation.csv` | Phase 1 ordering controls feeding `fig2`. |
| `experiments/results/pe_mask_ablation.csv` | Phase 2 PE × mask matrix feeding `fig3`. |
| `experiments/results/mechanistic_pe_mask.{json,csv}` | Attention mass share per graph-distance bin (the actual Fig 3 input). |
| `experiments/results/...__frozen.json` | Random-encoder control. |
| `experiments/results/classical_xgb.json` | ECFP4 + descriptors + XGBoost metrics. |
| `experiments/figures/fig1_distortion_vs_tokenizer.png` | Distortion metrics per tokenizer (needs the CPU distortion table). |
| `experiments/figures/fig2_causal_isolation_isoflops.png` | Ordering controls at iso-FLOPs. |
| `experiments/figures/fig3_mechanistic_pe_mask_heatmap.png` | PE/mask attention-alignment heatmap. |
| `experiments/figures/fig4_macrocycle_ring_span.png` | Ring-closure stretch vs. ring size. |

Quick checks:

```bash
ls -lh experiments/results/ experiments/figures/
python -c "import json,glob; [print(f, json.load(open(f))['val_metric']) for f in glob.glob('experiments/results/*.json')]"
```

`plot_results.py` skips any figure whose input artifact is not yet available, so
you can rerun it after each stage without errors.

## Sanity-check the tooling (no GPU needed)

```bash
uv run --no-sync pytest -q tests/test_models.py
uv run --no-sync python experiments/train_baselines.py \
    --task causal_lm --tokenizer rcm \
    --data-path autoresearch/splits/track_b_train.jsonl \
    --val-path  autoresearch/splits/track_b_val.jsonl \
    --iso-flops 2e8 --device cpu --smoke-test
```

## Troubleshooting

- **`torch.cuda.is_available()` is `False`** — the CUDA wheel was not installed
  or the driver is too old. Re-run
  `uv pip install torch --index-url https://download.pytorch.org/whl/cu124`,
  update the NVIDIA driver, and reboot. Confirm with the Step 2 check.
- **CUDA OOM on the 6 GB RTX 4050** — lower `BATCH_SIZE` (e.g. `8`) or
  `MAX_SEQ_LEN` (e.g. `128`), or use a smaller `PRESET` (`tiny`).
- **`uv run` not found / wrong Python** — run `uv sync` first, or set
  `PYTHON=/path/to/python` (Linux) / `$env:PYTHON="C:\path\python.exe"`
  (Windows) and re-run. A `PYTHON` value that is not an executable (e.g. a stale
  IDE path) is ignored with a warning and the suite falls back to
  `uv run --no-sync python`.
- **`molwarp.baselines` import error** — the tokenizer package is missing; run
  `uv sync` from the repo root.
- **`Validation split not found`** — confirm
  `autoresearch/splits/track_b_val.jsonl` exists (Step 3).
- **No figures** — the relevant artifact is missing; run Step 4 first, then
  `uv run --no-sync python experiments/plot_results.py --results-dir experiments/results`.
