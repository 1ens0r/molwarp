# `experiments/` — Baseline Runners, Metrics, & Publication Plots

Everything needed to prepare leakage-free splits, run CPU & GPU baselines, and generate NeurIPS figures.

## Contents
- `README_GPU_RUN.md` — Step-by-step guide for running the full GPU baseline suite on a CUDA machine.
- `prepare_splits.py` — Generates leakage-free Bemis-Murcko scaffold / Butina Tanimoto cluster splits into `autoresearch/splits/` (canonical SMILES + InChIKey deduplication, zero train/val overlap).
- `run_cpu_distortion_baselines.py` — Evaluates all 12 tokenizers on CPU and writes `results/cpu_distortion_baselines.{csv,json}` + `results/cpu_distortion_baselines_per_molecule.csv`.
- `train_baselines.py` — Runnable PyTorch + XGBoost trainer (`--task causal_lm|qm9_intensive|classical_xgb`, `--tokenizer`, `--pos-encoding rope|alibi|nope`, `--arch causal|mlm`, `--iso-flops`, `--budget-sec`, `--device cuda|cpu`, `--smoke-test`). Writes structured JSON metrics to `results/`.
- `run_gpu_suite.sh` / `run_gpu_suite.ps1` — One-command launchers (Linux / Windows) that run the complete Phase 1–2 GPU baseline matrix (all fixed-vocab controls × positional encodings × masking + external tokenizers + XGBoost + random encoder), aggregate the metrics, and invoke `plot_results.py`.
- `aggregate_results.py` — Folds the per-arm `results/*.json` into the tables the figures need: `causal_isolation.csv`, `pe_mask_ablation.csv`, `suite_summary.csv`.
- `mechanistic_probe.py` — Retrains each PE × mask arm at matched iso-FLOPs, probes the trained attention maps, and writes `results/mechanistic_pe_mask.{json,csv}` (attention mass vs molecular graph distance) + `results/mechanistic_probe_runs.csv`. This is the input for Fig 3.
- `plot_results.py` — Reads `results/` JSON/CSV files and writes publication figures (`fig1`–`fig4`) into `figures/`.
- `results/` — All structured metric outputs (`.json` and `.csv`).
- `figures/` — All rendered publication plots (`.png` / `.pdf`).

## Quick Run Commands
```bash
# 1. Sync environment
uv sync

# 2. CPU distortion baselines + Fig 1 & Fig 4
uv run python experiments/run_cpu_distortion_baselines.py
uv run python experiments/plot_results.py

# 3. Full GPU baseline suite + all figures (on a CUDA machine)
bash experiments/run_gpu_suite.sh          # Linux
powershell -ExecutionPolicy Bypass -File experiments\run_gpu_suite.ps1   # Windows

# 3b. Regenerate tables/figures only (no retraining)
uv run python experiments/aggregate_results.py --results-dir experiments/results
uv run python experiments/plot_results.py --results-dir experiments/results

# 4. Commit and push results & plots back to repo
git add experiments/results/ experiments/figures/
git commit -m "results: add GPU Phase 1-2 baseline metrics and figures"
git push
```
