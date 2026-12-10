# `experiments/results/` — Structured Experiment Metrics

All quantitative metrics from CPU and GPU runs MUST be saved here as `.json` or `.csv` files so `experiments/plot_results.py` can discover and plot them automatically.

## Naming & Schema Conventions
- **CPU Distortion Baselines:**
  - `cpu_distortion_baselines.csv` / `.json` — Aggregate distortion, bijection, `[UNK]` rate, fertility, and `ms_per_mol` across all tokenizers.
  - `cpu_distortion_baselines_per_molecule.csv` — Per-molecule breakdown (used by `fig4_macrocycle_ring_span.png`).
- **GPU Training Runs (`experiments/train_baselines.py`):**
  - Auto-named `<task>__<tokenizer>__<pos_encoding>__<arch>__<preset>.json` (e.g., `causal_lm__canonical__rope__causal__10m.json`).
  - Required fields: `val_metric`, `val_bp_atom` (for LM) or `val_mae_per_target` (for QM9 intensive), `total_flops`, `tokens_processed`, `param_count`, `mean_seq_len`, `p95_seq_len`, `max_seq_len`, `peak_vram_mb`, `wall_time_sec`, and `config`.

## After Running on GPU
Run `uv run python experiments/plot_results.py` to regenerate all figures in `experiments/figures/`, then commit both `experiments/results/` and `experiments/figures/`.
