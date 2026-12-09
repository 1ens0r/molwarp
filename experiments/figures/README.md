# `experiments/figures/` — Publication-Ready Figures

Generated automatically by `uv run python experiments/plot_results.py` from `experiments/results/`.

## Figure Registry
1. `fig1_distortion_vs_tokenizer.png` — 2D edge span, bandwidth, and 3D Boltzmann contact distortion across Fixed-Vocab Causal Controls and External Baselines (from `cpu_distortion_baselines.csv`).
2. `fig2_causal_isolation_isoflops.png` — Downstream `val_bp_atom` / QM9 intensive MAE vs. spatial distortion at strict iso-FLOPs, with XGBoost and random-encoder floors (from GPU run JSONs).
3. `fig3_mechanistic_pe_mask_heatmap.png` — `RoPE` vs. `ALiBi` vs. `NoPE` × `Causal GPT` vs. `Bidirectional MLM` distortion sensitivity heatmap (from GPU run JSONs).
4. `fig4_macrocycle_ring_span.png` — Distortion scaling vs. ring size and heavy-atom count (from `cpu_distortion_baselines_per_molecule.csv`).

## Regenerate Plots
```bash
uv run python experiments/plot_results.py
```
