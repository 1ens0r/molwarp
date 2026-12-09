# Stage 2 failure diagnosis summary

- prediction rows: **844068**
- unique molecules: **12925**
- bootstrap resamples: **1000**
- controls (after dropping constant/all-NaN): `seq_len`, `fertility`, `n_heavy_atoms`
- worst-case ranking score: `excess_transformer_error`

## Top confound-controlled partial correlations — `abs_error_z` (pooled, within-target standardized)

| metric | partial ρ | 95% CI | partial R² | n |
|--------|-----------|--------|-----------|---|
| max_ring_size | -0.081 | [-0.093, -0.069] | 0.007 | 329920 |
| ring_closure_stretch | -0.080 | [-0.093, -0.068] | 0.006 | 329920 |
| norm_bandwidth | -0.076 | [-0.093, -0.061] | 0.006 | 329920 |
| spearman_2d | 0.060 | [0.044, 0.077] | 0.004 | 329920 |
| ring_closure_jump_max | -0.050 | [-0.063, -0.037] | 0.002 | 329920 |
| ring_closure_jump_p95 | -0.043 | [-0.056, -0.031] | 0.002 | 329920 |
| norm_edge_span | -0.041 | [-0.063, -0.016] | 0.002 | 329920 |
| ring_closure_jump_mean | -0.037 | [-0.050, -0.024] | 0.001 | 329920 |
| boltzmann_3d_distortion | -0.028 | [-0.042, -0.014] | 0.001 | 329920 |

## Top confound-controlled partial correlations — `excess_transformer_error_z` (pooled)

| metric | partial ρ | 95% CI | partial R² | n |
|--------|-----------|--------|-----------|---|
| max_ring_size | -0.113 | [-0.127, -0.098] | 0.013 | 37056 |
| ring_closure_stretch | -0.097 | [-0.111, -0.083] | 0.010 | 37056 |
| ring_closure_jump_mean | -0.054 | [-0.067, -0.039] | 0.003 | 37056 |
| ring_closure_jump_max | -0.051 | [-0.065, -0.038] | 0.003 | 37056 |
| ring_closure_jump_p95 | -0.049 | [-0.061, -0.035] | 0.002 | 37056 |
| boltzmann_3d_distortion | -0.036 | [-0.047, -0.023] | 0.001 | 37056 |
| spearman_2d | 0.022 | [0.007, 0.036] | 0.000 | 37056 |
| norm_edge_span | -0.022 | [-0.034, -0.008] | 0.000 | 37056 |
| norm_bandwidth | -0.018 | [-0.031, -0.003] | 0.000 | 37056 |

## Per-target highlights (`abs_error` / `excess_transformer_error`)

- `target_name=gap` / `abs_error`: strongest metric `ring_closure_stretch` partial ρ = -0.109 [-0.123, -0.096], partial R² = 0.012, n = 82480
- `target_name=gap` / `excess_transformer_error`: strongest metric `ring_closure_stretch` partial ρ = 0.048 [0.027, 0.072], partial R² = 0.002, n = 9264
- `target_name=mu` / `abs_error`: strongest metric `ring_closure_jump_mean` partial ρ = -0.046 [-0.060, -0.030], partial R² = 0.002, n = 82480
- `target_name=mu` / `excess_transformer_error`: strongest metric `norm_bandwidth` partial ρ = 0.026 [0.005, 0.047], partial R² = 0.001, n = 9264
- `target_name=r2` / `abs_error`: strongest metric `max_ring_size` partial ρ = -0.242 [-0.252, -0.232], partial R² = 0.059, n = 82480
- `target_name=r2` / `excess_transformer_error`: strongest metric `max_ring_size` partial ρ = -0.233 [-0.252, -0.213], partial R² = 0.054, n = 9264
- `target_name=u0` / `abs_error`: strongest metric `ring_closure_stretch` partial ρ = -0.074 [-0.086, -0.061], partial R² = 0.005, n = 82480
- `target_name=u0` / `excess_transformer_error`: strongest metric `max_ring_size` partial ρ = -0.245 [-0.263, -0.227], partial R² = 0.060, n = 9264

## Top confound-controlled partial correlations — `abs_error` (legacy pooled view)

| metric | partial ρ | 95% CI | partial R² | n |
|--------|-----------|--------|-----------|---|
| max_ring_size | -0.087 | [-0.097, -0.077] | 0.008 | 329920 |
| ring_closure_stretch | -0.078 | [-0.087, -0.067] | 0.006 | 329920 |
| norm_bandwidth | -0.069 | [-0.084, -0.051] | 0.005 | 329920 |
| spearman_2d | 0.066 | [0.050, 0.082] | 0.004 | 329920 |
| norm_edge_span | -0.051 | [-0.069, -0.032] | 0.003 | 329920 |
| ring_closure_jump_max | -0.041 | [-0.051, -0.030] | 0.002 | 329920 |
| ring_closure_jump_p95 | -0.033 | [-0.043, -0.023] | 0.001 | 329920 |
| boltzmann_3d_distortion | -0.030 | [-0.042, -0.017] | 0.001 | 329920 |
| ring_closure_jump_mean | -0.028 | [-0.039, -0.017] | 0.001 | 329920 |

## Artifacts

- `metrics_manifest` → `experiments/results/stage2/metrics_manifest.csv`
- `stage2_predictions_with_features` → `experiments/results/stage2/stage2_predictions_with_features.parquet`
- `partial_correlations` → `experiments/results/stage2/partial_correlations.csv`
- `topology_stratified` → `experiments/results/stage2/topology_stratified.csv`
- `ring_span_bins` → `experiments/results/stage2/ring_span_bins.csv`
- `qm9_intensive_vs_extensive` → `experiments/results/stage2/qm9_intensive_vs_extensive.csv`
- `c7h10o2_isomer_breakdown` → `experiments/results/stage2/c7h10o2_isomer_breakdown.csv`
- `mechanistic_slopes` → `experiments/results/stage2/mechanistic_slopes.csv`
- `causal_isolation_report` → `experiments/results/stage2/causal_isolation_report.csv`
- `stage3_autoresearch_input` → `experiments/results/stage2/stage3_autoresearch_input.parquet`
- `worst_failure_cases_json` → `experiments/results/stage2/worst_failure_cases.json`
- `worst_failure_cases_md` → `experiments/results/stage2/worst_failure_cases.md`
