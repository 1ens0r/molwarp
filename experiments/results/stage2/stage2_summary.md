# Stage 2 failure diagnosis summary

- prediction rows: **958524**
- unique molecules: **38084**
- bootstrap resamples: **1000**
- controls (after dropping constant/all-NaN): `seq_len`, `fertility`, `n_heavy_atoms`
- worst-case ranking score: `excess_transformer_error`

## Top confound-controlled partial correlations — `abs_error_z` (pooled, within-target standardized)

| metric | partial ρ | 95% CI | partial R² | n |
|--------|-----------|--------|-----------|---|
| ring_closure_stretch | -0.090 | [-0.104, -0.076] | 0.008 | 324000 |
| max_ring_size | -0.089 | [-0.102, -0.075] | 0.008 | 324000 |
| norm_bandwidth | -0.079 | [-0.095, -0.063] | 0.006 | 324000 |
| ring_closure_jump_max | -0.064 | [-0.076, -0.051] | 0.004 | 324000 |
| spearman_2d | 0.060 | [0.044, 0.077] | 0.004 | 324000 |
| ring_closure_jump_p95 | -0.058 | [-0.070, -0.045] | 0.003 | 324000 |
| ring_closure_jump_mean | -0.053 | [-0.066, -0.039] | 0.003 | 324000 |
| norm_edge_span | -0.041 | [-0.067, -0.015] | 0.002 | 324000 |
| boltzmann_3d_distortion | -0.024 | [-0.038, -0.010] | 0.001 | 324000 |

## Top confound-controlled partial correlations — `excess_transformer_error_z` (pooled)

| metric | partial ρ | 95% CI | partial R² | n |
|--------|-----------|--------|-----------|---|
| max_ring_size | -0.146 | [-0.161, -0.130] | 0.021 | 55584 |
| ring_closure_stretch | -0.121 | [-0.136, -0.106] | 0.015 | 55584 |
| ring_closure_jump_max | -0.094 | [-0.107, -0.081] | 0.009 | 55584 |
| ring_closure_jump_p95 | -0.086 | [-0.100, -0.072] | 0.007 | 55584 |
| ring_closure_jump_mean | -0.085 | [-0.099, -0.072] | 0.007 | 55584 |
| norm_bandwidth | -0.070 | [-0.085, -0.056] | 0.005 | 55584 |
| spearman_2d | 0.065 | [0.051, 0.078] | 0.004 | 55584 |
| norm_edge_span | -0.051 | [-0.065, -0.037] | 0.003 | 55584 |
| boltzmann_3d_distortion | -0.007 | [-0.018, 0.006] | 0.000 | 55584 |

## Per-target highlights (`abs_error` / `excess_transformer_error`)

- `target_name=gap` / `abs_error`: strongest metric `ring_closure_stretch` partial ρ = -0.133 [-0.146, -0.120], partial R² = 0.018, n = 81000
- `target_name=gap` / `excess_transformer_error`: strongest metric `max_ring_size` partial ρ = -0.121 [-0.138, -0.104], partial R² = 0.015, n = 13896
- `target_name=mu` / `abs_error`: strongest metric `ring_closure_jump_mean` partial ρ = -0.075 [-0.089, -0.060], partial R² = 0.006, n = 81000
- `target_name=mu` / `excess_transformer_error`: strongest metric `ring_closure_jump_p95` partial ρ = 0.016 [-0.001, 0.032], partial R² = 0.000, n = 13896
- `target_name=r2` / `abs_error`: strongest metric `max_ring_size` partial ρ = -0.276 [-0.287, -0.266], partial R² = 0.076, n = 81000
- `target_name=r2` / `excess_transformer_error`: strongest metric `max_ring_size` partial ρ = -0.358 [-0.374, -0.343], partial R² = 0.128, n = 13896
- `target_name=u0` / `abs_error`: strongest metric `ring_closure_stretch` partial ρ = -0.121 [-0.132, -0.108], partial R² = 0.015, n = 81000
- `target_name=u0` / `excess_transformer_error`: strongest metric `max_ring_size` partial ρ = -0.101 [-0.117, -0.086], partial R² = 0.010, n = 13896

## Top confound-controlled partial correlations — `abs_error` (legacy pooled view)

| metric | partial ρ | 95% CI | partial R² | n |
|--------|-----------|--------|-----------|---|
| max_ring_size | -0.101 | [-0.113, -0.090] | 0.010 | 324000 |
| ring_closure_stretch | -0.093 | [-0.105, -0.082] | 0.009 | 324000 |
| norm_bandwidth | -0.075 | [-0.090, -0.058] | 0.006 | 324000 |
| spearman_2d | 0.068 | [0.052, 0.085] | 0.005 | 324000 |
| ring_closure_jump_max | -0.063 | [-0.074, -0.052] | 0.004 | 324000 |
| ring_closure_jump_p95 | -0.056 | [-0.067, -0.045] | 0.003 | 324000 |
| norm_edge_span | -0.052 | [-0.072, -0.032] | 0.003 | 324000 |
| ring_closure_jump_mean | -0.052 | [-0.064, -0.041] | 0.003 | 324000 |
| boltzmann_3d_distortion | -0.028 | [-0.040, -0.015] | 0.001 | 324000 |

## Artifacts

- `metrics_manifest` → `D:\VIT_MAIN\PROJECTS\molwarp\experiments\results\stage2\metrics_manifest.csv`
- `stage2_predictions_with_features` → `D:\VIT_MAIN\PROJECTS\molwarp\experiments\results\stage2\stage2_predictions_with_features.parquet`
- `partial_correlations` → `D:\VIT_MAIN\PROJECTS\molwarp\experiments\results\stage2\partial_correlations.csv`
- `topology_stratified` → `D:\VIT_MAIN\PROJECTS\molwarp\experiments\results\stage2\topology_stratified.csv`
- `ring_span_bins` → `D:\VIT_MAIN\PROJECTS\molwarp\experiments\results\stage2\ring_span_bins.csv`
- `qm9_intensive_vs_extensive` → `D:\VIT_MAIN\PROJECTS\molwarp\experiments\results\stage2\qm9_intensive_vs_extensive.csv`
- `c7h10o2_isomer_breakdown` → `D:\VIT_MAIN\PROJECTS\molwarp\experiments\results\stage2\c7h10o2_isomer_breakdown.csv`
- `mechanistic_slopes` → `D:\VIT_MAIN\PROJECTS\molwarp\experiments\results\stage2\mechanistic_slopes.csv`
- `causal_isolation_report` → `D:\VIT_MAIN\PROJECTS\molwarp\experiments\results\stage2\causal_isolation_report.csv`
- `stage3_autoresearch_input` → `D:\VIT_MAIN\PROJECTS\molwarp\experiments\results\stage2\stage3_autoresearch_input.parquet`
- `worst_failure_cases_json` → `D:\VIT_MAIN\PROJECTS\molwarp\experiments\results\stage2\worst_failure_cases.json`
- `worst_failure_cases_md` → `D:\VIT_MAIN\PROJECTS\molwarp\experiments\results\stage2\worst_failure_cases.md`
