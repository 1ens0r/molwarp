# Stage 2 failure diagnosis summary

- prediction rows: **844718**
- unique molecules: **13000**
- bootstrap resamples: **1000**
- controls (after dropping constant/all-NaN): `seq_len`, `fertility`, `n_heavy_atoms`
- worst-case ranking score: `abs_error`

## Top confound-controlled partial correlations (`abs_error`)

| metric | partial ρ | 95% CI | partial R² | n |
|--------|-----------|--------|-----------|---|
| norm_edge_span | 0.022 | [0.016, 0.027] | 0.000 | 337168 |
| boltzmann_3d_distortion | -0.018 | [-0.021, -0.014] | 0.000 | 337168 |
| max_ring_size | -0.011 | [-0.016, -0.007] | 0.000 | 337168 |
| ring_closure_jump_mean | 0.009 | [0.005, 0.012] | 0.000 | 337168 |
| spearman_2d | -0.007 | [-0.012, -0.003] | 0.000 | 337168 |
| ring_closure_jump_p95 | 0.006 | [0.002, 0.010] | 0.000 | 337168 |
| ring_closure_stretch | -0.003 | [-0.008, 0.001] | 0.000 | 337168 |
| ring_closure_jump_max | -0.002 | [-0.006, 0.002] | 0.000 | 337168 |
| norm_bandwidth | -0.001 | [-0.005, 0.004] | 0.000 | 337168 |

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
