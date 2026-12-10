# Phase 2 Metric Validity

Generated: 2026-12-10T22:32:58+0530

## Wave-1 causal-LM tokenizer table (target `val_bp_atom`)

- rows: 19, tokenizers: 9

| predictor | Pearson | Spearman | Kendall | partial Spearman [95% CI] | partial Kendall [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: |
| molwarp_distortion_W | -0.033 | 0.313 | 0.282 | 0.000 [-0.000, 0.000] | -0.071 [-0.201, 0.202] |
| fertility | 0.218 | 0.452 | 0.389 | 0.000 [-0.000, 0.000] | -0.040 [-0.191, 0.201] |
| seq_len | 0.216 | 0.452 | 0.389 | 0.000 [-0.000, 0.000] | -0.040 [-0.191, 0.201] |
| norm_edge_span | 0.355 | 0.504 | 0.389 | 0.100 [-0.000, 0.229] | 0.067 [-0.164, 0.268] |
| norm_bandwidth | 0.343 | 0.045 | 0.067 | 0.177 [-0.199, 0.532] | 0.127 [-0.248, 0.454] |

W* partial controlling for fertility + seq_len: Spearman -0.220 [-0.550, 0.224], Kendall -0.067 [-0.412, 0.290]

LOTO R^2 / Spearman: base -0.967 / -0.070; base + W* -0.961 / -0.088

Baseline monotonicity break: False (mean residual nan, overall Spearman -0.090)

## Stage 2 tokenizer x ordering table (target `mae`)

- rows: 17, tokenizers: 5

| predictor | Pearson | Spearman | Kendall | partial Spearman [95% CI] | partial Kendall [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: |
| molwarp_distortion_W | -0.170 | 0.061 | 0.037 | 0.000 [-0.000, 0.000] | -0.019 [-0.186, 0.203] |
| fertility | 0.278 | 0.376 | 0.261 | -0.000 [-0.000, 0.000] | -0.028 [-0.189, 0.167] |
| seq_len | 0.277 | 0.376 | 0.261 | -0.000 [-0.000, 0.000] | -0.028 [-0.189, 0.167] |
| norm_edge_span | 0.434 | 0.534 | 0.373 | 0.029 [-0.570, 0.672] | -0.056 [-0.456, 0.499] |
| norm_bandwidth | 0.459 | 0.546 | 0.410 | 0.226 [-0.355, 0.745] | 0.112 [-0.304, 0.614] |

W* partial controlling for fertility + seq_len: Spearman -0.432 [-0.807, 0.180], Kendall -0.280 [-0.628, 0.196]

LOTO R^2 / Spearman: base -0.697 / 0.400; base + W* -0.698 / 0.400

Baseline monotonicity break: False (mean residual nan, overall Spearman 0.061)

