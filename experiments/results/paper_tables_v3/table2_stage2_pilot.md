## Table 2: Stage 2 Local CPU Pilot (1.23M Body Params, 10 Seeds, Fair Selection-Split Tuning)
- **Source:** `experiments/results/stage2_v3/stage2_pilot_report.json` (git `e624abf0`)
- **Primary Candidate:** `molwarp_v3_mi_uncap` | **Gate 2 Verdict:** **`PASS`**
- **Power Analysis (90% power, Holm $\alpha=0.05/10$):** Recommended Colab seeds = **`6`**

### Table 2A: Head-to-Head vs. Best-Tuned External Baseline (Iso-FLOPs 6e11, 10 Seeds)

| Dataset | Candidate (`val_bp_atom`) | Best-Tuned Baseline (`val_bp_atom`) | Gain (bpa) | Seed-Std Margin | Paired $d_z$ | Holm $p_{\text{adj}}$ | Min Seeds |
|---|---|---|---:|---:|---:|---:|---:|
| `qm9` | `molwarp_v3_mi_uncap` `3.6827 +/- 0.0423` | `bpe_canon_length_matched` `4.0664 +/- 0.0507` | `+0.3838` | **`+8.22`** | `+6.83` | `3.68e-08` | `4` |
| `zinc250k` | `molwarp_v3_mi_uncap` `2.7314 +/- 0.0242` | `spe` `2.9804 +/- 0.0661` | `+0.2490` | **`+5.00`** | `+3.17` | `1.04e-05` | `6` |
| `macrocycles` | `molwarp_v3_mi_uncap` `2.5747 +/- 0.0100` | `bpe_canon` `3.0480 +/- 0.0609` | `+0.4733` | **`+10.85`** | `+7.47` | `6.28e-09` | `5` |

### Table 2B: Unconfounded 2x2 Ablation (Ring Encoding x Bracket Handling, Zero Subword Merges, 10 Seeds)

| Dataset | Digits + Char (`canonical`) | Digits + Atomic (`smiles_regex`) | LIFO + Char (`lifo_pure`) | LIFO + Atomic (`lifo_atomic`) | Pure LIFO Delta (char) | Pure LIFO Delta (atomic) |
|---|---|---|---|---|---:|---:|
| `qm9` | `4.4639 +/- 0.0769` | `4.1347 +/- 0.0450` | `3.9107 +/- 0.0553` | `3.6503 +/- 0.0297` | `-0.5533` | `-0.4843` |
| `zinc250k` | `3.5022 +/- 0.0709` | `3.4100 +/- 0.0294` | `3.0718 +/- 0.0525` | `3.0319 +/- 0.0546` | `-0.4304` | `-0.3781` |
| `macrocycles` | `3.5870 +/- 0.0500` | `3.5341 +/- 0.0274` | `3.1385 +/- 0.0638` | `3.1001 +/- 0.0355` | `-0.4484` | `-0.4340` |

### Table 2C: Iso-Data Parity Check (4,000 Exact Molecule Presentations, 10 Seeds)

| Dataset | Candidate | `lifo_atomic` | Best `bpe_canon` | `bpe_canon_length_matched` | `deepsmiles_bpe` | `canonical` |
|---|---|---|---|---|---|---|
| `qm9` | `4.1053 +/- 0.0902` | `3.9247 +/- 0.0231` | `5.3562 +/- 0.1138` | `4.8950 +/- 0.1375` | `5.1845 +/- 0.0518` | `4.5154 +/- 0.0604` |
| `zinc250k` | `2.9230 +/- 0.0242` | `2.7194 +/- 0.0360` | `3.1205 +/- 0.0146` | `3.4872 +/- 0.0519` | `3.4045 +/- 0.0252` | `3.0624 +/- 0.0486` |
| `macrocycles` | `2.6928 +/- 0.0236` | `2.5959 +/- 0.0162` | `2.9677 +/- 0.0528` | `3.5270 +/- 0.0157` | `3.3308 +/- 0.0252` | `3.0455 +/- 0.0391` |
