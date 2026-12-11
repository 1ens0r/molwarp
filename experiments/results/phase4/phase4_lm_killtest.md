# Phase 4 Head-to-Head LM Kill-Test

Generated: 2026-12-11T09:01:58+0530

Preset `tiny`, iso-FLOPs `1.500e+11`, batch tokens `512`, seed `42`.

## qm9

| tokenizer | val_bp_atom | fertility | seq_len | W_v2 | W_star | steps | FLOPs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| molwarp_v2 | 3.3274 | 0.7676 | 6.8 | 1.1146 | 0.3271 | 327 | 1.499e+11 |
| molwarp_v2_glyph | 3.6206 | 1.8465 | 16.3 | 1.1146 | 0.4732 | 377 | 1.499e+11 |
| molwarp_v1 | 4.0090 | 0.9879 | 8.7 | 1.4802 | 0.3402 | 333 | 1.500e+11 |
| canonical | 3.6935 | 2.5442 | 22.5 | 1.2720 | 0.4846 | 346 | 1.499e+11 |
| length_matched_control | 3.5273 | 0.9626 | 8.5 | 2.1052 | 0.3579 | 357 | 1.500e+11 |
| atom_in_smiles | 3.3219 | 1.6359 | 14.5 | 1.2720 | 0.4677 | 383 | 1.499e+11 |
| selfies | 3.5065 | 1.4599 | 12.9 | 1.6052 | 0.4224 | 313 | 1.499e+11 |
| safe | 4.8738 | 3.2060 | 28.4 | 1.7143 | 0.5075 | 253 | 1.498e+11 |
| smirk_gpe | 5.0311 | 0.6746 | 6.0 | 2.3912 | 0.3024 | 300 | 1.500e+11 |
| spe | 5.4820 | 0.4880 | 4.3 | 2.5067 | 0.2282 | 278 | 1.499e+11 |
| ape | 6.6182 | 0.5408 | 4.8 | 2.6286 | 0.2391 | 271 | 1.500e+11 |

- v2 beats v1: **True**
- v2 beats canonical: **True**
- v2 beats length-matched control: **True**
- v2 beats every SOTA baseline: **False**
- glyph beats canonical: **True** (fertility matched: False)

## zinc250k

| tokenizer | val_bp_atom | fertility | seq_len | W_v2 | W_star | steps | FLOPs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| molwarp_v2 | 3.3874 | 0.7460 | 14.7 | 2.0780 | 0.4316 | 333 | 1.499e+11 |
| molwarp_v2_glyph | 3.6193 | 1.6738 | 33.5 | 2.0780 | 0.4855 | 323 | 1.498e+11 |
| molwarp_v1 | 3.6976 | 0.7262 | 14.4 | 2.3225 | 0.4198 | 308 | 1.500e+11 |
| canonical | 3.7118 | 1.9530 | 38.8 | 2.1896 | 0.4882 | 304 | 1.495e+11 |
| length_matched_control | 3.4214 | 0.7896 | 15.5 | 3.5659 | 0.4295 | 345 | 1.499e+11 |
| atom_in_smiles | 3.8671 | 1.6728 | 33.5 | 2.1896 | 0.4855 | 334 | 1.500e+11 |
| selfies | 4.0142 | 1.5462 | 31.1 | 2.3474 | 0.4798 | 334 | 1.500e+11 |
| safe | 4.5354 | 2.4819 | 48.1 | 2.3221 | 0.4966 | 243 | 1.496e+11 |
| smirk_gpe | 3.8613 | 0.8351 | 16.3 | 4.0896 | 0.4325 | 219 | 1.499e+11 |
| spe | 3.8204 | 0.3985 | 7.7 | 4.4382 | 0.3218 | 192 | 1.499e+11 |
| ape | 3.7877 | 0.4334 | 8.3 | 4.4729 | 0.3310 | 183 | 1.499e+11 |

- v2 beats v1: **True**
- v2 beats canonical: **True**
- v2 beats length-matched control: **True**
- v2 beats every SOTA baseline: **True**
- glyph beats canonical: **True** (fertility matched: False)

## macrocycles

| tokenizer | val_bp_atom | fertility | seq_len | W_v2 | W_star | steps | FLOPs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| molwarp_v2 | 2.9191 | 0.7218 | 18.7 | 3.2803 | 0.4455 | 300 | 1.499e+11 |
| molwarp_v2_glyph | 3.4157 | 1.7516 | 45.6 | 3.2803 | 0.4858 | 255 | 1.495e+11 |
| molwarp_v1 | 3.6945 | 0.7101 | 18.3 | 3.5043 | 0.4389 | 279 | 1.498e+11 |
| canonical | 4.0360 | 2.0270 | 52.4 | 3.4548 | 0.4875 | 230 | 1.497e+11 |
| length_matched_control | 3.2807 | 0.7260 | 18.7 | 5.0905 | 0.4405 | 313 | 1.498e+11 |
| atom_in_smiles | 3.7557 | 1.7514 | 45.6 | 3.4548 | 0.4858 | 264 | 1.498e+11 |
| selfies | 4.0981 | 1.7079 | 44.4 | 3.7010 | 0.4864 | 268 | 1.498e+11 |
| safe | 4.8634 | 2.3260 | 60.0 | 2.8921 | 0.4904 | 197 | 1.494e+11 |
| smirk_gpe | 3.8243 | 0.8796 | 22.8 | 5.5131 | 0.4511 | 145 | 1.496e+11 |
| spe | 3.4372 | 0.3615 | 9.3 | 5.8858 | 0.3589 | 180 | 1.500e+11 |
| ape | 3.7608 | 0.4299 | 11.1 | 5.8135 | 0.3813 | 176 | 1.498e+11 |

- v2 beats v1: **True**
- v2 beats canonical: **True**
- v2 beats length-matched control: **True**
- v2 beats every SOTA baseline: **True**
- glyph beats canonical: **True** (fertility matched: False)

