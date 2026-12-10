# Act I Phase 2 Decomposition Kill-Tests

- dataset: `qm9`
- preset: `tiny` | device: `cpu`
- tune_train: 90196 mols | tune_val: 10022 mols | group overlap: 0
- bijection: 16 molecules per variant, 0 failures

## Validation bits-per-heavy-atom

| variant | fertility | seq_len | W* | W*_2D | W*_3D | vocab | val_bp_atom | FLOPs | steps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| molwarp_v1 | 0.7669 | 5.51 | 0.2573 | 0.1979 | 0.2853 | 512 | 4.4294 | 9.960e+10 | 248 |
| canonical | 2.3795 | 17.13 | 0.4662 | 0.4593 | 0.4752 | 165 | 4.7839 | 9.976e+10 | 289 |
| canonical_plus_molwarp_vocab | 0.8001 | 5.76 | 0.2813 | 0.1990 | 0.3188 | 512 | 4.3569 | 9.975e+10 | 243 |
| molwarp_order_plus_glyph_vocab | 2.3807 | 17.14 | 0.4651 | 0.4584 | 0.4741 | 166 | 4.8520 | 9.998e+10 | 288 |
| molwarp_vocab_plus_randomized_order | 0.9232 | 6.64 | 0.3150 | 0.2901 | 0.3280 | 512 | 5.1427 | 9.977e+10 | 244 |
| molwarp_max1_atom | 1.3939 | 10.07 | 0.4167 | 0.3581 | 0.4493 | 224 | 4.2827 | 9.972e+10 | 285 |
| molwarp_vocab_256 | 0.9452 | 6.84 | 0.2835 | 0.1962 | 0.3242 | 256 | 4.3105 | 9.969e+10 | 278 |
| molwarp_vocab_512 | 0.6478 | 4.66 | 0.2085 | 0.1252 | 0.2447 | 512 | 4.2163 | 9.959e+10 | 245 |
| molwarp_vocab_1024 | 0.5725 | 4.12 | 0.1863 | 0.1077 | 0.2191 | 1024 | 4.5622 | 9.959e+10 | 196 |
| length_matched_control | 0.8710 | 6.28 | 0.3084 | 0.2291 | 0.3468 | 236 | 4.0281 | 9.993e+10 | 287 |

## Exact attribution (bits / heavy atom)

| quantity | value |
|---|---:|
| compression_gain | 0.426988 |
| ordering_gain | -0.068098 |
| v1_total_gain | 0.354533 |
| vs_length_matched | -0.401306 |
| interaction_gain | -0.004356 |
| compression_fraction_of_v1_gain | 1.204365 |
| ordering_fraction_of_v1_gain | -0.192079 |
| compression_fraction | 1.204365 |
| ordering_fraction | -0.192079 |
| interaction_fraction_of_v1_gain | -0.012286 |
| compression_fraction_of_explained | 1.189747 |
| ordering_fraction_of_explained | -0.189747 |
