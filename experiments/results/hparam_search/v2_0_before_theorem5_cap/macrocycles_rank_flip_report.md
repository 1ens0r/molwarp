# Rank-Flip Analysis — macrocycles

- rank_flipped_with_lr: **True**
- rank_flipped_with_batch_tokens: **True**

## Tokenizer rankings by learning rate

| tokenizer | 0.0001 | 0.0003 | 0.001 | 0.003 |
|---|---|---|---|---|
| ape | 4 | 4 | 4 | 6 |
| atom_in_smiles | 8 | 8 | 7 | 7 |
| canonical | 9 | 9 | 9 | 10 |
| length_matched_control | 3 | 3 | 3 | 2 |
| molwarp_v1 | 5 | 5 | 5 | 4 |
| molwarp_v2 | 2 | 2 | 1 | 1 |
| molwarp_v2_glyph | 10 | 10 | 10 | 8 |
| safe | 11 | 11 | 11 | 11 |
| selfies | 7 | 7 | 8 | 9 |
| smirk_gpe | 6 | 6 | 6 | 5 |
| spe | 1 | 1 | 2 | 3 |

### Kendall tau between learning-rate rankings

- 0.0001|0.0003: 1.000000
- 0.0001|0.001: 0.927273
- 0.0001|0.003: 0.745455
- 0.0003|0.001: 0.927273
- 0.0003|0.003: 0.745455
- 0.001|0.003: 0.818182

## Tokenizer rankings by batch_tokens

| tokenizer | 512 | 1024 |
|---|---|---|
| ape | 6 | 5 |
| atom_in_smiles | 7 | 7 |
| canonical | 10 | 10 |
| length_matched_control | 2 | 2 |
| molwarp_v1 | 4 | 4 |
| molwarp_v2 | 1 | 1 |
| molwarp_v2_glyph | 8 | 8 |
| safe | 11 | 11 |
| selfies | 9 | 9 |
| smirk_gpe | 5 | 6 |
| spe | 3 | 3 |

### Kendall tau between batch-size rankings

- 512|1024: 0.963636

## Exact rank-swap pairs

- 0.0001 vs 0.001: atom_in_smiles <-> selfies (ranks [8, 7] -> [7, 8])
- 0.0001 vs 0.001: molwarp_v2 <-> spe (ranks [2, 1] -> [1, 2])
- 0.0001 vs 0.003: ape <-> molwarp_v1 (ranks [4, 5] -> [6, 4])
- 0.0001 vs 0.003: ape <-> smirk_gpe (ranks [4, 6] -> [6, 5])
- 0.0001 vs 0.003: atom_in_smiles <-> selfies (ranks [8, 7] -> [7, 9])
- 0.0001 vs 0.003: canonical <-> molwarp_v2_glyph (ranks [9, 10] -> [10, 8])
- 0.0001 vs 0.003: length_matched_control <-> spe (ranks [3, 1] -> [2, 3])
- 0.0001 vs 0.003: molwarp_v2 <-> spe (ranks [2, 1] -> [1, 3])
- 0.0001 vs 0.003: molwarp_v2_glyph <-> selfies (ranks [10, 7] -> [8, 9])
- 0.0003 vs 0.001: atom_in_smiles <-> selfies (ranks [8, 7] -> [7, 8])
- 0.0003 vs 0.001: molwarp_v2 <-> spe (ranks [2, 1] -> [1, 2])
- 0.0003 vs 0.003: ape <-> molwarp_v1 (ranks [4, 5] -> [6, 4])
- 0.0003 vs 0.003: ape <-> smirk_gpe (ranks [4, 6] -> [6, 5])
- 0.0003 vs 0.003: atom_in_smiles <-> selfies (ranks [8, 7] -> [7, 9])
- 0.0003 vs 0.003: canonical <-> molwarp_v2_glyph (ranks [9, 10] -> [10, 8])
- 0.0003 vs 0.003: length_matched_control <-> spe (ranks [3, 1] -> [2, 3])
- 0.0003 vs 0.003: molwarp_v2 <-> spe (ranks [2, 1] -> [1, 3])
- 0.0003 vs 0.003: molwarp_v2_glyph <-> selfies (ranks [10, 7] -> [8, 9])
- 0.001 vs 0.003: ape <-> molwarp_v1 (ranks [4, 5] -> [6, 4])
- 0.001 vs 0.003: ape <-> smirk_gpe (ranks [4, 6] -> [6, 5])
- 0.001 vs 0.003: canonical <-> molwarp_v2_glyph (ranks [9, 10] -> [10, 8])
- 0.001 vs 0.003: length_matched_control <-> spe (ranks [3, 2] -> [2, 3])
- 0.001 vs 0.003: molwarp_v2_glyph <-> selfies (ranks [10, 8] -> [8, 9])
- 512 vs 1024: ape <-> smirk_gpe (ranks [6, 5] -> [5, 6])
