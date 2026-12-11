# Rank-Flip Analysis — macrocycles

- rank_flipped_with_lr: **True**
- rank_flipped_with_batch_tokens: **True**

## Tokenizer rankings by learning rate

| tokenizer | 0.0001 | 0.0003 | 0.001 | 0.003 |
|---|---|---|---|---|
| ape | 2 | 2 | 4 | 7 |
| atom_in_smiles | 8 | 8 | 8 | 8 |
| canonical | 10 | 10 | 10 | 10 |
| length_matched_control | 3 | 4 | 3 | 2 |
| molwarp_v1 | 5 | 5 | 5 | 4 |
| molwarp_v2 | 4 | 3 | 1 | 1 |
| molwarp_v2_glyph | 9 | 9 | 7 | 6 |
| safe | 11 | 11 | 11 | 11 |
| selfies | 7 | 7 | 9 | 9 |
| smirk_gpe | 6 | 6 | 6 | 5 |
| spe | 1 | 1 | 2 | 3 |

### Kendall tau between learning-rate rankings

- 0.0001|0.0003: 0.963636
- 0.0001|0.001: 0.745455
- 0.0001|0.003: 0.600000
- 0.0003|0.001: 0.781818
- 0.0003|0.003: 0.636364
- 0.001|0.003: 0.854545

## Tokenizer rankings by batch_tokens

| tokenizer | 512 | 1024 |
|---|---|---|
| ape | 7 | 6 |
| atom_in_smiles | 8 | 8 |
| canonical | 10 | 10 |
| length_matched_control | 2 | 2 |
| molwarp_v1 | 4 | 5 |
| molwarp_v2 | 1 | 1 |
| molwarp_v2_glyph | 6 | 4 |
| safe | 11 | 11 |
| selfies | 9 | 9 |
| smirk_gpe | 5 | 7 |
| spe | 3 | 3 |

### Kendall tau between batch-size rankings

- 512|1024: 0.890909

## Exact rank-swap pairs

- 0.0001 vs 0.0003: length_matched_control <-> molwarp_v2 (ranks [3, 4] -> [4, 3])
- 0.0001 vs 0.001: ape <-> length_matched_control (ranks [2, 3] -> [4, 3])
- 0.0001 vs 0.001: ape <-> molwarp_v2 (ranks [2, 4] -> [4, 1])
- 0.0001 vs 0.001: atom_in_smiles <-> molwarp_v2_glyph (ranks [8, 9] -> [8, 7])
- 0.0001 vs 0.001: atom_in_smiles <-> selfies (ranks [8, 7] -> [8, 9])
- 0.0001 vs 0.001: length_matched_control <-> molwarp_v2 (ranks [3, 4] -> [3, 1])
- 0.0001 vs 0.001: molwarp_v2 <-> spe (ranks [4, 1] -> [1, 2])
- 0.0001 vs 0.001: molwarp_v2_glyph <-> selfies (ranks [9, 7] -> [7, 9])
- 0.0001 vs 0.003: ape <-> length_matched_control (ranks [2, 3] -> [7, 2])
- 0.0001 vs 0.003: ape <-> molwarp_v1 (ranks [2, 5] -> [7, 4])
- 0.0001 vs 0.003: ape <-> molwarp_v2 (ranks [2, 4] -> [7, 1])
- 0.0001 vs 0.003: ape <-> molwarp_v2_glyph (ranks [2, 9] -> [7, 6])
- 0.0001 vs 0.003: ape <-> smirk_gpe (ranks [2, 6] -> [7, 5])
- 0.0001 vs 0.003: atom_in_smiles <-> molwarp_v2_glyph (ranks [8, 9] -> [8, 6])
- 0.0001 vs 0.003: atom_in_smiles <-> selfies (ranks [8, 7] -> [8, 9])
- 0.0001 vs 0.003: length_matched_control <-> molwarp_v2 (ranks [3, 4] -> [2, 1])
- 0.0001 vs 0.003: length_matched_control <-> spe (ranks [3, 1] -> [2, 3])
- 0.0001 vs 0.003: molwarp_v2 <-> spe (ranks [4, 1] -> [1, 3])
- 0.0001 vs 0.003: molwarp_v2_glyph <-> selfies (ranks [9, 7] -> [6, 9])
- 0.0003 vs 0.001: ape <-> length_matched_control (ranks [2, 4] -> [4, 3])
- 0.0003 vs 0.001: ape <-> molwarp_v2 (ranks [2, 3] -> [4, 1])
- 0.0003 vs 0.001: atom_in_smiles <-> molwarp_v2_glyph (ranks [8, 9] -> [8, 7])
- 0.0003 vs 0.001: atom_in_smiles <-> selfies (ranks [8, 7] -> [8, 9])
- 0.0003 vs 0.001: molwarp_v2 <-> spe (ranks [3, 1] -> [1, 2])
- 0.0003 vs 0.001: molwarp_v2_glyph <-> selfies (ranks [9, 7] -> [7, 9])
- 0.0003 vs 0.003: ape <-> length_matched_control (ranks [2, 4] -> [7, 2])
- 0.0003 vs 0.003: ape <-> molwarp_v1 (ranks [2, 5] -> [7, 4])
- 0.0003 vs 0.003: ape <-> molwarp_v2 (ranks [2, 3] -> [7, 1])
- 0.0003 vs 0.003: ape <-> molwarp_v2_glyph (ranks [2, 9] -> [7, 6])
- 0.0003 vs 0.003: ape <-> smirk_gpe (ranks [2, 6] -> [7, 5])
- 0.0003 vs 0.003: atom_in_smiles <-> molwarp_v2_glyph (ranks [8, 9] -> [8, 6])
- 0.0003 vs 0.003: atom_in_smiles <-> selfies (ranks [8, 7] -> [8, 9])
- 0.0003 vs 0.003: length_matched_control <-> spe (ranks [4, 1] -> [2, 3])
- 0.0003 vs 0.003: molwarp_v2 <-> spe (ranks [3, 1] -> [1, 3])
- 0.0003 vs 0.003: molwarp_v2_glyph <-> selfies (ranks [9, 7] -> [6, 9])
- 0.001 vs 0.003: ape <-> molwarp_v1 (ranks [4, 5] -> [7, 4])
- 0.001 vs 0.003: ape <-> molwarp_v2_glyph (ranks [4, 7] -> [7, 6])
- 0.001 vs 0.003: ape <-> smirk_gpe (ranks [4, 6] -> [7, 5])
- 0.001 vs 0.003: length_matched_control <-> spe (ranks [3, 2] -> [2, 3])
- 512 vs 1024: ape <-> smirk_gpe (ranks [7, 5] -> [6, 7])
- 512 vs 1024: molwarp_v1 <-> molwarp_v2_glyph (ranks [4, 6] -> [5, 4])
- 512 vs 1024: molwarp_v2_glyph <-> smirk_gpe (ranks [6, 5] -> [4, 7])
