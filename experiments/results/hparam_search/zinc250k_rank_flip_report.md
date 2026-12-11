# Rank-Flip Analysis — zinc250k

- rank_flipped_with_lr: **True**
- rank_flipped_with_batch_tokens: **True**

## Tokenizer rankings by learning rate

| tokenizer | 0.0001 | 0.0003 | 0.001 | 0.003 |
|---|---|---|---|---|
| ape | 2 | 2 | 3 | 5 |
| atom_in_smiles | 8 | 8 | 8 | 7 |
| canonical | 10 | 10 | 10 | 9 |
| length_matched_control | 3 | 3 | 1 | 1 |
| molwarp_v1 | 5 | 5 | 6 | 4 |
| molwarp_v2 | 4 | 4 | 2 | 2 |
| molwarp_v2_glyph | 9 | 9 | 7 | 3 |
| safe | 11 | 11 | 11 | 11 |
| selfies | 7 | 7 | 9 | 10 |
| smirk_gpe | 6 | 6 | 5 | 6 |
| spe | 1 | 1 | 4 | 8 |

### Kendall tau between learning-rate rankings

- 0.0001|0.0003: 1.000000
- 0.0001|0.001: 0.672727
- 0.0001|0.003: 0.381818
- 0.0003|0.001: 0.672727
- 0.0003|0.003: 0.381818
- 0.001|0.003: 0.636364

## Tokenizer rankings by batch_tokens

| tokenizer | 512 | 1024 |
|---|---|---|
| ape | 5 | 5 |
| atom_in_smiles | 7 | 9 |
| canonical | 9 | 8 |
| length_matched_control | 1 | 2 |
| molwarp_v1 | 4 | 3 |
| molwarp_v2 | 2 | 1 |
| molwarp_v2_glyph | 3 | 4 |
| safe | 11 | 11 |
| selfies | 10 | 10 |
| smirk_gpe | 6 | 7 |
| spe | 8 | 6 |

### Kendall tau between batch-size rankings

- 512|1024: 0.818182

## Exact rank-swap pairs

- 0.0001 vs 0.001: ape <-> length_matched_control (ranks [2, 3] -> [3, 1])
- 0.0001 vs 0.001: ape <-> molwarp_v2 (ranks [2, 4] -> [3, 2])
- 0.0001 vs 0.001: ape <-> spe (ranks [2, 1] -> [3, 4])
- 0.0001 vs 0.001: atom_in_smiles <-> molwarp_v2_glyph (ranks [8, 9] -> [8, 7])
- 0.0001 vs 0.001: atom_in_smiles <-> selfies (ranks [8, 7] -> [8, 9])
- 0.0001 vs 0.001: length_matched_control <-> spe (ranks [3, 1] -> [1, 4])
- 0.0001 vs 0.001: molwarp_v1 <-> smirk_gpe (ranks [5, 6] -> [6, 5])
- 0.0001 vs 0.001: molwarp_v2 <-> spe (ranks [4, 1] -> [2, 4])
- 0.0001 vs 0.001: molwarp_v2_glyph <-> selfies (ranks [9, 7] -> [7, 9])
- 0.0001 vs 0.003: ape <-> length_matched_control (ranks [2, 3] -> [5, 1])
- 0.0001 vs 0.003: ape <-> molwarp_v1 (ranks [2, 5] -> [5, 4])
- 0.0001 vs 0.003: ape <-> molwarp_v2 (ranks [2, 4] -> [5, 2])
- 0.0001 vs 0.003: ape <-> molwarp_v2_glyph (ranks [2, 9] -> [5, 3])
- 0.0001 vs 0.003: ape <-> spe (ranks [2, 1] -> [5, 8])
- 0.0001 vs 0.003: atom_in_smiles <-> molwarp_v2_glyph (ranks [8, 9] -> [7, 3])
- 0.0001 vs 0.003: atom_in_smiles <-> selfies (ranks [8, 7] -> [7, 10])
- 0.0001 vs 0.003: atom_in_smiles <-> spe (ranks [8, 1] -> [7, 8])
- 0.0001 vs 0.003: canonical <-> selfies (ranks [10, 7] -> [9, 10])
- 0.0001 vs 0.003: length_matched_control <-> spe (ranks [3, 1] -> [1, 8])
- 0.0001 vs 0.003: molwarp_v1 <-> molwarp_v2_glyph (ranks [5, 9] -> [4, 3])
- 0.0001 vs 0.003: molwarp_v1 <-> spe (ranks [5, 1] -> [4, 8])
- 0.0001 vs 0.003: molwarp_v2 <-> spe (ranks [4, 1] -> [2, 8])
- 0.0001 vs 0.003: molwarp_v2_glyph <-> selfies (ranks [9, 7] -> [3, 10])
- 0.0001 vs 0.003: molwarp_v2_glyph <-> smirk_gpe (ranks [9, 6] -> [3, 6])
- 0.0001 vs 0.003: molwarp_v2_glyph <-> spe (ranks [9, 1] -> [3, 8])
- 0.0001 vs 0.003: smirk_gpe <-> spe (ranks [6, 1] -> [6, 8])
- 0.0003 vs 0.001: ape <-> length_matched_control (ranks [2, 3] -> [3, 1])
- 0.0003 vs 0.001: ape <-> molwarp_v2 (ranks [2, 4] -> [3, 2])
- 0.0003 vs 0.001: ape <-> spe (ranks [2, 1] -> [3, 4])
- 0.0003 vs 0.001: atom_in_smiles <-> molwarp_v2_glyph (ranks [8, 9] -> [8, 7])
- 0.0003 vs 0.001: atom_in_smiles <-> selfies (ranks [8, 7] -> [8, 9])
- 0.0003 vs 0.001: length_matched_control <-> spe (ranks [3, 1] -> [1, 4])
- 0.0003 vs 0.001: molwarp_v1 <-> smirk_gpe (ranks [5, 6] -> [6, 5])
- 0.0003 vs 0.001: molwarp_v2 <-> spe (ranks [4, 1] -> [2, 4])
- 0.0003 vs 0.001: molwarp_v2_glyph <-> selfies (ranks [9, 7] -> [7, 9])
- 0.0003 vs 0.003: ape <-> length_matched_control (ranks [2, 3] -> [5, 1])
- 0.0003 vs 0.003: ape <-> molwarp_v1 (ranks [2, 5] -> [5, 4])
- 0.0003 vs 0.003: ape <-> molwarp_v2 (ranks [2, 4] -> [5, 2])
- 0.0003 vs 0.003: ape <-> molwarp_v2_glyph (ranks [2, 9] -> [5, 3])
- 0.0003 vs 0.003: ape <-> spe (ranks [2, 1] -> [5, 8])
- 0.0003 vs 0.003: atom_in_smiles <-> molwarp_v2_glyph (ranks [8, 9] -> [7, 3])
- 0.0003 vs 0.003: atom_in_smiles <-> selfies (ranks [8, 7] -> [7, 10])
- 0.0003 vs 0.003: atom_in_smiles <-> spe (ranks [8, 1] -> [7, 8])
- 0.0003 vs 0.003: canonical <-> selfies (ranks [10, 7] -> [9, 10])
- 0.0003 vs 0.003: length_matched_control <-> spe (ranks [3, 1] -> [1, 8])
- 0.0003 vs 0.003: molwarp_v1 <-> molwarp_v2_glyph (ranks [5, 9] -> [4, 3])
- 0.0003 vs 0.003: molwarp_v1 <-> spe (ranks [5, 1] -> [4, 8])
- 0.0003 vs 0.003: molwarp_v2 <-> spe (ranks [4, 1] -> [2, 8])
- 0.0003 vs 0.003: molwarp_v2_glyph <-> selfies (ranks [9, 7] -> [3, 10])
- 0.0003 vs 0.003: molwarp_v2_glyph <-> smirk_gpe (ranks [9, 6] -> [3, 6])
- 0.0003 vs 0.003: molwarp_v2_glyph <-> spe (ranks [9, 1] -> [3, 8])
- 0.0003 vs 0.003: smirk_gpe <-> spe (ranks [6, 1] -> [6, 8])
- 0.001 vs 0.003: ape <-> molwarp_v1 (ranks [3, 6] -> [5, 4])
- 0.001 vs 0.003: ape <-> molwarp_v2_glyph (ranks [3, 7] -> [5, 3])
- 0.001 vs 0.003: atom_in_smiles <-> spe (ranks [8, 4] -> [7, 8])
- 0.001 vs 0.003: canonical <-> selfies (ranks [10, 9] -> [9, 10])
- 0.001 vs 0.003: molwarp_v1 <-> molwarp_v2_glyph (ranks [6, 7] -> [4, 3])
- 0.001 vs 0.003: molwarp_v1 <-> smirk_gpe (ranks [6, 5] -> [4, 6])
- 0.001 vs 0.003: molwarp_v1 <-> spe (ranks [6, 4] -> [4, 8])
- 0.001 vs 0.003: molwarp_v2_glyph <-> smirk_gpe (ranks [7, 5] -> [3, 6])
- 0.001 vs 0.003: molwarp_v2_glyph <-> spe (ranks [7, 4] -> [3, 8])
- 0.001 vs 0.003: smirk_gpe <-> spe (ranks [5, 4] -> [6, 8])
- 512 vs 1024: atom_in_smiles <-> canonical (ranks [7, 9] -> [9, 8])
- 512 vs 1024: atom_in_smiles <-> spe (ranks [7, 8] -> [9, 6])
- 512 vs 1024: length_matched_control <-> molwarp_v2 (ranks [1, 2] -> [2, 1])
- 512 vs 1024: molwarp_v1 <-> molwarp_v2_glyph (ranks [4, 3] -> [3, 4])
- 512 vs 1024: smirk_gpe <-> spe (ranks [6, 8] -> [7, 6])
