# Rank-Flip Analysis — qm9

- rank_flipped_with_lr: **True**
- rank_flipped_with_batch_tokens: **True**

## Tokenizer rankings by learning rate

| tokenizer | 0.0001 | 0.0003 | 0.001 | 0.003 |
|---|---|---|---|---|
| ape | 2 | 6 | 11 | 11 |
| atom_in_smiles | 8 | 8 | 2 | 2 |
| canonical | 10 | 9 | 5 | 6 |
| length_matched_control | 5 | 4 | 4 | 4 |
| molwarp_v1 | 6 | 7 | 6 | 7 |
| molwarp_v2 | 3 | 1 | 1 | 1 |
| molwarp_v2_glyph | 9 | 10 | 7 | 5 |
| safe | 11 | 11 | 10 | 8 |
| selfies | 7 | 5 | 3 | 3 |
| smirk_gpe | 4 | 3 | 8 | 9 |
| spe | 1 | 2 | 9 | 10 |

### Kendall tau between learning-rate rankings

- 0.0001|0.0003: 0.745455
- 0.0001|0.001: -0.090909
- 0.0001|0.003: -0.163636
- 0.0003|0.001: 0.163636
- 0.0003|0.003: 0.018182
- 0.001|0.003: 0.854545

## Tokenizer rankings by batch_tokens

| tokenizer | 512 | 1024 |
|---|---|---|
| ape | 11 | 11 |
| atom_in_smiles | 2 | 2 |
| canonical | 6 | 6 |
| length_matched_control | 4 | 3 |
| molwarp_v1 | 7 | 7 |
| molwarp_v2 | 1 | 1 |
| molwarp_v2_glyph | 5 | 5 |
| safe | 8 | 9 |
| selfies | 3 | 4 |
| smirk_gpe | 9 | 8 |
| spe | 10 | 10 |

### Kendall tau between batch-size rankings

- 512|1024: 0.927273

## Exact rank-swap pairs

- 0.0001 vs 0.0003: ape <-> length_matched_control (ranks [2, 5] -> [6, 4])
- 0.0001 vs 0.0003: ape <-> molwarp_v2 (ranks [2, 3] -> [6, 1])
- 0.0001 vs 0.0003: ape <-> selfies (ranks [2, 7] -> [6, 5])
- 0.0001 vs 0.0003: ape <-> smirk_gpe (ranks [2, 4] -> [6, 3])
- 0.0001 vs 0.0003: canonical <-> molwarp_v2_glyph (ranks [10, 9] -> [9, 10])
- 0.0001 vs 0.0003: molwarp_v1 <-> selfies (ranks [6, 7] -> [7, 5])
- 0.0001 vs 0.0003: molwarp_v2 <-> spe (ranks [3, 1] -> [1, 2])
- 0.0001 vs 0.001: ape <-> atom_in_smiles (ranks [2, 8] -> [11, 2])
- 0.0001 vs 0.001: ape <-> canonical (ranks [2, 10] -> [11, 5])
- 0.0001 vs 0.001: ape <-> length_matched_control (ranks [2, 5] -> [11, 4])
- 0.0001 vs 0.001: ape <-> molwarp_v1 (ranks [2, 6] -> [11, 6])
- 0.0001 vs 0.001: ape <-> molwarp_v2 (ranks [2, 3] -> [11, 1])
- 0.0001 vs 0.001: ape <-> molwarp_v2_glyph (ranks [2, 9] -> [11, 7])
- 0.0001 vs 0.001: ape <-> safe (ranks [2, 11] -> [11, 10])
- 0.0001 vs 0.001: ape <-> selfies (ranks [2, 7] -> [11, 3])
- 0.0001 vs 0.001: ape <-> smirk_gpe (ranks [2, 4] -> [11, 8])
- 0.0001 vs 0.001: atom_in_smiles <-> length_matched_control (ranks [8, 5] -> [2, 4])
- 0.0001 vs 0.001: atom_in_smiles <-> molwarp_v1 (ranks [8, 6] -> [2, 6])
- 0.0001 vs 0.001: atom_in_smiles <-> selfies (ranks [8, 7] -> [2, 3])
- 0.0001 vs 0.001: atom_in_smiles <-> smirk_gpe (ranks [8, 4] -> [2, 8])
- 0.0001 vs 0.001: atom_in_smiles <-> spe (ranks [8, 1] -> [2, 9])
- 0.0001 vs 0.001: canonical <-> molwarp_v1 (ranks [10, 6] -> [5, 6])
- 0.0001 vs 0.001: canonical <-> molwarp_v2_glyph (ranks [10, 9] -> [5, 7])
- 0.0001 vs 0.001: canonical <-> smirk_gpe (ranks [10, 4] -> [5, 8])
- 0.0001 vs 0.001: canonical <-> spe (ranks [10, 1] -> [5, 9])
- 0.0001 vs 0.001: length_matched_control <-> selfies (ranks [5, 7] -> [4, 3])
- 0.0001 vs 0.001: length_matched_control <-> smirk_gpe (ranks [5, 4] -> [4, 8])
- 0.0001 vs 0.001: length_matched_control <-> spe (ranks [5, 1] -> [4, 9])
- 0.0001 vs 0.001: molwarp_v1 <-> selfies (ranks [6, 7] -> [6, 3])
- 0.0001 vs 0.001: molwarp_v1 <-> smirk_gpe (ranks [6, 4] -> [6, 8])
- 0.0001 vs 0.001: molwarp_v1 <-> spe (ranks [6, 1] -> [6, 9])
- 0.0001 vs 0.001: molwarp_v2 <-> spe (ranks [3, 1] -> [1, 9])
- 0.0001 vs 0.001: molwarp_v2_glyph <-> smirk_gpe (ranks [9, 4] -> [7, 8])
- 0.0001 vs 0.001: molwarp_v2_glyph <-> spe (ranks [9, 1] -> [7, 9])
- 0.0001 vs 0.001: selfies <-> smirk_gpe (ranks [7, 4] -> [3, 8])
- 0.0001 vs 0.001: selfies <-> spe (ranks [7, 1] -> [3, 9])
- 0.0001 vs 0.001: smirk_gpe <-> spe (ranks [4, 1] -> [8, 9])
- 0.0001 vs 0.003: ape <-> atom_in_smiles (ranks [2, 8] -> [11, 2])
- 0.0001 vs 0.003: ape <-> canonical (ranks [2, 10] -> [11, 6])
- 0.0001 vs 0.003: ape <-> length_matched_control (ranks [2, 5] -> [11, 4])
- 0.0001 vs 0.003: ape <-> molwarp_v1 (ranks [2, 6] -> [11, 7])
- 0.0001 vs 0.003: ape <-> molwarp_v2 (ranks [2, 3] -> [11, 1])
- 0.0001 vs 0.003: ape <-> molwarp_v2_glyph (ranks [2, 9] -> [11, 5])
- 0.0001 vs 0.003: ape <-> safe (ranks [2, 11] -> [11, 8])
- 0.0001 vs 0.003: ape <-> selfies (ranks [2, 7] -> [11, 3])
- 0.0001 vs 0.003: ape <-> smirk_gpe (ranks [2, 4] -> [11, 9])
- 0.0001 vs 0.003: atom_in_smiles <-> length_matched_control (ranks [8, 5] -> [2, 4])
- 0.0001 vs 0.003: atom_in_smiles <-> molwarp_v1 (ranks [8, 6] -> [2, 7])
- 0.0001 vs 0.003: atom_in_smiles <-> selfies (ranks [8, 7] -> [2, 3])
- 0.0001 vs 0.003: atom_in_smiles <-> smirk_gpe (ranks [8, 4] -> [2, 9])
- 0.0001 vs 0.003: atom_in_smiles <-> spe (ranks [8, 1] -> [2, 10])
- 0.0001 vs 0.003: canonical <-> molwarp_v1 (ranks [10, 6] -> [6, 7])
- 0.0001 vs 0.003: canonical <-> smirk_gpe (ranks [10, 4] -> [6, 9])
- 0.0001 vs 0.003: canonical <-> spe (ranks [10, 1] -> [6, 10])
- 0.0001 vs 0.003: length_matched_control <-> selfies (ranks [5, 7] -> [4, 3])
- 0.0001 vs 0.003: length_matched_control <-> smirk_gpe (ranks [5, 4] -> [4, 9])
- 0.0001 vs 0.003: length_matched_control <-> spe (ranks [5, 1] -> [4, 10])
- 0.0001 vs 0.003: molwarp_v1 <-> molwarp_v2_glyph (ranks [6, 9] -> [7, 5])
- 0.0001 vs 0.003: molwarp_v1 <-> selfies (ranks [6, 7] -> [7, 3])
- 0.0001 vs 0.003: molwarp_v1 <-> smirk_gpe (ranks [6, 4] -> [7, 9])
- 0.0001 vs 0.003: molwarp_v1 <-> spe (ranks [6, 1] -> [7, 10])
- 0.0001 vs 0.003: molwarp_v2 <-> spe (ranks [3, 1] -> [1, 10])
- 0.0001 vs 0.003: molwarp_v2_glyph <-> smirk_gpe (ranks [9, 4] -> [5, 9])
- 0.0001 vs 0.003: molwarp_v2_glyph <-> spe (ranks [9, 1] -> [5, 10])
- 0.0001 vs 0.003: safe <-> smirk_gpe (ranks [11, 4] -> [8, 9])
- 0.0001 vs 0.003: safe <-> spe (ranks [11, 1] -> [8, 10])
- 0.0001 vs 0.003: selfies <-> smirk_gpe (ranks [7, 4] -> [3, 9])
- 0.0001 vs 0.003: selfies <-> spe (ranks [7, 1] -> [3, 10])
- 0.0001 vs 0.003: smirk_gpe <-> spe (ranks [4, 1] -> [9, 10])
- 0.0003 vs 0.001: ape <-> atom_in_smiles (ranks [6, 8] -> [11, 2])
- 0.0003 vs 0.001: ape <-> canonical (ranks [6, 9] -> [11, 5])
- 0.0003 vs 0.001: ape <-> molwarp_v1 (ranks [6, 7] -> [11, 6])
- 0.0003 vs 0.001: ape <-> molwarp_v2_glyph (ranks [6, 10] -> [11, 7])
- 0.0003 vs 0.001: ape <-> safe (ranks [6, 11] -> [11, 10])
- 0.0003 vs 0.001: atom_in_smiles <-> length_matched_control (ranks [8, 4] -> [2, 4])
- 0.0003 vs 0.001: atom_in_smiles <-> molwarp_v1 (ranks [8, 7] -> [2, 6])
- 0.0003 vs 0.001: atom_in_smiles <-> selfies (ranks [8, 5] -> [2, 3])
- 0.0003 vs 0.001: atom_in_smiles <-> smirk_gpe (ranks [8, 3] -> [2, 8])
- 0.0003 vs 0.001: atom_in_smiles <-> spe (ranks [8, 2] -> [2, 9])
- 0.0003 vs 0.001: canonical <-> molwarp_v1 (ranks [9, 7] -> [5, 6])
- 0.0003 vs 0.001: canonical <-> smirk_gpe (ranks [9, 3] -> [5, 8])
- 0.0003 vs 0.001: canonical <-> spe (ranks [9, 2] -> [5, 9])
- 0.0003 vs 0.001: length_matched_control <-> selfies (ranks [4, 5] -> [4, 3])
- 0.0003 vs 0.001: length_matched_control <-> smirk_gpe (ranks [4, 3] -> [4, 8])
- 0.0003 vs 0.001: length_matched_control <-> spe (ranks [4, 2] -> [4, 9])
- 0.0003 vs 0.001: molwarp_v1 <-> smirk_gpe (ranks [7, 3] -> [6, 8])
- 0.0003 vs 0.001: molwarp_v1 <-> spe (ranks [7, 2] -> [6, 9])
- 0.0003 vs 0.001: molwarp_v2_glyph <-> smirk_gpe (ranks [10, 3] -> [7, 8])
- 0.0003 vs 0.001: molwarp_v2_glyph <-> spe (ranks [10, 2] -> [7, 9])
- 0.0003 vs 0.001: selfies <-> smirk_gpe (ranks [5, 3] -> [3, 8])
- 0.0003 vs 0.001: selfies <-> spe (ranks [5, 2] -> [3, 9])
- 0.0003 vs 0.001: smirk_gpe <-> spe (ranks [3, 2] -> [8, 9])
- 0.0003 vs 0.003: ape <-> atom_in_smiles (ranks [6, 8] -> [11, 2])
- 0.0003 vs 0.003: ape <-> canonical (ranks [6, 9] -> [11, 6])
- 0.0003 vs 0.003: ape <-> molwarp_v1 (ranks [6, 7] -> [11, 7])
- 0.0003 vs 0.003: ape <-> molwarp_v2_glyph (ranks [6, 10] -> [11, 5])
- 0.0003 vs 0.003: ape <-> safe (ranks [6, 11] -> [11, 8])
- 0.0003 vs 0.003: atom_in_smiles <-> length_matched_control (ranks [8, 4] -> [2, 4])
- 0.0003 vs 0.003: atom_in_smiles <-> molwarp_v1 (ranks [8, 7] -> [2, 7])
- 0.0003 vs 0.003: atom_in_smiles <-> selfies (ranks [8, 5] -> [2, 3])
- 0.0003 vs 0.003: atom_in_smiles <-> smirk_gpe (ranks [8, 3] -> [2, 9])
- 0.0003 vs 0.003: atom_in_smiles <-> spe (ranks [8, 2] -> [2, 10])
- 0.0003 vs 0.003: canonical <-> molwarp_v1 (ranks [9, 7] -> [6, 7])
- 0.0003 vs 0.003: canonical <-> molwarp_v2_glyph (ranks [9, 10] -> [6, 5])
- 0.0003 vs 0.003: canonical <-> smirk_gpe (ranks [9, 3] -> [6, 9])
- 0.0003 vs 0.003: canonical <-> spe (ranks [9, 2] -> [6, 10])
- 0.0003 vs 0.003: length_matched_control <-> selfies (ranks [4, 5] -> [4, 3])
- 0.0003 vs 0.003: length_matched_control <-> smirk_gpe (ranks [4, 3] -> [4, 9])
- 0.0003 vs 0.003: length_matched_control <-> spe (ranks [4, 2] -> [4, 10])
- 0.0003 vs 0.003: molwarp_v1 <-> molwarp_v2_glyph (ranks [7, 10] -> [7, 5])
- 0.0003 vs 0.003: molwarp_v1 <-> smirk_gpe (ranks [7, 3] -> [7, 9])
- 0.0003 vs 0.003: molwarp_v1 <-> spe (ranks [7, 2] -> [7, 10])
- 0.0003 vs 0.003: molwarp_v2_glyph <-> smirk_gpe (ranks [10, 3] -> [5, 9])
- 0.0003 vs 0.003: molwarp_v2_glyph <-> spe (ranks [10, 2] -> [5, 10])
- 0.0003 vs 0.003: safe <-> smirk_gpe (ranks [11, 3] -> [8, 9])
- 0.0003 vs 0.003: safe <-> spe (ranks [11, 2] -> [8, 10])
- 0.0003 vs 0.003: selfies <-> smirk_gpe (ranks [5, 3] -> [3, 9])
- 0.0003 vs 0.003: selfies <-> spe (ranks [5, 2] -> [3, 10])
- 0.0003 vs 0.003: smirk_gpe <-> spe (ranks [3, 2] -> [9, 10])
- 0.001 vs 0.003: canonical <-> molwarp_v2_glyph (ranks [5, 7] -> [6, 5])
- 0.001 vs 0.003: molwarp_v1 <-> molwarp_v2_glyph (ranks [6, 7] -> [7, 5])
- 0.001 vs 0.003: safe <-> smirk_gpe (ranks [10, 8] -> [8, 9])
- 0.001 vs 0.003: safe <-> spe (ranks [10, 9] -> [8, 10])
- 512 vs 1024: length_matched_control <-> selfies (ranks [4, 3] -> [3, 4])
- 512 vs 1024: safe <-> smirk_gpe (ranks [8, 9] -> [9, 8])
