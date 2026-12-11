# Rank-Flip Analysis — qm9

- rank_flipped_with_lr: **True**
- rank_flipped_with_batch_tokens: **True**

## Tokenizer rankings by learning rate

| tokenizer | 0.0001 | 0.0003 | 0.001 | 0.003 |
|---|---|---|---|---|
| ape | 4 | 6 | 11 | 11 |
| atom_in_smiles | 8 | 8 | 1 | 1 |
| canonical | 9 | 9 | 4 | 4 |
| length_matched_control | 1 | 1 | 8 | 9 |
| molwarp_v1 | 6 | 7 | 6 | 5 |
| molwarp_v2 | 2 | 2 | 5 | 7 |
| molwarp_v2_glyph | 10 | 10 | 3 | 2 |
| safe | 11 | 11 | 10 | 6 |
| selfies | 7 | 5 | 2 | 3 |
| smirk_gpe | 5 | 4 | 7 | 8 |
| spe | 3 | 3 | 9 | 10 |

### Kendall tau between learning-rate rankings

- 0.0001|0.0003: 0.890909
- 0.0001|0.001: -0.272727
- 0.0001|0.003: -0.490909
- 0.0003|0.001: -0.163636
- 0.0003|0.003: -0.381818
- 0.001|0.003: 0.781818

## Tokenizer rankings by batch_tokens

| tokenizer | 512 | 1024 |
|---|---|---|
| ape | 11 | 11 |
| atom_in_smiles | 1 | 1 |
| canonical | 4 | 4 |
| length_matched_control | 9 | 8 |
| molwarp_v1 | 5 | 5 |
| molwarp_v2 | 6 | 6 |
| molwarp_v2_glyph | 2 | 2 |
| safe | 7 | 9 |
| selfies | 3 | 3 |
| smirk_gpe | 8 | 7 |
| spe | 10 | 10 |

### Kendall tau between batch-size rankings

- 512|1024: 0.927273

## Exact rank-swap pairs

- 0.0001 vs 0.0003: ape <-> selfies (ranks [4, 7] -> [6, 5])
- 0.0001 vs 0.0003: ape <-> smirk_gpe (ranks [4, 5] -> [6, 4])
- 0.0001 vs 0.0003: molwarp_v1 <-> selfies (ranks [6, 7] -> [7, 5])
- 0.0001 vs 0.001: ape <-> atom_in_smiles (ranks [4, 8] -> [11, 1])
- 0.0001 vs 0.001: ape <-> canonical (ranks [4, 9] -> [11, 4])
- 0.0001 vs 0.001: ape <-> molwarp_v1 (ranks [4, 6] -> [11, 6])
- 0.0001 vs 0.001: ape <-> molwarp_v2_glyph (ranks [4, 10] -> [11, 3])
- 0.0001 vs 0.001: ape <-> safe (ranks [4, 11] -> [11, 10])
- 0.0001 vs 0.001: ape <-> selfies (ranks [4, 7] -> [11, 2])
- 0.0001 vs 0.001: ape <-> smirk_gpe (ranks [4, 5] -> [11, 7])
- 0.0001 vs 0.001: atom_in_smiles <-> length_matched_control (ranks [8, 1] -> [1, 8])
- 0.0001 vs 0.001: atom_in_smiles <-> molwarp_v1 (ranks [8, 6] -> [1, 6])
- 0.0001 vs 0.001: atom_in_smiles <-> molwarp_v2 (ranks [8, 2] -> [1, 5])
- 0.0001 vs 0.001: atom_in_smiles <-> selfies (ranks [8, 7] -> [1, 2])
- 0.0001 vs 0.001: atom_in_smiles <-> smirk_gpe (ranks [8, 5] -> [1, 7])
- 0.0001 vs 0.001: atom_in_smiles <-> spe (ranks [8, 3] -> [1, 9])
- 0.0001 vs 0.001: canonical <-> length_matched_control (ranks [9, 1] -> [4, 8])
- 0.0001 vs 0.001: canonical <-> molwarp_v1 (ranks [9, 6] -> [4, 6])
- 0.0001 vs 0.001: canonical <-> molwarp_v2 (ranks [9, 2] -> [4, 5])
- 0.0001 vs 0.001: canonical <-> molwarp_v2_glyph (ranks [9, 10] -> [4, 3])
- 0.0001 vs 0.001: canonical <-> smirk_gpe (ranks [9, 5] -> [4, 7])
- 0.0001 vs 0.001: canonical <-> spe (ranks [9, 3] -> [4, 9])
- 0.0001 vs 0.001: length_matched_control <-> molwarp_v1 (ranks [1, 6] -> [8, 6])
- 0.0001 vs 0.001: length_matched_control <-> molwarp_v2 (ranks [1, 2] -> [8, 5])
- 0.0001 vs 0.001: length_matched_control <-> molwarp_v2_glyph (ranks [1, 10] -> [8, 3])
- 0.0001 vs 0.001: length_matched_control <-> selfies (ranks [1, 7] -> [8, 2])
- 0.0001 vs 0.001: length_matched_control <-> smirk_gpe (ranks [1, 5] -> [8, 7])
- 0.0001 vs 0.001: molwarp_v1 <-> molwarp_v2_glyph (ranks [6, 10] -> [6, 3])
- 0.0001 vs 0.001: molwarp_v1 <-> selfies (ranks [6, 7] -> [6, 2])
- 0.0001 vs 0.001: molwarp_v1 <-> smirk_gpe (ranks [6, 5] -> [6, 7])
- 0.0001 vs 0.001: molwarp_v1 <-> spe (ranks [6, 3] -> [6, 9])
- 0.0001 vs 0.001: molwarp_v2 <-> molwarp_v2_glyph (ranks [2, 10] -> [5, 3])
- 0.0001 vs 0.001: molwarp_v2 <-> selfies (ranks [2, 7] -> [5, 2])
- 0.0001 vs 0.001: molwarp_v2_glyph <-> smirk_gpe (ranks [10, 5] -> [3, 7])
- 0.0001 vs 0.001: molwarp_v2_glyph <-> spe (ranks [10, 3] -> [3, 9])
- 0.0001 vs 0.001: selfies <-> smirk_gpe (ranks [7, 5] -> [2, 7])
- 0.0001 vs 0.001: selfies <-> spe (ranks [7, 3] -> [2, 9])
- 0.0001 vs 0.001: smirk_gpe <-> spe (ranks [5, 3] -> [7, 9])
- 0.0001 vs 0.003: ape <-> atom_in_smiles (ranks [4, 8] -> [11, 1])
- 0.0001 vs 0.003: ape <-> canonical (ranks [4, 9] -> [11, 4])
- 0.0001 vs 0.003: ape <-> molwarp_v1 (ranks [4, 6] -> [11, 5])
- 0.0001 vs 0.003: ape <-> molwarp_v2_glyph (ranks [4, 10] -> [11, 2])
- 0.0001 vs 0.003: ape <-> safe (ranks [4, 11] -> [11, 6])
- 0.0001 vs 0.003: ape <-> selfies (ranks [4, 7] -> [11, 3])
- 0.0001 vs 0.003: ape <-> smirk_gpe (ranks [4, 5] -> [11, 8])
- 0.0001 vs 0.003: atom_in_smiles <-> length_matched_control (ranks [8, 1] -> [1, 9])
- 0.0001 vs 0.003: atom_in_smiles <-> molwarp_v1 (ranks [8, 6] -> [1, 5])
- 0.0001 vs 0.003: atom_in_smiles <-> molwarp_v2 (ranks [8, 2] -> [1, 7])
- 0.0001 vs 0.003: atom_in_smiles <-> selfies (ranks [8, 7] -> [1, 3])
- 0.0001 vs 0.003: atom_in_smiles <-> smirk_gpe (ranks [8, 5] -> [1, 8])
- 0.0001 vs 0.003: atom_in_smiles <-> spe (ranks [8, 3] -> [1, 10])
- 0.0001 vs 0.003: canonical <-> length_matched_control (ranks [9, 1] -> [4, 9])
- 0.0001 vs 0.003: canonical <-> molwarp_v1 (ranks [9, 6] -> [4, 5])
- 0.0001 vs 0.003: canonical <-> molwarp_v2 (ranks [9, 2] -> [4, 7])
- 0.0001 vs 0.003: canonical <-> molwarp_v2_glyph (ranks [9, 10] -> [4, 2])
- 0.0001 vs 0.003: canonical <-> smirk_gpe (ranks [9, 5] -> [4, 8])
- 0.0001 vs 0.003: canonical <-> spe (ranks [9, 3] -> [4, 10])
- 0.0001 vs 0.003: length_matched_control <-> molwarp_v1 (ranks [1, 6] -> [9, 5])
- 0.0001 vs 0.003: length_matched_control <-> molwarp_v2 (ranks [1, 2] -> [9, 7])
- 0.0001 vs 0.003: length_matched_control <-> molwarp_v2_glyph (ranks [1, 10] -> [9, 2])
- 0.0001 vs 0.003: length_matched_control <-> safe (ranks [1, 11] -> [9, 6])
- 0.0001 vs 0.003: length_matched_control <-> selfies (ranks [1, 7] -> [9, 3])
- 0.0001 vs 0.003: length_matched_control <-> smirk_gpe (ranks [1, 5] -> [9, 8])
- 0.0001 vs 0.003: molwarp_v1 <-> molwarp_v2 (ranks [6, 2] -> [5, 7])
- 0.0001 vs 0.003: molwarp_v1 <-> molwarp_v2_glyph (ranks [6, 10] -> [5, 2])
- 0.0001 vs 0.003: molwarp_v1 <-> selfies (ranks [6, 7] -> [5, 3])
- 0.0001 vs 0.003: molwarp_v1 <-> smirk_gpe (ranks [6, 5] -> [5, 8])
- 0.0001 vs 0.003: molwarp_v1 <-> spe (ranks [6, 3] -> [5, 10])
- 0.0001 vs 0.003: molwarp_v2 <-> molwarp_v2_glyph (ranks [2, 10] -> [7, 2])
- 0.0001 vs 0.003: molwarp_v2 <-> safe (ranks [2, 11] -> [7, 6])
- 0.0001 vs 0.003: molwarp_v2 <-> selfies (ranks [2, 7] -> [7, 3])
- 0.0001 vs 0.003: molwarp_v2_glyph <-> selfies (ranks [10, 7] -> [2, 3])
- 0.0001 vs 0.003: molwarp_v2_glyph <-> smirk_gpe (ranks [10, 5] -> [2, 8])
- 0.0001 vs 0.003: molwarp_v2_glyph <-> spe (ranks [10, 3] -> [2, 10])
- 0.0001 vs 0.003: safe <-> smirk_gpe (ranks [11, 5] -> [6, 8])
- 0.0001 vs 0.003: safe <-> spe (ranks [11, 3] -> [6, 10])
- 0.0001 vs 0.003: selfies <-> smirk_gpe (ranks [7, 5] -> [3, 8])
- 0.0001 vs 0.003: selfies <-> spe (ranks [7, 3] -> [3, 10])
- 0.0001 vs 0.003: smirk_gpe <-> spe (ranks [5, 3] -> [8, 10])
- 0.0003 vs 0.001: ape <-> atom_in_smiles (ranks [6, 8] -> [11, 1])
- 0.0003 vs 0.001: ape <-> canonical (ranks [6, 9] -> [11, 4])
- 0.0003 vs 0.001: ape <-> molwarp_v1 (ranks [6, 7] -> [11, 6])
- 0.0003 vs 0.001: ape <-> molwarp_v2_glyph (ranks [6, 10] -> [11, 3])
- 0.0003 vs 0.001: ape <-> safe (ranks [6, 11] -> [11, 10])
- 0.0003 vs 0.001: atom_in_smiles <-> length_matched_control (ranks [8, 1] -> [1, 8])
- 0.0003 vs 0.001: atom_in_smiles <-> molwarp_v1 (ranks [8, 7] -> [1, 6])
- 0.0003 vs 0.001: atom_in_smiles <-> molwarp_v2 (ranks [8, 2] -> [1, 5])
- 0.0003 vs 0.001: atom_in_smiles <-> selfies (ranks [8, 5] -> [1, 2])
- 0.0003 vs 0.001: atom_in_smiles <-> smirk_gpe (ranks [8, 4] -> [1, 7])
- 0.0003 vs 0.001: atom_in_smiles <-> spe (ranks [8, 3] -> [1, 9])
- 0.0003 vs 0.001: canonical <-> length_matched_control (ranks [9, 1] -> [4, 8])
- 0.0003 vs 0.001: canonical <-> molwarp_v1 (ranks [9, 7] -> [4, 6])
- 0.0003 vs 0.001: canonical <-> molwarp_v2 (ranks [9, 2] -> [4, 5])
- 0.0003 vs 0.001: canonical <-> molwarp_v2_glyph (ranks [9, 10] -> [4, 3])
- 0.0003 vs 0.001: canonical <-> smirk_gpe (ranks [9, 4] -> [4, 7])
- 0.0003 vs 0.001: canonical <-> spe (ranks [9, 3] -> [4, 9])
- 0.0003 vs 0.001: length_matched_control <-> molwarp_v1 (ranks [1, 7] -> [8, 6])
- 0.0003 vs 0.001: length_matched_control <-> molwarp_v2 (ranks [1, 2] -> [8, 5])
- 0.0003 vs 0.001: length_matched_control <-> molwarp_v2_glyph (ranks [1, 10] -> [8, 3])
- 0.0003 vs 0.001: length_matched_control <-> selfies (ranks [1, 5] -> [8, 2])
- 0.0003 vs 0.001: length_matched_control <-> smirk_gpe (ranks [1, 4] -> [8, 7])
- 0.0003 vs 0.001: molwarp_v1 <-> molwarp_v2_glyph (ranks [7, 10] -> [6, 3])
- 0.0003 vs 0.001: molwarp_v1 <-> smirk_gpe (ranks [7, 4] -> [6, 7])
- 0.0003 vs 0.001: molwarp_v1 <-> spe (ranks [7, 3] -> [6, 9])
- 0.0003 vs 0.001: molwarp_v2 <-> molwarp_v2_glyph (ranks [2, 10] -> [5, 3])
- 0.0003 vs 0.001: molwarp_v2 <-> selfies (ranks [2, 5] -> [5, 2])
- 0.0003 vs 0.001: molwarp_v2_glyph <-> smirk_gpe (ranks [10, 4] -> [3, 7])
- 0.0003 vs 0.001: molwarp_v2_glyph <-> spe (ranks [10, 3] -> [3, 9])
- 0.0003 vs 0.001: selfies <-> smirk_gpe (ranks [5, 4] -> [2, 7])
- 0.0003 vs 0.001: selfies <-> spe (ranks [5, 3] -> [2, 9])
- 0.0003 vs 0.001: smirk_gpe <-> spe (ranks [4, 3] -> [7, 9])
- 0.0003 vs 0.003: ape <-> atom_in_smiles (ranks [6, 8] -> [11, 1])
- 0.0003 vs 0.003: ape <-> canonical (ranks [6, 9] -> [11, 4])
- 0.0003 vs 0.003: ape <-> molwarp_v1 (ranks [6, 7] -> [11, 5])
- 0.0003 vs 0.003: ape <-> molwarp_v2_glyph (ranks [6, 10] -> [11, 2])
- 0.0003 vs 0.003: ape <-> safe (ranks [6, 11] -> [11, 6])
- 0.0003 vs 0.003: atom_in_smiles <-> length_matched_control (ranks [8, 1] -> [1, 9])
- 0.0003 vs 0.003: atom_in_smiles <-> molwarp_v1 (ranks [8, 7] -> [1, 5])
- 0.0003 vs 0.003: atom_in_smiles <-> molwarp_v2 (ranks [8, 2] -> [1, 7])
- 0.0003 vs 0.003: atom_in_smiles <-> selfies (ranks [8, 5] -> [1, 3])
- 0.0003 vs 0.003: atom_in_smiles <-> smirk_gpe (ranks [8, 4] -> [1, 8])
- 0.0003 vs 0.003: atom_in_smiles <-> spe (ranks [8, 3] -> [1, 10])
- 0.0003 vs 0.003: canonical <-> length_matched_control (ranks [9, 1] -> [4, 9])
- 0.0003 vs 0.003: canonical <-> molwarp_v1 (ranks [9, 7] -> [4, 5])
- 0.0003 vs 0.003: canonical <-> molwarp_v2 (ranks [9, 2] -> [4, 7])
- 0.0003 vs 0.003: canonical <-> molwarp_v2_glyph (ranks [9, 10] -> [4, 2])
- 0.0003 vs 0.003: canonical <-> smirk_gpe (ranks [9, 4] -> [4, 8])
- 0.0003 vs 0.003: canonical <-> spe (ranks [9, 3] -> [4, 10])
- 0.0003 vs 0.003: length_matched_control <-> molwarp_v1 (ranks [1, 7] -> [9, 5])
- 0.0003 vs 0.003: length_matched_control <-> molwarp_v2 (ranks [1, 2] -> [9, 7])
- 0.0003 vs 0.003: length_matched_control <-> molwarp_v2_glyph (ranks [1, 10] -> [9, 2])
- 0.0003 vs 0.003: length_matched_control <-> safe (ranks [1, 11] -> [9, 6])
- 0.0003 vs 0.003: length_matched_control <-> selfies (ranks [1, 5] -> [9, 3])
- 0.0003 vs 0.003: length_matched_control <-> smirk_gpe (ranks [1, 4] -> [9, 8])
- 0.0003 vs 0.003: molwarp_v1 <-> molwarp_v2 (ranks [7, 2] -> [5, 7])
- 0.0003 vs 0.003: molwarp_v1 <-> molwarp_v2_glyph (ranks [7, 10] -> [5, 2])
- 0.0003 vs 0.003: molwarp_v1 <-> smirk_gpe (ranks [7, 4] -> [5, 8])
- 0.0003 vs 0.003: molwarp_v1 <-> spe (ranks [7, 3] -> [5, 10])
- 0.0003 vs 0.003: molwarp_v2 <-> molwarp_v2_glyph (ranks [2, 10] -> [7, 2])
- 0.0003 vs 0.003: molwarp_v2 <-> safe (ranks [2, 11] -> [7, 6])
- 0.0003 vs 0.003: molwarp_v2 <-> selfies (ranks [2, 5] -> [7, 3])
- 0.0003 vs 0.003: molwarp_v2_glyph <-> selfies (ranks [10, 5] -> [2, 3])
- 0.0003 vs 0.003: molwarp_v2_glyph <-> smirk_gpe (ranks [10, 4] -> [2, 8])
- 0.0003 vs 0.003: molwarp_v2_glyph <-> spe (ranks [10, 3] -> [2, 10])
- 0.0003 vs 0.003: safe <-> smirk_gpe (ranks [11, 4] -> [6, 8])
- 0.0003 vs 0.003: safe <-> spe (ranks [11, 3] -> [6, 10])
- 0.0003 vs 0.003: selfies <-> smirk_gpe (ranks [5, 4] -> [3, 8])
- 0.0003 vs 0.003: selfies <-> spe (ranks [5, 3] -> [3, 10])
- 0.0003 vs 0.003: smirk_gpe <-> spe (ranks [4, 3] -> [8, 10])
- 0.001 vs 0.003: length_matched_control <-> safe (ranks [8, 10] -> [9, 6])
- 0.001 vs 0.003: molwarp_v1 <-> molwarp_v2 (ranks [6, 5] -> [5, 7])
- 0.001 vs 0.003: molwarp_v2 <-> safe (ranks [5, 10] -> [7, 6])
- 0.001 vs 0.003: molwarp_v2_glyph <-> selfies (ranks [3, 2] -> [2, 3])
- 0.001 vs 0.003: safe <-> smirk_gpe (ranks [10, 7] -> [6, 8])
- 0.001 vs 0.003: safe <-> spe (ranks [10, 9] -> [6, 10])
- 512 vs 1024: length_matched_control <-> safe (ranks [9, 7] -> [8, 9])
- 512 vs 1024: safe <-> smirk_gpe (ranks [7, 8] -> [9, 7])
