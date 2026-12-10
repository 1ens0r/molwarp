# Stage 2 worst failure cases

Ranked by `excess_transformer_error` (one case per molecule).

| # | mol_id | smiles | tokenizer | PE / mask | abs_error | excess |
|---|--------|--------|-----------|-----------|-----------|--------|
| 1 | qm9_c7h10o2:val:577 | `COCCCC#CC=O` | spectral | rope/causal | 1413 | 1348 |
| 2 | qm9_c7h10o2:val:266 | `CC#CCCOCC=O` | spectral | rope/causal | 1296 | 1234 |
| 3 | qm9_c7h10o2:val:555 | `O=CCCC#CCCO` | randomized | nope/causal | 1291 | 1190 |
| 4 | qm9_c7h10o2:val:572 | `CCOCC#CCC=O` | randomized | nope/causal | 1193 | 1143 |
| 5 | qm9_c7h10o2:val:515 | `CCC#CCCOC=O` | spectral | rope/causal | 1251 | 1142 |
| 6 | qm9_c7h10o2:val:220 | `CC#CCOCCC=O` | randomized | nope/causal | 1192 | 1130 |
| 7 | qm9_c7h10o2:val:277 | `C[C@@H](O)C#CCCC=O` | canonical | rope/causal | 1135 | 1099 |
| 8 | qm9_c7h10o2:val:312 | `O[C@]12C[C@H](C1)[C@]21COC1` | selfies | rope/causal | 1120 | 1089 |
| 9 | qm9_c7h10o2:val:219 | `CC#CCCCOC=O` | randomized | nope/causal | 1102 | 1050 |
| 10 | qm9_c7h10o2:val:257 | `C#CCOCCCC=O` | spectral | rope/causal | 1122 | 1048 |
| 11 | qm9_c7h10o2:val:571 | `CCOCC#CC(C)=O` | spectral | rope/causal | 1076 | 1042 |
| 12 | qm9_c7h10o2:val:570 | `CC(=O)C#CCCCO` | randomized | nope/causal | 1074 | 1035 |
| 13 | qm9_c7h10o2:val:210 | `C#CCCCOCC=O` | randomized | nope/causal | 1086 | 1004 |
| 14 | qm9_c7h10o2:val:558 | `COCC#C[C@@H](C)C=O` | spectral | rope/causal | 944.3 | 863.4 |
| 15 | qm9_c7h10o2:val:556 | `CCCC#CC(=O)OC` | spectral | rope/causal | 887.4 | 855.8 |
| 16 | qm9_c7h10o2:val:218 | `CC#CCC[C@@H](O)C=O` | randomized | nope/causal | 920 | 845.6 |
| 17 | qm9_c7h10o2:val:551 | `CCC(=O)C#CCCO` | randomized | nope/causal | 982.7 | 839 |
| 18 | qm9_c7h10o2:val:554 | `CCCC#CCOC=O` | randomized | nope/causal | 972.8 | 827.6 |
| 19 | qm9_c7h10o2:val:510 | `CCC#C[C@@H](O)CC=O` | spectral | rope/causal | 899.5 | 825 |
| 20 | qm9_c7h10o2:val:503 | `C[C@H](C#CCO)CC=O` | randomized | nope/causal | 832 | 808.5 |
| 21 | qm9_c7h10o2:val:538 | `CC[C@@H](O)CC#CC=O` | canonical | rope/causal | 879.9 | 804.3 |
| 22 | qm9_c7h10o2:val:563 | `COC[C@@H](C)C#CC=O` | randomized | nope/causal | 850.3 | 797.1 |
| 23 | qm9_c7h10o2:val:507 | `CCC(=O)CC#CCO` | randomized | nope/causal | 838.1 | 796.8 |
| 24 | qm9_c7h10o2:val:264 | `CC#CC[C@@H](O)CC=O` | spectral | rope/causal | 828.7 | 796.6 |
| 25 | qm9_c7h10o2:val:521 | `CC#CCCC(=O)OC` | spectral | rope/causal | 824.2 | 780.8 |

## 1. qm9_c7h10o2:val:577 — `COCCCC#CC=O`

- model: `spectral` / `rope` / `causal`; target `r2`
- atom→token mappings: 9 heavy atoms; longest ring-closure jumps: 
- 3D contact gap 0.329 Å (d3D=4.171, hops=4, token span=4)
- 3D contact gap 0.208 Å (d3D=4.292, hops=4, token span=4)

## 2. qm9_c7h10o2:val:266 — `CC#CCCOCC=O`

- model: `spectral` / `rope` / `causal`; target `r2`
- atom→token mappings: 9 heavy atoms; longest ring-closure jumps: 
- 3D contact gap 0.443 Å (d3D=4.057, hops=4, token span=5)
- 3D contact gap 0.189 Å (d3D=4.311, hops=4, token span=4)

## 3. qm9_c7h10o2:val:555 — `O=CCCC#CCCO`

- model: `randomized` / `nope` / `causal`; target `r2`
- atom→token mappings: 9 heavy atoms; longest ring-closure jumps: 
- 3D contact gap 0.617 Å (d3D=3.883, hops=4, token span=5)
- 3D contact gap 0.246 Å (d3D=4.254, hops=4, token span=5)

## 4. qm9_c7h10o2:val:572 — `CCOCC#CCC=O`

- model: `randomized` / `nope` / `causal`; target `r2`
- atom→token mappings: 9 heavy atoms; longest ring-closure jumps: 
- 3D contact gap 0.127 Å (d3D=4.373, hops=4, token span=4)

## 5. qm9_c7h10o2:val:515 — `CCC#CCCOC=O`

- model: `spectral` / `rope` / `causal`; target `r2`
- atom→token mappings: 9 heavy atoms; longest ring-closure jumps: 
- 3D contact gap 0.930 Å (d3D=3.570, hops=4, token span=5)
- 3D contact gap 0.191 Å (d3D=4.309, hops=4, token span=4)
- 3D contact gap 0.029 Å (d3D=4.471, hops=5, token span=6)
- 3D contact gap 0.007 Å (d3D=4.493, hops=4, token span=5)

## 6. qm9_c7h10o2:val:220 — `CC#CCOCCC=O`

- model: `randomized` / `nope` / `causal`; target `r2`
- atom→token mappings: 9 heavy atoms; longest ring-closure jumps: 
- 3D contact gap 0.300 Å (d3D=4.200, hops=4, token span=5)
- 3D contact gap 0.214 Å (d3D=4.286, hops=4, token span=5)
- 3D contact gap 0.000 Å (d3D=4.500, hops=4, token span=4)

## 7. qm9_c7h10o2:val:277 — `C[C@@H](O)C#CCCC=O`

- model: `canonical` / `rope` / `causal`; target `r2`
- atom→token mappings: 9 heavy atoms; longest ring-closure jumps: 
- 3D contact gap 0.246 Å (d3D=4.254, hops=4, token span=5)

## 8. qm9_c7h10o2:val:312 — `O[C@]12C[C@H](C1)[C@]21COC1`

- model: `selfies` / `rope` / `causal`; target `r2`
- detail error: Cannot set unknown attribute 'maxAttempts'
- atom→token mappings: 9 heavy atoms; longest ring-closure jumps: 16, 13, 9, 8, 6

## 9. qm9_c7h10o2:val:219 — `CC#CCCCOC=O`

- model: `randomized` / `nope` / `causal`; target `r2`
- atom→token mappings: 9 heavy atoms; longest ring-closure jumps: 
- 3D contact gap 0.485 Å (d3D=4.015, hops=4, token span=5)
- 3D contact gap 0.369 Å (d3D=4.131, hops=4, token span=8)
- 3D contact gap 0.279 Å (d3D=4.221, hops=4, token span=5)

## 10. qm9_c7h10o2:val:257 — `C#CCOCCCC=O`

- model: `spectral` / `rope` / `causal`; target `r2`
- atom→token mappings: 9 heavy atoms; longest ring-closure jumps: 
- 3D contact gap 1.035 Å (d3D=3.465, hops=4, token span=5)
- 3D contact gap 0.302 Å (d3D=4.198, hops=4, token span=4)
- 3D contact gap 0.262 Å (d3D=4.238, hops=5, token span=6)
- 3D contact gap 0.015 Å (d3D=4.485, hops=4, token span=5)

## 11. qm9_c7h10o2:val:571 — `CCOCC#CC(C)=O`

- model: `spectral` / `rope` / `causal`; target `r2`
- atom→token mappings: 9 heavy atoms; longest ring-closure jumps: 
- 3D contact gap 0.208 Å (d3D=4.292, hops=4, token span=5)
- 3D contact gap 0.140 Å (d3D=4.360, hops=4, token span=4)

## 12. qm9_c7h10o2:val:570 — `CC(=O)C#CCCCO`

- model: `randomized` / `nope` / `causal`; target `r2`
- atom→token mappings: 9 heavy atoms; longest ring-closure jumps: 
- 3D contact gap 0.135 Å (d3D=4.365, hops=4, token span=8)
- 3D contact gap 0.083 Å (d3D=4.417, hops=4, token span=11)

## 13. qm9_c7h10o2:val:210 — `C#CCCCOCC=O`

- model: `randomized` / `nope` / `causal`; target `r2`
- atom→token mappings: 9 heavy atoms; longest ring-closure jumps: 
- 3D contact gap 0.226 Å (d3D=4.274, hops=4, token span=7)
- 3D contact gap 0.169 Å (d3D=4.331, hops=4, token span=10)

## 14. qm9_c7h10o2:val:558 — `COCC#C[C@@H](C)C=O`

- model: `spectral` / `rope` / `causal`; target `r2`
- atom→token mappings: 9 heavy atoms; longest ring-closure jumps: 
- 3D contact gap 0.551 Å (d3D=3.949, hops=4, token span=5)

## 15. qm9_c7h10o2:val:556 — `CCCC#CC(=O)OC`

- model: `spectral` / `rope` / `causal`; target `r2`
- atom→token mappings: 9 heavy atoms; longest ring-closure jumps: 
- 3D contact gap 0.376 Å (d3D=4.124, hops=4, token span=5)

## 16. qm9_c7h10o2:val:218 — `CC#CCC[C@@H](O)C=O`

- model: `randomized` / `nope` / `causal`; target `r2`
- atom→token mappings: 9 heavy atoms; longest ring-closure jumps: 
- 3D contact gap 0.120 Å (d3D=4.380, hops=4, token span=9)

## 17. qm9_c7h10o2:val:551 — `CCC(=O)C#CCCO`

- model: `randomized` / `nope` / `causal`; target `r2`
- atom→token mappings: 9 heavy atoms; longest ring-closure jumps: 
- 3D contact gap 0.581 Å (d3D=3.919, hops=4, token span=11)

## 18. qm9_c7h10o2:val:554 — `CCCC#CCOC=O`

- model: `randomized` / `nope` / `causal`; target `r2`
- atom→token mappings: 9 heavy atoms; longest ring-closure jumps: 
- 3D contact gap 0.395 Å (d3D=4.105, hops=4, token span=3)
- 3D contact gap 0.062 Å (d3D=4.438, hops=4, token span=5)

## 19. qm9_c7h10o2:val:510 — `CCC#C[C@@H](O)CC=O`

- model: `spectral` / `rope` / `causal`; target `r2`
- atom→token mappings: 9 heavy atoms; longest ring-closure jumps: 
- 3D contact gap 0.587 Å (d3D=3.913, hops=4, token span=10)

## 20. qm9_c7h10o2:val:503 — `C[C@H](C#CCO)CC=O`

- model: `randomized` / `nope` / `causal`; target `r2`
- atom→token mappings: 9 heavy atoms; longest ring-closure jumps: 
- 3D contact gap 1.143 Å (d3D=3.357, hops=4, token span=5)
- 3D contact gap 0.166 Å (d3D=4.334, hops=4, token span=12)

## 21. qm9_c7h10o2:val:538 — `CC[C@@H](O)CC#CC=O`

- model: `canonical` / `rope` / `causal`; target `r2`
- atom→token mappings: 9 heavy atoms; longest ring-closure jumps: 
- 3D contact gap 0.690 Å (d3D=3.810, hops=4, token span=5)
- 3D contact gap 0.393 Å (d3D=4.107, hops=4, token span=12)

## 22. qm9_c7h10o2:val:563 — `COC[C@@H](C)C#CC=O`

- model: `randomized` / `nope` / `causal`; target `r2`
- atom→token mappings: 9 heavy atoms; longest ring-closure jumps: 
- 3D contact gap 0.658 Å (d3D=3.842, hops=4, token span=6)
- 3D contact gap 0.250 Å (d3D=4.250, hops=4, token span=10)
- 3D contact gap 0.248 Å (d3D=4.252, hops=4, token span=2)

## 23. qm9_c7h10o2:val:507 — `CCC(=O)CC#CCO`

- model: `randomized` / `nope` / `causal`; target `r2`
- atom→token mappings: 9 heavy atoms; longest ring-closure jumps: 
- 3D contact gap 0.470 Å (d3D=4.030, hops=4, token span=7)
- 3D contact gap 0.095 Å (d3D=4.405, hops=4, token span=9)

## 24. qm9_c7h10o2:val:264 — `CC#CC[C@@H](O)CC=O`

- model: `spectral` / `rope` / `causal`; target `r2`
- atom→token mappings: 9 heavy atoms; longest ring-closure jumps: 
- 3D contact gap 0.610 Å (d3D=3.890, hops=4, token span=10)
- 3D contact gap 0.459 Å (d3D=4.041, hops=4, token span=5)

## 25. qm9_c7h10o2:val:521 — `CC#CCCC(=O)OC`

- model: `spectral` / `rope` / `causal`; target `r2`
- atom→token mappings: 9 heavy atoms; longest ring-closure jumps: 
- 3D contact gap 0.317 Å (d3D=4.183, hops=4, token span=4)
