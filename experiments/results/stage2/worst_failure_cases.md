# Stage 2 worst failure cases

Ranked by `excess_transformer_error` (one case per molecule).

| # | mol_id | smiles | tokenizer | PE / mask | abs_error | excess |
|---|--------|--------|-----------|-----------|-----------|--------|
| 1 | qm9_c7h10o2:val:220 | `CC#CCOCCC=O` | randomized | rope/causal | 1219 | 1199 |
| 2 | qm9_c7h10o2:val:577 | `CCCOCC#CC=O` | randomized | nope/causal | 1270 | 1184 |
| 3 | qm9_c7h10o2:val:572 | `CCOCC#CCC=O` | randomized | rope/causal | 1214 | 1176 |
| 4 | qm9_c7h10o2:val:555 | `O=CCCC#CCCO` | randomized | nope/causal | 1291 | 1172 |
| 5 | qm9_c7h10o2:val:570 | `CC(=O)C#CCCCO` | randomized | nope/causal | 1074 | 1037 |
| 6 | qm9_c7h10o2:val:219 | `CC#CCCCOC=O` | randomized | rope/causal | 1102 | 1018 |
| 7 | qm9_c7h10o2:val:571 | `COCCC#CC(C)=O` | randomized | nope/causal | 1025 | 999.6 |
| 8 | qm9_c7h10o2:val:210 | `C#CCCCOCC=O` | randomized | rope/causal | 1094 | 968.2 |
| 9 | qm9_c7h10o2:val:551 | `CCC(=O)C#CCCO` | randomized | rope/causal | 984.4 | 868.6 |
| 10 | qm9_c7h10o2:val:563 | `COC[C@@H](C)C#CC=O` | randomized | nope/causal | 850.3 | 821.7 |
| 11 | qm9_c7h10o2:val:218 | `CC#CCC[C@@H](O)C=O` | randomized | nope/causal | 920 | 815.1 |
| 12 | qm9_c7h10o2:val:215 | `CC#C[C@@H](O)CCC=O` | randomized | rope/causal | 847.4 | 802.8 |
| 13 | qm9_c7h10o2:val:503 | `C[C@H](C#CCO)CC=O` | randomized | nope/causal | 832 | 801.1 |
| 14 | qm9_c7h10o2:val:554 | `CCCC#CCOC=O` | randomized | rope/causal | 987.3 | 798.2 |
| 15 | qm9_c7h10o2:val:562 | `C[C@H](C#CC=O)CCO` | randomized | nope/causal | 833.2 | 770.5 |
| 16 | qm9_c7h10o2:val:552 | `CC(=O)CC#CCCO` | randomized | rope/causal | 795.3 | 757.8 |
| 17 | qm9_c7h10o2:val:573 | `CC#CC(=O)CCOC` | randomized | rope/causal | 829.5 | 751.3 |
| 18 | qm9_c7h10o2:val:507 | `CCC(=O)CC#CCO` | randomized | nope/causal | 838.1 | 740.8 |
| 19 | qm9_c7h10o2:val:234 | `C[C@@H](O)CC#CCC=O` | randomized | nope/causal | 855.8 | 735.6 |
| 20 | qm9_c7h10o2:val:578 | `C#CC(=O)CCCOC` | randomized | nope/causal | 745.7 | 730.6 |
| 21 | qm9_c7h10o2:val:558 | `CC#CCC(=O)CCO` | randomized | nope/causal | 790.3 | 717.8 |
| 22 | qm9_c7h10o2:val:525 | `CC[C@@H](O)C#CC(C)=O` | randomized | nope/causal | 712.3 | 692.9 |
| 23 | qm9_c7h10o2:val:556 | `CCC#CC(=O)COC` | randomized | nope/causal | 722.7 | 685 |
| 24 | qm9_c7h10o2:val:214 | `CC#C[C@@H](C)COC=O` | randomized | rope/causal | 710.1 | 657.1 |
| 25 | qm9_c7h10o2:val:236 | `CC(C)OCC#CC=O` | randomized | nope/causal | 891.1 | 646.3 |

## 1. qm9_c7h10o2:val:220 — `CC#CCOCCC=O`

- model: `randomized` / `rope` / `causal`; target `r2`
- atom→token mappings: 9 heavy atoms; longest ring-closure jumps: 
- 3D contact gap 0.300 Å (d3D=4.200, hops=4, token span=5)
- 3D contact gap 0.214 Å (d3D=4.286, hops=4, token span=5)
- 3D contact gap 0.000 Å (d3D=4.500, hops=4, token span=4)

## 2. qm9_c7h10o2:val:577 — `CCCOCC#CC=O`

- model: `randomized` / `nope` / `causal`; target `r2`
- atom→token mappings: 9 heavy atoms; longest ring-closure jumps: 

## 3. qm9_c7h10o2:val:572 — `CCOCC#CCC=O`

- model: `randomized` / `rope` / `causal`; target `r2`
- atom→token mappings: 9 heavy atoms; longest ring-closure jumps: 
- 3D contact gap 0.127 Å (d3D=4.373, hops=4, token span=4)

## 4. qm9_c7h10o2:val:555 — `O=CCCC#CCCO`

- model: `randomized` / `nope` / `causal`; target `r2`
- atom→token mappings: 9 heavy atoms; longest ring-closure jumps: 
- 3D contact gap 0.617 Å (d3D=3.883, hops=4, token span=5)
- 3D contact gap 0.246 Å (d3D=4.254, hops=4, token span=5)

## 5. qm9_c7h10o2:val:570 — `CC(=O)C#CCCCO`

- model: `randomized` / `nope` / `causal`; target `r2`
- atom→token mappings: 9 heavy atoms; longest ring-closure jumps: 
- 3D contact gap 0.135 Å (d3D=4.365, hops=4, token span=8)
- 3D contact gap 0.083 Å (d3D=4.417, hops=4, token span=11)

## 6. qm9_c7h10o2:val:219 — `CC#CCCCOC=O`

- model: `randomized` / `rope` / `causal`; target `r2`
- atom→token mappings: 9 heavy atoms; longest ring-closure jumps: 
- 3D contact gap 0.485 Å (d3D=4.015, hops=4, token span=5)
- 3D contact gap 0.369 Å (d3D=4.131, hops=4, token span=8)
- 3D contact gap 0.279 Å (d3D=4.221, hops=4, token span=5)

## 7. qm9_c7h10o2:val:571 — `COCCC#CC(C)=O`

- model: `randomized` / `nope` / `causal`; target `r2`
- atom→token mappings: 9 heavy atoms; longest ring-closure jumps: 
- 3D contact gap 0.501 Å (d3D=3.999, hops=4, token span=6)
- 3D contact gap 0.190 Å (d3D=4.310, hops=4, token span=4)

## 8. qm9_c7h10o2:val:210 — `C#CCCCOCC=O`

- model: `randomized` / `rope` / `causal`; target `r2`
- atom→token mappings: 9 heavy atoms; longest ring-closure jumps: 
- 3D contact gap 0.226 Å (d3D=4.274, hops=4, token span=7)
- 3D contact gap 0.169 Å (d3D=4.331, hops=4, token span=10)

## 9. qm9_c7h10o2:val:551 — `CCC(=O)C#CCCO`

- model: `randomized` / `rope` / `causal`; target `r2`
- atom→token mappings: 9 heavy atoms; longest ring-closure jumps: 
- 3D contact gap 0.581 Å (d3D=3.919, hops=4, token span=11)

## 10. qm9_c7h10o2:val:563 — `COC[C@@H](C)C#CC=O`

- model: `randomized` / `nope` / `causal`; target `r2`
- atom→token mappings: 9 heavy atoms; longest ring-closure jumps: 
- 3D contact gap 0.658 Å (d3D=3.842, hops=4, token span=6)
- 3D contact gap 0.250 Å (d3D=4.250, hops=4, token span=11)
- 3D contact gap 0.248 Å (d3D=4.252, hops=4, token span=2)

## 11. qm9_c7h10o2:val:218 — `CC#CCC[C@@H](O)C=O`

- model: `randomized` / `nope` / `causal`; target `r2`
- atom→token mappings: 9 heavy atoms; longest ring-closure jumps: 
- 3D contact gap 0.120 Å (d3D=4.380, hops=4, token span=10)

## 12. qm9_c7h10o2:val:215 — `CC#C[C@@H](O)CCC=O`

- model: `randomized` / `rope` / `causal`; target `r2`
- atom→token mappings: 9 heavy atoms; longest ring-closure jumps: 
- 3D contact gap 0.093 Å (d3D=4.407, hops=4, token span=4)
- 3D contact gap 0.013 Å (d3D=4.487, hops=4, token span=19)

## 13. qm9_c7h10o2:val:503 — `C[C@H](C#CCO)CC=O`

- model: `randomized` / `nope` / `causal`; target `r2`
- atom→token mappings: 9 heavy atoms; longest ring-closure jumps: 
- 3D contact gap 1.143 Å (d3D=3.357, hops=4, token span=5)
- 3D contact gap 0.166 Å (d3D=4.334, hops=4, token span=13)

## 14. qm9_c7h10o2:val:554 — `CCCC#CCOC=O`

- model: `randomized` / `rope` / `causal`; target `r2`
- atom→token mappings: 9 heavy atoms; longest ring-closure jumps: 
- 3D contact gap 0.395 Å (d3D=4.105, hops=4, token span=3)
- 3D contact gap 0.064 Å (d3D=4.436, hops=4, token span=5)

## 15. qm9_c7h10o2:val:562 — `C[C@H](C#CC=O)CCO`

- model: `randomized` / `nope` / `causal`; target `r2`
- atom→token mappings: 9 heavy atoms; longest ring-closure jumps: 
- 3D contact gap 0.554 Å (d3D=3.946, hops=4, token span=11)
- 3D contact gap 0.537 Å (d3D=3.963, hops=4, token span=10)
- 3D contact gap 0.016 Å (d3D=4.484, hops=4, token span=17)

## 16. qm9_c7h10o2:val:552 — `CC(=O)CC#CCCO`

- model: `randomized` / `rope` / `causal`; target `r2`
- atom→token mappings: 9 heavy atoms; longest ring-closure jumps: 
- 3D contact gap 0.956 Å (d3D=3.544, hops=4, token span=5)
- 3D contact gap 0.652 Å (d3D=3.848, hops=4, token span=14)
- 3D contact gap 0.209 Å (d3D=4.291, hops=7, token span=8)

## 17. qm9_c7h10o2:val:573 — `CC#CC(=O)CCOC`

- model: `randomized` / `rope` / `causal`; target `r2`
- atom→token mappings: 9 heavy atoms; longest ring-closure jumps: 
- 3D contact gap 0.309 Å (d3D=4.191, hops=4, token span=4)

## 18. qm9_c7h10o2:val:507 — `CCC(=O)CC#CCO`

- model: `randomized` / `nope` / `causal`; target `r2`
- atom→token mappings: 9 heavy atoms; longest ring-closure jumps: 
- 3D contact gap 0.469 Å (d3D=4.031, hops=4, token span=7)
- 3D contact gap 0.096 Å (d3D=4.404, hops=4, token span=9)

## 19. qm9_c7h10o2:val:234 — `C[C@@H](O)CC#CCC=O`

- model: `randomized` / `nope` / `causal`; target `r2`
- atom→token mappings: 9 heavy atoms; longest ring-closure jumps: 
- 3D contact gap 0.826 Å (d3D=3.674, hops=4, token span=6)
- 3D contact gap 0.688 Å (d3D=3.812, hops=4, token span=4)

## 20. qm9_c7h10o2:val:578 — `C#CC(=O)CCCOC`

- model: `randomized` / `nope` / `causal`; target `r2`
- atom→token mappings: 9 heavy atoms; longest ring-closure jumps: 
- 3D contact gap 0.258 Å (d3D=4.242, hops=4, token span=3)
- 3D contact gap 0.173 Å (d3D=4.327, hops=4, token span=5)
- 3D contact gap 0.173 Å (d3D=4.327, hops=4, token span=10)

## 21. qm9_c7h10o2:val:558 — `CC#CCC(=O)CCO`

- model: `randomized` / `nope` / `causal`; target `r2`
- atom→token mappings: 9 heavy atoms; longest ring-closure jumps: 
- 3D contact gap 0.668 Å (d3D=3.832, hops=4, token span=9)
- 3D contact gap 0.545 Å (d3D=3.955, hops=4, token span=4)
- 3D contact gap 0.390 Å (d3D=4.110, hops=4, token span=2)

## 22. qm9_c7h10o2:val:525 — `CC[C@@H](O)C#CC(C)=O`

- model: `randomized` / `nope` / `causal`; target `r2`
- atom→token mappings: 9 heavy atoms; longest ring-closure jumps: 

## 23. qm9_c7h10o2:val:556 — `CCC#CC(=O)COC`

- model: `randomized` / `nope` / `causal`; target `r2`
- atom→token mappings: 9 heavy atoms; longest ring-closure jumps: 
- 3D contact gap 0.818 Å (d3D=3.682, hops=4, token span=11)
- 3D contact gap 0.286 Å (d3D=4.214, hops=4, token span=4)
- 3D contact gap 0.137 Å (d3D=4.363, hops=4, token span=7)

## 24. qm9_c7h10o2:val:214 — `CC#C[C@@H](C)COC=O`

- model: `randomized` / `rope` / `causal`; target `r2`
- atom→token mappings: 9 heavy atoms; longest ring-closure jumps: 
- 3D contact gap 0.324 Å (d3D=4.176, hops=4, token span=2)
- 3D contact gap 0.109 Å (d3D=4.391, hops=4, token span=14)
- 3D contact gap 0.059 Å (d3D=4.441, hops=4, token span=16)
- 3D contact gap 0.013 Å (d3D=4.487, hops=4, token span=11)

## 25. qm9_c7h10o2:val:236 — `CC(C)OCC#CC=O`

- model: `randomized` / `nope` / `causal`; target `r2`
- atom→token mappings: 9 heavy atoms; longest ring-closure jumps: 
- 3D contact gap 0.006 Å (d3D=4.494, hops=4, token span=12)
