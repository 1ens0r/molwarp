# Stage 2 worst failure cases

Ranked by `abs_error` (one case per molecule).

| # | mol_id | smiles | tokenizer | PE / mask | abs_error | excess |
|---|--------|--------|-----------|-----------|-----------|--------|
| 1 | qm9_scaffold:val:11601 | `CCCCCCCCO` | canonical | nope/mlm | 1796 | n/a |
| 2 | qm9_scaffold:val:11605 | `OCCCCCCCO` | adversarial | nope/causal | 1781 | n/a |
| 3 | qm9_scaffold:val:11580 | `CCCCCO[CH+][NH2+]C` | adversarial | nope/causal | 1706 | n/a |
| 4 | qm9_scaffold:val:11604 | `COCCCCCOC` | adversarial | nope/causal | 1677 | n/a |
| 5 | qm9_scaffold:val:11581 | `C[NH2+][CH+]OCCCOC` | adversarial | rope/causal | 1630 | n/a |
| 6 | qm9_scaffold:val:11597 | `COCCCCCC=O` | adversarial | nope/causal | 1604 | n/a |
| 7 | qm9_scaffold:val:0 | `C#C` | rcm | rope/causal | 1597 | n/a |
| 8 | qm9_scaffold:val:11297 | `CC#CC#CCCCC` | randomized | rope/mlm | 1582 | n/a |
| 9 | qm9_scaffold:val:11595 | `CCCCCOCC=O` | adversarial | nope/causal | 1565 | n/a |
| 10 | qm9_scaffold:val:11483 | `O=CC#CCCCCO` | randomized | rope/mlm | 1560 | n/a |
| 11 | qm9_scaffold:val:10800 | `CCCC#CC#CCO` | adversarial | nope/causal | 1560 | n/a |
| 12 | qm9_scaffold:val:9709 | `C[NH2+][CH+]OCCCC=O` | adversarial | rope/causal | 1536 | n/a |
| 13 | qm9_scaffold:val:10799 | `CCC#CC#CCCO` | randomized | rope/mlm | 1536 | n/a |
| 14 | qm9_scaffold:val:11603 | `CCOCCCOCC` | adversarial | nope/causal | 1535 | n/a |
| 15 | qm9_scaffold:val:10801 | `COCC#CC#CCO` | adversarial | nope/causal | 1526 | n/a |
| 16 | qm9_scaffold:val:5887 | `CC#CC#CC#CC#N` | randomized | rope/mlm | 1524 | n/a |
| 17 | qm9_scaffold:val:11602 | `CCCOCCOCC` | adversarial | nope/causal | 1518 | n/a |
| 18 | qm9_scaffold:val:11596 | `CCCCOCCC=O` | adversarial | nope/causal | 1516 | n/a |
| 19 | qm9_scaffold:val:11598 | `COCCCOCC=O` | adversarial | nope/causal | 1513 | n/a |
| 20 | qm9_scaffold:val:11599 | `O=CCCOCCCO` | adversarial | nope/causal | 1512 | n/a |
| 21 | qm9_scaffold:val:11582 | `CCCCCCCC#N` | randomized | rope/mlm | 1501 | n/a |
| 22 | qm9_scaffold:val:11312 | `CCCC#CCCCO` | adversarial | nope/causal | 1495 | n/a |
| 23 | qm9_scaffold:val:11313 | `COCC#CCCCO` | adversarial | nope/causal | 1490 | n/a |
| 24 | qm9_scaffold:val:11594 | `CCCCCCOC=O` | adversarial | nope/causal | 1486 | n/a |
| 25 | qm9_scaffold:val:11485 | `CCC#CCCCCO` | adversarial | nope/causal | 1483 | n/a |

## 1. qm9_scaffold:val:11601 — `CCCCCCCCO`

- model: `canonical` / `nope` / `mlm`; target `r2`
- atom→token mappings: 9 heavy atoms; longest ring-closure jumps: 
- 3D contact gap 0.042 Å (d3D=4.458, hops=4, token span=4)
- 3D contact gap 0.041 Å (d3D=4.459, hops=4, token span=4)
- 3D contact gap 0.029 Å (d3D=4.471, hops=4, token span=4)

## 2. qm9_scaffold:val:11605 — `OCCCCCCCO`

- model: `adversarial` / `nope` / `causal`; target `r2`
- atom→token mappings: 9 heavy atoms; longest ring-closure jumps: 
- 3D contact gap 0.090 Å (d3D=4.410, hops=4, token span=4)

## 3. qm9_scaffold:val:11580 — `CCCCCO[CH+][NH2+]C`

- model: `adversarial` / `nope` / `causal`; target `r2`
- atom→token mappings: 9 heavy atoms; longest ring-closure jumps: 
- 3D contact gap 0.720 Å (d3D=3.780, hops=4, token span=4)
- 3D contact gap 0.109 Å (d3D=4.391, hops=4, token span=8)
- 3D contact gap 0.037 Å (d3D=4.463, hops=4, token span=4)
- 3D contact gap 0.022 Å (d3D=4.478, hops=4, token span=4)
- 3D contact gap 0.010 Å (d3D=4.490, hops=4, token span=13)

## 4. qm9_scaffold:val:11604 — `COCCCCCOC`

- model: `adversarial` / `nope` / `causal`; target `r2`
- atom→token mappings: 9 heavy atoms; longest ring-closure jumps: 

## 5. qm9_scaffold:val:11581 — `C[NH2+][CH+]OCCCOC`

- model: `adversarial` / `rope` / `causal`; target `r2`
- atom→token mappings: 9 heavy atoms; longest ring-closure jumps: 
- 3D contact gap 1.807 Å (d3D=2.693, hops=6, token span=15)
- 3D contact gap 1.256 Å (d3D=3.244, hops=4, token span=4)
- 3D contact gap 1.109 Å (d3D=3.391, hops=5, token span=9)
- 3D contact gap 1.055 Å (d3D=3.445, hops=5, token span=14)
- 3D contact gap 0.969 Å (d3D=3.531, hops=7, token span=16)

## 6. qm9_scaffold:val:11597 — `COCCCCCC=O`

- model: `adversarial` / `nope` / `causal`; target `r2`
- atom→token mappings: 9 heavy atoms; longest ring-closure jumps: 
- 3D contact gap 0.481 Å (d3D=4.019, hops=4, token span=5)
- 3D contact gap 0.336 Å (d3D=4.164, hops=4, token span=4)
- 3D contact gap 0.142 Å (d3D=4.358, hops=4, token span=4)

## 7. qm9_scaffold:val:0 — `C#C`

- model: `rcm` / `rope` / `causal`; target `r2`
- atom→token mappings: 2 heavy atoms; longest ring-closure jumps: 

## 8. qm9_scaffold:val:11297 — `CC#CC#CCCCC`

- model: `randomized` / `rope` / `mlm`; target `r2`
- atom→token mappings: 9 heavy atoms; longest ring-closure jumps: 
- 3D contact gap 0.111 Å (d3D=4.389, hops=4, token span=5)

## 9. qm9_scaffold:val:11595 — `CCCCCOCC=O`

- model: `adversarial` / `nope` / `causal`; target `r2`
- atom→token mappings: 9 heavy atoms; longest ring-closure jumps: 
- 3D contact gap 0.307 Å (d3D=4.193, hops=4, token span=5)

## 10. qm9_scaffold:val:11483 — `O=CC#CCCCCO`

- model: `randomized` / `rope` / `mlm`; target `r2`
- atom→token mappings: 9 heavy atoms; longest ring-closure jumps: 
- 3D contact gap 0.249 Å (d3D=4.251, hops=4, token span=5)

## 11. qm9_scaffold:val:10800 — `CCCC#CC#CCO`

- model: `adversarial` / `nope` / `causal`; target `r2`
- atom→token mappings: 9 heavy atoms; longest ring-closure jumps: 
- 3D contact gap 0.166 Å (d3D=4.334, hops=4, token span=5)

## 12. qm9_scaffold:val:9709 — `C[NH2+][CH+]OCCCC=O`

- model: `adversarial` / `rope` / `causal`; target `r2`
- atom→token mappings: 9 heavy atoms; longest ring-closure jumps: 
- 3D contact gap 1.860 Å (d3D=2.640, hops=7, token span=17)
- 3D contact gap 1.386 Å (d3D=3.114, hops=5, token span=6)
- 3D contact gap 1.377 Å (d3D=3.123, hops=6, token span=11)
- 3D contact gap 1.270 Å (d3D=3.230, hops=4, token span=5)
- 3D contact gap 1.198 Å (d3D=3.302, hops=4, token span=4)

## 13. qm9_scaffold:val:10799 — `CCC#CC#CCCO`

- model: `randomized` / `rope` / `mlm`; target `r2`
- atom→token mappings: 9 heavy atoms; longest ring-closure jumps: 
- 3D contact gap 0.514 Å (d3D=3.986, hops=4, token span=5)

## 14. qm9_scaffold:val:11603 — `CCOCCCOCC`

- model: `adversarial` / `nope` / `causal`; target `r2`
- atom→token mappings: 9 heavy atoms; longest ring-closure jumps: 
- 3D contact gap 0.252 Å (d3D=4.248, hops=4, token span=4)
- 3D contact gap 0.023 Å (d3D=4.477, hops=4, token span=4)

## 15. qm9_scaffold:val:10801 — `COCC#CC#CCO`

- model: `adversarial` / `nope` / `causal`; target `r2`
- atom→token mappings: 9 heavy atoms; longest ring-closure jumps: 
- 3D contact gap 0.158 Å (d3D=4.342, hops=4, token span=5)

## 16. qm9_scaffold:val:5887 — `CC#CC#CC#CC#N`

- model: `randomized` / `rope` / `mlm`; target `r2`
- atom→token mappings: 9 heavy atoms; longest ring-closure jumps: 

## 17. qm9_scaffold:val:11602 — `CCCOCCOCC`

- model: `adversarial` / `nope` / `causal`; target `r2`
- atom→token mappings: 9 heavy atoms; longest ring-closure jumps: 

## 18. qm9_scaffold:val:11596 — `CCCCOCCC=O`

- model: `adversarial` / `nope` / `causal`; target `r2`
- atom→token mappings: 9 heavy atoms; longest ring-closure jumps: 
- 3D contact gap 0.699 Å (d3D=3.801, hops=4, token span=5)
- 3D contact gap 0.208 Å (d3D=4.292, hops=4, token span=4)

## 19. qm9_scaffold:val:11598 — `COCCCOCC=O`

- model: `adversarial` / `nope` / `causal`; target `r2`
- atom→token mappings: 9 heavy atoms; longest ring-closure jumps: 
- 3D contact gap 1.135 Å (d3D=3.365, hops=4, token span=5)

## 20. qm9_scaffold:val:11599 — `O=CCCOCCCO`

- model: `adversarial` / `nope` / `causal`; target `r2`
- atom→token mappings: 9 heavy atoms; longest ring-closure jumps: 
- 3D contact gap 0.564 Å (d3D=3.936, hops=4, token span=5)
- 3D contact gap 0.240 Å (d3D=4.260, hops=4, token span=4)
- 3D contact gap 0.077 Å (d3D=4.423, hops=4, token span=4)

## 21. qm9_scaffold:val:11582 — `CCCCCCCC#N`

- model: `randomized` / `rope` / `mlm`; target `r2`
- atom→token mappings: 9 heavy atoms; longest ring-closure jumps: 
- 3D contact gap 0.524 Å (d3D=3.976, hops=4, token span=5)

## 22. qm9_scaffold:val:11312 — `CCCC#CCCCO`

- model: `adversarial` / `nope` / `causal`; target `r2`
- atom→token mappings: 9 heavy atoms; longest ring-closure jumps: 

## 23. qm9_scaffold:val:11313 — `COCC#CCCCO`

- model: `adversarial` / `nope` / `causal`; target `r2`
- atom→token mappings: 9 heavy atoms; longest ring-closure jumps: 
- 3D contact gap 0.151 Å (d3D=4.349, hops=4, token span=5)
- 3D contact gap 0.076 Å (d3D=4.424, hops=4, token span=4)

## 24. qm9_scaffold:val:11594 — `CCCCCCOC=O`

- model: `adversarial` / `nope` / `causal`; target `r2`
- atom→token mappings: 9 heavy atoms; longest ring-closure jumps: 
- 3D contact gap 0.802 Å (d3D=3.698, hops=4, token span=5)

## 25. qm9_scaffold:val:11485 — `CCC#CCCCCO`

- model: `adversarial` / `nope` / `causal`; target `r2`
- atom→token mappings: 9 heavy atoms; longest ring-closure jumps: 
- 3D contact gap 0.014 Å (d3D=4.486, hops=4, token span=4)
