# Phase 2 Mathematical Autopsy of W*

Generated: 2026-12-10T22:15:29+0530

## Counterexamples

| case | W* | auxiliary |
| --- | ---: | --- |
| A(i) collapse | 0.000000 | token bandwidth 0.0 |
| A(ii) hidden ring | 0.224016 | alpha_3D 0.827, atomic bandwidth 11.0, consecutive W* 0.430 |
| A(iii) unit rescaling | 0.349295 -> 0.403746 | dW 0.054451 |
| A(iii) 3D fallback | 0.349295 -> 0.000000 | drop -0.349295 |
| B(i) syntax inflation | 0.000000 -> 0.739138 | bandwidth 1.0, cutwidth 1 |
| B(ii) compression | 0.649966 -> 0.000000 | fertility 1.667 -> 0.667 |

## Sensitivity sweep

- grid size: 80 parameter combinations
- Kendall tau across tokenizer rankings: min 0.8462, median 0.9487, mean 0.9473

## Term dominance (mean over panel)

| tokenizer | W* | alpha_3D | N ring 2D | N non-ring 2D | N 3D |
| --- | ---: | ---: | ---: | ---: | ---: |
| adversarial | 0.399933 | 0.662 | 0.148 | 0.022 | 0.830 |
| canonical | 0.400012 | 0.662 | 0.148 | 0.022 | 0.829 |
| molwarp | 0.241617 | 0.662 | 0.175 | 0.000 | 0.825 |
| rcm | 0.404517 | 0.662 | 0.156 | 0.023 | 0.821 |
