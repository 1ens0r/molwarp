# Autoresearch Program — Stage 3 Metric Discovery

## Mission
Discover an interpretable, cheap molecular linearization distortion metric
`W(graph_data)` that predicts downstream Transformer error *causally* and
*out-of-fold*, beating every legacy Stage 2 sub-metric and the legacy composite
under a strict scaffold-disjoint and leave-one-tokenizer-out protocol.

## Scope & Immutability Contract
- **Single Mutable Target:** `autoresearch/candidate_metric.py`
  - Must export `METRIC_NAME: str`, `FAMILY: str`,
    `PARAMS: dict[str, float]`, and `compute_w(graph_data: dict) -> float`.
  - `compute_w` is a pure numpy/python function of the precomputed
    `graph_data` dictionary. It must never read files, train models, or touch
    the network.
- **Immutable Evaluator:** `autoresearch/eval_stage3_metric.py` (NEVER edit).
- **Immutable Invariants:** `tests/invariants/` (NEVER edit, weaken, skip, or
  xfail).
- **Locked Test Data:** `data/locked_test/` and any path matching `test` /
  `locked_test` are never read. The evaluator fails closed on such paths.

## Optimization Objective (`higher_is_better`)
```
val_metric = (1/3) * 0.5*(scaffold_cv_abs_rho + scaffold_cv_exc_rho)
           + (1/3) * 0.5*(loto_cv_abs_rho     + loto_cv_exc_rho)
           + (1/3) * 0.5*(within_mol_abs_rho  + within_mol_exc_rho)
```
Each sub-score is an out-of-fold partial Spearman `rho` between the candidate
metric and the target error (`abs_error_z`, `excess_transformer_error_z`) after
residualizing on `[1, seq_len, fertility, n_heavy_atoms]`.

- **Scaffold CV:** 5 deterministic folds grouped by Bemis-Murcko scaffold, with
  zero scaffold overlap between train and validation folds.
- **Leave-One-Tokenizer-Out (LOTO):** residualizer fit on three tokenizers,
  evaluated on the held-out tokenizer (`canonical`, `rcm`, `randomized`,
  `adversarial`).
- **Within-Molecule Causal:** demean `W`, error and controls across the four
  tokenizers per molecule, then score held-out scaffold folds.
- **Equal dataset weighting:** `abs_error_z` averages the `qm9_c7h10o2` and
  `qm9_scaffold` sub-scores equally; `excess_transformer_error_z` uses
  `qm9_c7h10o2` (the only dataset with a matched XGBoost baseline).

The candidate must strictly dominate `legacy_composite` and every legacy
sub-metric (`norm_edge_span`, `norm_bandwidth`, `ring_closure_stretch`,
`ring_closure_jump_mean`, `ring_closure_jump_max`, `spearman_2d`,
`boltzmann_3d_distortion`, `norm_cutwidth`) on the exact same `val_metric`.

## Hard Gates (Automatic DISCARD if ANY fail)
1. **`invariants_pass: true`**, requiring all of:
   - **AST whitelist:** no imports of `sklearn`, `xgboost`, `lightgbm`,
     `catboost`, `torch`, `scipy.optimize`, `pickle`, `pandas`, `pyarrow`,
     `urllib`, `requests`; no `open(...)` / `Path(...)` / data-reading shortcuts.
   - **Parameter budget:** `PARAMS` is a dict with `len(PARAMS) <= 4` and all
     finite float values.
   - **Axioms:** `0 <= W <= 1` on synthetic + all 20,000 real entries; `W == 0`
     on `C` and `C.C`; atom-permutation invariance (`< 1e-10`); edge-stretch
     monotonicity (non-decreasing, strictly increasing on at least one case).
   - **Throughput:** mean `compute_w` runtime `< 1.0 ms/mol` over 1,000 real
     cached entries.
2. **Single-File Scope:** `git diff --name-only HEAD~1..HEAD` touches ONLY
   `autoresearch/candidate_metric.py`.

## Simplicity Criterion
- Equal `val_metric` (within noise) with shorter/faster/cleaner code → **KEEP**.
- Marginal gain (`< 0.2%`) from brittle molecule-specific special cases or
  unreadable complexity → **DISCARD**.
- Never increase `PARAM_COUNT` past 4 or add black-box models.

## Execution Protocol & Budget
- **Default Cap:** `MAX_ITERS=12` per direct batch (or `20` per parallel
  `herdr-core` (`hc`) DeepSeek worker batch).
- **Quiet Evaluation:** ALWAYS redirect evaluator output:
  ```bash
  timeout 120 python autoresearch/eval_stage3_metric.py \
      > autoresearch/run.log 2>&1
  grep -E "^(val_metric|baseline_metric|delta_pct|invariants_pass|flops_or_ms_per_mol|scaffold_cv_abs_rho|scaffold_cv_exc_rho|loto_cv_abs_rho|loto_cv_exc_rho|within_mol_abs_rho|within_mol_exc_rho|param_count|beats_legacy_composite|beats_all_legacy|runtime_sec):" autoresearch/run.log
  ```
- **Cache:** built once at `autoresearch/artifacts/stage3_graph_cache.pkl`
  (fallback read-only shared cache at
  `/home/raghav/molwarp/autoresearch/artifacts/stage3_graph_cache.pkl`). A warm
  evaluation must finish in `< 10 s`.
- **Ledger:** log every iteration to the untracked
  `autoresearch/results_<tag>.tsv`.
- **Revert Rule:** Any non-improving, failed-invariant, crashed, or timed-out
  iteration MUST be logged and immediately reverted via
  `git reset --hard HEAD~1`.
