# `tests/` - Verification & Frozen Scientific Invariants

## Structure
- `invariants/` - **PLANNED, not yet committed on this branch.** When added it will hold the frozen scientific invariants that the autoresearch evaluators execute programmatically. Workers and autoresearch loops must never edit, weaken, skip, or xfail any file in `tests/invariants/`. Until it is committed, `eval_track_a.py` uses its fallback unit tests and `eval_track_b.py` fails closed.
- `test_diagnose_failures.py` - Stage 2 failure-diagnosis pipeline: per-molecule schema, XGBoost matching, partial correlations, worst-case auditing, and figure hand-off.
- `test_download_datasets.py` - Offline dataset builder & zero-leakage split verification, target handling, 3D coordinate alignment, scaffold splits, and zero-leakage verification.
- `test_gpu_pack.py` - GPU-pack contract: trainer CLI, preflight checks, prediction artifacts, truncation guard, and shell/PowerShell driver parity.
- `test_measure.py` - Unit tests for `molwarp.measure` (12 metrics, bounds, single-atom/linear-chain exact MinLA, 3D Boltzmann contacts, W* axioms/parity).
- `test_models.py` - CPU smoke tests for `flops.py`, `MolWarpTransformer` (RoPE/ALiBi/NoPE x causal/MLM masks), `val_bp_atom`, attention probes, CNN-free Transformer probing, and the XGBoost classical floor.
- `test_molwarp_tokenizer.py` - Promoted `MolWarpTokenizer` contract: 100% InChIKey/canonical-SMILES bijection, closed 512-token vocab, determinism, atom-order invariance, throughput, and baseline W* reduction.
- `test_splits_and_plots.py` - Leakage-free split verification and matplotlib figure smoke tests.
- `test_stage1_2_pipeline.py` - End-to-end Stage 1-2 integration: dataset builder, baseline trainer, Stage 2 diagnosis, Stage 3 hand-off, figures, and script syntax.
- `test_stage3_metric_eval.py` - Stage 3 metric evaluator: AST/parameter/axiom gates, graph-cache construction, OOF scoring, and CLI output.
- `test_tokenizers.py` - Unit tests for `opensmiles.py`, `baselines.py`, and `candidate_tokenizer.py` (100% InChIKey + stereo bijection, 0% `[UNK]`, determinism, atom-order invariance).

## Run Full Suite
```bash
uv run pytest -q tests/
```

On Windows:
```powershell
.venv\Scripts\pytest.exe -q
```
