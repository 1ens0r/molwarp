# `tests/` - Verification & Frozen Scientific Invariants

## Structure
- `invariants/` - Frozen scientific invariants executed by the autoresearch evaluators. This directory is **not committed on this branch yet**; when present, workers and autoresearch loops must never edit, weaken, skip, or xfail any file inside it. Until it is committed, `eval_track_a.py` uses its fallback unit tests and `eval_track_b.py` fails closed.
- `test_diagnose_failures.py` - Stage 2 failure-diagnosis pipeline: per-molecule schema, XGBoost matching, partial correlations, constant-input Spearman guarding, worst-case auditing, and figure hand-off.
- `test_download_datasets.py` - Offline dataset builder & zero-leakage split verification: target handling, `is_synthetic_targets` provenance, stereoisomer-preserving deduplication, InChIKey-connectivity split grouping (no connectivity block straddles splits), 3D coordinate alignment, scaffold splits, and SHA256 verification.
- `test_gpu_pack.py` - GPU-pack contract: trainer CLI, preflight checks, prediction artifacts, truncation guard, synthetic-target detection, deterministic `config_hash` in `.DONE.json` (resume mismatch detection), and shell/PowerShell driver parity.
- `test_measure.py` - Unit tests for `molwarp.measure` (12 metrics, bounds, single-atom/linear-chain exact MinLA, 3D Boltzmann contacts, W* axioms/parity).
- `test_models.py` - CPU smoke tests for `flops.py`, `MolWarpTransformer` (RoPE/ALiBi/NoPE x causal/MLM masks), `val_bp_atom`, attention probes, CNN-free Transformer probing, and the XGBoost classical floor.
- `test_molwarp_tokenizer.py` - Promoted `MolWarpTokenizer` contract: 100% InChIKey/canonical-SMILES bijection, closed 512-token vocab, determinism, atom-order invariance, throughput, and baseline W* reduction.
- `test_splits_and_plots.py` - Leakage-free split verification and matplotlib figure smoke tests.
- `test_stage1_2_pipeline.py` - End-to-end Stage 1-2 integration: dataset builder, baseline trainer, Stage 2 diagnosis, Stage 3 hand-off, figures, connectivity-block leakage checks, and script syntax.
- `test_stage3_metric_eval.py` - Stage 3 metric evaluator: AST/parameter/axiom gates, graph-cache construction, OOF scoring, and CLI output.
- `test_tokenizers.py` - Unit tests for `opensmiles.py`, `baselines.py`, and `candidate_tokenizer.py` (100% InChIKey + stereo bijection, 0% `[UNK]`, determinism, atom-order invariance).

## Continuous Integration
`.github/workflows/ci.yml` runs two jobs:

- `python-tests` on `ubuntu-latest`: `uv sync`, `uv run pytest -q`, then `git diff --check`.
- `lean4-verify`: installs `elan` with the pinned `formal/lean-toolchain` (`leanprover/lean4:v4.36.0`), checks `formal/MolWarpMetric.lean`, and audits all 11 headline theorems via `#print axioms` for zero `sorryAx` / zero custom axioms.

## Run Full Suite
```bash
uv sync
uv run pytest -q tests/
```

Focused Stage 1-2 regression gate:
```bash
uv run pytest -q tests/test_download_datasets.py tests/test_gpu_pack.py \
  tests/test_diagnose_failures.py tests/test_stage1_2_pipeline.py
```

On Windows:
```powershell
.venv\Scripts\pytest.exe -q
```
