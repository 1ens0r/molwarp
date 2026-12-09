# `tests/` — Verification & Frozen Scientific Invariants

## Structure
- `invariants/` — **FROZEN SCIENTIFIC INVARIANTS.** Workers and autoresearch loops MUST NEVER edit, weaken, skip, or xfail any file in `tests/invariants/`. Executed programmatically by `autoresearch/eval_track_a.py` and `eval_track_b.py`.
- `test_measure.py` — Unit tests for `molwarp.measure` (12 metrics, bounds, single-atom/linear-chain exact MinLA, 3D Boltzmann contacts).
- `test_tokenizers.py` — Unit tests for `opensmiles.py`, `baselines.py`, and `candidate_tokenizer.py` (100% InChIKey + stereo bijection, 0% `[UNK]`, determinism, atom-order invariance).
- `test_models.py` — CPU smoke tests for `flops.py`, `MolWarpTransformer` (`RoPE`/`ALiBi`/`NoPE` × `Causal`/`MLM`), `val_bp_atom`, and XGBoost classical floor.
- `test_splits_and_plots.py` — Leakage-free split verification and matplotlib figure smoke tests.

## Run Full Suite
```bash
uv run pytest -q tests/
```
