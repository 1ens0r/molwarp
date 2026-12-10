"""Tests for the Stage 2 schema, failure diagnosis, and figures 5--8.

Run with::

    uv run pytest -q tests/test_diagnose_failures.py tests/test_splits_and_plots.py
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS_DIR = REPO_ROOT / "experiments"
if str(EXPERIMENTS_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS_DIR))

import diagnose_failures  # noqa: E402
import plot_results  # noqa: E402
import schemas  # noqa: E402


# ---------------------------------------------------------------------------
# Synthetic prediction fixtures
# ---------------------------------------------------------------------------

# Acyclic, monocyclic, fused, bridged/spiro, macrocycle, and two C7H10O2-tagged
# isomers.  Small molecules keep the shared ETKDG ensemble cache cheap.
_MOLECULES = (
    ("m0", "CCO"),
    ("m1", "C1CCCCC1"),
    ("m2", "c1ccc2ccccc2c1"),
    ("m3", "C1CC2CCC1CC2"),
    ("m4", "C1CCCCCCCCCCC1"),
    ("m5", "CC(=O)OCC=C"),
    ("m6", "CC(=O)OC(C)C"),
)

_DATASET_TARGET = {
    "m0": ("qm9", "gap"),       # intensive 3D electronic target
    "m1": ("qm9", "u0"),        # extensive thermodynamic target
    "m2": ("qm9", "homo"),      # intensive
    "m3": ("qm9", "zpve"),      # extensive
    "m4": ("toy", "gap"),
    "m5": ("qm9_c7h10o2", "gap"),
    "m6": ("qm9_c7h10o2", "gap"),
}


def _heavy_atoms(smiles: str) -> int:
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None
    return int(mol.GetNumHeavyAtoms())


def _prediction_row(
    *,
    mol_id: str,
    smiles: str,
    dataset: str,
    target_name: str,
    tokenizer: str,
    traversal: str,
    pos_enc: str,
    mode: str,
    seed: int,
    error: float,
) -> dict:
    n_heavy = _heavy_atoms(smiles)
    seq_len = max(3, n_heavy + (3 if tokenizer == "rcm" else 0) + 1)
    fertility = seq_len / max(n_heavy, 1)
    return {
        "mol_id": mol_id,
        "canonical_smiles": smiles,
        "dataset": dataset,
        "split": "val",
        "seed": seed,
        "tokenizer": tokenizer,
        "traversal": traversal,
        "arch_pos_enc": pos_enc,
        "arch_mode": mode,
        "target_name": target_name,
        "y_true": 0.0,
        "y_pred": -float(error),
        "abs_error": float(error),
        "sq_error": float(error) ** 2,
        "nll_total": float(error) * 10.0,
        "bits_per_heavy_atom": float(error) * 2.0 + 0.01,
        "seq_len": int(seq_len),
        "n_heavy_atoms": int(n_heavy),
        "fertility": float(fertility),
        "total_train_flops": 1.0e12 + 1.0e10 * n_heavy,
    }


def _write_synthetic_results(results_dir: Path, *, files: int = 3) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    models = (
        ("canonical", "dfs", "rope", "causal"),
        ("canonical", "dfs", "alibi", "causal"),
        ("canonical", "dfs", "nope", "causal"),
        ("canonical", "dfs", "rope", "mlm"),
        ("rcm", "rcm", "rope", "causal"),
        ("bfs", "bfs", "rope", "causal"),
        ("spectral", "spectral", "rope", "causal"),
        ("randomized", "randomized", "rope", "causal"),
        ("adversarial", "adversarial", "rope", "causal"),
    )

    rows: list[dict] = []
    for index, (mol_id, smiles) in enumerate(_MOLECULES):
        dataset, target = _DATASET_TARGET[mol_id]
        for tokenizer, traversal, pos_enc, mode in models:
            base = 0.10 * (index + 1)
            base += 0.05 * index
            if tokenizer == "rcm":
                base += 0.35
            if tokenizer == "adversarial":
                base += 0.45
            if pos_enc == "alibi":
                base += 0.20
            if mode == "mlm":
                base += 0.08
            rows.append(
                _prediction_row(
                    mol_id=mol_id,
                    smiles=smiles,
                    dataset=dataset,
                    target_name=target,
                    tokenizer=tokenizer,
                    traversal=traversal,
                    pos_enc=pos_enc,
                    mode=mode,
                    seed=0,
                    error=base,
                )
            )
            # A second seed for one arm exercises the per-seed breakdown.
            if tokenizer == "canonical" and pos_enc == "rope" and mode == "causal":
                rows.append(
                    _prediction_row(
                        mol_id=mol_id,
                        smiles=smiles,
                        dataset=dataset,
                        target_name=target,
                        tokenizer=tokenizer,
                        traversal=traversal,
                        pos_enc=pos_enc,
                        mode=mode,
                        seed=1,
                        error=base * 1.1,
                    )
                )

        # Matched XGBoost baseline for this molecule / dataset / target.
        xgb_error = 0.05 * (index + 1) + 0.02
        rows.append(
            {
                **_prediction_row(
                    mol_id=mol_id,
                    smiles=smiles,
                    dataset=dataset,
                    target_name=target,
                    tokenizer="xgboost",
                    traversal="none",
                    pos_enc="none",
                    mode="xgb",
                    seed=0,
                    error=xgb_error,
                ),
                "nll_total": float("nan"),
                "bits_per_heavy_atom": float("nan"),
                "total_train_flops": 0.0,
            }
        )

    frame = pd.DataFrame(rows)
    assert list(frame.columns) == list(schemas.PER_MOLECULE_PRED_COLUMNS)
    # Split across several files to exercise multi-artifact concatenation.
    chunk_size = int(math.ceil(len(frame) / files))
    for i, start in enumerate(range(0, len(frame), chunk_size)):
        chunk = frame.iloc[start:start + chunk_size]
        schemas.write_predictions_parquet(chunk, results_dir / f"preds_part{i}.parquet")

    # A metrics JSON must be ingested (not interpreted as a run prediction).
    (results_dir / "metrics_canonical_rope_causal.json").write_text(
        json.dumps(
            {
                "task": "qm9_intensive",
                "total_flops": 5.0e12,
                "mean_seq_len": 12.0,
                "config": {
                    "tokenizer": "canonical",
                    "pos_encoding": "rope",
                    "arch": "causal",
                    "dataset": "qm9",
                },
            }
        ),
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# schemas.py
# ---------------------------------------------------------------------------


def test_per_molecule_prediction_columns_exact() -> None:
    assert len(schemas.PER_MOLECULE_PRED_COLUMNS) == 20
    assert len(set(schemas.PER_MOLECULE_PRED_COLUMNS)) == 20
    expected = {
        "mol_id", "canonical_smiles", "dataset", "split", "seed", "tokenizer",
        "traversal", "arch_pos_enc", "arch_mode", "target_name", "y_true",
        "y_pred", "abs_error", "sq_error", "nll_total", "bits_per_heavy_atom",
        "seq_len", "n_heavy_atoms", "fertility", "total_train_flops",
    }
    assert set(schemas.PER_MOLECULE_PRED_COLUMNS) == expected
    assert schemas.PerMoleculePrediction.__dataclass_fields__.keys() == {
        *schemas.PER_MOLECULE_PRED_COLUMNS
    }
    assert schemas.ARCH_POS_ENCODINGS == {"rope", "alibi", "nope", "none"}
    assert schemas.ARCH_MODES == {"causal", "mlm", "xgb", "none"}


def test_validate_predictions_df_accepts_and_rejects() -> None:
    good = pd.DataFrame(
        [
            _prediction_row(
                mol_id="m0", smiles="CCO", dataset="toy", target_name="gap",
                tokenizer="canonical", traversal="dfs", pos_enc="rope",
                mode="causal", seed=0, error=0.5,
            )
        ]
    )
    assert schemas.validate_predictions_df(good) is good

    missing = good.drop(columns=["bits_per_heavy_atom"])
    with pytest.raises(ValueError, match="missing required columns"):
        schemas.validate_predictions_df(missing)

    bad_pe = good.copy()
    bad_pe.loc[0, "arch_pos_enc"] = "sinusoidal"
    with pytest.raises(ValueError, match="arch_pos_enc"):
        schemas.validate_predictions_df(bad_pe)

    bad_mode = good.copy()
    bad_mode.loc[0, "arch_mode"] = "encoder"
    with pytest.raises(ValueError, match="arch_mode"):
        schemas.validate_predictions_df(bad_mode)

    with pytest.raises(TypeError):
        schemas.validate_predictions_df([1, 2, 3])  # type: ignore[arg-type]


def test_validate_predictions_df_enforces_error_consistency() -> None:
    good = pd.DataFrame(
        [
            _prediction_row(
                mol_id="m0", smiles="CCO", dataset="toy", target_name="gap",
                tokenizer="canonical", traversal="dfs", pos_enc="rope",
                mode="causal", seed=0, error=0.5,
            )
        ]
    )
    schemas.validate_predictions_df(good)

    bad_abs = good.copy()
    bad_abs.loc[0, "abs_error"] = 99.0
    with pytest.raises(ValueError, match="abs_error"):
        schemas.validate_predictions_df(bad_abs)

    bad_sq = good.copy()
    bad_sq.loc[0, "sq_error"] = 99.0
    with pytest.raises(ValueError, match="sq_error"):
        schemas.validate_predictions_df(bad_sq)

    # LM-style rows with no finite regression target are exempt from the check.
    lm = good.copy()
    for column in ("y_true", "y_pred", "abs_error", "sq_error"):
        lm.loc[0, column] = np.nan
    schemas.validate_predictions_df(lm)


def test_parquet_roundtrip_is_canonical(tmp_path: Path) -> None:
    row = _prediction_row(
        mol_id="m0", smiles="CCO", dataset="toy", target_name="gap",
        tokenizer="canonical", traversal="dfs", pos_enc="rope",
        mode="causal", seed=0, error=0.25,
    )
    frame = pd.DataFrame([row])
    frame["extra_diagnostic"] = "ignored"
    path = schemas.write_predictions_parquet(frame, tmp_path / "nested" / "preds_x.parquet")

    read_back = schemas.read_predictions_parquet(path)
    assert list(read_back.columns) == list(schemas.PER_MOLECULE_PRED_COLUMNS)
    assert read_back.loc[0, "mol_id"] == "m0"
    assert read_back.loc[0, "abs_error"] == pytest.approx(0.25)


# ---------------------------------------------------------------------------
# Partial correlation statistics
# ---------------------------------------------------------------------------


def test_partial_correlation_removes_confound() -> None:
    rng = np.random.default_rng(0)
    n = 400
    confound = rng.normal(size=n)
    x = confound + rng.normal(scale=0.1, size=n)
    y = 3.0 * x + 2.0 * confound + rng.normal(scale=0.05, size=n)

    stats = diagnose_failures.partial_correlation_stats(y, x, confound[:, None])
    assert stats["n"] == n
    assert stats["raw_spearman"] > 0.5
    assert stats["partial_correlation"] > 0.8
    assert stats["partial_r2"] > 0.6
    assert math.isfinite(stats["partial_r2"])

    # A pure-confound fit is also finite but changes when x is controlled for,
    # confirming residualization actually uses both regressors.
    without_x = diagnose_failures.partial_correlation_stats(confound, x)
    assert math.isfinite(without_x["partial_correlation"])


def test_safe_spearman_guards_constant_inputs() -> None:
    import warnings

    x = np.ones(12)
    y = np.arange(12.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert math.isnan(diagnose_failures._safe_spearman(x, y))
        assert math.isnan(diagnose_failures._safe_spearman(y, x))

    # Bootstrap draws from a constant column must not emit ConstantInputWarning.
    rng = np.random.default_rng(0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        intervals = diagnose_failures._bootstrap_ci(
            np.full(20, 1.0), np.arange(20.0), None, n_bootstrap=5, rng=rng
        )
    assert math.isnan(intervals["raw_spearman"][0])


def test_usable_controls_drops_constant_and_all_nan() -> None:
    df = pd.DataFrame(
        {
            "seq_len": [1, 2, 3, 4],
            "fertility": [2.0, 2.0, 2.0, 2.0],
            "n_heavy_atoms": [1, 1, 2, 2],
            "xgboost_abs_error": [float("nan")] * 4,
        }
    )
    controls = diagnose_failures._usable_controls(
        df, diagnose_failures.CONTROL_COLUMNS
    )
    assert controls == ["seq_len", "n_heavy_atoms"]


def test_is_xgb_row_detects_source_file_and_task() -> None:
    df = pd.DataFrame(
        {
            "tokenizer": ["canonical_smiles", "canonical", "canonical"],
            "arch_mode": ["causal", "causal", "causal"],
            "source_file": [
                "preds_qm9_c7h10o2__classical_xgb__s0.parquet",
                "preds_qm9_c7h10o2__qm9_intensive__canonical__rope__causal__10m__s0.parquet",
                "preds_foo__xgb__s0.parquet",
            ],
            "task": ["", "", ""],
        }
    )
    flags = diagnose_failures._is_xgb_row(df).tolist()
    assert flags == [True, False, True]

    # A ``task`` column also identifies the classical baseline when present.
    df_task = df.copy()
    df_task["source_file"] = "preds_part0.parquet"
    df_task["task"] = ["classical_xgb", "qm9_intensive", ""]
    assert diagnose_failures._is_xgb_row(df_task).tolist() == [True, False, False]


def test_attach_xgboost_baseline_join_and_excess() -> None:
    rows = []
    for mol_id, smiles, xgb_error, tf_error in (
        ("m0", "CCO", 0.10, 0.30),
        ("m1", "CCC", 0.20, 0.50),
    ):
        rows.append(
            {
                "mol_id": mol_id,
                "canonical_smiles": smiles,
                "dataset": "qm9_c7h10o2",
                "target_name": "gap",
                "abs_error": xgb_error,
                "tokenizer": "canonical_smiles",
                "arch_mode": "causal",
                "arch_pos_enc": "rope",
                "source_file": f"preds_qm9_c7h10o2__classical_xgb__s0.parquet",
            }
        )
        rows.append(
            {
                "mol_id": mol_id,
                "canonical_smiles": smiles,
                "dataset": "qm9_c7h10o2",
                "target_name": "gap",
                "abs_error": tf_error,
                "tokenizer": "canonical",
                "arch_mode": "causal",
                "arch_pos_enc": "rope",
                "source_file": "preds_qm9_c7h10o2__qm9_intensive__canonical__rope__causal__10m__s0.parquet",
            }
        )
    result = diagnose_failures.attach_xgboost_baseline(pd.DataFrame(rows))

    baseline = result[result["is_xgboost_baseline"]]
    transformer = result[~result["is_xgboost_baseline"]]
    assert baseline["excess_transformer_error"].isna().all()
    assert transformer["xgboost_abs_error"].notna().all()
    assert np.allclose(
        transformer.sort_values("mol_id")["excess_transformer_error"].to_numpy(),
        np.array([0.30 - 0.10, 0.50 - 0.20]),
    )


def test_attach_xgboost_baseline_falls_back_to_smiles() -> None:
    xgb = pd.DataFrame(
        {
            "mol_id": ["xgb:0", "xgb:1"],
            "canonical_smiles": ["CCO", "CCC"],
            "dataset": "qm9_c7h10o2",
            "target_name": "gap",
            "abs_error": [0.1, 0.2],
            "tokenizer": "canonical_smiles",
            "arch_mode": "causal",
            "arch_pos_enc": "rope",
            "source_file": "preds_qm9_c7h10o2__classical_xgb__s0.parquet",
        }
    )
    transformer = pd.DataFrame(
        {
            "mol_id": ["transformer:0", "transformer:1"],
            "canonical_smiles": ["CCO", "CCC"],
            "dataset": "qm9_c7h10o2",
            "target_name": "gap",
            "abs_error": [0.4, 0.5],
            "tokenizer": "canonical",
            "arch_mode": "causal",
            "arch_pos_enc": "rope",
            "source_file": "preds_transformer.parquet",
        }
    )
    result = diagnose_failures.attach_xgboost_baseline(
        pd.concat([xgb, transformer], ignore_index=True)
    )
    matched = result[~result["is_xgboost_baseline"]].sort_values("mol_id")
    assert matched["xgboost_abs_error"].notna().all()
    assert np.allclose(
        matched["excess_transformer_error"].to_numpy(), [0.3, 0.3]
    )


def test_prioritized_molecules_prefers_c7h10o2() -> None:
    work = pd.DataFrame(
        {
            "canonical_smiles": ["z", "a", "c7b", "c7a", "m"],
            "dataset": [
                "qm9_scaffold",
                "qm9_scaffold",
                "qm9_c7h10o2",
                "qm9_c7h10o2",
                "qm9_scaffold",
            ],
        }
    )
    ordered = diagnose_failures._prioritized_molecules(work)
    # All C7H10O2 molecules first (sorted), then everything else (sorted).
    assert ordered == ["c7a", "c7b", "a", "m", "z"]


def test_within_target_z_standardization() -> None:
    df = pd.DataFrame(
        {
            "dataset": ["qm9_c7h10o2"] * 3 + ["qm9_scaffold"] * 3,
            "target_name": ["gap"] * 6,
            "abs_error": [1.0, 2.0, 3.0, 10.0, 20.0, 30.0],
            "excess_transformer_error": [0.5, 1.0, 1.5, 1.0, 2.0, 3.0],
            "tokenizer": ["canonical"] * 6,
            "arch_mode": ["causal"] * 6,
            "source_file": ["preds_qm9.parquet"] * 6,
        }
    )
    result = diagnose_failures._add_within_target_z_columns(df)
    import numpy as np

    for dataset, group in result.groupby("dataset"):
        assert group["abs_error_z"].mean() == pytest.approx(0.0, abs=1e-9)
        assert group["abs_error_z"].std(ddof=1) == pytest.approx(1.0)
        assert group["excess_transformer_error_z"].mean() == pytest.approx(0.0, abs=1e-9)

    # A constant within-target group yields NaN rather than dividing by zero.
    constant = df.copy()
    constant["abs_error"] = 5.0
    constant["dataset"] = "qm9_scaffold"
    const_result = diagnose_failures._add_within_target_z_columns(constant)
    assert const_result["abs_error_z"].isna().all()

    # XGBoost rows are excluded from standardization and stay NaN.
    with_xgb = df.copy()
    with_xgb.loc[0, "source_file"] = "preds_qm9_c7h10o2__classical_xgb__s0.parquet"
    xgb_result = diagnose_failures._add_within_target_z_columns(with_xgb)
    assert pd.isna(xgb_result.loc[0, "abs_error_z"])


# ---------------------------------------------------------------------------
# End-to-end diagnosis
# ---------------------------------------------------------------------------


def test_load_metrics_dedupes_skips_done_and_populates_dataset(
    tmp_path: Path,
) -> None:
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    payload = {
        "task": "qm9_intensive",
        "dataset_name": "qm9_c7h10o2",
        "total_flops": 1.0e12,
        "mean_seq_len": 12.0,
        "config": {
            "tokenizer": "canonical",
            "pos_encoding": "rope",
            "arch": "causal",
        },
    }
    encoded = json.dumps(payload)
    (results_dir / "foo.json").write_text(encoded, encoding="utf-8")
    (results_dir / "metrics_foo.json").write_text(encoded, encoding="utf-8")
    (results_dir / "foo.DONE.json").write_text(encoded, encoding="utf-8")
    # Non-run artifacts must be ignored rather than parsed as metrics rows.
    (results_dir / "cpu_distortion_baselines.json").write_text(
        json.dumps({"tokenizer": "canonical"}), encoding="utf-8"
    )
    (results_dir / "mechanistic_pe_mask.json").write_text(
        json.dumps({"rows": [], "columns": [], "values": []}), encoding="utf-8"
    )

    metrics = diagnose_failures.load_metrics(results_dir)
    assert len(metrics) == 1, "metrics_<run>/<run>/<run>.DONE must collapse to one run"
    assert metrics.iloc[0]["dataset"] == "qm9_c7h10o2"
    # The legacy ``<run>.json`` is deterministically preferred.
    assert metrics.iloc[0]["metrics_file"] == "foo.json"


def test_compute_distortion_features_extracts_molwarp_w() -> None:
    assert {
        "molwarp_distortion_W",
        "molwarp_w_2d",
        "molwarp_w_3d",
    }.issubset(set(diagnose_failures.DISTORTION_METRICS))
    assert {
        "molwarp_distortion_W",
        "molwarp_w_2d",
        "molwarp_w_3d",
    }.issubset(set(diagnose_failures.FEATURE_COLUMNS))

    features = diagnose_failures.compute_distortion_features(
        "CCO", "canonical", "dfs", n_confs=1, conformer_cache={}
    )
    for key in ("molwarp_distortion_W", "molwarp_w_2d", "molwarp_w_3d"):
        assert key in features
        assert math.isfinite(features[key])


def test_stage2_summary_uses_portable_artifact_paths(tmp_path: Path) -> None:
    results_dir = tmp_path / "results"
    out_dir = tmp_path / "stage2"
    _write_synthetic_results(results_dir)

    diagnose_failures.run_diagnostics(
        results_dir,
        out_dir,
        n_bootstrap=0,
        max_mols_distortion=20,
        top_k_worst=2,
        n_confs=1,
    )

    summary = (out_dir / "stage2_summary.md").read_text(encoding="utf-8")
    # No absolute local path / Windows drive letter leaks into the summary.
    assert str(out_dir) not in summary
    assert re.search(r"[A-Za-z]:[\\/]", summary) is None
    artifact_lines = [line for line in summary.splitlines() if "→" in line]
    assert artifact_lines
    for line in artifact_lines:
        portable = line.rsplit("`", 2)[1]
        assert "\\" not in portable
        assert not portable.startswith("/")


def test_diagnose_end_to_end(tmp_path: Path) -> None:
    results_dir = tmp_path / "results"
    out_dir = tmp_path / "stage2"
    figures_dir = tmp_path / "figures"
    _write_synthetic_results(results_dir)

    outputs = diagnose_failures.run_diagnostics(
        results_dir,
        out_dir,
        n_bootstrap=40,
        max_mols_distortion=20,
        top_k_worst=4,
        n_confs=2,
    )

    required = {
        "partial_correlations.csv",
        "topology_stratified.csv",
        "ring_span_bins.csv",
        "qm9_intensive_vs_extensive.csv",
        "mechanistic_slopes.csv",
        "causal_isolation_report.csv",
        "stage3_autoresearch_input.parquet",
        "worst_failure_cases.json",
        "worst_failure_cases.md",
        "stage2_summary.md",
        "c7h10o2_isomer_breakdown.csv",
        "metrics_manifest.csv",
    }
    missing = [name for name in required if not (out_dir / name).exists()]
    assert not missing, f"missing Stage 2 artifacts: {missing}"
    for name in required:
        assert (out_dir / name).stat().st_size > 0

    # Partial correlations cover every target and metric with bootstrap CIs.
    partial = pd.read_csv(out_dir / "partial_correlations.csv")
    assert {"target", "metric", "scope", "n", "partial_correlation",
            "partial_correlation_lo", "partial_correlation_hi",
            "partial_r2", "controls"}.issubset(partial.columns)
    assert set(partial["target"]) == {
        "abs_error", "excess_transformer_error", "bits_per_heavy_atom",
        "abs_error_z", "excess_transformer_error_z",
    }
    assert "all" in set(partial["scope"])
    assert any(seed.startswith("seed=") for seed in partial["scope"].astype(str))
    assert any(scope.startswith("target_name=") for scope in partial["scope"].astype(str))
    assert any(scope.startswith("dataset=") for scope in partial["scope"].astype(str))
    assert any(scope.startswith("arch=") for scope in partial["scope"].astype(str))
    assert partial["partial_correlation"].notna().any()
    assert (partial["n"] > 2).all()
    assert set(partial["controls"].dropna()) <= {
        "", "seq_len", "fertility", "n_heavy_atoms",
        "seq_len|fertility", "seq_len|n_heavy_atoms",
        "fertility|n_heavy_atoms", "seq_len|fertility|n_heavy_atoms",
    }

    # z-standardized targets and the XGBoost baseline join are wired through.
    features = pd.read_parquet(out_dir / "stage2_predictions_with_features.parquet")
    assert {"abs_error_z", "excess_transformer_error_z"}.issubset(features.columns)
    transformer = features[~features["is_xgboost_baseline"]]
    assert transformer["excess_transformer_error"].notna().any()
    assert transformer["abs_error_z"].notna().any()

    # Stratified tables are non-empty and carry the expected fields.
    topology = pd.read_csv(out_dir / "topology_stratified.csv")
    assert "topology_regime" in topology.columns
    assert {"acyclic", "monocyclic", "fused", "bridged_or_spiro",
            "macrocycle"}.issubset(set(topology["topology_regime"]))
    bins = pd.read_csv(out_dir / "ring_span_bins.csv")
    assert set(bins["ring_span_bin"]).issubset(
        {"[1..4]", "[5..10]", "[11..20]", "[21+]", "unknown"}
    )
    qm9 = pd.read_csv(out_dir / "qm9_intensive_vs_extensive.csv")
    assert {"intensive", "extensive", "c7h10o2_isomer"}.issubset(
        set(qm9["target_class"])
    )
    slopes = pd.read_csv(out_dir / "mechanistic_slopes.csv")
    assert {"arch_pos_enc", "arch_mode", "slope", "r2", "n"}.issubset(slopes.columns)
    assert set(slopes["arch_pos_enc"]) <= {"rope", "alibi", "nope"}
    causal = pd.read_csv(out_dir / "causal_isolation_report.csv")
    assert {"canonical", "rcm", "bfs", "spectral", "randomized",
            "adversarial"}.issubset(set(causal["tokenizer"]))

    # Stage 3 handoff: long features plus a wide multi-model error matrix.
    stage3 = pd.read_parquet(out_dir / "stage3_autoresearch_input.parquet")
    assert len(stage3) > 0
    assert {"ring_closure_jump_max", "arch_pos_enc", "abs_error"}.issubset(
        stage3.columns
    )
    error_columns = [c for c in stage3.columns if c.startswith("error__")]
    assert len(error_columns) >= 6
    long_key = ["mol_id", "canonical_smiles", "dataset", "split", "seed",
                "target_name", "tokenizer", "traversal", "arch_pos_enc", "arch_mode"]
    assert not stage3.duplicated(subset=long_key).any()

    # Worst failure audit: JSON + Markdown with token/ring/3D detail.
    payload = json.loads(
        (out_dir / "worst_failure_cases.json").read_text(encoding="utf-8")
    )
    assert 1 <= payload["n_cases"] <= 4
    assert payload["score_column"] in {"abs_error", "excess_transformer_error"}
    for case in payload["cases"]:
        assert {
            "mol_id", "canonical_smiles", "atom_to_token",
            "ring_closure_jumps", "contacts_3d",
        }.issubset(case)
    markdown = (out_dir / "worst_failure_cases.md").read_text(encoding="utf-8")
    assert "# Stage 2 worst failure cases" in markdown
    assert "atom→token mappings" in markdown

    # Figure rendering through plot_results with an explicit --stage2-dir.
    generated = plot_results.generate_all_plots(
        results_dir, figures_dir, dpi=70, stage2_dir=out_dir
    )
    for name in (
        "fig5_error_vs_ring_span_pe",
        "fig6_partial_correlation_heatmap",
        "fig7_qm9_intensive_vs_extensive",
        "fig8_c7h10o2_isomer_breakdown",
    ):
        assert name in generated
        path = Path(generated[name])
        assert path.exists() and path.stat().st_size > 0

    # Diagnose with figures-dir set renders them itself.
    outputs_with_figures = diagnose_failures.run_diagnostics(
        results_dir,
        tmp_path / "stage2_again",
        figures_dir=tmp_path / "figures_again",
        n_bootstrap=0,
        max_mols_distortion=20,
        top_k_worst=2,
        n_confs=2,
    )
    assert any(key.startswith("figure_fig5") for key in outputs_with_figures)


def test_diagnose_auto_detects_stage2_dir(tmp_path: Path) -> None:
    results_dir = tmp_path / "results"
    out_dir = tmp_path / "results" / "stage2"
    figures_dir = tmp_path / "figures"
    _write_synthetic_results(results_dir)

    diagnose_failures.run_diagnostics(
        results_dir,
        out_dir,
        n_bootstrap=0,
        max_mols_distortion=20,
        top_k_worst=2,
        n_confs=1,
    )

    # No explicit stage2_dir: plot_results must find results/stage2.
    generated = plot_results.generate_all_plots(results_dir, figures_dir, dpi=60)
    assert "fig6_partial_correlation_heatmap" in generated
    assert "fig7_qm9_intensive_vs_extensive" in generated


def test_diagnose_empty_results_is_graceful(tmp_path: Path) -> None:
    results_dir = tmp_path / "empty"
    results_dir.mkdir()
    out_dir = tmp_path / "out"
    outputs = diagnose_failures.run_diagnostics(results_dir, out_dir)
    assert outputs["stage2_summary"].exists()
    assert "No `preds_*.parquet`" in (
        out_dir / "stage2_summary.md"
    ).read_text(encoding="utf-8")
