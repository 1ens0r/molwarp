"""Unit tests for the Phase 2 mathematical autopsy experiments.

Covers the exact W* channel decomposition, the analytical/synthetic scaling
laws, both adversarial counterexample classes, the beta/rho/lam rank-stability
sweep, the CPU benchmark bootstrap and the metric-validity partial-correlation
mathematics.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS_DIR = REPO_ROOT / "experiments"
if str(EXPERIMENTS_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS_DIR))

import phase2_cpu_benchmark as bench  # noqa: E402
import phase2_math_autopsy as autopsy  # noqa: E402
import phase2_metric_validity as validity  # noqa: E402
from molwarp import measure  # noqa: E402
from molwarp.baselines import get_tokenizer  # noqa: E402


# ---------------------------------------------------------------------------
# Exact decomposition + scaling
# ---------------------------------------------------------------------------


def test_decomposition_matches_production_kernel():
    arrays = autopsy.molecule_arrays("C1CCCCC1", n_confs=1)
    tokens = get_tokenizer("canonical").encode(arrays["mol"])
    positions = autopsy.token_positions_for_tokenizer(arrays, tokens)
    decomposition = autopsy.decompose_for_positions(arrays, positions, len(tokens))
    exact = measure._molwarp_w_from_arrays(
        arrays["n_atoms"],
        len(tokens),
        positions,
        arrays["edges"],
        arrays["ring"],
        arrays["bond_order"],
        arrays["dist_2d"],
        arrays["r_bar"],
        measure.MOLWARP_W_BETA,
        measure.MOLWARP_W_RHO,
        measure.MOLWARP_W_LAM,
    )
    assert decomposition["W"] == pytest.approx(exact["molwarp_distortion_W"], abs=1e-12)
    assert decomposition["w_2d"] == pytest.approx(exact["molwarp_w_2d"], abs=1e-12)
    assert decomposition["w_3d"] == pytest.approx(exact["molwarp_w_3d"], abs=1e-12)
    assert decomposition["N_2D"] + decomposition["N_3D"] >= 0.0
    assert decomposition["D_2D"] + decomposition["D_3D"] > 0.0
    assert 0.0 <= decomposition["alpha_3D"] <= 1.0


def test_decomposition_empty_graph_is_zero():
    arrays = autopsy.molecule_arrays("C", n_confs=1)
    decomposition = autopsy.decompose_for_positions(arrays, np.array([0.0]), 1)
    assert decomposition["W"] == 0.0
    assert decomposition["N_2D"] == 0.0
    assert decomposition["D_2D"] == 0.0


def test_psi_scaling_is_monotonic_and_bounded():
    rows = autopsy.verify_psi_scaling(deltas=(0, 1, 2, 3, 5, 8), rhos=(0.5, 1.1, 2.5))
    for rho in (0.5, 1.1, 2.5):
        group = [row for row in rows if row["rho"] == rho]
        psi1 = [row["psi_1"] for row in group]
        psi2 = [row["psi_2"] for row in group]
        assert psi1 == sorted(psi1)
        assert psi2 == sorted(psi2)
        assert psi1[0] == 0.0 and psi2[0] == 0.0
        assert all(0.0 <= value < 1.0 for value in psi1 + psi2)


def test_synthetic_fertility_scaling():
    experiment = autopsy.synthetic_fertility_experiment(
        "CCCCCC", syntax_gaps=(0, 1, 2), merge_sizes=(1, 2, 3)
    )
    syntax = experiment["syntax_insertion"]
    w_values = [row["W"] for row in syntax]
    assert w_values == sorted(w_values)
    assert syntax[0]["delta_adjacent"] == 0.0
    assert syntax[-1]["fertility"] > syntax[0]["fertility"]
    assert syntax[-1]["psi_1"] > syntax[0]["psi_1"]

    merging = experiment["atom_merging"]
    assert merging[0]["fertility"] == pytest.approx(1.0)
    assert merging[-1]["fertility"] < merging[0]["fertility"]
    assert merging[-1]["W"] <= merging[0]["W"]


# ---------------------------------------------------------------------------
# Counterexamples
# ---------------------------------------------------------------------------


def test_class_a_collapse_has_zero_w():
    result = autopsy.counterexample_a1_collapse("C1CCCCC1")
    assert result["W"] == pytest.approx(0.0)
    assert result["w_measure"] == pytest.approx(0.0)
    assert result["seq_len"] >= 2


def test_class_a_hidden_ring_low_w_with_destroyed_locality():
    result = autopsy.counterexample_a2_hidden_ring("C1CCCCCCCCCCC1")
    assert result["W"] < 0.30
    assert result["W"] < result["consecutive_W"]
    assert result["atomic_bandwidth"] > 2.0
    assert result["alpha_3D"] > 0.5


def test_class_a_unit_rescaling_and_fallback():
    rescaled = autopsy.counterexample_a3_unit_rescaling()
    assert rescaled["topology_unchanged"] is True
    assert not math.isclose(rescaled["W_angstrom"], rescaled["W_nanometre"])

    fallback = autopsy.counterexample_a3_conformer_fallback()
    assert fallback["W_2d_only_fallback"] < fallback["W_full"]


def test_class_b_syntax_inflation_jumps_w_despite_bandwidth_one():
    result = autopsy.counterexample_b1_syntax_inflation("CC")
    assert result["clean_W"] == pytest.approx(0.0)
    assert result["inflated_W"] > 0.35
    assert result["atomic_bandwidth"] == 1.0
    assert result["cutwidth"] == 1
    assert result["delta_T"] == 1.0


def test_class_b_compression_beats_canonical_via_fertility():
    result = autopsy.counterexample_b2_compression("CCC")
    assert result["compressed_beats_canonical"] is True
    assert result["compressed_W"] < result["canonical_W"]
    assert result["compressed_fertility"] < result["canonical_fertility"]


# ---------------------------------------------------------------------------
# Sensitivity sweep
# ---------------------------------------------------------------------------


def test_sensitivity_sweep_rank_stability():
    sweep = autopsy.sensitivity_sweep(
        molecule_names=["ethane", "propane"],
        tokenizer_names=["canonical", "adversarial"],
        betas=(1.0, 4.0),
        rhos=(1.1,),
        lams=(5.0,),
        n_confs=1,
    )
    assert len(sweep["rankings"]) == 2
    for ranking in sweep["rankings"]:
        assert sorted(ranking) == sorted(["canonical", "adversarial"])
    assert sweep["tau_min"] == pytest.approx(1.0)
    assert all(-1.0 <= row["tau"] <= 1.0 for row in sweep["pairwise_taus"])
    assert autopsy._kendall_tau(sweep["rankings"][0], sweep["rankings"][0]) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Bootstrap CI validity
# ---------------------------------------------------------------------------


def test_bootstrap_ci_is_deterministic_and_brackets_mean():
    values = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    first = bench.bootstrap_ci(values, n_bootstrap=200, seed=7)
    second = bench.bootstrap_ci(values, n_bootstrap=200, seed=7)
    assert first == second
    assert first["ci_low"] <= first["mean"] <= first["ci_high"]
    assert first["ci_low"] < first["ci_high"]


def test_bootstrap_ci_constant_and_empty():
    constant = bench.bootstrap_ci([2.5] * 20, n_bootstrap=50)
    assert constant["ci_low"] == constant["ci_high"] == 2.5
    empty = bench.bootstrap_ci([], n_bootstrap=10)
    assert math.isnan(empty["mean"])


# ---------------------------------------------------------------------------
# CPU benchmark dataset loading / evaluation
# ---------------------------------------------------------------------------


def _write_smiles_parquet(path: Path, smiles: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "mol_id": list(range(len(smiles))),
            "canonical_smiles": smiles,
        }
    ).to_parquet(path, index=False)


def test_load_dataset_molecules_is_deterministic_and_deduplicated(tmp_path):
    data_root = tmp_path / "processed"
    smiles = ["CC", "CCC", "C1CCCCC1", "c1ccccc1", "CC", "CCO"]
    _write_smiles_parquet(data_root / "qm9" / "val.parquet", smiles)

    first = bench.load_dataset_molecules(data_root, "qm9", max_mols=3, seed=42)
    second = bench.load_dataset_molecules(data_root, "qm9", max_mols=3, seed=42)
    assert [row["canonical_smiles"] for row in first] == [
        row["canonical_smiles"] for row in second
    ]
    assert len(first) == 3
    assert len({row["canonical_smiles"] for row in first}) == 3


def test_macrocycle_loader_reads_all_when_val_is_small(tmp_path):
    data_root = tmp_path / "processed"
    directory = data_root / "macrocycles"
    _write_smiles_parquet(directory / "val.parquet", ["C1CCCCCCCCCCC1", "CCCCCCCCCCCCCC"])
    _write_smiles_parquet(
        directory / "all.parquet",
        ["C1CCCCCCCCCCC1", "CCCCCCCCCCCCCC", "C1CCCCCCCCCCCCC1", "CCCC"],
    )
    molecules = bench.load_dataset_molecules(data_root, "macrocycles", max_mols=4, seed=42)
    assert len(molecules) == 4
    assert {row["canonical_smiles"] for row in molecules} == {
        "C1CCCCCCCCCCC1",
        "CCCCCCCCCCCCCC",
        "C1CCCCCCCCCCCCC1",
        "CCCC",
    }


def test_evaluate_molecule_uses_metric_schema():
    tokenizers = {"canonical": bench.build_tokenizer("canonical")}
    rows = bench.evaluate_molecule(
        {
            "dataset": "toy",
            "mol_id": "0",
            "smiles": "C1CCCCC1",
            "canonical_smiles": "C1CCCCC1",
            "coords": None,
        },
        tokenizers,
        n_confs=1,
        seed=42,
    )
    assert len(rows) == 1
    row = rows[0]
    for key in bench.MOLECULE_METRICS:
        assert key in row, key
        assert math.isfinite(float(row[key])), key
    assert 0.0 <= row["molwarp_distortion_W"] < 1.0
    assert row["bijection_ok"] is True
    assert row["seq_len"] > 0.0


def test_summarize_and_stage4_flag_lowest_w():
    tokenizers = {
        name: bench.build_tokenizer(name) for name in ("canonical", "molwarp")
    }
    molecule = {
        "dataset": "toy",
        "mol_id": "0",
        "smiles": "C1CCCCC1",
        "canonical_smiles": "C1CCCCC1",
        "coords": None,
    }
    rows = bench.evaluate_molecule(molecule, tokenizers, n_confs=1, seed=42)
    payload, summaries = bench.summarize_dataset(
        rows, dataset="toy", n_bootstrap=20, seed=42
    )
    assert payload["n_molecules"] == 1
    for summary in summaries:
        assert summary["molwarp_distortion_W_ci_low"] <= summary["molwarp_distortion_W_mean"]
        assert summary["molwarp_distortion_W_mean"] <= summary["molwarp_distortion_W_ci_high"]

    out_path = Path(__file__).resolve().parent / "_tmp_stage4.csv"
    try:
        bench.write_stage4(summaries, out_path)
        frame = pd.read_csv(out_path)
        assert "beats_molwarp_v1_on_W" in frame.columns
        molwarp_row = frame[frame["tokenizer"] == "molwarp"].iloc[0]
        assert bool(molwarp_row["beats_molwarp_v1_on_W"]) is False
    finally:
        out_path.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Metric-validity partial correlation math
# ---------------------------------------------------------------------------


def test_partial_spearman_matches_manual_rank_residuals():
    rng = np.random.default_rng(0)
    control = rng.normal(size=160)
    x = 2.0 * control + rng.normal(size=160) * 0.5
    y = 1.5 * control + rng.normal(size=160) * 0.5
    manual_x = validity.rank_residualize(x, [control])
    manual_y = validity.rank_residualize(y, [control])
    manual = validity._pearson(manual_x, manual_y)
    assert validity.partial_spearman(y, x, [control]) == pytest.approx(manual, abs=1e-12)
    assert abs(validity.partial_spearman(y, x, [control])) < 0.2


def test_partial_correlations_remove_shared_confounding():
    rng = np.random.default_rng(1)
    control = rng.normal(size=300)
    x = control + rng.normal(size=300) * 0.5
    y = control + rng.normal(size=300) * 0.5
    assert validity._spearman(x, y) > 0.5
    assert abs(validity.partial_spearman(y, x, [control])) < 0.15
    assert abs(validity.partial_kendall(y, x, [control])) < 0.15


def test_partial_correlation_bootstrap_ci_brackets_point():
    rng = np.random.default_rng(2)
    control = rng.normal(size=120)
    x = control + rng.normal(size=120)
    y = 0.8 * control + rng.normal(size=120)
    report = validity.correlation_report(y, x, [control], n_bootstrap=120, seed=3)
    assert report["partial_spearman_ci_low"] <= report["partial_spearman"] <= report["partial_spearman_ci_high"]
    assert report["partial_kendall_ci_low"] <= report["partial_kendall"] <= report["partial_kendall_ci_high"]


def test_loto_cv_recovers_linear_signal():
    rng = np.random.default_rng(4)
    rows = []
    for tokenizer in ("a", "b", "c", "d"):
        for _ in range(8):
            f1 = float(rng.normal())
            f2 = float(rng.normal())
            rows.append(
                {
                    "tokenizer": tokenizer,
                    "target": 2.0 * f1 - 3.0 * f2,
                    "f1": f1,
                    "f2": f2,
                }
            )
    frame = pd.DataFrame(rows)
    result = validity.loto_cv(
        frame, group_column="tokenizer", target_column="target", feature_columns=["f1", "f2"]
    )
    assert result["r2"] > 0.95
    assert result["spearman"] > 0.9
    assert result["n_groups"] == 4


def test_baseline_monotonicity_check_detects_break():
    frame = pd.DataFrame(
        {
            "tokenizer": ["a", "b", "c", "d", "molwarp", "spe"],
            "val_bp_atom": [1.0, 2.0, 3.0, 4.0, 8.0, 9.0],
            "molwarp_distortion_W": [0.1, 0.2, 0.3, 0.4, 0.05, 0.06],
        }
    )
    result = validity.baseline_monotonicity_check(frame, target_column="val_bp_atom")
    assert result["n_baselines"] == 2
    assert result["breaches_monotonicity"] is True
    assert result["mean_baseline_residual"] > 0.0
