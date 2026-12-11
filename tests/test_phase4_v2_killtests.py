"""Tests for the Act II Phase 4 ``W_v2`` kill-test suite."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
for _path in (REPO_ROOT / "src", REPO_ROOT / "experiments"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import phase4_v2_killtests as p4  # noqa: E402

CPU_SMILES = [
    "CCO",
    "CCN",
    "CC(=O)O",
    "C1CCCCC1",
    "c1ccccc1",
    "Cc1ccncc1",
    "C1CC2CCC1CC2",
    "N[C@@H](C)C(=O)O",
    "CC(Cl)Br",
    "c1ccc2ccccc2c1",
]

LM_SMILES = [
    "CCO",
    "CCN",
    "CCCl",
    "CCCCO",
    "CC(=O)O",
    "CC(C)O",
    "CC#N",
    "c1ccccc1",
    "Cc1ccccc1",
    "Oc1ccccc1",
    "Nc1ccccc1",
    "Clc1ccccc1",
    "c1ccncc1",
    "Cc1ccncc1",
    "Nc1ccncc1",
    "C1CCCCC1",
    "CC1CCCCC1",
    "OC1CCCCC1",
    "c1ccc2ccccc2c1",
    "Cc1ccc2ccccc2c1",
    "c1ccc2[nH]ccc2c1",
    "Cc1ccc2[nH]ccc2c1",
    "c1cncnc1",
    "C1CC2CCC1CC2",
]


def _write_dataset(tmp_path: Path, smiles: list[str]) -> Path:
    data_dir = tmp_path / "data"
    base = data_dir / "processed" / "qm9"
    base.mkdir(parents=True)
    rows = [{"smiles": smi, "canonical_smiles": smi} for smi in smiles]
    pd.DataFrame(rows).to_parquet(base / "train.parquet")
    pd.DataFrame(rows).to_parquet(base / "val.parquet")
    (base / "locked_test.parquet").write_bytes(b"NOT A PARQUET FILE")
    return data_dir


def test_counterexamples_all_nine_pass() -> None:
    result = p4.run_counterexamples()
    assert result["n_total"] == 9
    assert result["n_passed"] == 9, [check for check in result["checks"] if not check["passed"]]
    assert result["all_passed"] is True
    names = {check["name"] for check in result["checks"]}
    for expected in ("A(i)", "A(ii)", "A(iii)", "B(i)", "B(ii)", "C(i)", "C(ii)", "C(iii)"):
        assert any(name.startswith(expected) for name in names)


def test_small_synthetic_cpu_benchmark(tmp_path: Path) -> None:
    data_dir = _write_dataset(tmp_path, CPU_SMILES)
    out_dir = tmp_path / "out"
    payload = p4.run_cpu_benchmark(
        data_dir=data_dir,
        out_dir=out_dir,
        datasets=("qm9",),
        max_mols=8,
        fit_train_limit=8,
        n_bootstrap=50,
        seed=42,
        n_confs=1,
        workers=1,
    )
    csv_path = out_dir / "qm9_phase4_benchmark.csv"
    json_path = out_dir / "phase4_cpu_killtests.json"
    md_path = out_dir / "phase4_cpu_killtests.md"
    assert csv_path.exists() and json_path.exists() and md_path.exists()

    frame = pd.read_csv(csv_path)
    assert set(frame["tokenizer"]) == set(p4.CPU_TOKENIZERS)
    assert len(frame) == len(p4.CPU_TOKENIZERS)
    for column in (
        "W_v2_mean",
        "F_2d_mean",
        "F_3d_mean",
        "W_star_mean",
        "fertility_mean",
        "bijection_rate_mean",
        "unk_rate_mean",
    ):
        assert column in frame.columns

    saved = json.loads(json_path.read_text(encoding="utf-8"))
    assert saved["kc2_counterexamples"]["all_passed"] is True
    assert saved["kc4_bijection_stereo"]["passed"] is True
    assert saved["kc1_fertility_orthogonality"]["datasets"]["qm9"]["W_v2"]["passed"] is True
    assert payload["kc2_counterexamples"]["n_total"] == 9


def test_small_tiny_lm_killtest(tmp_path: Path) -> None:
    data_dir = _write_dataset(tmp_path, LM_SMILES)
    out_dir = tmp_path / "out"
    payload = p4.run_lm_killtest(
        data_dir=data_dir,
        out_dir=out_dir,
        datasets=("qm9",),
        max_train_mols=16,
        max_val_mols=6,
        fit_train_limit=12,
        seed=42,
        preset="tiny",
        device="cpu",
        iso_flops=1e7,
        batch_tokens=64,
        micro_batch_size=8,
        n_confs=1,
        max_steps=1,
        lr=1e-3,
    )
    csv_path = out_dir / "qm9_phase4_lm_killtest.csv"
    json_path = out_dir / "phase4_lm_killtest.json"
    md_path = out_dir / "phase4_lm_killtest.md"
    assert csv_path.exists() and json_path.exists() and md_path.exists()

    frame = pd.read_csv(csv_path)
    assert set(frame["tokenizer"]) == set(p4.LM_TOKENIZERS)
    assert len(frame) == len(p4.LM_TOKENIZERS)
    for column in (
        "val_bp_atom",
        "W_v2",
        "F_2d",
        "R_route",
        "C_ring",
        "F_3d",
        "psi_collapse",
        "W_star",
        "fertility",
        "seq_len",
        "norm_edge_span",
        "norm_bandwidth",
        "vocab_size",
        "total_flops",
        "optimizer_steps",
        "mean_tokens_per_step",
        "val_unk_count",
        "stop_reason",
    ):
        assert column in frame.columns, column
    assert (frame["total_flops"] > 0).all()
    assert frame["stop_reason"].isin({"iso_flops", "max_steps"}).all()
    assert frame["optimizer_steps"].max() >= 1

    saved = json.loads(json_path.read_text(encoding="utf-8"))
    assert saved["beats"]["qm9"]["v2_beats_v1"] in (True, False)
    assert "glyph_beats_canonical" in saved["beats"]["qm9"]
    assert payload["rows"]


def test_metric_validity_partial_and_loto_functions() -> None:
    rng = np.random.default_rng(123)
    rows: list[dict[str, float | str]] = []
    for tokenizer_index in range(8):
        for arm in range(3):
            w_v2 = tokenizer_index + 0.25 * arm
            rows.append(
                {
                    "tokenizer": f"tok{tokenizer_index}",
                    "arm": arm,
                    "val_bp_atom": 2.0 + 0.75 * w_v2 + 0.01 * float(rng.normal()),
                    "W_v2": w_v2,
                    "W_star": float(rng.normal()),
                    "F_2d": float(rng.normal()),
                    "R_route": float(rng.normal()),
                    "C_ring": float(rng.normal()),
                    "M_mem": float(rng.normal()),
                    "M_spec": float(rng.normal()),
                    "M_info": float(rng.normal()),
                    "fertility": float(rng.normal()),
                    "seq_len": float(rng.normal()),
                    "norm_edge_span": float(rng.normal()),
                    "norm_bandwidth": float(rng.normal()),
                }
            )

    y = [row["val_bp_atom"] for row in rows]
    x = [row["W_v2"] for row in rows]
    controls = np.column_stack(
        [[row["fertility"] for row in rows], [row["seq_len"] for row in rows]]
    )
    partial = p4.partial_spearman(y, x, controls)
    assert partial > 0.75

    frame = pd.DataFrame(rows)
    loto = p4.loto_cv(
        frame,
        group_column="tokenizer",
        target_column="val_bp_atom",
        feature_columns=("fertility", "seq_len", "W_v2"),
    )
    assert loto["n"] > 0
    assert loto["r2"] > 0.75

    analysis = p4.analyze_metric_table(
        rows,
        label="synthetic",
        target_column="val_bp_atom",
        n_bootstrap=100,
        seed=42,
    )
    assert "W_v2" in analysis["correlations"]
    assert analysis["kc3"]["passed"] is True
    assert analysis["correlations"]["W_v2"]["partial_spearman_ci_low"] > 0.0


def test_relabel_ring_digits_keeps_molecule() -> None:
    smiles = "C1CC2CCC1CC2"
    permuted = p4._relabel_ring_digits(smiles, {"1": "7", "2": "3"})
    assert p4._canonical(permuted) == p4._canonical(smiles)
