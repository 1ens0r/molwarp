"""Tests for the Act III Phase 5 fair hyperparameter search and rank-flip audit."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
for _path in (REPO_ROOT / "src", REPO_ROOT / "experiments"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import phase5_hparam_search as ph  # noqa: E402

SMILES = [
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
    "Cc1cncnc1",
    "C1CC2CCC1CC2",
    "CC1CC2CCC1CC2",
    "O=C1CCCCC1",
    "CC1CCCCC1=O",
]


def _write_dataset(tmp_path: Path) -> Path:
    data_dir = tmp_path / "data"
    base = data_dir / "processed" / "qm9"
    base.mkdir(parents=True)
    rows = [{"smiles": smi, "canonical_smiles": smi} for smi in SMILES]
    pd.DataFrame(rows).to_parquet(base / "train.parquet")

    # Corrupt every forbidden split: any attempt to read them would raise.
    (base / "val.parquet").write_bytes(b"NOT A PARQUET FILE")
    locked = data_dir / "locked_test"
    locked.mkdir(parents=True)
    (locked / "locked_test.parquet").write_bytes(b"NOT A PARQUET FILE")
    return data_dir


def test_zero_leakage_and_never_reads_val(tmp_path: Path) -> None:
    data_dir = _write_dataset(tmp_path)
    train_path = ph.dataset_train_path(data_dir, "qm9")
    assert train_path.name == "train.parquet"

    smiles = ph.load_dataset_train_smiles(train_path)
    assert len(smiles) == len(set(smiles))
    assert len(smiles) >= 10

    tune_train, tune_val = ph.carve_tuning_split(smiles, val_fraction=0.1, seed=42)
    assert tune_train and tune_val
    assert not (set(tune_train) & set(tune_val))
    assert ph.scaffold_set(tune_train).isdisjoint(ph.scaffold_set(tune_val))

    repeated_train, repeated_val = ph.carve_tuning_split(
        smiles, val_fraction=0.1, seed=42
    )
    assert tune_train == repeated_train
    assert tune_val == repeated_val


def test_identical_evaluation_budget_per_tokenizer() -> None:
    tokenizers = ["canonical", "molwarp_v2", "selfies"]
    batch_grid = [1024, 2048]
    counts: dict[str, int] = {}
    for tokenizer in tokenizers:
        configs = ph.stage1_configs(tokenizer, ph.LR_GRID, batch_grid)
        best_lr = ph.LR_GRID[1]
        configs += ph.stage2_configs(tokenizer, best_lr, batch_grid)
        counts[tokenizer] = len(configs)
        warmups = {config["warmup_frac"] for config in configs}
        weight_decays = {config["weight_decay"] for config in configs}
        dropouts = {config["dropout"] for config in configs}
        batch_tokens = {config["batch_tokens"] for config in configs}
        assert warmups == set(ph.WARMUP_GRID)
        assert weight_decays == set(ph.WEIGHT_DECAY_GRID)
        assert dropouts == set(ph.DROPOUT_GRID)
        assert batch_tokens == set(batch_grid)
    assert len(set(counts.values())) == 1
    assert counts["canonical"] == len(ph.LR_GRID) + 4
    assert len(ph.build_evaluation_plan(tokenizers, ph.LR_GRID, batch_grid)) == (
        len(tokenizers) * len(ph.LR_GRID)
    )


def test_rank_flip_detector_detects_stability() -> None:
    rankings = {
        "1e-4": {"a": 1.0, "b": 2.0, "c": 3.0},
        "3e-4": {"a": 1.1, "b": 2.1, "c": 3.1},
        "1e-3": {"a": 0.9, "b": 1.9, "c": 2.9},
    }
    result = ph.detect_rank_flips(rankings)
    assert result["rank_flipped"] is False
    assert result["rank_swap_pairs"] == []
    assert result["rankings"]["1e-4"]["order"] == ["a", "b", "c"]
    assert all(abs(tau - 1.0) < 1e-9 for tau in result["kendall_taus"].values())


def test_rank_flip_detector_detects_synthetic_flip() -> None:
    rankings = {
        "1e-4": {"a": 1.0, "b": 2.0, "c": 3.0},
        "3e-4": {"a": 2.0, "b": 1.0, "c": 3.0},
    }
    result = ph.detect_rank_flips(rankings)
    assert result["rank_flipped"] is True
    assert result["kendall_taus"]["1e-4|3e-4"] < 1.0
    pairs = result["rank_swap_pairs"]
    assert any(
        {pair["tokenizer_a"], pair["tokenizer_b"]} == {"a", "b"} for pair in pairs
    )


def test_end_to_end_smoke_writes_all_artifacts(tmp_path: Path) -> None:
    data_dir = _write_dataset(tmp_path)
    out_dir = tmp_path / "out"
    frozen_out = tmp_path / "frozen_hparams.json"

    rc = ph.main(
        [
            "--dataset",
            "qm9",
            "--data-dir",
            str(data_dir),
            "--preset",
            "tiny",
            "--device",
            "cpu",
            "--iso-flops",
            "1e9",
            "--seed",
            "42",
            "--tokenizers",
            "canonical,molwarp_v2",
            "--batch-tokens-grid",
            "64,128",
            "--max-train-mols",
            "24",
            "--max-val-mols",
            "8",
            "--fit-train-limit",
            "8",
            "--out-dir",
            str(out_dir),
            "--frozen-out",
            str(frozen_out),
            "--max-steps",
            "1",
            "--micro-batch-size",
            "8",
        ]
    )
    assert rc == 0

    csv_path = out_dir / "qm9_hparam_runs.csv"
    assert csv_path.exists()
    frame = pd.read_csv(csv_path)
    for column in ph.CSV_FIELDS:
        assert column in frame.columns, column
    assert set(frame["tokenizer"]) == {"canonical", "molwarp_v2"}
    counts = frame.groupby("tokenizer").size()
    assert counts.nunique() == 1
    assert int(counts.iloc[0]) == len(ph.LR_GRID) + 4
    assert set(frame["stage"]) == {"stage1", "stage2"}
    assert (frame["val_unk_count"] == 0).all()
    assert (frame["total_flops"] > 0).all()
    assert frame["stop_reason"].isin({"iso_flops", "max_steps"}).all()

    report_path = out_dir / "qm9_rank_flip_report.json"
    md_path = out_dir / "qm9_rank_flip_report.md"
    assert report_path.exists() and md_path.exists()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    for key in (
        "rankings_by_lr",
        "kendall_tau_by_lr",
        "rank_flipped_with_lr",
        "rankings_by_batch_tokens",
        "kendall_tau_by_batch_tokens",
        "rank_flipped_with_batch_tokens",
        "rank_swap_pairs",
    ):
        assert key in report, key
    assert set(report["rankings_by_lr"]) == {f"{lr:g}" for lr in ph.LR_GRID}
    assert set(report["rankings_by_batch_tokens"]) == {"64", "128"}
    assert md_path.read_text(encoding="utf-8").strip()

    frozen = json.loads(frozen_out.read_text(encoding="utf-8"))
    for key in (
        "git_commit_hash",
        "dataset",
        "dataset_train_sha256",
        "tune_train_size",
        "tune_val_size",
        "preset",
        "iso_flops",
        "seed",
        "tokenizers",
    ):
        assert key in frozen, key
    assert frozen["dataset"] == "qm9"
    assert frozen["preset"] == "tiny"
    assert frozen["tune_train_size"] > 0
    assert frozen["tune_val_size"] > 0
    assert len(frozen["dataset_train_sha256"]) == 64
    assert set(frozen["tokenizers"]) == {"canonical", "molwarp_v2"}
    for payload in frozen["tokenizers"].values():
        assert set(payload["best"]) == {
            "lr",
            "warmup_frac",
            "weight_decay",
            "dropout",
            "batch_tokens",
        }
        assert payload["best_tune_val_bp_atom"] >= 0.0
        assert payload["vocab_size"] > 0
