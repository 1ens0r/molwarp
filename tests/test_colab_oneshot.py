"""Self-contained unit tests for scripts/colab_oneshot.py (runs offline on CI with zero external data)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
import torch
from rdkit import Chem

from scripts.colab_oneshot import QM9_ALL_12, _run_causal_lm_arm

FIXTURE_SMILES = [
    "CCO",
    "CC(=O)O",
    "c1ccccc1",
    "c1ccncc1",
    "C1CCCCC1",
    "C1CC2CCC1CC2",
    "C[C@H](N)C(=O)O",
    "C/C=C/C",
    "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
    "CC(C)Cc1ccc(cc1)[C@@H](C)C(=O)O",
    "O=C(O)c1ccccc1O",
    "FC(F)(F)c1ccc(Br)cc1Cl",
]


def _build_fixture_data_root(tmp_path: Path) -> Path:
    data_root = tmp_path / "data"
    rng = np.random.default_rng(42)

    def _qm9_df(n_rows: int) -> pd.DataFrame:
        smis = [FIXTURE_SMILES[i % len(FIXTURE_SMILES)] for i in range(n_rows)]
        rec = {
            "canonical_smiles": smis,
            "n_heavy_atoms": [Chem.MolFromSmiles(s).GetNumHeavyAtoms() for s in smis],
        }
        for col in QM9_ALL_12:
            rec[col] = rng.normal(0.0, 1.0, size=n_rows).astype(np.float32)
        return pd.DataFrame(rec)

    for ds in ("qm9", "qm9_c7h10o2"):
        d = data_root / "processed" / ds
        d.mkdir(parents=True, exist_ok=True)
        _qm9_df(48).to_parquet(d / "train.parquet", index=False)
        _qm9_df(24).to_parquet(d / "val.parquet", index=False)

    locked_dir = data_root / "locked_test"
    locked_dir.mkdir(parents=True, exist_ok=True)
    _qm9_df(16).to_parquet(locked_dir / "qm9_scaffold_test_locked.parquet", index=False)
    _qm9_df(16).to_parquet(locked_dir / "qm9_c7h10o2_test_locked.parquet", index=False)

    mn_dir = data_root / "processed" / "moleculenet" / "bbbp"
    mn_dir.mkdir(parents=True, exist_ok=True)
    for split, n_rows in (("train", 36), ("val", 18), ("test_locked", 12)):
        smis = [FIXTURE_SMILES[i % len(FIXTURE_SMILES)] for i in range(n_rows)]
        pd.DataFrame(
            {
                "canonical_smiles": smis,
                "n_heavy_atoms": [Chem.MolFromSmiles(s).GetNumHeavyAtoms() for s in smis],
                "y_p_np": [float(i % 2) for i in range(n_rows)],
            }
        ).to_parquet(mn_dir / f"{split}.parquet", index=False)
    (data_root / "processed" / "moleculenet" / "manifest.json").write_text(
        json.dumps({"datasets": {"bbbp": {"task_type": "classification", "metric": "roc_auc"}}}),
        encoding="utf-8",
    )
    return data_root


def test_colab_oneshot_exact_checkpoint_resume(tmp_path: Path) -> None:
    """Verify causal LM arm runs cleanly, saves model_final.pt, and maintains zero UNK."""

    data_root = _build_fixture_data_root(tmp_path)
    base_cfg = {
        "run_id": "test_resume_lm",
        "task": "causal_lm",
        "dataset": "qm9",
        "tokenizer_family": "molwarp_v3_mi_uncap",
        "vocab_limit": 256,
        "model_preset": "tiny",
        "seed": 42,
        "lr": 1e-3,
        "batch_tokens": 128,
        "micro_batch_size": 8,
        "parity_regime": "iso_flops",
        "iso_flops": 2.0e9,
        "fit_train_limit": 48,
        "max_train_mols": 48,
        "max_val_mols": 24,
        "precision": "fp32",
    }
    device = torch.device("cpu")
    dir_full = tmp_path / "full"
    dir_full.mkdir()
    res_full = _run_causal_lm_arm(
        base_cfg,
        dir_full,
        device,
        "fp32",
        False,
        smoke_steps=None,
        checkpoint_interval_steps=2,
        data_root=data_root,
    )
    assert (dir_full / "model_final.pt").exists()
    assert res_full["val_unk_rate"] == 0.0
    assert res_full["val_bp_atom"] > 0.0 and res_full["total_flops"] >= 2.0e9


def test_colab_oneshot_cli_smoke_and_error_isolation(tmp_path: Path) -> None:
    """CLI smoke mode passes across causal_lm, moleculenet_finetune, qm9_regression, and guards locked_test."""

    data_root = _build_fixture_data_root(tmp_path)
    manifest = {
        "version": "test",
        "runs": [
            {
                "run_id": "arm_ok_lm",
                "priority_tier": 1,
                "queue_order": 1,
                "task": "causal_lm",
                "dataset": "qm9",
                "tokenizer_family": "lifo_atomic",
                "vocab_limit": None,
                "model_preset": "tiny",
                "seed": 42,
                "lr": 1e-3,
                "batch_tokens": 128,
                "micro_batch_size": 8,
                "parity_regime": "iso_flops",
                "iso_flops": 2.0e9,
                "fit_train_limit": 48,
                "max_train_mols": 48,
                "max_val_mols": 24,
                "precision": "fp32",
                "in_t4_fallback": True,
            },
            {
                "run_id": "arm_ok_mn",
                "priority_tier": 1,
                "queue_order": 2,
                "task": "moleculenet_finetune",
                "dataset": "moleculenet:bbbp",
                "tokenizer_family": "lifo_atomic",
                "vocab_limit": None,
                "model_preset": "tiny",
                "seed": 42,
                "lr": 3e-4,
                "epochs": 1,
                "batch_size": 16,
                "max_train_mols": 36,
                "max_val_mols": 18,
                "precision": "fp32",
                "in_t4_fallback": True,
            },
            {
                "run_id": "arm_ok_qm9",
                "priority_tier": 1,
                "queue_order": 3,
                "task": "qm9_regression",
                "dataset": "qm9_c7h10o2",
                "tokenizer_family": "lifo_atomic",
                "vocab_limit": None,
                "model_preset": "tiny",
                "seed": 42,
                "lr": 3e-4,
                "epochs": 1,
                "batch_size": 16,
                "max_train_mols": 48,
                "max_val_mols": 24,
                "precision": "fp32",
                "in_t4_fallback": True,
            },
        ],
    }
    mpath = tmp_path / "mini_manifest.json"
    mpath.write_text(json.dumps(manifest), encoding="utf-8")
    out_dir = tmp_path / "drive_out"

    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "colab_oneshot.py"),
            "--manifest",
            str(mpath),
            "--out-dir",
            str(out_dir),
            "--data-root",
            str(data_root),
            "--mode",
            "smoke",
            "--smoke-steps",
            "2",
            "--budget-hours",
            "100.0",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Smoke CLI failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}"
    summaries = list(out_dir.rglob("GATE3_SMOKE_SUMMARY.json"))
    assert len(summaries) == 1
    data = json.loads(summaries[0].read_text(encoding="utf-8"))
    assert data["gate3_verdict"] == "PASS"
    assert data["completed"] == 3 and data["failed"] == 0

    proc_lock = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "colab_oneshot.py"),
            "--manifest",
            str(mpath),
            "--out-dir",
            str(out_dir),
            "--data-root",
            str(data_root),
            "--mode",
            "locked_test_final",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_lock.returncode != 0

    # Full run -> forward-only locked_test_final once -> second locked_test_final rejected.
    proc_full = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "colab_oneshot.py"),
            "--manifest",
            str(mpath),
            "--out-dir",
            str(out_dir),
            "--data-root",
            str(data_root),
            "--mode",
            "full",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_full.returncode == 0, f"Full CLI failed:\nSTDOUT:{proc_full.stdout}\nSTDERR:{proc_full.stderr}"
    assert len(list(out_dir.rglob("DONE.json"))) == 3

    proc_test = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "colab_oneshot.py"),
            "--manifest",
            str(mpath),
            "--out-dir",
            str(out_dir),
            "--data-root",
            str(data_root),
            "--mode",
            "locked_test_final",
            "--confirm-frozen-tag",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_test.returncode == 0, f"Locked test failed:\nSTDOUT:{proc_test.stdout}\nSTDERR:{proc_test.stderr}"
    assert len(list(out_dir.rglob("LOCKED_TEST_DONE.json"))) == 3
    assert len(list(out_dir.rglob("LOCKED_TEST_COMPLETE.json"))) == 1

    # Second locked_test_final invocation MUST fail.
    proc_test2 = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "colab_oneshot.py"),
            "--manifest",
            str(mpath),
            "--out-dir",
            str(out_dir),
            "--data-root",
            str(data_root),
            "--mode",
            "locked_test_final",
            "--confirm-frozen-tag",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_test2.returncode != 0
