"""Tests for the Deliverable 3 GPU pack (trainer, preflight, drivers)."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent


def _usable_bash() -> str:
    """Return a working bash executable, or skip when none is available."""
    candidates: list[str] = []
    if sys.platform == "win32":
        git_bash = Path(r"C:\Program Files\Git\bin\bash.exe")
        if git_bash.exists():
            candidates.append(str(git_bash))
        which = shutil.which("bash")
        if which:
            candidates.append(which)
    else:
        candidates.append(shutil.which("bash") or "bash")

    for candidate in candidates:
        try:
            probe = subprocess.run(
                [candidate, "-c", "exit 0"],
                capture_output=True,
                text=True,
                timeout=10,
            )
        except (OSError, subprocess.SubprocessError):
            continue
        if probe.returncode == 0:
            return candidate
    pytest.skip("no usable bash executable (install Git Bash or bash)")


SRC_DIR = REPO_ROOT / "src"
EXPERIMENTS_DIR = REPO_ROOT / "experiments"
for _path in (SRC_DIR, EXPERIMENTS_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

PREDICTION_COLUMNS = [
    "mol_id",
    "canonical_smiles",
    "dataset",
    "split",
    "seed",
    "tokenizer",
    "traversal",
    "arch_pos_enc",
    "arch_mode",
    "target_name",
    "y_true",
    "y_pred",
    "abs_error",
    "sq_error",
    "nll_total",
    "bits_per_heavy_atom",
    "seq_len",
    "n_heavy_atoms",
    "fertility",
    "total_train_flops",
]

TRAIN_SMILES = ["CCO", "c1ccccc1", "CC(=O)O", "CCN(CC)CC", "C1CCCCC1", "CCCCO"]
VAL_SMILES = ["COc1ccccc1", "CC(C)O"]


def _write_jsonl(path: Path, smiles, targets: dict[str, list[float]] | None) -> None:
    rows = []
    for i, smi in enumerate(smiles):
        row = {"canonical_smiles": smi}
        if targets is not None:
            for key, values in targets.items():
                row[key] = values[i]
        rows.append(row)
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def _reg_dataset(tmp_path: Path, targets: dict[str, list[float]]) -> tuple[Path, Path]:
    train = tmp_path / "train.jsonl"
    val = tmp_path / "val.jsonl"
    _write_jsonl(train, TRAIN_SMILES, targets)
    _write_jsonl(val, VAL_SMILES, {k: v[-len(VAL_SMILES):] for k, v in targets.items()})
    return train, val


def _lm_dataset(tmp_path: Path) -> tuple[Path, Path]:
    train = tmp_path / "train.jsonl"
    val = tmp_path / "val.jsonl"
    _write_jsonl(train, TRAIN_SMILES, None)
    _write_jsonl(val, VAL_SMILES, None)
    return train, val


def _run_cli(module: str, argv: list[str]) -> int:
    import importlib

    mod = importlib.import_module(module)
    return mod.main(argv)


def _base_args(task: str, train: Path, val: Path, out_dir: Path) -> list[str]:
    return [
        "--task", task,
        "--tokenizer", "canonical",
        "--pos-encoding", "rope",
        "--arch", "causal",
        "--device", "cpu",
        "--preset", "tiny",
        "--batch-size", "3",
        "--max-seq-len", "64",
        "--max-steps", "2",
        "--amp", "none",
        "--data-path", str(train),
        "--val-path", str(val),
        "--output-dir", str(out_dir),
    ]


def test_parquet_splits_are_loaded(tmp_path: Path) -> None:
    pd = pytest.importorskip("pandas")
    import train_baselines as tb

    frame = pd.DataFrame(
        {
            "canonical_smiles": TRAIN_SMILES,
            "gap": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "mu": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
        }
    )
    path = tmp_path / "train.parquet"
    frame.to_parquet(path, index=False)

    records = tb._read_records(path)
    assert len(records) == len(TRAIN_SMILES)
    smile = tb._record_smiles(records[0])
    assert smile == "CCO"

    train_s, train_t, val_s, val_t, synth = tb.load_train_val(
        "qm9_intensive", path, path, target_names=["gap", "mu"]
    )
    assert synth is False
    assert len(train_s) == len(TRAIN_SMILES)
    assert train_t is not None and len(train_t[0]) == 2


def test_resolve_amp_defaults_on_cpu() -> None:
    import argparse

    import train_baselines as tb
    import torch

    dtype, enabled, scaler = tb._resolve_amp(argparse.Namespace(amp="auto"), torch.device("cpu"))
    assert dtype == "none"
    assert enabled is False
    assert scaler is None


def test_effective_batch_size_derives_grad_accum() -> None:
    import argparse

    import train_baselines as tb

    args = argparse.Namespace(grad_accum_steps=1, effective_batch_size=10, batch_size=4)
    assert tb.resolve_grad_accum_steps(args) == 3
    args.effective_batch_size = None
    args.grad_accum_steps = 2
    assert tb.resolve_grad_accum_steps(args) == 2


def test_grad_accum_and_effective_batch_in_metrics(tmp_path: Path) -> None:
    train, val = _lm_dataset(tmp_path)
    out = tmp_path / "out"
    argv = _base_args("causal_lm", train, val, out)
    argv += ["--grad-accum-steps", "2", "--effective-batch-size", "6"]
    assert _run_cli("train_baselines", argv) == 0
    (metrics_path,) = out.glob("metrics_causal_lm__*.json")
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert metrics["grad_accum_steps"] == 2
    assert metrics["amp_dtype"] == "none"
    assert "truncated_frac" in metrics


def test_save_predictions_schema_and_done_marker(tmp_path: Path) -> None:
    pd = pytest.importorskip("pandas")
    train, val = _lm_dataset(tmp_path)
    out = tmp_path / "out"
    argv = _base_args("causal_lm", train, val, out)
    argv += ["--save-predictions", "--run-name", "lm_pred_test"]
    assert _run_cli("train_baselines", argv) == 0

    preds = pd.read_parquet(out / "preds_lm_pred_test.parquet")
    assert list(preds.columns) == PREDICTION_COLUMNS
    assert len(preds) == len(VAL_SMILES)
    assert set(preds["target_name"]) == {"lm"}
    assert preds["y_true"].isna().all()

    done = json.loads((out / "lm_pred_test.DONE.json").read_text(encoding="utf-8"))
    assert done["status"] == "complete"
    for key in ("preds_file", "metrics_file", "total_train_flops", "tokens_seen", "peak_vram_mb", "wall_sec"):
        assert key in done
    assert Path(done["preds_file"]).exists()
    assert Path(done["metrics_file"]).exists()


def test_targets_override_controls_regression_and_predictions(tmp_path: Path) -> None:
    pd = pytest.importorskip("pandas")
    targets = {
        "gap": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        "mu": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
        "r2": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
    }
    train, val = _reg_dataset(tmp_path, targets)
    out = tmp_path / "out"
    argv = _base_args("qm9_intensive", train, val, out)
    argv += ["--targets", "gap,mu", "--save-predictions", "--run-name", "reg_targets"]
    assert _run_cli("train_baselines", argv) == 0

    metrics = json.loads((out / "metrics_reg_targets.json").read_text(encoding="utf-8"))
    assert metrics["target_names"] == ["gap", "mu"]
    assert set(metrics["val_mae_by_target"]) == {"gap", "mu"}

    preds = pd.read_parquet(out / "preds_reg_targets.parquet")
    assert list(preds.columns) == PREDICTION_COLUMNS
    assert set(preds["target_name"]) == {"gap", "mu"}
    assert len(preds) == len(VAL_SMILES) * 2


def test_truncation_guard_fails_loudly(tmp_path: Path) -> None:
    import train_baselines as tb

    long_smiles = ["C" * 60, "C" * 62]
    train = tmp_path / "train.jsonl"
    val = tmp_path / "val.jsonl"
    _write_jsonl(train, long_smiles, None)
    _write_jsonl(val, long_smiles, None)
    out = tmp_path / "out"
    argv = _base_args("causal_lm", train, val, out)
    argv[argv.index("--max-seq-len") + 1] = "8"
    argv += ["--max-truncation-frac", "0.0"]
    with pytest.raises(RuntimeError, match="Truncation guard tripped"):
        tb.main(argv)


def test_require_real_data_fails_on_synthetic(tmp_path: Path) -> None:
    import train_baselines as tb

    out = tmp_path / "out"
    argv = [
        "--task", "causal_lm",
        "--device", "cpu",
        "--preset", "tiny",
        "--max-steps", "1",
        "--data-dir", str(tmp_path / "empty_data"),
        "--dataset-name", "does_not_exist",
        "--require-real-data",
        "--output-dir", str(out),
    ]
    with pytest.raises(RuntimeError, match="require-real-data"):
        tb.main(argv)


def _write_synthetic_target_parquet(path: Path) -> None:
    pd = pytest.importorskip("pandas")
    frame = pd.DataFrame(
        {
            "canonical_smiles": TRAIN_SMILES,
            "gap": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "mu": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
            "is_synthetic_targets": [True] * len(TRAIN_SMILES),
        }
    )
    frame.to_parquet(path, index=False)


def test_is_synthetic_targets_parquet_fails_closed(tmp_path: Path) -> None:
    import train_baselines as tb

    train = tmp_path / "train.parquet"
    val = tmp_path / "val.parquet"
    _write_synthetic_target_parquet(train)
    _write_synthetic_target_parquet(val)

    smiles, targets, synth = tb.load_raw_data(
        "qm9_intensive", train, ["gap", "mu"], "demo"
    )
    assert smiles and targets is not None
    assert synth is True

    out = tmp_path / "out"
    argv = _base_args("qm9_intensive", train, val, out) + ["--require-real-data"]
    with pytest.raises(RuntimeError, match="require-real-data"):
        tb.main(argv)

    # The explicit opt-in must override the fail-closed guard.
    out_ok = tmp_path / "out_ok"
    argv_ok = _base_args("qm9_intensive", train, val, out_ok) + [
        "--require-real-data",
        "--allow-synthetic-data",
    ]
    assert tb.main(argv_ok) == 0


def test_config_hash_is_deterministic_and_config_sensitive() -> None:
    import train_baselines as tb

    base = tb.build_parser().parse_args(
        [
            "--task", "qm9_intensive",
            "--tokenizer", "canonical",
            "--pos-encoding", "rope",
            "--arch", "causal",
            "--targets", "gap,mu",
            "--preset", "tiny",
            "--iso-flops", "1e9",
            "--seed", "3",
            "--max-seq-len", "128",
        ]
    )
    base.target_names = tb.resolve_target_names(base.task, base.targets)
    first = tb.compute_config_hash(base, "qm9")
    second = tb.compute_config_hash(base, "qm9")
    assert first == second
    assert len(first) == 64

    base.max_seq_len = 256
    assert tb.compute_config_hash(base, "qm9") != first
    base.max_seq_len = 128
    assert tb.compute_config_hash(base, "other_dataset") != first


def test_done_marker_config_hash_and_resume(tmp_path: Path) -> None:
    import train_baselines as tb

    train, val = _lm_dataset(tmp_path)
    out = tmp_path / "out"
    argv = _base_args("causal_lm", train, val, out) + [
        "--save-predictions",
        "--run-name",
        "hash_run",
    ]
    assert tb.main(argv) == 0

    done = json.loads((out / "hash_run.DONE.json").read_text(encoding="utf-8"))
    config_hash = done["config_hash"]
    assert isinstance(config_hash, str) and len(config_hash) == 64
    assert tb.resume_config_hash_matches("hash_run", out, config_hash) is True
    assert tb.resume_config_hash_matches("hash_run", out, "0" * 64) is False
    assert tb.resume_config_hash_matches("missing_run", out, config_hash) is False

    check_argv = _base_args("causal_lm", train, val, out) + [
        "--run-name",
        "hash_run",
        "--check-done",
    ]
    assert tb.main(check_argv) == 0

    # A changed config must make the DONE marker stale (exit code 1, no reuse).
    stale_argv = list(check_argv)
    stale_argv[stale_argv.index("--max-seq-len") + 1] = "80"
    assert tb.main(stale_argv) == 1


def test_done_marker_invalidated_on_data_rebuild(tmp_path: Path) -> None:
    import train_baselines as tb

    train, val = _lm_dataset(tmp_path)
    out = tmp_path / "out"
    run_argv = _base_args("causal_lm", train, val, out) + [
        "--save-predictions",
        "--run-name",
        "rebuild_run",
    ]
    assert tb.main(run_argv) == 0

    check_argv = _base_args("causal_lm", train, val, out) + [
        "--run-name",
        "rebuild_run",
        "--check-done",
    ]
    assert tb.main(check_argv) == 0

    # Rebuilding the training split changes its bytes (and fingerprint), so the
    # stale DONE marker must be rejected on the next --check-done.
    original = train.read_text(encoding="utf-8")
    train.write_text(original + "\n", encoding="utf-8")
    assert tb.main(check_argv) == 1


def test_token_codec_caches_tokens() -> None:
    import train_baselines as tb

    class CountingBackend:
        def __init__(self) -> None:
            self.calls: list[str] = []

        def tokenize(self, smiles: str) -> list[str]:
            self.calls.append(smiles)
            return list(smiles)

    codec = tb.TokenCodec("canonical")
    backend = CountingBackend()
    codec.backend = backend

    codec.build_vocab(["CCO", "c1ccccc1", "CCO"])
    codec.encode_ids("CCO")
    codec.encode_ids("c1ccccc1")
    codec.encode_ids("CCN")

    # Exactly one backend tokenization per unique SMILES across vocabulary
    # construction and encoding (no redundant RDKit/graph traversals).
    assert backend.calls.count("CCO") == 1
    assert backend.calls.count("c1ccccc1") == 1
    assert backend.calls.count("CCN") == 1
    assert len(backend.calls) == 3



def test_preflight_check_passes_on_cpu(tmp_path: Path) -> None:
    import preflight_check

    code = preflight_check.main(
        [
            "--device", "cpu",
            "--preset", "tiny",
            "--batch-size", "2",
            "--max-seq-len", "16",
            "--amp", "none",
            "--skip-data-check",
            "--json-out", str(tmp_path / "preflight.json"),
        ]
    )
    assert code == 0
    payload = json.loads((tmp_path / "preflight.json").read_text(encoding="utf-8"))
    assert payload["status"] == "PASS"


def test_preflight_dataset_integrity_and_leak_check(tmp_path: Path) -> None:
    import preflight_check

    base = tmp_path / "data" / "processed" / "demo"
    base.mkdir(parents=True)
    _write_jsonl(base / "train.jsonl", TRAIN_SMILES, None)
    _write_jsonl(base / "val.jsonl", VAL_SMILES, None)
    checks = preflight_check.check_dataset(tmp_path / "data", "demo")
    assert all(c["status"] != "FAIL" for c in checks)
    assert any(c["check"].endswith("no_leak") for c in checks)


def test_bash_script_syntax() -> None:
    script = REPO_ROOT / "scripts" / "run_stage1_2_gpu.sh"
    result = subprocess.run(
        [_usable_bash(), "-n", script.as_posix()],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_sh_and_ps1_driver_parity() -> None:
    sh = (REPO_ROOT / "scripts" / "run_stage1_2_gpu.sh").read_text(encoding="utf-8")
    ps1 = (REPO_ROOT / "scripts" / "run_stage1_2_gpu.ps1").read_text(encoding="utf-8")
    for token in (
        "smoke",
        "causal_priority",
        "full_baselines",
        "stage5",
        "molwarp",
        "MOLWARP_MICRO_BATCH",
        "EFFECTIVE_BATCH_SIZE",
        "MAX_SEQ_LEN",
        "ISO_FLOPS",
        "BUDGET_SEC",
        "DATA_DIR",
        "OUT_DIR",
        "FIGURES_DIR",
        "FORCE",
        "OFFLINE",
        "qm9_c7h10o2",
        "qm9_scaffold",
        "zinc250k",
        "macrocycles",
        "preflight_check.py",
        "DONE.json",
        "diagnose_failures.py",
        "plot_results.py",
    ):
        assert token in sh, f"missing {token!r} in bash driver"
        assert token in ps1, f"missing {token!r} in PowerShell driver"
    for tokenizer in (
        "canonical", "rcm", "spectral", "bfs", "randomized", "adversarial",
        "smirk_gpe", "spe", "ape", "atom_in_smiles", "selfies", "safe",
    ):
        assert tokenizer in sh and tokenizer in ps1, tokenizer
    # ZINC250k has no real regression targets under --require-real-data, so the
    # unsupported ZINC XGBoost arm must be gone from both drivers.
    assert "zinc250k__classical_xgb" not in sh
    assert "zinc250k__classical_xgb" not in ps1
