"""Act I Phase 1 harness audit regression tests.

Covers the stopping rule (1a), UNK/truncation parity (1c/1d), the
``--batch-tokens`` optimization confound (1f) and full determinism (1g) of the
``experiments/train_baselines.py`` trainer.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
EXPERIMENTS_DIR = REPO_ROOT / "experiments"
for _path in (SRC_DIR, EXPERIMENTS_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))


TRAIN_SMILES = [
    "CCO",
    "CC(=O)O",
    "c1ccccc1",
    "CCN(CC)CC",
    "C1CCCCC1",
    "CCCCO",
    "CC(C)C",
    "COc1ccccc1",
    "O=C(O)CCCC(=O)O",
    "OCC1OC(O)C(O)C(O)C1O",
    "C[C@H](N)C(=O)O",
    "C/C=C\\C",
    "FC(F)(F)c1ccc(Cl)cc1",
    "c1ccc2[nH]ccc2c1",
    "CC(=O)Nc1ccc(O)cc1",
    "N#Cc1ccc(cc1)C(=O)N",
    "C1CC2CCC1CC2",
    "O=C1NC(=O)C(=O)N1",
    "c1ccc(cc1)-c1ccccc1",
    "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
    "O=C(O)c1ccccc1O",
    "CN1C=NC2=C1C(=O)N(C)C(=O)N2C",
    "C1=CC2=CC=CC=C2C=C1",
    "CCCCCCCC",
]

VAL_SMILES = [
    "C[C@@H](N)C(=O)O",
    "[Na+].[O-]C(=O)C",
    "Cl[Pt](Cl)(N)N",
    "[13CH4]",
    "C/C=C/C",
    "CC(=O)[O-]",
    "N[C@@H](Cc1ccccc1)C(=O)O",
    "c1ccc(cc1)S(=O)(=O)N",
]


def _write_jsonl(path: Path, smiles: list[str]) -> None:
    path.write_text(
        "\n".join(json.dumps({"canonical_smiles": s}) for s in smiles) + "\n",
        encoding="utf-8",
    )


def _datasets(tmp_path: Path) -> tuple[Path, Path]:
    train = tmp_path / "train.jsonl"
    val = tmp_path / "val.jsonl"
    _write_jsonl(train, TRAIN_SMILES)
    _write_jsonl(val, VAL_SMILES)
    return train, val


def _base_lm_args(train: Path, val: Path, out_dir: Path) -> list[str]:
    return [
        "--task", "causal_lm",
        "--tokenizer", "canonical",
        "--pos-encoding", "rope",
        "--arch", "causal",
        "--device", "cpu",
        "--preset", "tiny",
        "--batch-size", "4",
        "--max-seq-len", "128",
        "--amp", "none",
        "--seed", "7",
        "--dropout", "0.0",
        "--data-path", str(train),
        "--val-path", str(val),
        "--output-dir", str(out_dir),
    ]


def test_a_stopping_rule_raises_and_writes_no_done(tmp_path: Path) -> None:
    """1(a): an unreachable iso-FLOPs budget + tiny wall clock must fail hard."""
    import train_baselines as tb

    train, val = _datasets(tmp_path)
    out = tmp_path / "out"
    argv = _base_lm_args(train, val, out) + [
        "--iso-flops", "1e18",
        "--budget-sec", "1",
        "--run-name", "incomplete_flops",
        "--save-predictions",
    ]
    with pytest.raises(RuntimeError, match="iso-FLOPs"):
        tb.main(argv)

    # The DONE marker must never be written for an incomplete iso-FLOPs run.
    assert not (out / "incomplete_flops.DONE.json").exists()


def test_c_val_unk_is_zero_for_lossless_tokenizers() -> None:
    """1(c): static/closed vocabs must not spuriously <unk> unseen valid val."""
    pytest.importorskip("rdkit")
    import train_baselines as tb

    for name in ("molwarp", "canonical"):
        codec = tb.TokenCodec(name, seed=0)
        codec.build_vocab(TRAIN_SMILES)
        unk_count, unk_rate = tb._unk_stats(codec, VAL_SMILES)
        assert unk_count == 0, name
        assert unk_rate == 0.0


def test_d_truncation_guard_strict_under_iso_flops(tmp_path: Path) -> None:
    """1(d): >0.5% truncation must raise even when --iso-flops is set."""
    import train_baselines as tb

    long_smiles = ["C" * 60, "C" * 62, "C" * 58, "C" * 64, "CC" * 40]
    train = tmp_path / "train.jsonl"
    val = tmp_path / "val.jsonl"
    _write_jsonl(train, long_smiles)
    _write_jsonl(val, long_smiles)

    out = tmp_path / "out"
    argv = _base_lm_args(train, val, out) + [
        "--max-seq-len", "8",
        "--iso-flops", "1e9",
        "--max-steps", "1",
    ]
    with pytest.raises(RuntimeError, match="Truncation guard tripped"):
        tb.main(argv)


def _run_batch_tokens(tmp_path: Path, tokenizer: str) -> dict:
    import train_baselines as tb

    train, val = _datasets(tmp_path)
    out = tmp_path / f"out_{tokenizer}"
    run_name = f"bt_{tokenizer}"
    argv = _base_lm_args(train, val, out) + [
        "--tokenizer", tokenizer,
        "--max-steps", "3",
        "--batch-tokens", "256",
        "--run-name", run_name,
    ]
    assert tb.main(argv) == 0
    return json.loads((out / f"metrics_{run_name}.json").read_text(encoding="utf-8"))


def test_f_batch_tokens_matches_across_fidelity(tmp_path: Path) -> None:
    """1(f): --batch-tokens gives ~equal tokens/optimizer-step across tokenizers."""
    pytest.importorskip("rdkit")
    import train_baselines as tb

    canonical = _run_batch_tokens(tmp_path, "canonical")
    molwarp = _run_batch_tokens(tmp_path, "molwarp")

    for metrics in (canonical, molwarp):
        assert metrics["batch_tokens"] == 256
        assert metrics["optimizer_steps"] == 3
        assert metrics["microbatch_steps"] >= metrics["optimizer_steps"]
        mean = metrics["mean_tokens_per_optimizer_step"]
        # Budget must actually be reached and the exact token bookkeeping must
        # agree with tokens_processed / optimizer_steps.
        assert mean >= 256.0
        assert mean == pytest.approx(
            float(metrics["tokens_processed"]) / metrics["optimizer_steps"], rel=1e-6
        )
        assert metrics["std_tokens_per_optimizer_step"] >= 0.0
        assert metrics["mean_tokens_per_microbatch"] > 0.0

    a = canonical["mean_tokens_per_optimizer_step"]
    b = molwarp["mean_tokens_per_optimizer_step"]
    assert abs(a - b) / max(a, b) < 0.35, (a, b)


def _capture_run(tokenizer: str, seed: int):
    import torch
    import train_baselines as tb

    args = tb.build_parser().parse_args(
        [
            "--task", "causal_lm",
            "--tokenizer", tokenizer,
            "--pos-encoding", "rope",
            "--arch", "causal",
            "--device", "cpu",
            "--preset", "tiny",
            "--batch-size", "4",
            "--max-seq-len", "64",
            "--max-steps", "50",
            "--amp", "none",
            "--seed", str(seed),
            "--dropout", "0.0",
            "--lr-schedule", "constant",
        ]
    )
    args.target_names = tb.resolve_target_names(args.task, args.targets)
    args.data_path = None
    args.val_path = None
    args.dataset_name = "synthetic"
    args._explicit_truncation = False
    args.dropout = 0.0

    codec = tb.TokenCodec(tokenizer, seed=seed)
    codec.build_vocab(TRAIN_SMILES)
    metrics, model = tb.train_language_model(
        args, codec, TRAIN_SMILES, VAL_SMILES, torch.device("cpu"), capture_model=True
    )
    state = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
    return metrics, state


@pytest.mark.parametrize("tokenizer", ["canonical", "randomized"])
def test_g_determinism_is_bit_for_bit(tokenizer: str) -> None:
    """1(g): back-to-back runs must reproduce metrics and final weights exactly."""
    pytest.importorskip("rdkit")
    import torch

    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        metrics_a, state_a = _capture_run(tokenizer, 123)
        metrics_b, state_b = _capture_run(tokenizer, 123)
    finally:
        torch.set_num_threads(previous_threads)

    assert metrics_a["val_bp_atom"] == metrics_b["val_bp_atom"]
    assert metrics_a["total_flops"] == metrics_b["total_flops"]
    assert metrics_a["tokens_processed"] == metrics_b["tokens_processed"]
    assert metrics_a["optimizer_steps"] == metrics_b["optimizer_steps"] == 50

    assert set(state_a) == set(state_b)
    for name in state_a:
        assert torch.equal(state_a[name], state_b[name]), name
