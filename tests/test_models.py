"""Tests for molwarp model zoo, iso-FLOPs accounting and classical baseline."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from molwarp.flops import (  # noqa: E402
    FLOPsAccountant,
    count_parameters,
    peak_vram_mb,
    seq_len_stats,
)
from molwarp.models.transformer import (  # noqa: E402
    MolWarpTransformer,
    attention_distance_correlation,
    bits_per_heavy_atom,
)


POS_ENCODINGS = ("rope", "alibi", "nope")
ARCHS = ("causal", "mlm")


def _make_model(pos_encoding: str, arch: str, **kwargs) -> MolWarpTransformer:
    task = "causal_lm" if arch == "causal" else "mlm"
    return MolWarpTransformer(
        vocab_size=24,
        d_model=16,
        n_layers=2,
        n_heads=2,
        d_ff=32,
        max_seq_len=16,
        pos_encoding=pos_encoding,
        arch=arch,
        task=task,
        dropout=0.0,
        **kwargs,
    )


@pytest.mark.parametrize("pos_encoding", POS_ENCODINGS)
@pytest.mark.parametrize("arch", ARCHS)
def test_forward_backward_all_six_configs(pos_encoding: str, arch: str) -> None:
    torch.manual_seed(0)
    model = _make_model(pos_encoding, arch)
    input_ids = torch.randint(4, 24, (2, 8))
    attention_mask = torch.ones(2, 8, dtype=torch.long)
    attention_mask[1, -2:] = 0

    logits = model(input_ids, attention_mask=attention_mask)
    assert logits.shape == (2, 8, 24)
    assert torch.isfinite(logits).all()

    loss = logits.float().pow(2).mean()
    loss.backward()

    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert any(g is not None and torch.isfinite(g).all() and g.abs().sum() > 0 for g in grads)


def test_causal_and_mlm_masking_semantics() -> None:
    torch.manual_seed(1)
    causal = _make_model("nope", "causal").eval()
    mlm = _make_model("nope", "mlm").eval()
    ids = torch.randint(4, 24, (1, 6))

    with torch.no_grad():
        ac = causal.get_attention_probe()
        causal.enable_attention_probe()
        causal(ids)
        causal_attn = causal.get_attention_probe()[0]

        mlm.enable_attention_probe()
        mlm(ids)
        mlm_attn = mlm.get_attention_probe()[0]

    assert ac == []
    # Causal attention cannot look at future tokens.
    upper = torch.triu(torch.ones(6, 6, dtype=torch.bool), diagonal=1)
    assert torch.allclose(causal_attn[0, 0][upper], torch.zeros_like(causal_attn[0, 0][upper]))
    # Bidirectional attention is dense (no strict upper-triangular zeros).
    assert (mlm_attn[0, 0][upper] > 0).any()


def test_attention_distance_probe() -> None:
    torch.manual_seed(2)
    # Perfectly anti-correlated toy attention: nearby tokens attend more.
    seq = 5
    dist = torch.arange(seq).unsqueeze(0) - torch.arange(seq).unsqueeze(1)
    dist = dist.abs().float()
    attn = torch.softmax(-dist, dim=-1).unsqueeze(0).unsqueeze(0)
    corr = attention_distance_correlation(attn, dist)
    assert len(corr) == 1
    assert corr[0] < 0.0


def test_freeze_encoder_keeps_head_trainable() -> None:
    model = _make_model("rope", "causal", freeze_encoder=True)
    assert all(not p.requires_grad for p in model.embedding.parameters())
    assert all(not p.requires_grad for p in model.blocks.parameters())
    assert all(p.requires_grad for p in model.lm_head.parameters())


def test_exact_iso_flops_accounting() -> None:
    acc = FLOPsAccountant(param_count=1000, n_layers=2, d_model=8)
    acc.record_step(2, 5)
    acc.record_step(3, 7)

    assert acc.tokens_processed == 10 + 21
    assert acc.attention_seq_sq == pytest.approx(2 * 5**2 + 3 * 7**2)
    expected = 6 * 1000 * 31 + 12 * 2 * 8 * (2 * 25 + 3 * 49)
    assert acc.total_flops == pytest.approx(expected)
    assert acc.linear_flops == pytest.approx(6 * 1000 * 31)
    assert acc.attention_flops == pytest.approx(12 * 2 * 8 * 197)

    summary = acc.summary(peak_vram_mb_value=0.0)
    assert summary["tokens_processed"] == 31
    assert summary["param_count"] == 1000
    assert summary["mean_seq_len"] == pytest.approx(31 / 5)
    assert summary["p95_seq_len"] == pytest.approx(7.0)
    assert summary["max_seq_len"] == pytest.approx(7.0)
    assert summary["total_flops"] == pytest.approx(expected)
    assert "peak_vram_mb" in summary and summary["peak_vram_mb"] == 0.0


def test_flops_with_attention_mask_ignores_padding() -> None:
    acc = FLOPsAccountant(param_count=10, n_layers=1, d_model=4)
    mask = torch.tensor([[1, 1, 0], [1, 1, 1]])
    acc.record_step(2, 3, attention_mask=mask)
    assert acc.tokens_processed == 5
    assert acc.attention_seq_sq == pytest.approx(2**2 + 3**2)


def test_seq_len_stats_and_param_count() -> None:
    stats = seq_len_stats([1, 2, 3, 4, 5])
    assert stats["mean_seq_len"] == pytest.approx(3.0)
    assert stats["p95_seq_len"] == pytest.approx(4.8)
    assert stats["max_seq_len"] == 5.0
    assert count_parameters(_make_model("rope", "causal")) > 0
    # 0.0 on CPU-only hosts, but always a finite non-negative float.
    assert peak_vram_mb() >= 0.0


def test_val_bp_atom() -> None:
    torch.manual_seed(3)
    vocab = 5
    logits = torch.zeros(1, 3, vocab)
    labels = torch.tensor([[1, 2, -100]])
    bp_atom = bits_per_heavy_atom(logits, labels, heavy_atom_counts=[3])
    expected_bits = 2 * math.log(vocab) / math.log(2)
    assert bp_atom == pytest.approx(expected_bits / 3)

    model = _make_model("rope", "causal").eval()
    ids = torch.randint(4, 24, (1, 5))
    lm_labels = ids.clone()
    with torch.no_grad():
        value = model.val_bp_atom(ids, lm_labels, heavy_atom_counts=[4])
    assert math.isfinite(value) and value > 0.0


def test_qm9_regression_head_shape() -> None:
    torch.manual_seed(4)
    model = MolWarpTransformer(
        vocab_size=24,
        d_model=16,
        n_layers=1,
        n_heads=2,
        d_ff=32,
        max_seq_len=16,
        pos_encoding="alibi",
        arch="mlm",
        task="qm9_intensive",
        dropout=0.0,
    )
    ids = torch.randint(4, 24, (3, 7))
    mask = torch.ones(3, 7, dtype=torch.long)
    out = model(ids, attention_mask=mask)
    assert out.shape == (3, 6)
    out.sum().backward()


def test_classical_xgboost_baseline() -> None:
    pytest.importorskip("xgboost")
    pytest.importorskip("rdkit")
    from molwarp.models.classical import XGBoostBaseline, descriptor_names

    smiles = [
        "CCO",
        "CCCO",
        "CCCCO",
        "c1ccccc1",
        "CCOC(=O)C",
        "CC(=O)O",
        "CCN(CC)CC",
        "C1CCCCC1",
    ]
    targets = [
        [0.2, 30.0, 0.40, -0.30, 0.10, 120.0],
        [0.3, 45.0, 0.38, -0.29, 0.09, 150.0],
        [0.4, 60.0, 0.36, -0.28, 0.08, 180.0],
        [0.1, 75.0, 0.30, -0.25, 0.05, 210.0],
        [0.5, 90.0, 0.34, -0.27, 0.07, 240.0],
        [0.25, 40.0, 0.42, -0.31, 0.11, 140.0],
        [0.35, 55.0, 0.33, -0.26, 0.07, 170.0],
        [0.15, 48.0, 0.44, -0.32, 0.12, 160.0],
    ]
    clf = XGBoostBaseline(
        n_estimators=10, max_depth=2, n_jobs=1, random_state=0, tree_method="hist"
    )
    clf.fit(smiles, targets)
    assert clf.feature_dim == 2048 + len(descriptor_names())
    pred = clf.predict(smiles[:2])
    assert pred.shape == (2, 6)
    assert torch.isfinite(torch.tensor(pred)).all()
