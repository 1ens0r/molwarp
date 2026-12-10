"""Tests for molwarp model zoo, iso-FLOPs accounting and classical baseline."""

from __future__ import annotations

import importlib
import json
import math
import sys
from pathlib import Path

import pytest
import torch
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
EXPERIMENTS_DIR = REPO_ROOT / "experiments"
AUTORESEARCH_DIR = REPO_ROOT / "autoresearch"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(EXPERIMENTS_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS_DIR))
if str(AUTORESEARCH_DIR) not in sys.path:
    sys.path.insert(0, str(AUTORESEARCH_DIR))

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


BASELINE_TOKENIZER_NAMES = (
    "canonical",
    "canonical_smiles",
    "rcm",
    "spectral",
    "bfs",
    "randomized",
    "adversarial",
    "smirk_gpe",
    "selfies",
    "atom_in_smiles",
)


@pytest.mark.parametrize("name", BASELINE_TOKENIZER_NAMES)
def test_token_codec_resolves_all_baseline_names(name: str) -> None:
    pytest.importorskip("rdkit")
    import train_baselines as tb

    codec = tb.TokenCodec(name)
    assert codec.is_fallback is False, f"{name} fell back to the glyph tokenizer"
    assert codec.tokens("C[C@H](N)C(=O)O")


def test_direct_train_val_loading_zero_leakage(tmp_path: Path) -> None:
    pytest.importorskip("rdkit")
    import train_baselines as tb

    train = ["CCO", "c1ccccc1", "CC(=O)O"]
    val = ["CCN(CC)CC", "C1CCCCC1"]
    train_path = tmp_path / "track_b_train.jsonl"
    val_path = tmp_path / "track_b_val.jsonl"
    train_path.write_text(
        "\n".join(json.dumps({"canonical_smiles": s}) for s in train) + "\n",
        encoding="utf-8",
    )
    val_path.write_text(
        "\n".join(json.dumps({"canonical_smiles": s}) for s in val) + "\n",
        encoding="utf-8",
    )

    # Sibling track_b_val.jsonl is auto-detected from track_b_train.jsonl.
    tr_s, tr_t, va_s, va_t, synth = tb.load_train_val("causal_lm", train_path)
    assert synth is False
    assert tr_s == train and va_s == val
    assert set(tr_s).isdisjoint(va_s)
    assert tr_t is None and va_t is None

    # Explicit --val-path loads directly without reshuffling either.
    tr_s2, _, va_s2, _, synth2 = tb.load_train_val("causal_lm", train_path, val_path)
    assert synth2 is False
    assert tr_s2 == train and va_s2 == val

    with pytest.raises(FileNotFoundError):
        tb.load_train_val("causal_lm", train_path, tmp_path / "missing.jsonl")


def test_bin_index_maps_distances_to_bins() -> None:
    import mechanistic_probe as mp

    idx = mp.bin_index(np.array([[1, 2], [4, 9]], dtype=float))
    # 1->0, 2->1, 4->3, anything >=5 clipped into the last bin.
    assert idx.tolist() == [[0, 1], [3, 4]]


def test_attention_mass_by_distance_is_row_normalized() -> None:
    import mechanistic_probe as mp

    attn = np.array(
        [
            [0.1, 0.6, 0.3],
            [0.5, 0.1, 0.4],
            [0.2, 0.3, 0.5],
        ]
    )
    dist = np.array(
        [
            [0.0, 1.0, 3.0],
            [1.0, 0.0, 5.0],
            [3.0, 5.0, 0.0],
        ]
    )
    shares = mp.attention_mass_by_distance(attn, dist)
    # Self-attention is excluded and each row is renormalized over its valid
    # targets; the aggregate is the mean row distribution over 5 bins.
    assert shares.sum() == pytest.approx(1.0)
    assert shares[0] == pytest.approx(1.2222 / 3.0, abs=1e-4)
    assert shares[1] == pytest.approx(0.0, abs=1e-12)
    assert shares[2] == pytest.approx(0.7333 / 3.0, abs=1e-4)
    assert shares[3] == pytest.approx(0.0, abs=1e-12)
    assert shares[4] == pytest.approx(1.0444 / 3.0, abs=1e-4)


def test_attention_mass_ignores_unmapped_tokens() -> None:
    import mechanistic_probe as mp

    attn = np.array([[0.2, 0.5, 0.3], [0.4, 0.3, 0.3], [0.1, 0.1, 0.8]])
    dist = np.array(
        [
            [0.0, np.nan, 2.0],  # column 1 is a structural glyph, not an atom
            [np.nan, 0.0, 2.0],
            [2.0, np.nan, 0.0],
        ]
    )
    shares = mp.attention_mass_by_distance(attn, dist)
    assert np.isfinite(shares).all()
    assert shares.sum() == pytest.approx(1.0)
    assert shares[0] == pytest.approx(0.0, abs=1e-12)  # no distance-1 targets
    assert shares[1] == pytest.approx(1.0, abs=1e-6)   # everything else is d=2


def test_token_graph_distances_match_smiles_chain() -> None:
    pytest.importorskip("rdkit")
    import mechanistic_probe as mp
    from rdkit import Chem

    mol = Chem.MolFromSmiles("CCO")
    tokens = ["C", "C", "O"]
    dist = mp.token_graph_distances(mol, tokens)
    expected = np.array([[0.0, 1.0, 2.0], [1.0, 0.0, 1.0], [2.0, 1.0, 0.0]])
    assert np.allclose(dist, expected)


def test_batch_flops_matches_accountant() -> None:
    pytest.importorskip("rdkit")
    import train_baselines as tb

    mask = torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1]])
    acc = FLOPsAccountant(param_count=1234, n_layers=3, d_model=16)
    probe = tb._batch_flops(acc, 2, 4, mask)
    acc.record_step(2, 4, mask)
    assert probe == pytest.approx(acc.total_flops)


@pytest.mark.parametrize("arch", ["causal", "mlm"])
def test_iso_flops_cap_is_hard(tmp_path: Path, arch: str) -> None:
    """The --iso-flops budget must stop training, not just one batch.

    Regression: the cap used to break only the inner batch loop, so the outer
    epoch loop restarted and total_flops ran ~5x past the configured budget.
    """
    pytest.importorskip("rdkit")
    import train_baselines as tb

    cap = 3e8
    out_dir = tmp_path / "results"
    rc = tb.main(
        [
            "--task", "causal_lm",
            "--tokenizer", "canonical",
            "--pos-encoding", "rope",
            "--arch", arch,
            "--device", "cpu",
            "--preset", "tiny",
            "--budget-sec", "120",
            "--max-seq-len", "64",
            "--batch-size", "8",
            "--iso-flops", str(cap),
            "--output-dir", str(out_dir),
        ]
    )
    assert rc == 0

    (path,) = sorted(out_dir.glob("causal_lm__*.json"))
    metrics = json.loads(path.read_text(encoding="utf-8"))
    assert metrics["stop_reason"] == "iso_flops"
    assert metrics["num_steps"] > 0
    # Never start a step that would overshoot the cap.
    assert metrics["total_flops"] <= cap


def test_attention_distance_correlation_accepts_all_mask_ranks() -> None:
    seq = 5
    dist = (
        torch.arange(seq).unsqueeze(0) - torch.arange(seq).unsqueeze(1)
    ).abs().float()
    attn = torch.softmax(-dist, dim=-1).unsqueeze(0).unsqueeze(0)
    masks = (
        torch.ones(seq, seq, dtype=torch.bool),
        torch.ones(1, seq, dtype=torch.bool),
        torch.ones(1, seq, seq, dtype=torch.bool),
        torch.ones(1, 1, seq, seq, dtype=torch.bool),
    )
    for mask in masks:
        corr = attention_distance_correlation(attn, dist, mask=mask)
        assert len(corr) == 1
        assert math.isfinite(corr[0])


def test_attention_distance_correlation_mask_kind_auto_3d_is_pairwise() -> None:
    seq = 5
    dist = (
        torch.arange(seq).unsqueeze(0) - torch.arange(seq).unsqueeze(1)
    ).abs().float()
    # 3-D attention is [H, S, S]; a square 2-D mask is unambiguously pairwise.
    attn = torch.softmax(-dist, dim=-1).unsqueeze(0)
    mask = torch.ones(seq, seq, dtype=torch.bool)

    auto = attention_distance_correlation(attn, dist, mask=mask)
    pairwise = attention_distance_correlation(attn, dist, mask=mask, mask_kind="pairwise")
    assert auto == pairwise


def test_attention_distance_correlation_mask_kind_disambiguates_b_equals_s() -> None:
    torch.manual_seed(0)
    seq = 3
    dist = torch.arange(seq).float().unsqueeze(0) - torch.arange(seq).float().unsqueeze(1)
    dist = dist.abs()
    attn = torch.rand(seq, 1, seq, seq)  # [B, H, S, S] with B == S
    token_mask = torch.ones(seq, seq, dtype=torch.bool)
    token_mask[0, :] = False  # batch 0 has no valid tokens

    auto = attention_distance_correlation(attn, dist, mask=token_mask)
    pairwise = attention_distance_correlation(
        attn, dist, mask=token_mask, mask_kind="pairwise"
    )
    token = attention_distance_correlation(
        attn, dist, mask=token_mask, mask_kind="token"
    )

    assert auto == pairwise  # auto preserves the historical pairwise choice
    assert math.isfinite(token[0])
    assert token != pairwise

    with pytest.raises(ValueError):
        attention_distance_correlation(attn, dist, mask=token_mask, mask_kind="bogus")


def test_tied_embeddings_keep_padding_row_zero() -> None:
    model = _make_model("rope", "causal", tie_embeddings=True)
    assert model.lm_head is not None
    assert model.lm_head.weight is model.embedding.weight
    pad = model.embedding.padding_idx
    assert pad is not None
    assert torch.count_nonzero(model.embedding.weight[pad]).item() == 0


def test_causal_lm_flop_accounting_uses_s_minus_one() -> None:
    pytest.importorskip("rdkit")
    import train_baselines as tb

    train = ["CCO", "CCN"]
    val = ["CCO"]
    codec = tb.TokenCodec("canonical")
    codec.build_vocab(train)
    args = tb.build_parser().parse_args(
        [
            "--task", "causal_lm",
            "--tokenizer", "canonical",
            "--pos-encoding", "rope",
            "--arch", "causal",
            "--device", "cpu",
            "--preset", "tiny",
            "--budget-sec", "60",
            "--max-steps", "1",
            "--max-seq-len", "32",
            "--batch-size", "8",
            "--amp", "none",
            "--seed", "0",
        ]
    )
    metrics = tb.train_language_model(
        args, codec, train, val, torch.device("cpu")
    )
    expected = sum(
        len(codec.encode_ids(smiles, add_special_tokens=True)) - 1
        for smiles in train
    )
    assert int(metrics["tokens_processed"]) == expected


def test_csv_bom_does_not_trigger_synthetic_fallback(tmp_path: Path) -> None:
    import train_baselines as tb

    path = tmp_path / "bom.csv"
    path.write_bytes(b"\xef\xbb\xbfsmiles\nCCO\nCCN\n")
    smiles, targets, synthetic = tb.load_raw_data("causal_lm", path)
    assert smiles == ["CCO", "CCN"]
    assert targets is None
    assert synthetic is False


@pytest.mark.parametrize(
    "module_name",
    [
        "eval_track_a",
        "eval_track_b",
        "prepare_splits",
        "run_cpu_distortion_baselines",
    ],
)
def test_test_split_path_guards_check_all_components(module_name: str) -> None:
    guard = importlib.import_module(module_name)._assert_not_test_path
    bad_paths = (
        Path("data/locked_test/val.smi"),
        Path("data/tests/val.smi"),
        Path("data/test/val.smi"),
        Path("tests/frozen.parquet"),
        Path("track_b_test.jsonl"),
        Path("test_split.smi"),
        Path(r"D:\data\locked_test\val.smi"),
    )
    for path in bad_paths:
        with pytest.raises(RuntimeError):
            guard(path)
    guard(Path("data/splits/track_a_val.smi"))

