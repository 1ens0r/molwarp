"""Phase 1b/1c/1d tests: exact iso-FLOPs, sparse embeddings, bp-atom, init parity."""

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
    count_linear_parameters,
)
from molwarp.models.transformer import (  # noqa: E402
    MolWarpTransformer,
    bits_per_heavy_atom,
    cross_entropy_bits,
)

BREAKDOWN_KEYS = (
    "param_count_total",
    "param_count_embedding",
    "param_count_non_embed",
    "param_count_lm_head",
    "param_count_regression_head",
    "param_count_body",
    "param_count_token",
    "per_sequence_param_count",
)


def _make_model(
    vocab_size: int,
    task: str,
    *,
    tie_embeddings: bool = False,
    d_model: int = 16,
    n_layers: int = 2,
    n_heads: int = 2,
    d_ff: int = 32,
    max_seq_len: int = 128,
    seed: int = 123,
) -> MolWarpTransformer:
    torch.manual_seed(seed)
    return MolWarpTransformer(
        vocab_size=vocab_size,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        d_ff=d_ff,
        max_seq_len=max_seq_len,
        task=task,
        dropout=0.0,
        tie_embeddings=tie_embeddings,
    )


def _hand_derived_flops(
    breakdown: dict[str, int], task: str, *, batch: int, seq_len: int, n_layers: int, d_model: int
) -> tuple[float, float]:
    """Return ``(linear_flops, attention_flops)`` for one recorded step.

    For ``causal_lm`` the caller passes the S-1 input length (the labels are the
    next-token shift).  Embedding lookups are charged zero dense FLOPs; the LM
    head is charged once per token; the regression head once per sequence.
    """
    if task == "causal_lm":
        token_params = breakdown["param_count_token"]
        linear = 6.0 * token_params * batch * seq_len
    else:
        body = breakdown["param_count_body"]
        reg = breakdown["param_count_regression_head"]
        linear = 6.0 * body * batch * seq_len + 6.0 * reg * batch
    attention = 12.0 * n_layers * d_model * batch * seq_len * seq_len
    return float(linear), float(attention)


def _relative_error(a: float, b: float) -> float:
    return abs(a - b) / max(abs(b), 1.0)


@pytest.mark.parametrize("vocab_size", [165, 2048])
@pytest.mark.parametrize("seq_len", [16, 64])
@pytest.mark.parametrize("task", ["causal_lm", "qm9_intensive"])
def test_from_model_flops_matches_hand_derivation(
    vocab_size: int, seq_len: int, task: str
) -> None:
    model = _make_model(vocab_size, task)
    breakdown = count_linear_parameters(model)
    assert breakdown == model.param_breakdown()

    accountant = FLOPsAccountant.from_model(model, model.n_layers, model.d_model)
    batch = 3
    input_len = seq_len - 1 if task == "causal_lm" else seq_len

    expected_linear, expected_attention = _hand_derived_flops(
        breakdown,
        task,
        batch=batch,
        seq_len=input_len,
        n_layers=model.n_layers,
        d_model=model.d_model,
    )
    expected_total = expected_linear + expected_attention

    accountant.record_step(batch, input_len)

    assert _relative_error(accountant.linear_flops, expected_linear) < 1e-9
    assert _relative_error(accountant.attention_flops, expected_attention) < 1e-9
    assert _relative_error(accountant.total_flops, expected_total) < 1e-9
    # The canonical 6*P*N term is driven by the dense token parameter count.
    assert accountant.param_count == breakdown["param_count_token"]

    summary = accountant.summary(peak_vram_mb_value=0.0)
    assert _relative_error(summary["linear_flops"], expected_linear) < 1e-9
    assert _relative_error(summary["attention_flops"], expected_attention) < 1e-9
    assert _relative_error(summary["total_flops"], expected_total) < 1e-9
    for key in BREAKDOWN_KEYS:
        assert summary[key] == float(breakdown[key])


def test_qm9_flops_are_vocab_invariant() -> None:
    small = _make_model(165, "qm9_intensive")
    large = _make_model(2048, "qm9_intensive")

    small_bd = count_linear_parameters(small)
    large_bd = count_linear_parameters(large)
    # Body/regression parameters are independent of vocabulary size.
    assert small_bd["param_count_body"] == large_bd["param_count_body"]
    assert small_bd["param_count_token"] == large_bd["param_count_token"]
    assert small_bd["param_count_token"] == small_bd["param_count_body"]
    assert small_bd["param_count_embedding"] != large_bd["param_count_embedding"]

    acc_small = FLOPsAccountant.from_model(small, small.n_layers, small.d_model)
    acc_large = FLOPsAccountant.from_model(large, large.n_layers, large.d_model)
    acc_small.record_step(4, 32)
    acc_large.record_step(4, 32)

    assert acc_small.total_flops == acc_large.total_flops
    assert acc_small.linear_flops == acc_large.linear_flops


@pytest.mark.parametrize("vocab_size", [165, 2048])
def test_tied_and_untied_causal_flops_identical(vocab_size: int) -> None:
    tied = _make_model(vocab_size, "causal_lm", tie_embeddings=True)
    untied = _make_model(vocab_size, "causal_lm", tie_embeddings=False)

    tied_bd = count_linear_parameters(tied)
    untied_bd = count_linear_parameters(untied)
    # A tied embedding shares storage, so total differs, but the dense projection
    # is charged exactly once in both cases.
    assert tied_bd["param_count_total"] != untied_bd["param_count_total"]
    assert tied_bd["param_count_token"] == untied_bd["param_count_token"]
    assert tied_bd["param_count_lm_head"] == untied_bd["param_count_lm_head"]

    acc_tied = FLOPsAccountant.from_model(tied, tied.n_layers, tied.d_model)
    acc_untied = FLOPsAccountant.from_model(untied, untied.n_layers, untied.d_model)
    acc_tied.record_step(2, 15)
    acc_untied.record_step(2, 15)

    assert acc_tied.total_flops == acc_untied.total_flops
    assert acc_tied.linear_flops == acc_untied.linear_flops


def test_sparse_embedding_lookups_are_not_charged_dense_flops() -> None:
    # Growing the vocabulary must not inflate a QM9 regression run (embedding
    # lookup is sparse; only the dense body/head matmuls are charged).
    acc = FLOPsAccountant.from_model(
        _make_model(2048, "qm9_intensive"), n_layers=2, d_model=16
    )
    bd = count_linear_parameters(_make_model(2048, "qm9_intensive"))
    acc.record_step(1, 8)
    dense_token_cost = 6.0 * bd["param_count_body"] * 8
    assert acc.linear_flops == pytest.approx(
        dense_token_cost + 6.0 * bd["param_count_regression_head"] * 1
    )
    # Embedding parameters (V * d_model) are entirely absent from the charge.
    assert acc.linear_flops < 6.0 * (bd["param_count_body"] + bd["param_count_embedding"]) * 8


# ---------------------------------------------------------------------------
# bits-per-heavy-atom exactness
# ---------------------------------------------------------------------------
def _distribution_logits(probs: list[float], dtype: torch.dtype = torch.float64) -> torch.Tensor:
    return torch.log(torch.tensor(probs, dtype=dtype))


def _tokenization_a(
    heavy_atoms: list[int], lengths: list[int]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Baseline tokenization: vocab 2, one token per step, oracle p=(0.7, 0.3)."""
    logits = _distribution_logits([0.7, 0.3]).reshape(1, 1, 2).expand(len(lengths), max(lengths), 2)
    labels = torch.full((len(lengths), max(lengths)), -100, dtype=torch.long)
    for m, length in enumerate(lengths):
        for t in range(length):
            labels[m, t] = (t + m) % 2
    return logits.clone(), labels


def _tokenization_b(
    heavy_atoms: list[int], lengths: list[int]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Lossless re-tokenization: each A token -> (choice, deterministic continuation).

    Vocab 4.  The first sub-token carries the full oracle probability of the A
    symbol; the second sub-token is a deterministic (probability-1) continuation
    indexed ``2 + choice``.  The total bit cost is therefore identical.
    """
    n_mol = len(lengths)
    max_steps = 2 * max(lengths)
    neg_inf = float("-inf")
    logits = torch.full((n_mol, max_steps, 4), neg_inf, dtype=torch.float64)
    labels = torch.full((n_mol, max_steps), -100, dtype=torch.long)
    log_p = [math.log(0.7), math.log(0.3)]
    for m, length in enumerate(lengths):
        for t in range(length):
            choice = (t + m) % 2
            first = 2 * t
            logits[m, first, 0] = log_p[0]
            logits[m, first, 1] = log_p[1]
            labels[m, first] = choice
            second = first + 1
            logits[m, second, 2 + choice] = 0.0
            labels[m, second] = 2 + choice
    return logits, labels


def test_bits_per_heavy_atom_invariant_under_lossless_retokenization() -> None:
    heavy_atoms = [4, 2, 7]
    lengths = [3, 5, 2]

    logits_a, labels_a = _tokenization_a(heavy_atoms, lengths)
    logits_b, labels_b = _tokenization_b(heavy_atoms, lengths)

    assert logits_a.shape[-1] == 2 and logits_b.shape[-1] == 4
    assert labels_b.shape[1] == 2 * labels_a.shape[1]

    bits_a = float(cross_entropy_bits(logits_a, labels_a).item())
    bits_b = float(cross_entropy_bits(logits_b, labels_b).item())
    # Identical total bits (the doubled deterministic sub-token costs 0 bits).
    assert bits_a == pytest.approx(bits_b, rel=0.0, abs=1e-12)

    bp_a = bits_per_heavy_atom(logits_a, labels_a, heavy_atoms)
    bp_b = bits_per_heavy_atom(logits_b, labels_b, heavy_atoms)
    assert bp_a == pytest.approx(bp_b, rel=0.0, abs=1e-12)


def test_cross_entropy_bits_masks_bos_eos_pad_and_uses_exact_log2() -> None:
    vocab = 8
    # Uniform logits -> exactly log2(vocab) bits per *included* position.
    logits = torch.zeros(1, 6, vocab, dtype=torch.float64)
    # BOS (index 0) excluded, real tokens + EOS included, PAD excluded.
    labels = torch.tensor([[-100, 1, 2, 3, -100, -100]])
    bits = float(cross_entropy_bits(logits, labels).item())
    expected_bits = 3.0 * math.log(vocab) / math.log(2.0)
    assert bits == pytest.approx(expected_bits, rel=1e-12, abs=1e-12)

    bp_atom = bits_per_heavy_atom(logits, labels, heavy_atom_counts=[3])
    assert bp_atom == pytest.approx(expected_bits / 3.0, rel=1e-12, abs=1e-12)


# ---------------------------------------------------------------------------
# Transformer block initialization parity
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("task", ["causal_lm", "qm9_intensive"])
def test_block_init_parity_across_vocab(task: str) -> None:
    small = _make_model(165, task, seed=99)
    large = _make_model(2048, task, seed=99)

    small_blocks = dict(small.blocks.named_parameters())
    large_blocks = dict(large.blocks.named_parameters())
    assert small_blocks.keys() == large_blocks.keys()
    for name, param in small_blocks.items():
        assert torch.equal(param, large_blocks[name]), name

    small_norm = dict(small.final_norm.named_parameters())
    large_norm = dict(large.final_norm.named_parameters())
    assert small_norm.keys() == large_norm.keys()
    for name, param in small_norm.items():
        assert torch.equal(param, large_norm[name]), name


@pytest.mark.parametrize("tie_embeddings", [False, True])
def test_padding_row_stays_zero(tie_embeddings: bool) -> None:
    model = _make_model(165, "causal_lm", tie_embeddings=tie_embeddings)
    pad = model.embedding.padding_idx
    assert pad is not None
    assert torch.count_nonzero(model.embedding.weight[pad]).item() == 0
    if tie_embeddings:
        assert model.lm_head is not None
        assert model.lm_head.weight is model.embedding.weight
