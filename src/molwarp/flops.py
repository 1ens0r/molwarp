"""Exact iso-FLOPs compute accounting for molwarp (MATH_SPEC Section 7).

The canonical estimator used throughout the codebase is::

    FLOPs = 6 * P * N_tok + 12 * L * d_model * sum_b (B_b * S_b ** 2)

where ``P`` is the parameter count (embedding + non-embedding), ``N_tok`` is
the number of training tokens processed, ``L`` is the number of Transformer
layers, ``d_model`` is the residual width, and ``B_b`` / ``S_b`` are the batch
size and sequence length at step ``b``.

The :class:`FLOPsAccountant` records per-step statistics so a training loop can
report ``tokens_processed``, ``param_count``, the sequence-length distribution
(mean / p95 / max), ``total_flops`` and ``peak_vram_mb`` in one structured dict.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

__all__ = [
    "FLOPsAccountant",
    "IsoFLOPsAccountant",
    "compute_flops",
    "compute_iso_flops",
    "count_parameters",
    "count_params",
    "count_trainable_parameters",
    "estimate_training_flops",
    "peak_vram_mb",
    "reset_peak_vram",
    "seq_len_stats",
]


def count_parameters(model: Any) -> int:
    """Return the total number of parameters in a PyTorch module (or 0)."""
    if model is None:
        return 0
    if hasattr(model, "parameters"):
        return int(sum(p.numel() for p in model.parameters()))
    if isinstance(model, int):
        return int(model)
    raise TypeError(f"Cannot count parameters of object of type {type(model)!r}")


def count_trainable_parameters(model: Any) -> int:
    """Return the number of trainable parameters in a PyTorch module."""
    if model is None:
        return 0
    if not hasattr(model, "parameters"):
        raise TypeError(f"Cannot inspect parameters of object of type {type(model)!r}")
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


# Backwards-compatible short alias used by some scripts.
count_params = count_parameters


def _percentile(sorted_values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile matching ``numpy.percentile`` defaults."""
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    if q <= 0:
        return float(sorted_values[0])
    if q >= 100:
        return float(sorted_values[-1])
    pos = (len(sorted_values) - 1) * (q / 100.0)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_values[lo])
    frac = pos - lo
    return float(sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac)


def seq_len_stats(lengths: Iterable[int]) -> dict[str, float]:
    """Return ``mean`` / ``p95`` / ``max`` sequence-length statistics."""
    vals = sorted(float(x) for x in lengths)
    if not vals:
        return {"mean_seq_len": 0.0, "p95_seq_len": 0.0, "max_seq_len": 0.0}
    return {
        "mean_seq_len": float(sum(vals) / len(vals)),
        "p95_seq_len": _percentile(vals, 95.0),
        "max_seq_len": float(vals[-1]),
    }


def estimate_training_flops(
    param_count: int,
    tokens_processed: int,
    n_layers: int,
    d_model: int,
    attention_seq_sq: float,
) -> float:
    """Compute the exact Section 7 FLOPs estimate.

    ``attention_seq_sq`` is ``sum_b B_b * S_b ** 2``.
    """
    linear_flops = 6.0 * float(param_count) * float(tokens_processed)
    attention_flops = 12.0 * float(n_layers) * float(d_model) * float(attention_seq_sq)
    return linear_flops + attention_flops


# Alternate public name used by callers that prefer an explicit signature.
def compute_flops(
    param_count: int,
    tokens_processed: int,
    n_layers: int,
    d_model: int,
    attention_seq_sq: float,
) -> float:
    """Alias of :func:`estimate_training_flops`."""
    return estimate_training_flops(
        param_count=param_count,
        tokens_processed=tokens_processed,
        n_layers=n_layers,
        d_model=d_model,
        attention_seq_sq=attention_seq_sq,
    )


compute_iso_flops = compute_flops


def peak_vram_mb(device: Any = None) -> float:
    """Return peak allocated CUDA memory in MiB (0.0 when unavailable)."""
    try:
        import torch  # noqa: PLC0415 - optional dependency on CPU-only hosts
    except Exception:  # pragma: no cover - torch is always present in training
        return 0.0
    if not torch.cuda.is_available():
        return 0.0
    try:
        if device is not None:
            return float(torch.cuda.max_memory_allocated(device)) / (1024.0**2)
        return float(torch.cuda.max_memory_allocated()) / (1024.0**2)
    except Exception:  # pragma: no cover
        return 0.0


def reset_peak_vram(device: Any = None) -> None:
    """Reset CUDA peak-memory counters so ``peak_vram_mb`` reflects this run."""
    try:
        import torch  # noqa: PLC0415
    except Exception:  # pragma: no cover
        return
    if not torch.cuda.is_available():
        return
    try:
        if device is not None:
            torch.cuda.reset_peak_memory_stats(device)
        else:
            torch.cuda.reset_peak_memory_stats()
    except Exception:  # pragma: no cover
        pass


@dataclass
class FLOPsAccountant:
    """Accumulate exact iso-FLOPs statistics over a training run."""

    param_count: int = 0
    n_layers: int = 0
    d_model: int = 0
    tokens_processed: int = 0
    attention_seq_sq: float = 0.0
    num_steps: int = 0
    seq_lengths: list[int] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.param_count = int(self.param_count)
        self.n_layers = int(self.n_layers)
        self.d_model = int(self.d_model)

    # ------------------------------------------------------------------ setup
    @classmethod
    def from_model(
        cls, model: Any, n_layers: int, d_model: int, param_count: int | None = None
    ) -> "FLOPsAccountant":
        p = count_parameters(model) if param_count is None else int(param_count)
        return cls(param_count=p, n_layers=int(n_layers), d_model=int(d_model))

    def reset(self) -> None:
        self.tokens_processed = 0
        self.attention_seq_sq = 0.0
        self.num_steps = 0
        self.seq_lengths.clear()

    # -------------------------------------------------------------- recording
    def record_step(
        self,
        batch_size: int,
        seq_len: int | Sequence[int],
        attention_mask: Any = None,
    ) -> int:
        """Record one optimizer/training step and return tokens added.

        ``seq_len`` may be a scalar (all sequences padded to the same length) or
        a per-example sequence-length sequence (variable-length batching). When
        an ``attention_mask`` is supplied its per-row sum is used as the true
        token length so padding never inflates the FLOP accounting.
        """
        if isinstance(seq_len, (list, tuple)):
            lengths = [int(x) for x in seq_len]
            if attention_mask is not None and hasattr(attention_mask, "sum"):
                lengths = [int(v) for v in attention_mask.sum(dim=-1).tolist()]
            bs = len(lengths) if batch_size is None else int(batch_size)
            n_tokens = int(sum(lengths))
            self.attention_seq_sq += float(sum(length * length for length in lengths))
            self.seq_lengths.extend(lengths)
        else:
            bs = int(batch_size)
            sl = int(seq_len)
            if attention_mask is not None and hasattr(attention_mask, "sum"):
                n_tokens = int(attention_mask.sum().item())
                per_row = [int(v) for v in attention_mask.sum(dim=-1).tolist()]
                self.attention_seq_sq += float(sum(v * v for v in per_row))
                self.seq_lengths.extend(per_row)
            else:
                n_tokens = bs * sl
                self.attention_seq_sq += float(bs * sl * sl)
                self.seq_lengths.extend([sl] * bs)
        self.tokens_processed += n_tokens
        self.num_steps += 1
        return n_tokens

    # Alias for API discoverability.
    record_batch = record_step
    add_step = record_step
    log_step = record_step

    # ---------------------------------------------------------------- results
    @property
    def linear_flops(self) -> float:
        return 6.0 * float(self.param_count) * float(self.tokens_processed)

    @property
    def attention_flops(self) -> float:
        return (
            12.0
            * float(self.n_layers)
            * float(self.d_model)
            * float(self.attention_seq_sq)
        )

    @property
    def total_flops(self) -> float:
        return self.linear_flops + self.attention_flops

    def summary(self, peak_vram_mb_value: float | None = None) -> dict[str, float]:
        """Return the structured metrics block required by MATH_SPEC Section 7."""
        stats = seq_len_stats(self.seq_lengths)
        vram = peak_vram_mb() if peak_vram_mb_value is None else float(peak_vram_mb_value)
        return {
            "tokens_processed": float(self.tokens_processed),
            "param_count": float(self.param_count),
            "mean_seq_len": stats["mean_seq_len"],
            "p95_seq_len": stats["p95_seq_len"],
            "max_seq_len": stats["max_seq_len"],
            "total_flops": float(self.total_flops),
            "peak_vram_mb": float(vram),
            "linear_flops": float(self.linear_flops),
            "attention_flops": float(self.attention_flops),
            "n_layers": float(self.n_layers),
            "d_model": float(self.d_model),
            "num_steps": float(self.num_steps),
        }

    # Common aliases.
    as_dict = summary
    get_summary = summary

    def ledger(self, **extra: Any) -> dict[str, Any]:
        """Return :meth:`summary` merged with arbitrary extra fields."""
        out: dict[str, Any] = dict(self.summary())
        out.update(extra)
        return out


# Explicit name mirroring the metric family.
IsoFLOPsAccountant = FLOPsAccountant
