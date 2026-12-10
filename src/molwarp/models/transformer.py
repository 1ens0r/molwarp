"""Self-contained MolWarp Transformer for iso-FLOPs molecular baselines.

Supports the full Phase 1-2 ablation matrix required by ``GEMINI.md`` and
``docs/MATH_SPEC.md``:

* ``pos_encoding`` in ``{"rope", "alibi", "nope"}``
* ``arch`` in ``{"causal", "mlm"}`` (GPT-style causal vs. bidirectional MLM)
* ``freeze_encoder=True`` random-encoder control
* attention-vs-distance probing hooks
* vocabulary-independent ``val_bp_atom`` (validation bits per heavy atom)
* QM9 intensive 6-target regression head
  (``mu, alpha, gap, homo, lumo, r2``)

The implementation is dependency-free beyond PyTorch (no ``transformers``
imports) so it runs identically on CPU and GPU.
"""

from __future__ import annotations

import math
from typing import Callable, Iterable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "MolWarpTransformer",
    "QM9_TARGETS",
    "QM9_TARGET_INDEX",
    "attention_distance_correlation",
    "bits_per_heavy_atom",
    "build_model",
    "cross_entropy_bits",
]

QM9_TARGETS: tuple[str, ...] = ("mu", "alpha", "gap", "homo", "lumo", "r2")
QM9_TARGET_INDEX: dict[str, int] = {name: i for i, name in enumerate(QM9_TARGETS)}


# ---------------------------------------------------------------------------
# Positional encodings
# ---------------------------------------------------------------------------
class RotaryEmbedding(nn.Module):
    """Minimal rotary positional embedding (RoPE) applied to Q/K."""

    def __init__(self, dim: int, max_seq_len: int = 1024, base: float = 10000.0) -> None:
        super().__init__()
        if dim % 2 != 0:
            raise ValueError(f"RoPE requires an even head dim, got {dim}")
        self.dim = int(dim)
        self.max_seq_len = int(max_seq_len)
        self.base = float(base)
        inv_freq = 1.0 / (self.base ** (torch.arange(0, self.dim, 2).float() / self.dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._cache: tuple[torch.Tensor, torch.Tensor] | None = None
        self._cache_key: tuple[int, torch.device, torch.dtype] | None = None

    def _build(self, seq_len: int, device: torch.device, dtype: torch.dtype):
        key = (seq_len, device, dtype)
        if self._cache is not None and self._cache_key == key:
            return self._cache
        positions = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(positions, self.inv_freq.to(device=device))
        emb = torch.cat((freqs, freqs), dim=-1)  # [S, dim]
        cache = (emb.cos().to(dtype), emb.sin().to(dtype))
        self._cache = cache
        self._cache_key = key
        return cache

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        half = x.shape[-1] // 2
        x1 = x[..., :half]
        x2 = x[..., half:]
        return torch.cat((-x2, x1), dim=-1)

    def forward(self, q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        seq_len = q.shape[-2]
        cos, sin = self._build(seq_len, q.device, q.dtype)
        cos = cos.unsqueeze(0).unsqueeze(0)
        sin = sin.unsqueeze(0).unsqueeze(0)
        q_out = (q * cos) + (self._rotate_half(q) * sin)
        k_out = (k * cos) + (self._rotate_half(k) * sin)
        return q_out, k_out


def _alibi_slopes(n_heads: int) -> torch.Tensor:
    """Standard ALiBi geometric slopes, one per attention head."""
    ratio = 2.0 ** (-8.0 / max(n_heads, 1))
    return torch.tensor([ratio ** (i + 1) for i in range(n_heads)], dtype=torch.float32)


# ---------------------------------------------------------------------------
# Attention block
# ---------------------------------------------------------------------------
class _SelfAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        pos_encoding: str,
        max_seq_len: int,
        dropout: float,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.pos_encoding = pos_encoding
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.qkv = nn.Linear(self.d_model, 3 * self.d_model)
        self.proj = nn.Linear(self.d_model, self.d_model)
        self.dropout = nn.Dropout(dropout)

        self.rope = (
            RotaryEmbedding(self.head_dim, max_seq_len=max_seq_len)
            if pos_encoding == "rope"
            else None
        )
        if pos_encoding == "alibi":
            self.register_buffer("alibi_slopes", _alibi_slopes(self.n_heads), persistent=False)
        else:
            self.alibi_slopes = None

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
        causal: bool = True,
        probe_store: list[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        if self.rope is not None:
            q, k = self.rope(q, k)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # [B,H,S,S]

        if self.alibi_slopes is not None:
            positions = torch.arange(seq_len, device=x.device)
            dist = (positions[:, None] - positions[None, :]).abs().to(x.dtype)
            bias = -self.alibi_slopes.to(x.device, x.dtype)[:, None, None] * dist[None, None]
            scores = scores + bias

        if causal:
            future = torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool).triu(1)
            scores = scores.masked_fill(future[None, None], float("-inf"))

        if key_padding_mask is not None:
            pad = key_padding_mask.to(torch.bool)[:, None, None, :]
            scores = scores.masked_fill(pad, float("-inf"))

        attn = F.softmax(scores, dim=-1)
        attn = torch.nan_to_num(attn, nan=0.0)

        if probe_store is not None:
            probe_store.append(attn.detach().float())

        attn = self.dropout(attn)
        out = torch.matmul(attn, v)  # [B,H,S,Dh]
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        return self.proj(out)


class _TransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        pos_encoding: str,
        max_seq_len: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = _SelfAttention(d_model, n_heads, pos_encoding, max_seq_len, dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: torch.Tensor | None,
        causal: bool,
        probe_store: list[torch.Tensor] | None,
    ) -> torch.Tensor:
        x = x + self.attn(
            self.norm1(x), key_padding_mask=key_padding_mask, causal=causal, probe_store=probe_store
        )
        x = x + self.ff(self.norm2(x))
        return x


# ---------------------------------------------------------------------------
# Loss / probing helpers
# ---------------------------------------------------------------------------
def _heavy_atom_total(heavy_atom_counts: Sequence[int] | torch.Tensor) -> int:
    """Exact integer sum of heavy-atom counts (used as the bp-atom denominator).

    Kept as a small helper so the split between tokenization/loss code and the
    denominator is testable: ``bits_per_heavy_atom`` must divide the *same*
    total heavy atoms regardless of how a molecule was tokenized.
    """
    if isinstance(heavy_atom_counts, torch.Tensor):
        return int(heavy_atom_counts.sum().item())
    return int(sum(int(x) for x in heavy_atom_counts))


def cross_entropy_bits(
    logits: torch.Tensor, labels: torch.Tensor, ignore_index: int = -100
) -> torch.Tensor:
    """Total cross-entropy in **bits** (summed over non-ignored positions).

    NLL is computed in nats with ``F.cross_entropy(reduction="sum")`` and then
    converted with the exact factor ``1 / math.log(2.0)``.  Positions whose
    label equals ``ignore_index`` (default ``-100``) contribute neither loss
    nor token count, so BOS tokens and PAD positions are excluded while EOS
    tokens (which carry a real label) are included.
    """
    vocab = logits.shape[-1]
    nll_nats = F.cross_entropy(
        logits.reshape(-1, vocab),
        labels.reshape(-1),
        ignore_index=ignore_index,
        reduction="sum",
    )
    return nll_nats / math.log(2.0)


def bits_per_heavy_atom(
    logits: torch.Tensor,
    labels: torch.Tensor,
    heavy_atom_counts: Sequence[int] | torch.Tensor,
    ignore_index: int = -100,
) -> float:
    """Vocabulary-independent ``val_bp_atom`` = validation bits / heavy atoms.

    Exact by construction: total bits come from :func:`cross_entropy_bits`
    (nats / ``math.log(2.0)``, masked with ``ignore_index``), and the
    denominator is the exact integer heavy-atom total.  Because the numerator
    is the *total* sequence NLL, a lossless re-tokenization that preserves the
    probability of each molecule yields an identical value.
    """
    total_atoms = _heavy_atom_total(heavy_atom_counts)
    total_bits = float(cross_entropy_bits(logits, labels, ignore_index=ignore_index).item())
    return total_bits / max(total_atoms, 1)


def attention_distance_correlation(
    attention: torch.Tensor | Sequence[torch.Tensor],
    distances: torch.Tensor,
    mask: torch.Tensor | None = None,
    mask_kind: str = "auto",
) -> list[float]:
    """Pearson correlation between attention weights and graph/token distances.

    ``attention`` is ``[B, H, S, S]`` (or a list of per-layer such tensors, in
    which case layer/head correlations are averaged into one value per head).
    ``distances`` is ``[B, S, S]`` or ``[S, S]``. Returns one correlation per
    attention head (``nan`` when a head has constant inputs).

    ``mask_kind`` disambiguates a 2-D mask whose shape is ambiguous when
    ``B == S``:

    * ``"auto"`` (default) preserves the historical behaviour: a
      ``[S, S]``-shaped mask is treated as pairwise (and a ``[B, S]`` one as a
      per-token mask).  For a 3-D ``[H, S, S]`` attention tensor a square mask
      is therefore always pairwise.
    * ``"pairwise"`` forces a pairwise ``[S, S]`` interpretation.
    * ``"token"`` forces a per-token ``[B, S]`` interpretation (its outer
      product is used as the pairwise validity mask).
    """
    if mask_kind not in ("auto", "token", "pairwise"):
        raise ValueError(f"Unknown mask_kind={mask_kind!r}")
    if isinstance(attention, (list, tuple)):
        stacked = torch.stack([a.float() for a in attention], dim=0)
        attention = stacked.mean(dim=0)
    if not isinstance(attention, torch.Tensor):
        raise TypeError("attention must be a Tensor or list of Tensors")
    attn = attention.detach().float()
    if attn.dim() == 3:
        attn = attn.unsqueeze(0)
    if attn.dim() != 4:
        raise ValueError(
            "attention must be [B, H, S, S] or [H, S, S] after batching"
        )
    dist = distances.detach().float()
    if dist.dim() == 2:
        dist = dist.unsqueeze(0).expand(attn.shape[0], -1, -1)
    dist = dist.unsqueeze(1).expand(-1, attn.shape[1], -1, -1)

    if mask is not None:
        valid = mask.detach().to(torch.bool)
        if valid.dim() == 1:
            valid = valid.unsqueeze(0)
        if valid.dim() == 2:
            is_pairwise_shape = tuple(valid.shape) == (attn.shape[-2], attn.shape[-1])
            is_token_shape = valid.shape[-1] == attn.shape[-1] and valid.shape[0] in (
                1,
                attn.shape[0],
            )
            if mask_kind == "pairwise" or (
                mask_kind == "auto" and is_pairwise_shape
            ):
                if not is_pairwise_shape:
                    raise ValueError(
                        "pairwise mask must be [S, S] compatible with attention"
                    )
                # Pairwise [S, S] mask.
                valid = valid.unsqueeze(0).unsqueeze(0)
            elif mask_kind == "token" or is_token_shape:
                if not is_token_shape:
                    raise ValueError(
                        "token mask must be [B, S] or [S] compatible with attention"
                    )
                # Key/valid-token mask [B, S] (or [S]); form its outer product.
                valid = valid.unsqueeze(1).unsqueeze(-1) & valid.unsqueeze(1).unsqueeze(2)
            else:
                raise ValueError(
                    "2-D mask must be [S, S] or [B, S] compatible with attention"
                )
        elif valid.dim() == 3:
            if tuple(valid.shape[-2:]) != (attn.shape[-2], attn.shape[-1]):
                raise ValueError(
                    "3-D mask must be [B, S, S] compatible with attention"
                )
            valid = valid.unsqueeze(1)
        elif valid.dim() == 4:
            if tuple(valid.shape[-2:]) != (attn.shape[-2], attn.shape[-1]):
                raise ValueError(
                    "4-D mask must be [B, H, S, S] compatible with attention"
                )
        else:
            raise ValueError("mask must be 1-D, 2-D, 3-D, or 4-D")
        try:
            valid = valid.expand(
                attn.shape[0], attn.shape[1], attn.shape[-2], attn.shape[-1]
            )
        except RuntimeError as exc:
            raise ValueError(
                "mask cannot broadcast to the attention batch/head shape"
            ) from exc
        valid = valid & valid.transpose(-1, -2)
    else:
        valid = torch.ones_like(attn, dtype=torch.bool)

    per_head: list[float] = []
    for h in range(attn.shape[1]):
        a = attn[:, h][valid[:, h]]
        d = dist[:, h][valid[:, h]]
        if a.numel() < 2:
            per_head.append(float("nan"))
            continue
        a = a - a.mean()
        d = d - d.mean()
        denom = float(a.norm().item()) * float(d.norm().item())
        if denom <= 1e-12:
            per_head.append(float("nan"))
        else:
            per_head.append(float((a * d).sum().item() / denom))
    return per_head


# ---------------------------------------------------------------------------
# Full model
# ---------------------------------------------------------------------------
class MolWarpTransformer(nn.Module):
    """Configurable molecular Transformer for LM and QM9 regression baselines."""

    PRESETS: dict[str, dict[str, int]] = {
        "tiny": {"d_model": 64, "n_layers": 2, "n_heads": 4, "d_ff": 256, "max_seq_len": 512},
        "10m": {"d_model": 320, "n_layers": 8, "n_heads": 8, "d_ff": 1280, "max_seq_len": 512},
        "30m": {"d_model": 512, "n_layers": 10, "n_heads": 8, "d_ff": 2048, "max_seq_len": 512},
    }

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 64,
        n_layers: int = 2,
        n_heads: int = 4,
        d_ff: int = 256,
        max_seq_len: int = 512,
        pos_encoding: str = "rope",
        arch: str = "causal",
        dropout: float = 0.0,
        task: str | None = None,
        freeze_encoder: bool = False,
        num_regression_targets: int = 6,
        pad_token_id: int = 0,
        tie_embeddings: bool = False,
    ) -> None:
        super().__init__()
        pos_encoding = str(pos_encoding).lower()
        arch = str(arch).lower()
        if pos_encoding not in ("rope", "alibi", "nope"):
            raise ValueError(f"Unknown pos_encoding={pos_encoding!r}")
        if arch not in ("causal", "mlm"):
            raise ValueError(f"Unknown arch={arch!r}")
        if task is None:
            task = "causal_lm" if arch == "causal" else "mlm"
        task = str(task).lower()
        if task not in ("causal_lm", "mlm", "qm9_intensive"):
            raise ValueError(f"Unknown task={task!r}")

        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        self.n_layers = int(n_layers)
        self.n_heads = int(n_heads)
        self.d_ff = int(d_ff)
        self.max_seq_len = int(max_seq_len)
        self.pos_encoding = pos_encoding
        self.arch = arch
        self.task = task
        self.pad_token_id = int(pad_token_id)
        self.num_regression_targets = int(num_regression_targets)
        self.freeze_encoder = bool(freeze_encoder)

        # Build (and initialize) the encoder stack *before* the vocabulary-sized
        # embedding and heads.  This keeps the RNG draws for
        # ``blocks``/``final_norm`` independent of ``vocab_size``: two models
        # created with the same seed but different vocabularies receive
        # bit-identical body weights.
        self.blocks = nn.ModuleList(
            [
                _TransformerBlock(
                    self.d_model, self.n_heads, self.d_ff, self.pos_encoding, self.max_seq_len, dropout
                )
                for _ in range(self.n_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(self.d_model)
        # Initialize the body *before* constructing vocabulary-sized modules and
        # before any other RNG consumer.  ``self.apply`` re-inits from the global
        # RNG state, so doing it here guarantees the body weights depend only on
        # the seed and architecture, never on ``vocab_size``.
        self.blocks.apply(self._init_weights)
        self.final_norm.apply(self._init_weights)

        self.embedding = nn.Embedding(self.vocab_size, self.d_model, padding_idx=self.pad_token_id)
        self.embed_dropout = nn.Dropout(dropout)

        if self.task in ("causal_lm", "mlm"):
            self.lm_head = nn.Linear(self.d_model, self.vocab_size, bias=False)
            if tie_embeddings:
                self.lm_head.weight = self.embedding.weight
            self.regression_head = None
        else:
            self.lm_head = None
            self.regression_head = nn.Sequential(
                nn.Linear(self.d_model, self.d_model),
                nn.GELU(),
                nn.Linear(self.d_model, self.num_regression_targets),
            )

        # Initialize the vocabulary lookup and heads (body is already fixed).
        self.embedding.apply(self._init_weights)
        if self.lm_head is not None and not tie_embeddings:
            self.lm_head.apply(self._init_weights)
        if self.regression_head is not None:
            self.regression_head.apply(self._init_weights)

        if self.freeze_encoder:
            for module in (self.embedding, self.blocks, self.final_norm):
                for p in module.parameters():
                    p.requires_grad_(False)

        # Attention-vs-distance probe configuration.
        self._probe_enabled = False
        self._probe_store: list[torch.Tensor] = []
        self._probe_callbacks: list[Callable[[int, torch.Tensor, torch.Tensor], None]] = []

        if tie_embeddings and self.embedding.padding_idx is not None:
            # The tied ``lm_head`` shares this weight; keep the padding row zero.
            with torch.no_grad():
                self.embedding.weight[self.embedding.padding_idx].zero_()

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.padding_idx is not None:
                with torch.no_grad():
                    module.weight[module.padding_idx].zero_()

    @classmethod
    def from_preset(cls, preset: str, vocab_size: int, **overrides) -> "MolWarpTransformer":
        if preset not in cls.PRESETS:
            raise ValueError(f"Unknown preset={preset!r}; choose from {sorted(cls.PRESETS)}")
        cfg = dict(cls.PRESETS[preset])
        cfg.update(overrides)
        return cls(vocab_size=vocab_size, **cfg)

    @property
    def param_count(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    @property
    def param_count_total(self) -> int:
        """All unique parameters (tied embedding/head storage counted once)."""
        return self.param_count

    @property
    def param_count_embedding(self) -> int:
        """Sparse embedding-lookup parameters (``V * d_model``)."""
        return int(self.embedding.weight.numel())

    @property
    def param_count_lm_head(self) -> int:
        """Dense LM-projection parameters (``V * d_model``), or 0 if absent."""
        if self.lm_head is None:
            return 0
        return int(self.lm_head.weight.numel())

    @property
    def param_count_regression_head(self) -> int:
        """Parameters in the QM9 regression head, or 0 if absent."""
        if self.regression_head is None:
            return 0
        return int(sum(p.numel() for p in self.regression_head.parameters()))

    @property
    def param_count_non_embed(self) -> int:
        """Unique non-embedding parameters (``total - embedding``)."""
        return int(self.param_count_total - self.param_count_embedding)

    def param_breakdown(self) -> dict[str, int]:
        """Return the dense/sparse/per-sequence parameter breakdown.

        Delegates to :func:`molwarp.flops.count_linear_parameters` so the model
        and the FLOPs accountant always agree on which parameters are charged
        per token, per sequence, or not at all (sparse embedding lookups).
        """
        from molwarp.flops import count_linear_parameters  # local import: avoid cycle

        return count_linear_parameters(self)

    @property
    def is_causal(self) -> bool:
        return self.arch == "causal"

    def _key_padding_mask(
        self, attention_mask: torch.Tensor | None, seq_len: int, device: torch.device
    ) -> torch.Tensor | None:
        if attention_mask is None:
            return None
        mask = attention_mask.to(device)
        if mask.dtype == torch.bool:
            return ~mask
        return mask == 0

    # ------------------------------------------------------------- probe API
    def enable_attention_probe(self, enabled: bool = True, clear: bool = True) -> None:
        self._probe_enabled = bool(enabled)
        if clear:
            self._probe_store = []

    def clear_attention_probe(self) -> None:
        self._probe_store = []

    def get_attention_probe(self) -> list[torch.Tensor]:
        """Return per-layer attention probabilities from the last forward pass."""
        return list(self._probe_store)

    def register_attention_probe_hook(
        self, callback: Callable[[int, torch.Tensor, torch.Tensor], None]
    ) -> None:
        """Register ``callback(layer_idx, attention_probs, input_ids)``."""
        self._probe_callbacks.append(callback)

    # ---------------------------------------------------------------- forward
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if input_ids.dim() != 2:
            raise ValueError(f"input_ids must be [B, S], got {tuple(input_ids.shape)}")
        bsz, seq_len = input_ids.shape
        if seq_len > self.max_seq_len:
            raise ValueError(f"Sequence length {seq_len} exceeds max_seq_len {self.max_seq_len}")

        key_padding_mask = self._key_padding_mask(attention_mask, seq_len, input_ids.device)

        x = self.embed_dropout(self.embedding(input_ids))
        if self._probe_enabled:
            self._probe_store = []
            store: list[torch.Tensor] | None = self._probe_store
        else:
            store = None

        for layer_idx, block in enumerate(self.blocks):
            x = block(x, key_padding_mask=key_padding_mask, causal=self.is_causal, probe_store=store)
            if store is not None and self._probe_callbacks:
                for cb in self._probe_callbacks:
                    cb(layer_idx, store[-1], input_ids)

        x = self.final_norm(x)

        if self.task == "qm9_intensive":
            if key_padding_mask is not None:
                keep = (~key_padding_mask).to(x.dtype).unsqueeze(-1)
                pooled = (x * keep).sum(dim=1) / keep.sum(dim=1).clamp(min=1.0)
            else:
                pooled = x.mean(dim=1)
            return self.regression_head(pooled)

        assert self.lm_head is not None
        return self.lm_head(x)

    # ------------------------------------------------------------------ loss
    def lm_loss(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        ignore_index: int = -100,
        reduction: str = "mean",
    ) -> torch.Tensor:
        return F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            labels.reshape(-1),
            ignore_index=ignore_index,
            reduction=reduction,
        )

    def val_bp_atom(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        heavy_atom_counts: Sequence[int] | torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        ignore_index: int = -100,
    ) -> float:
        """Validation bits-per-heavy-atom for an LM forward pass."""
        logits = self.forward(input_ids, attention_mask=attention_mask)
        return bits_per_heavy_atom(
            logits, labels, heavy_atom_counts, ignore_index=ignore_index
        )


def build_model(preset: str = "tiny", vocab_size: int = 128, **kwargs) -> MolWarpTransformer:
    """Convenience constructor mirroring ``MolWarpTransformer.from_preset``."""
    return MolWarpTransformer.from_preset(preset, vocab_size=vocab_size, **kwargs)
