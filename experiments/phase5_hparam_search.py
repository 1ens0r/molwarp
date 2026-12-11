#!/usr/bin/env python3
"""Act III Phase 5: fair coarse-to-fine hyperparameter search + rank-flip audit.

The script carves a deterministic Bemis-Murcko scaffold-disjoint tuning split
strictly from ``<data>/processed/<dataset>/train.parquet`` and runs an identical
coarse-to-fine hyperparameter grid for every tokenizer under an exact,
tokenizer-independent iso-FLOPs budget.  Every run is logged, tokenizer rankings
are compared across learning rates and microbatch sizes, and the selected best
configuration per tokenizer is frozen for downstream phases.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
EXPERIMENTS_DIR = REPO_ROOT / "experiments"
for _path in (SRC_DIR, EXPERIMENTS_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from molwarp.flops import FLOPsAccountant  # noqa: E402
from molwarp.models.transformer import MolWarpTransformer  # noqa: E402

import train_baselines as tb  # noqa: E402

__all__ = [
    "DEFAULT_TOKENIZERS",
    "LR_GRID",
    "WARMUP_GRID",
    "WEIGHT_DECAY_GRID",
    "DROPOUT_GRID",
    "CSV_FIELDS",
    "build_evaluation_plan",
    "carve_tuning_split",
    "detect_rank_flips",
    "fit_length_matched_control",
    "load_dataset_train_smiles",
    "main",
    "make_codec",
    "run_search",
    "stage1_configs",
    "stage2_configs",
    "tokenizer_fertility",
    "train_and_evaluate",
]

DEFAULT_TOKENIZERS: tuple[str, ...] = (
    "molwarp_v2",
    "molwarp_v2_glyph",
    "molwarp_v1",
    "canonical",
    "length_matched_control",
    "atom_in_smiles",
    "selfies",
    "safe",
    "smirk_gpe",
    "spe",
    "ape",
)

LR_GRID: tuple[float, ...] = (1e-4, 3e-4, 1e-3, 3e-3)
WARMUP_GRID: tuple[float, ...] = (0.02, 0.05)
WEIGHT_DECAY_GRID: tuple[float, ...] = (0.0, 0.1)
DROPOUT_GRID: tuple[float, ...] = (0.0, 0.1)
DEFAULT_WARMUP = 0.05
DEFAULT_WEIGHT_DECAY = 0.0
DEFAULT_DROPOUT = 0.0

CSV_FIELDS: tuple[str, ...] = (
    "tokenizer",
    "stage",
    "lr",
    "warmup_frac",
    "weight_decay",
    "dropout",
    "batch_tokens",
    "val_bp_atom",
    "fertility",
    "vocab_size",
    "total_flops",
    "optimizer_steps",
    "mean_tokens_per_step",
    "val_unk_count",
    "stop_reason",
)

_CORPUS_FITTED: frozenset[str] = frozenset(
    {"molwarp_v2", "spe", "ape", "smirk_gpe", "length_matched_control"}
)
_TOKENIZER_ALIASES: dict[str, str] = {
    "molwarp_v1": "molwarp",
    "canonical": "canonical",
    "canonical_smiles": "canonical",
    "atom_in_smiles": "atom_in_smiles",
    "selfies": "selfies",
    "safe": "safe",
    "molwarp_v2_glyph": "molwarp_v2_glyph",
}


def _normalize_tokenizer(name: str) -> str:
    return re.sub(r"[\s\-]+", "_", str(name).strip().lower())


def parse_tokenizers(value: str | Sequence[str] | None) -> list[str]:
    """Resolve a comma-separated tokenizer list (``all`` -> default list)."""

    if value is None:
        value = "all"
    if isinstance(value, (list, tuple)):
        names = [str(item) for item in value]
    else:
        names = [part.strip() for part in str(value).split(",") if part.strip()]
    if len(names) == 1 and names[0].lower() == "all":
        return list(DEFAULT_TOKENIZERS)
    resolved: list[str] = []
    seen: set[str] = set()
    for name in names:
        key = _normalize_tokenizer(name)
        if key in seen:
            continue
        seen.add(key)
        resolved.append(key)
    return resolved


def parse_batch_tokens_grid(value: str | Sequence[int] | None) -> list[int]:
    if value is None:
        value = "1024,2048"
    if isinstance(value, (list, tuple)):
        items = [int(item) for item in value]
    else:
        items = [int(part.strip()) for part in str(value).split(",") if part.strip()]
    if not items or any(item <= 0 for item in items):
        raise ValueError("--batch-tokens-grid must contain positive integers")
    deduped: list[int] = []
    for item in items:
        if item not in deduped:
            deduped.append(item)
    return deduped


# ---------------------------------------------------------------------------
# Data loading and leakage-free tuning split
# ---------------------------------------------------------------------------
def dataset_train_path(data_dir: Path | str, dataset: str) -> Path:
    """Return ``<data-dir>/processed/<dataset>/train.parquet`` only."""

    return Path(data_dir) / "processed" / str(dataset) / "train.parquet"


def _canonical_and_inchikey(smiles: str) -> tuple[str | None, str]:
    try:
        from rdkit import Chem
        from rdkit.Chem import inchi
    except Exception:
        return tb._canonical(smiles), ""

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, ""
    canonical = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    try:
        inchikey = inchi.MolToInchiKey(mol)
    except Exception:
        inchikey = ""
    return canonical, inchikey


def load_dataset_train_smiles(train_path: Path | str) -> list[str]:
    """Load, canonicalize and deduplicate the training split's SMILES.

    Only the supplied ``train.parquet`` path is ever opened; validation and
    locked-test files are never referenced anywhere in this module.
    """

    path = Path(train_path)
    if not path.exists():
        raise FileNotFoundError(f"Training split not found: {path}")
    if path.name != "train.parquet":
        raise ValueError(f"Refusing to read non-training split: {path}")

    records = tb._read_records(path)
    seen: set[str] = set()
    smiles_out: list[str] = []
    for record in records:
        raw = tb._record_smiles(record)
        if not raw:
            continue
        canonical, inchikey = _canonical_and_inchikey(raw)
        if canonical is None:
            continue
        key = inchikey or canonical
        if canonical in seen or (inchikey and inchikey in seen) or key in seen:
            continue
        seen.add(canonical)
        if inchikey:
            seen.add(inchikey)
        smiles_out.append(canonical)
    smiles_out.sort()
    return smiles_out


def _scaffold(smiles: str) -> str:
    return tb._murcko(smiles)


def scaffold_set(smiles: Sequence[str]) -> set[str]:
    return {_scaffold(smi) for smi in smiles}


def carve_tuning_split(
    smiles: Sequence[str], val_fraction: float = 0.1, seed: int = 42
) -> tuple[list[str], list[str]]:
    """Deterministically split molecules into scaffold-disjoint train/val.

    Whole Bemis-Murcko scaffold groups are assigned to exactly one side, so the
    non-empty scaffold overlap is guaranteed to be zero.  Both sides are
    non-empty for any corpus with at least two scaffold groups.
    """

    unique = sorted({str(smi) for smi in smiles if smi})
    if len(unique) < 2:
        raise ValueError("Need at least two unique molecules to carve a tuning split")

    groups: dict[str, list[str]] = {}
    for smi in unique:
        groups.setdefault(_scaffold(smi), []).append(smi)
    if len(groups) < 2:
        raise ValueError(
            "Need at least two distinct Bemis-Murcko scaffolds to carve a "
            "leakage-free tuning split"
        )

    keys = sorted(groups)
    random.Random(int(seed)).shuffle(keys)
    target = max(1, int(math.ceil(float(val_fraction) * len(unique))))

    val: list[str] = []
    val_keys: set[str] = set()
    for key in keys:
        if len(val) >= target:
            break
        members = groups[key]
        if len(val) + len(members) >= len(unique):
            continue
        val.extend(members)
        val_keys.add(key)
    if not val:
        for key in keys:
            members = groups[key]
            if len(unique) - len(members) >= 1:
                val.extend(members)
                val_keys.add(key)
                break
    if not val:
        raise ValueError("Could not allocate a non-empty validation split")

    train = [smi for key in sorted(groups) if key not in val_keys for smi in groups[key]]
    val_out = sorted(val)
    train_out = sorted(train)
    if not train_out:
        raise ValueError("Tuning split left no training molecules")
    if scaffold_set(train_out) & scaffold_set(val_out):
        raise RuntimeError("Scaffold leakage detected while carving tuning split")
    return train_out, val_out


# ---------------------------------------------------------------------------
# Tokenizer fitting (train-only) and codecs
# ---------------------------------------------------------------------------
def _heavy_atom_count(smiles: str) -> int:
    try:
        from rdkit import Chem
    except Exception:
        return max(len(smiles), 1)
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return 1
    return max(int(mol.GetNumHeavyAtoms()), 1)


def tokenizer_fertility(codec: "tb.TokenCodec", smiles: Sequence[str]) -> float:
    if not smiles:
        return 0.0
    total_tokens = 0
    total_atoms = 0
    for smi in smiles:
        total_tokens += len(codec.tokens(smi))
        total_atoms += _heavy_atom_count(smi)
    return float(total_tokens) / float(max(total_atoms, 1))


def _length_matched_class():
    from molwarp.baselines import SpeTokenizer

    class LengthMatchedControlTokenizer(SpeTokenizer):
        """Generic frequency BPE over canonical SMILES (no LIFO transform)."""

        def __init__(self, vocab_limit: int = 512, corpus: Sequence[str] | None = None):
            super().__init__(vocab_limit=vocab_limit, corpus=corpus)
            self.name = "length_matched_control"

    return LengthMatchedControlTokenizer


def fit_length_matched_control(
    fit_smiles: Sequence[str],
    target_fertility: float,
    seed: int = 42,
    tolerance: float = 0.02,
) -> tuple[Any, dict[str, Any]]:
    """Fit a LIFO-free generic BPE whose fertility matches the target +/-2%.

    The vocabulary size is bisected because more merges monotonically reduce
    the token/atom ratio.  Fitting always uses *only* the supplied ``fit_smiles``
    corpus (zero leakage).
    """

    tokenizer_cls = _length_matched_class()
    lo, hi = 166, 2048
    cache: dict[int, tuple[Any, float]] = {}

    def build(limit: int) -> tuple[Any, float]:
        if limit not in cache:
            tokenizer = tokenizer_cls(vocab_limit=int(limit), corpus=list(fit_smiles))
            fertility = tokenizer_fertility(_wrap_backend(tokenizer), fit_smiles)
            cache[limit] = (tokenizer, fertility)
        return cache[limit]

    best: tuple[float, int, Any, float] | None = None
    for _ in range(12):
        if lo > hi:
            break
        mid = (lo + hi) // 2
        tokenizer, fertility = build(mid)
        error = abs(fertility - target_fertility) / max(abs(target_fertility), 1e-12)
        if best is None or error < best[0]:
            best = (error, mid, tokenizer, fertility)
        if error <= 0.005:
            break
        if fertility > target_fertility:
            lo = mid + 1
        else:
            hi = mid - 1

    for limit in (166, 2048):
        if limit in cache:
            continue
        tokenizer, fertility = build(limit)
        error = abs(fertility - target_fertility) / max(abs(target_fertility), 1e-12)
        if best is None or error < best[0]:
            best = (error, limit, tokenizer, fertility)

    assert best is not None
    error, limit, tokenizer, fertility = best
    info = {
        "target_fertility": float(target_fertility),
        "achieved_fertility": float(fertility),
        "relative_error": float(error),
        "matched_within_tolerance": bool(error <= tolerance),
        "vocab_limit": int(limit),
        "seed": int(seed),
    }
    return tokenizer, info


def _wrap_backend(backend: Any) -> "tb.TokenCodec":
    codec = tb.TokenCodec("canonical")
    codec.backend = backend
    codec._reset_vocab()
    return codec


def _build_backend(name: str, fit_smiles: Sequence[str], seed: int) -> tuple[Any, dict[str, Any]]:
    key = _normalize_tokenizer(name)
    from molwarp.baselines import get_tokenizer

    if key == "length_matched_control":
        v2 = get_tokenizer("molwarp_v2", corpus=list(fit_smiles))
        target = tokenizer_fertility(_wrap_backend(v2), fit_smiles)
        tokenizer, info = fit_length_matched_control(fit_smiles, target, seed=seed)
        return tokenizer, {"length_match": info, "fitted_on": "tune_train"}

    registry_name = _TOKENIZER_ALIASES.get(key, key)
    if key in _CORPUS_FITTED:
        tokenizer = get_tokenizer(registry_name, corpus=list(fit_smiles))
        return tokenizer, {"fitted_on": "tune_train"}
    tokenizer = get_tokenizer(registry_name)
    return tokenizer, {"fitted_on": "fixed"}


def make_codec(
    name: str,
    fit_smiles: Sequence[str],
    vocab_smiles: Sequence[str],
    seed: int = 42,
) -> tuple["tb.TokenCodec", dict[str, Any]]:
    """Build a codec with a train-only-fitted backend and deterministic vocab."""

    backend, info = _build_backend(name, fit_smiles, seed)
    codec = tb.TokenCodec(name, seed=seed)
    codec.backend = backend
    codec.is_fallback = False
    codec._reset_vocab()
    codec.build_vocab(vocab_smiles)
    info["vocab_size"] = int(codec.vocab_size)
    return codec, info


# ---------------------------------------------------------------------------
# Coarse-to-fine grid (identical evaluation budget for every tokenizer)
# ---------------------------------------------------------------------------
def stage1_configs(
    tokenizer: str,
    lr_grid: Sequence[float] = LR_GRID,
    batch_tokens_grid: Sequence[int] = (1024, 2048),
) -> list[dict[str, Any]]:
    first = int(batch_tokens_grid[0])
    return [
        {
            "tokenizer": tokenizer,
            "stage": "stage1",
            "variant": "lr",
            "lr": float(lr),
            "warmup_frac": DEFAULT_WARMUP,
            "weight_decay": DEFAULT_WEIGHT_DECAY,
            "dropout": DEFAULT_DROPOUT,
            "batch_tokens": first,
        }
        for lr in lr_grid
    ]


def stage2_configs(
    tokenizer: str,
    best_lr: float,
    batch_tokens_grid: Sequence[int] = (1024, 2048),
) -> list[dict[str, Any]]:
    """One-factor-at-a-time fine sweep around a tokenizer's best Stage-1 LR.

    The default values (warmup=0.05, weight_decay=0.0, dropout=0.0, first
    batch size) are already evaluated at ``best_lr`` by Stage 1, so the fine
    sweep evaluates only the alternate factor values.  The number of configs is
    therefore identical for every tokenizer.
    """

    first = int(batch_tokens_grid[0])
    configs: list[dict[str, Any]] = []

    for warmup in WARMUP_GRID:
        if warmup == DEFAULT_WARMUP:
            continue
        configs.append(
            {
                "tokenizer": tokenizer,
                "stage": "stage2",
                "variant": "warmup_frac",
                "lr": float(best_lr),
                "warmup_frac": float(warmup),
                "weight_decay": DEFAULT_WEIGHT_DECAY,
                "dropout": DEFAULT_DROPOUT,
                "batch_tokens": first,
            }
        )
    for weight_decay in WEIGHT_DECAY_GRID:
        if weight_decay == DEFAULT_WEIGHT_DECAY:
            continue
        configs.append(
            {
                "tokenizer": tokenizer,
                "stage": "stage2",
                "variant": "weight_decay",
                "lr": float(best_lr),
                "warmup_frac": DEFAULT_WARMUP,
                "weight_decay": float(weight_decay),
                "dropout": DEFAULT_DROPOUT,
                "batch_tokens": first,
            }
        )
    for dropout in DROPOUT_GRID:
        if dropout == DEFAULT_DROPOUT:
            continue
        configs.append(
            {
                "tokenizer": tokenizer,
                "stage": "stage2",
                "variant": "dropout",
                "lr": float(best_lr),
                "warmup_frac": DEFAULT_WARMUP,
                "weight_decay": DEFAULT_WEIGHT_DECAY,
                "dropout": float(dropout),
                "batch_tokens": first,
            }
        )
    for batch_tokens in batch_tokens_grid[1:]:
        configs.append(
            {
                "tokenizer": tokenizer,
                "stage": "stage2",
                "variant": "batch_tokens",
                "lr": float(best_lr),
                "warmup_frac": DEFAULT_WARMUP,
                "weight_decay": DEFAULT_WEIGHT_DECAY,
                "dropout": DEFAULT_DROPOUT,
                "batch_tokens": int(batch_tokens),
            }
        )
    return configs


def build_evaluation_plan(
    tokenizers: Sequence[str],
    lr_grid: Sequence[float] = LR_GRID,
    batch_tokens_grid: Sequence[int] = (1024, 2048),
) -> list[dict[str, Any]]:
    """Stage-1 plan (Stage 2 depends on each tokenizer's best LR)."""

    plan: list[dict[str, Any]] = []
    for tokenizer in tokenizers:
        plan.extend(stage1_configs(tokenizer, lr_grid, batch_tokens_grid))
    return plan


# ---------------------------------------------------------------------------
# Exact iso-FLOPs training / evaluation
# ---------------------------------------------------------------------------
def _estimate_total_steps(
    accountant: FLOPsAccountant,
    examples: Sequence[tuple[list[int], int]],
    micro_batch_size: int,
    batch_tokens: int,
    iso_flops: float | None,
    max_steps: int | None,
) -> int:
    import torch

    if max_steps is not None:
        return max(int(max_steps), 1)
    if not iso_flops or iso_flops <= 0 or not examples:
        return 1000
    n_sample = min(len(examples), 256)
    lengths = [max(len(examples[i][0]) - 1, 1) for i in range(n_sample)]
    mean_len = max(1, int(round(sum(lengths) / float(len(lengths)))))
    mask = torch.ones((micro_batch_size, mean_len), dtype=torch.long)
    flops_per_micro = tb._batch_flops(accountant, micro_batch_size, mean_len, mask)
    tokens_per_micro = float(micro_batch_size * mean_len)
    if batch_tokens > 0:
        micro_per_step = max(1, int(math.ceil(float(batch_tokens) / max(tokens_per_micro, 1.0))))
    else:
        micro_per_step = 1
    step_flops = flops_per_micro * micro_per_step
    if step_flops <= 0:
        return 1000
    return max(1, int(float(iso_flops) / step_flops))


def train_and_evaluate(
    codec: "tb.TokenCodec",
    train_smiles: Sequence[str],
    val_smiles: Sequence[str],
    *,
    preset: str,
    device: Any,
    iso_flops: float | None,
    seed: int,
    lr: float,
    warmup_frac: float,
    weight_decay: float,
    dropout: float,
    batch_tokens: int,
    micro_batch_size: int = 32,
    max_steps: int | None = None,
) -> dict[str, Any]:
    """Train one configuration and return exact metrics."""

    import torch

    tb._set_deterministic(seed, device)
    model = MolWarpTransformer.from_preset(
        preset,
        vocab_size=codec.vocab_size,
        pos_encoding="rope",
        arch="causal",
        task="causal_lm",
        dropout=float(dropout),
    ).to(device)
    max_seq_len = int(model.max_seq_len)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(lr), weight_decay=float(weight_decay)
    )

    train_examples, _ = tb._build_lm_examples(
        train_smiles, codec, max_seq_len, return_stats=True
    )
    val_examples, _ = tb._build_lm_examples(
        val_smiles, codec, max_seq_len, return_stats=True
    )
    if not train_examples or not val_examples:
        raise RuntimeError("Empty train or validation examples after tokenization")

    accountant = FLOPsAccountant.from_model(model, model.n_layers, model.d_model)
    total_steps = _estimate_total_steps(
        accountant,
        train_examples,
        int(micro_batch_size),
        int(batch_tokens),
        iso_flops,
        max_steps,
    )

    model.train()
    optimizer.zero_grad(set_to_none=True)
    optimizer_steps = 0
    microbatch_steps = 0
    window_micro = 0
    window_input_tokens = 0
    window_loss_terms = 0
    optimizer_token_counts: list[int] = []
    stop_reason = "iso_flops"
    stop_training = False

    def flush_window() -> None:
        nonlocal window_micro, window_input_tokens, window_loss_terms, optimizer_steps
        if window_micro == 0:
            return
        grad_scale = 1.0
        if batch_tokens > 0 and window_loss_terms > 0:
            grad_scale = float(batch_tokens) / float(window_loss_terms)
        if grad_scale != 1.0:
            for parameter in model.parameters():
                if parameter.grad is not None:
                    parameter.grad.mul_(grad_scale)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        optimizer_steps += 1
        optimizer_token_counts.append(window_input_tokens)
        window_micro = 0
        window_input_tokens = 0
        window_loss_terms = 0

    epoch = 0
    while not stop_training:
        epoch += 1
        for batch in tb._iter_batches(train_examples, int(micro_batch_size), seed=seed + epoch):
            if iso_flops and iso_flops > 0 and accountant.num_steps > 0:
                if accountant.total_flops >= float(iso_flops):
                    stop_reason = "iso_flops"
                    stop_training = True
                    break

            ids_list = [example[0] for example in batch]
            input_ids, attention = tb._pad_batch(ids_list, codec.pad_id)
            input_ids = input_ids.to(device)
            attention = attention.to(device)
            inp = input_ids[:, :-1]
            labels = input_ids[:, 1:].clone()
            labels[attention[:, 1:] == 0] = -100
            step_attention = attention[:, :-1]

            if iso_flops and iso_flops > 0 and accountant.num_steps > 0:
                projected = accountant.total_flops + tb._batch_flops(
                    accountant, inp.shape[0], inp.shape[1], step_attention
                )
                if projected > float(iso_flops):
                    stop_reason = "iso_flops"
                    stop_training = True
                    break

            multiplier = tb._lr_multiplier(
                optimizer_steps, total_steps, "cosine", float(warmup_frac)
            )
            for group in optimizer.param_groups:
                group["lr"] = float(lr) * multiplier

            logits = model(inp, attention_mask=step_attention)
            loss_sum = model.lm_loss(logits, labels, reduction="sum")
            n_loss_terms = int((labels != -100).sum().item())
            denominator = float(batch_tokens) if batch_tokens > 0 else 1.0
            loss = loss_sum / max(denominator, 1.0)
            loss.backward()

            accountant.record_step(inp.shape[0], inp.shape[1], step_attention)
            microbatch_steps += 1
            window_micro += 1
            window_input_tokens += int(step_attention.sum().item())
            window_loss_terms += n_loss_terms

            should_flush = (
                window_input_tokens >= batch_tokens if batch_tokens > 0 else True
            )
            if should_flush:
                flush_window()
                if max_steps is not None and optimizer_steps >= int(max_steps):
                    stop_reason = "max_steps"
                    stop_training = True
                    break

            if iso_flops and iso_flops > 0 and accountant.total_flops >= float(iso_flops):
                stop_reason = "iso_flops"
                stop_training = True
                break

        if max_steps is not None and optimizer_steps >= int(max_steps):
            stop_reason = "max_steps"
            stop_training = True

    flush_window()

    bp_atom, _, _ = tb._evaluate_lm(
        model,
        val_examples,
        codec,
        "causal_lm",
        int(micro_batch_size),
        device,
        seed,
        smiles=val_smiles,
    )
    mean_tokens = (
        float(sum(optimizer_token_counts)) / float(len(optimizer_token_counts))
        if optimizer_token_counts
        else 0.0
    )
    return {
        "val_bp_atom": float(bp_atom),
        "total_flops": float(accountant.total_flops),
        "optimizer_steps": int(optimizer_steps),
        "mean_tokens_per_step": mean_tokens,
        "stop_reason": stop_reason,
        "vocab_size": int(codec.vocab_size),
        "microbatch_steps": int(microbatch_steps),
    }


# ---------------------------------------------------------------------------
# Rank-flip analysis
# ---------------------------------------------------------------------------
def _kendall_tau_b(scores_a: dict[str, float], scores_b: dict[str, float]) -> float:
    keys = sorted(set(scores_a) & set(scores_b))
    n = len(keys)
    if n < 2:
        return 1.0
    n0 = n * (n - 1) / 2.0
    n1 = 0
    n2 = 0
    concordant = 0
    discordant = 0
    for i in range(n):
        for j in range(i + 1, n):
            da = scores_a[keys[i]] - scores_a[keys[j]]
            db = scores_b[keys[i]] - scores_b[keys[j]]
            if da == 0:
                n1 += 1
            if db == 0:
                n2 += 1
            if da != 0 and db != 0:
                if (da > 0) == (db > 0):
                    concordant += 1
                else:
                    discordant += 1
    denominator = math.sqrt((n0 - n1) * (n0 - n2))
    if denominator <= 0:
        return 1.0 if concordant >= discordant else -1.0
    return float((concordant - discordant) / denominator)


def _rank_order(scores: dict[str, float]) -> list[str]:
    return sorted(scores, key=lambda tokenizer: (scores[tokenizer], tokenizer))


def _rank_swap_pairs(
    condition_a: str,
    scores_a: dict[str, float],
    condition_b: str,
    scores_b: dict[str, float],
) -> list[dict[str, Any]]:
    keys = sorted(set(scores_a) & set(scores_b))
    order_a = {tokenizer: index for index, tokenizer in enumerate(_rank_order(scores_a))}
    order_b = {tokenizer: index for index, tokenizer in enumerate(_rank_order(scores_b))}
    swaps: list[dict[str, Any]] = []
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            left, right = keys[i], keys[j]
            da = scores_a[left] - scores_a[right]
            db = scores_b[left] - scores_b[right]
            if da == 0 or db == 0:
                continue
            if (da > 0) == (db > 0):
                continue
            swaps.append(
                {
                    "condition_a": condition_a,
                    "condition_b": condition_b,
                    "tokenizer_a": left,
                    "tokenizer_b": right,
                    "rank_a": [order_a[left] + 1, order_a[right] + 1],
                    "rank_b": [order_b[left] + 1, order_b[right] + 1],
                    "score_a": [float(scores_a[left]), float(scores_a[right])],
                    "score_b": [float(scores_b[left]), float(scores_b[right])],
                }
            )
    return swaps


def detect_rank_flips(rankings: dict[str, dict[str, float]]) -> dict[str, Any]:
    """Detect rank swaps and Kendall-tau drift across score conditions."""

    conditions = list(rankings)
    kendall_taus: dict[str, float] = {}
    swap_pairs: list[dict[str, Any]] = []
    ranking_detail: dict[str, Any] = {}
    for condition, scores in rankings.items():
        order = _rank_order(scores)
        ranking_detail[condition] = {
            "order": order,
            "scores": {name: float(scores[name]) for name in order},
            "ranks": {name: index + 1 for index, name in enumerate(order)},
        }
    for i in range(len(conditions)):
        for j in range(i + 1, len(conditions)):
            a, b = conditions[i], conditions[j]
            key = f"{a}|{b}"
            kendall_taus[key] = _kendall_tau_b(rankings[a], rankings[b])
            swap_pairs.extend(_rank_swap_pairs(a, rankings[a], b, rankings[b]))

    tau_drift = any(abs(tau - 1.0) > 1e-9 for tau in kendall_taus.values())
    return {
        "conditions": conditions,
        "rankings": ranking_detail,
        "kendall_taus": kendall_taus,
        "rank_swap_pairs": swap_pairs,
        "rank_flipped": bool(swap_pairs) or tau_drift,
    }


# ---------------------------------------------------------------------------
# Artifact writers
# ---------------------------------------------------------------------------
def _git_commit_hash() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip()
    except Exception:
        return "unknown"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_rank_flip_report(
    out_dir: Path,
    dataset: str,
    lr_analysis: dict[str, Any],
    batch_analysis: dict[str, Any],
    lr_values: Sequence[float],
    batch_values: Sequence[int],
) -> tuple[Path, Path]:
    report = {
        "dataset": str(dataset),
        "lr_values": [float(value) for value in lr_values],
        "batch_tokens_values": [int(value) for value in batch_values],
        "rankings_by_lr": lr_analysis["rankings"],
        "kendall_tau_by_lr": lr_analysis["kendall_taus"],
        "rank_flipped_with_lr": lr_analysis["rank_flipped"],
        "rank_swap_pairs_by_lr": lr_analysis["rank_swap_pairs"],
        "rankings_by_batch_tokens": batch_analysis["rankings"],
        "kendall_tau_by_batch_tokens": batch_analysis["kendall_taus"],
        "rank_flipped_with_batch_tokens": batch_analysis["rank_flipped"],
        "rank_swap_pairs_by_batch_tokens": batch_analysis["rank_swap_pairs"],
        "rank_swap_pairs": {
            "lr": lr_analysis["rank_swap_pairs"],
            "batch_tokens": batch_analysis["rank_swap_pairs"],
        },
    }
    json_path = out_dir / f"{dataset}_rank_flip_report.json"
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    lines = [
        f"# Rank-Flip Analysis — {dataset}",
        "",
        f"- rank_flipped_with_lr: **{report['rank_flipped_with_lr']}**",
        f"- rank_flipped_with_batch_tokens: **{report['rank_flipped_with_batch_tokens']}**",
        "",
        "## Tokenizer rankings by learning rate",
        "",
        "| tokenizer | " + " | ".join(f"{value:g}" for value in lr_values) + " |",
        "|---|" + "|".join("---" for _ in lr_values) + "|",
    ]
    for tokenizer in sorted(lr_analysis["rankings"][f"{lr_values[0]:g}"]["ranks"]):
        ranks = [
            str(lr_analysis["rankings"][f"{value:g}"]["ranks"].get(tokenizer, "-"))
            for value in lr_values
        ]
        lines.append("| " + tokenizer + " | " + " | ".join(ranks) + " |")
    lines += ["", "### Kendall tau between learning-rate rankings", ""]
    for key, tau in sorted(lr_analysis["kendall_taus"].items()):
        lines.append(f"- {key}: {tau:.6f}")

    lines += [
        "",
        "## Tokenizer rankings by batch_tokens",
        "",
        "| tokenizer | " + " | ".join(str(value) for value in batch_values) + " |",
        "|---|" + "|".join("---" for _ in batch_values) + "|",
    ]
    for tokenizer in sorted(batch_analysis["rankings"][str(batch_values[0])]["ranks"]):
        ranks = [
            str(batch_analysis["rankings"][str(value)]["ranks"].get(tokenizer, "-"))
            for value in batch_values
        ]
        lines.append("| " + tokenizer + " | " + " | ".join(ranks) + " |")
    lines += ["", "### Kendall tau between batch-size rankings", ""]
    for key, tau in sorted(batch_analysis["kendall_taus"].items()):
        lines.append(f"- {key}: {tau:.6f}")

    lines += ["", "## Exact rank-swap pairs", ""]
    all_swaps = list(lr_analysis["rank_swap_pairs"]) + list(
        batch_analysis["rank_swap_pairs"]
    )
    if not all_swaps:
        lines.append("None — rankings are stable across all swept factors.")
    else:
        for swap in all_swaps:
            lines.append(
                f"- {swap['condition_a']} vs {swap['condition_b']}: "
                f"{swap['tokenizer_a']} <-> {swap['tokenizer_b']} "
                f"(ranks {swap['rank_a']} -> {swap['rank_b']})"
            )

    md_path = out_dir / f"{dataset}_rank_flip_report.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, md_path


# ---------------------------------------------------------------------------
# End-to-end search
# ---------------------------------------------------------------------------
def run_search(args: argparse.Namespace) -> dict[str, Any]:
    dataset = str(args.dataset)
    data_dir = Path(args.data_dir)
    train_path = dataset_train_path(data_dir, dataset)
    if not train_path.exists():
        raise FileNotFoundError(
            f"Expected training split at {train_path}; Phase 5 never reads val.parquet."
        )

    tokenizers = parse_tokenizers(args.tokenizers)
    batch_grid = parse_batch_tokens_grid(args.batch_tokens_grid)
    device = tb._resolve_device(str(args.device))
    iso_flops = float(args.iso_flops) if args.iso_flops is not None else 0.0
    if iso_flops <= 0 and args.max_steps is None:
        raise ValueError("Provide a positive --iso-flops budget or an explicit --max-steps")

    train_sha = _sha256_file(train_path)
    all_smiles = load_dataset_train_smiles(train_path)
    if not all_smiles:
        raise RuntimeError(f"No valid molecules in {train_path}")

    tune_train, tune_val = carve_tuning_split(
        all_smiles, val_fraction=0.1, seed=int(args.seed)
    )
    if args.max_train_mols is not None:
        tune_train = tune_train[: max(int(args.max_train_mols), 1)]
    if args.max_val_mols is not None:
        tune_val = tune_val[: max(int(args.max_val_mols), 1)]
    if not tune_train or not tune_val:
        raise RuntimeError("Empty tuning train or validation split after capping")

    fit_corpus = tune_train[: max(int(args.fit_train_limit), 1)]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{dataset}_hparam_runs.csv"

    stage1_rows: dict[str, dict[float, dict[str, Any]]] = {}
    tokenizer_meta: dict[str, dict[str, Any]] = {}
    best_configs: dict[str, dict[str, Any]] = {}
    best_scores: dict[str, float] = {}
    batch_best_scores: dict[str, dict[int, float]] = {}
    stage2_meta: dict[str, dict[int, dict[str, Any]]] = {}

    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()

        for tokenizer in tokenizers:
            codec, info = make_codec(tokenizer, fit_corpus, tune_train, seed=int(args.seed))
            fertility = tokenizer_fertility(codec, tune_train)
            val_unk_count, val_unk_rate = tb._unk_stats(codec, tune_val)
            info["fertility"] = float(fertility)
            info["val_unk_count"] = int(val_unk_count)
            info["val_unk_rate"] = float(val_unk_rate)
            tokenizer_meta[tokenizer] = info

            def run_config(config: dict[str, Any]) -> dict[str, Any]:
                metrics = train_and_evaluate(
                    codec,
                    tune_train,
                    tune_val,
                    preset=str(args.preset),
                    device=device,
                    iso_flops=iso_flops if iso_flops > 0 else None,
                    seed=int(args.seed),
                    lr=float(config["lr"]),
                    warmup_frac=float(config["warmup_frac"]),
                    weight_decay=float(config["weight_decay"]),
                    dropout=float(config["dropout"]),
                    batch_tokens=int(config["batch_tokens"]),
                    micro_batch_size=int(args.micro_batch_size),
                    max_steps=args.max_steps,
                )
                row = {
                    "tokenizer": tokenizer,
                    "stage": config["stage"],
                    "lr": float(config["lr"]),
                    "warmup_frac": float(config["warmup_frac"]),
                    "weight_decay": float(config["weight_decay"]),
                    "dropout": float(config["dropout"]),
                    "batch_tokens": int(config["batch_tokens"]),
                    "val_bp_atom": float(metrics["val_bp_atom"]),
                    "fertility": float(fertility),
                    "vocab_size": int(metrics["vocab_size"]),
                    "total_flops": float(metrics["total_flops"]),
                    "optimizer_steps": int(metrics["optimizer_steps"]),
                    "mean_tokens_per_step": float(metrics["mean_tokens_per_step"]),
                    "val_unk_count": int(val_unk_count),
                    "stop_reason": str(metrics["stop_reason"]),
                }
                writer.writerow(row)
                handle.flush()
                return row

            rows_by_lr: dict[float, dict[str, Any]] = {}
            for config in stage1_configs(tokenizer, LR_GRID, batch_grid):
                rows_by_lr[float(config["lr"])] = run_config(config)
            stage1_rows[tokenizer] = rows_by_lr

            best_lr = min(LR_GRID, key=lambda value: (rows_by_lr[value]["val_bp_atom"], value))
            best_row = rows_by_lr[best_lr]
            best_batch_scores = {int(batch_grid[0]): float(best_row["val_bp_atom"])}
            stage2_rows: list[tuple[dict[str, Any], dict[str, Any]]] = []
            for config in stage2_configs(tokenizer, best_lr, batch_grid):
                row = run_config(config)
                stage2_rows.append((config, row))
                if config["variant"] == "batch_tokens":
                    best_batch_scores[int(config["batch_tokens"])] = float(
                        row["val_bp_atom"]
                    )

            candidates = [best_row] + [row for _config, row in stage2_rows]
            chosen = min(
                candidates,
                key=lambda row: (
                    row["val_bp_atom"],
                    row["batch_tokens"],
                    row["lr"],
                    0 if row["stage"] == "stage1" else 1,
                ),
            )
            best_configs[tokenizer] = chosen
            best_scores[tokenizer] = float(chosen["val_bp_atom"])
            batch_best_scores[tokenizer] = best_batch_scores
            stage2_meta[tokenizer] = {
                int(config["batch_tokens"]): row
                for config, row in stage2_rows
                if config["variant"] == "batch_tokens"
            }

    lr_scores = {
        f"{lr:g}": {
            tokenizer: float(stage1_rows[tokenizer][lr]["val_bp_atom"])
            for tokenizer in tokenizers
        }
        for lr in LR_GRID
    }
    batch_scores: dict[str, dict[str, float]] = {}
    for batch_tokens in batch_grid:
        if int(batch_tokens) not in batch_best_scores[tokenizers[0]]:
            continue
        batch_scores[str(batch_tokens)] = {
            tokenizer: float(batch_best_scores[tokenizer][int(batch_tokens)])
            for tokenizer in tokenizers
        }

    lr_analysis = detect_rank_flips(lr_scores)
    batch_analysis = detect_rank_flips(batch_scores)
    json_path, md_path = _write_rank_flip_report(
        out_dir,
        dataset,
        lr_analysis,
        batch_analysis,
        LR_GRID,
        [int(value) for value in batch_scores],
    )

    frozen = {
        "git_commit_hash": _git_commit_hash(),
        "dataset": dataset,
        "dataset_train_sha256": str(train_sha),
        "tune_train_size": int(len(tune_train)),
        "tune_val_size": int(len(tune_val)),
        "preset": str(args.preset),
        "iso_flops": float(iso_flops),
        "seed": int(args.seed),
        "tokenizers": {},
    }
    for tokenizer in tokenizers:
        row = best_configs[tokenizer]
        frozen["tokenizers"][tokenizer] = {
            "best": {
                "lr": float(row["lr"]),
                "warmup_frac": float(row["warmup_frac"]),
                "weight_decay": float(row["weight_decay"]),
                "dropout": float(row["dropout"]),
                "batch_tokens": int(row["batch_tokens"]),
            },
            "best_tune_val_bp_atom": float(best_scores[tokenizer]),
            "vocab_size": int(row["vocab_size"]),
            "fertility": float(row["fertility"]),
            "total_flops": float(row["total_flops"]),
            "optimizer_steps": int(row["optimizer_steps"]),
            "stop_reason": str(row["stop_reason"]),
            **{
                key: value
                for key, value in tokenizer_meta[tokenizer].items()
                if key not in {"vocab_size", "fertility", "val_unk_count", "val_unk_rate"}
            },
        }
    frozen_path = Path(args.frozen_out)
    frozen_path.parent.mkdir(parents=True, exist_ok=True)
    frozen_path.write_text(json.dumps(frozen, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    summary = {
        "dataset": dataset,
        "csv_path": str(csv_path),
        "rank_flip_json": str(json_path),
        "rank_flip_md": str(md_path),
        "frozen_out": str(frozen_path),
        "tokenizers": tokenizers,
        "best_scores": best_scores,
        "rank_flipped_with_lr": bool(lr_analysis["rank_flipped"]),
        "rank_flipped_with_batch_tokens": bool(batch_analysis["rank_flipped"]),
    }
    print(
        "[phase5] tokenizers={} runs/ tokenizer={} tune_train={} tune_val={} "
        "rank_flip_lr={} rank_flip_bt={}".format(
            len(tokenizers),
            len(LR_GRID) + len(stage2_configs("x", LR_GRID[0], batch_grid)),
            len(tune_train),
            len(tune_val),
            summary["rank_flipped_with_lr"],
            summary["rank_flipped_with_batch_tokens"],
        )
    )
    print(f"[phase5] wrote {csv_path}")
    print(f"[phase5] wrote {json_path} and {md_path}")
    print(f"[phase5] wrote {frozen_path}")
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Act III Phase 5 fair coarse-to-fine hyperparameter search "
        "and rank-flip audit."
    )
    parser.add_argument("--dataset", default="qm9", help="qm9, zinc250k or macrocycles")
    parser.add_argument("--data-dir", default="data", help="Root data directory")
    parser.add_argument("--preset", choices=["tiny", "10m"], default="10m")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--iso-flops", type=float, default=1e13)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--tokenizers",
        default="all",
        help="Comma-separated tokenizer names or 'all'",
    )
    parser.add_argument(
        "--batch-tokens-grid",
        default="1024,2048",
        help="Comma-separated microbatch accumulation targets",
    )
    parser.add_argument("--max-train-mols", type=int, default=None)
    parser.add_argument("--max-val-mols", type=int, default=None)
    parser.add_argument("--fit-train-limit", type=int, default=2000)
    parser.add_argument(
        "--out-dir",
        default=str(REPO_ROOT / "experiments" / "results" / "hparam_search"),
    )
    parser.add_argument(
        "--frozen-out",
        default=str(REPO_ROOT / "experiments" / "frozen_hparams.json"),
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Optional optimizer-step cap (debug/smoke runs only)",
    )
    parser.add_argument(
        "--micro-batch-size",
        type=int,
        default=32,
        help="Molecules per microbatch (VRAM cap)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    run_search(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
