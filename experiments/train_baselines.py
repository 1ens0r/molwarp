#!/usr/bin/env python3
"""Phase 1-2 baseline training suite for molwarp.

Runs the full iso-FLOPs model matrix (RoPE/ALiBi/NoPE x causal/MLM x
QM9-regression) plus the ECFP4+XGBoost classical control, and writes structured
JSON metrics containing exact token, parameter, sequence-length, FLOP and VRAM
accounting per ``docs/MATH_SPEC.md`` Section 7.

Examples
--------
    python experiments/train_baselines.py --task causal_lm --smoke-test
    python experiments/train_baselines.py --task qm9_intensive \\
        --pos-encoding rope --arch causal --budget-sec 300 --device cuda
    python experiments/train_baselines.py --task classical_xgb --smoke-test
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from molwarp.flops import (  # noqa: E402
    FLOPsAccountant,
    peak_vram_mb,
    reset_peak_vram,
)

QM9_TARGETS_LOCAL = ("mu", "alpha", "gap", "homo", "lumo", "r2")
QM9_EXTENSIVE_TARGETS = ("u0", "u298", "h298", "g298", "cv", "zpve")

#: Canonical target order per regression task.  ``qm9_local`` is an explicit
#: alias of the original intensive six-target set so callers can be unambiguous.
TASK_TARGETS: dict[str, tuple[str, ...]] = {
    "qm9_intensive": QM9_TARGETS_LOCAL,
    "qm9_local": QM9_TARGETS_LOCAL,
    "qm9_extensive": QM9_EXTENSIVE_TARGETS,
    "classical_xgb": QM9_TARGETS_LOCAL,
}
REGRESSION_TASKS = frozenset(TASK_TARGETS)
LM_TASKS = frozenset({"causal_lm"})
VALID_TASKS = tuple(sorted(LM_TASKS | REGRESSION_TASKS))
PARQUET_SUFFIXES = (".parquet",)
SPLIT_SUFFIXES = (".parquet", ".jsonl", ".csv", ".tsv", ".smi", ".txt")

#: Exact Deliverable 2 per-molecule prediction schema (order matters).
PREDICTION_COLUMNS = (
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
)

SYNTHETIC_SMILES = [
    "CCO",
    "CCOC(=O)C",
    "c1ccccc1",
    "CC(=O)O",
    "CCN(CC)CC",
    "O=C(O)c1ccccc1O",
    "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
    "c1ccc2[nH]ccc2c1",
    "CC1=CC(=O)CC(C)(C)C1",
    "N#Cc1ccc(cc1)C(=O)N",
    "C1CCCCC1",
    "c1ccncc1",
    "COc1ccc2ccccc2c1",
    "CC(C)(C)OC(=O)N1CCCC1",
    "O=C1NC(=O)C(=O)N1",
    "c1ccc(cc1)-c1ccccc1",
    "CC(=O)Nc1ccc(O)cc1",
    "C[C@H](N)C(=O)O",
    "C1=CC2=CC=CC=C2C=C1",
    "FC(F)(F)c1ccc(Cl)cc1",
    "CCCCCCCC",
    "O=C(O)CCCC(=O)O",
    "c1ccc2c(c1)ccc1ccccc12",
    "CN1C=NC2=C1C(=O)N(C)C(=O)N2C",
    "C1CC2CCC1CC2",
    "OCC1OC(O)C(O)C(O)C1O",
    "c1ccc(cc1)S(=O)(=O)N",
    "CC(=O)OC1=CC=CC=C1C(=O)O",
    "NCCc1ccc(O)c(O)c1",
    "C1=CC=C(C=C1)P(c1ccccc1)c1ccccc1",
]

SMILES_GLYPH_RE = re.compile(
    r"\[[^\]]+\]|%[0-9]{2}|Br|Cl|Si|Se|@@|@|->|<-|[A-Za-z]|[0-9]|[^\s]"
)


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if hasattr(obj, "item"):
        try:
            return obj.item()
        except Exception:
            pass
    return str(obj)


def _is_synthetic_flag(value: Any) -> bool:
    """Robustly interpret an ``is_synthetic_targets`` cell (bool/int/str/NaN)."""
    if value is None:
        return False
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value) != 0
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return not math.isnan(number) and number != 0.0
    return str(value).strip().lower() in {"true", "1", "yes", "y", "t"}


# ---------------------------------------------------------------------------
# Task / target / compute helpers (6 GB VRAM bulletproofing)
# ---------------------------------------------------------------------------
def resolve_target_names(task: str, targets: str | Sequence[str] | None = None) -> list[str]:
    """Resolve the ordered regression targets for ``task``.

    ``targets`` is the raw ``--targets`` value (comma-separated string or a
    sequence); when given it overrides the task defaults so e.g. a
    ``causal_priority`` arm can train on ``gap,mu,r2,u0`` only.
    """
    if isinstance(targets, str):
        names = [t.strip() for t in targets.split(",") if t.strip()]
    elif targets is None:
        names = []
    else:
        names = [str(t).strip() for t in targets if str(t).strip()]
    if names:
        return names
    return list(TASK_TARGETS.get(task, QM9_TARGETS_LOCAL))


def _resolve_amp(args, device):
    """Return ``(amp_dtype_str, enabled, grad_scaler)`` for this device.

    CUDA ``auto`` prefers bfloat16 when supported, otherwise float16 + a
    :class:`GradScaler`.  CPU (and ``--amp none``) disables autocast entirely.
    """
    import torch

    requested = str(getattr(args, "amp", "auto") or "auto").lower()
    is_cuda = _use_pinned_memory(device)
    if requested == "none" or not is_cuda:
        return "none", False, None
    if requested == "auto":
        if torch.cuda.is_bf16_supported():
            return "bf16", True, None
        scaler = torch.amp.GradScaler("cuda") if hasattr(torch, "amp") else torch.cuda.amp.GradScaler()
        return "fp16", True, scaler
    if requested == "bf16":
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError(
                "--amp bf16 requested but this GPU/driver does not support bfloat16; "
                "use --amp fp16 or --amp none."
            )
        return "bf16", True, None
    if requested == "fp16":
        scaler = torch.amp.GradScaler("cuda") if hasattr(torch, "amp") else torch.cuda.amp.GradScaler()
        return "fp16", True, scaler
    raise ValueError(f"Unknown --amp={requested!r}; choose auto|bf16|fp16|none")


def _autocast_context(amp_dtype: str, enabled: bool):
    import torch
    from contextlib import nullcontext

    if not enabled:
        return nullcontext()
    dtype = torch.bfloat16 if amp_dtype == "bf16" else torch.float16
    return torch.autocast(device_type="cuda", dtype=dtype)


def resolve_grad_accum_steps(args) -> int:
    """Resolve gradient accumulation from ``--grad-accum-steps``/effective batch."""
    gas = max(1, int(getattr(args, "grad_accum_steps", 1) or 1))
    effective = getattr(args, "effective_batch_size", None)
    batch_size = max(1, int(getattr(args, "batch_size", 1) or 1))
    if effective is not None and int(effective) > 0:
        gas = max(1, math.ceil(int(effective) / batch_size))
    return gas


def check_truncation(
    args,
    truncated_count: int,
    total_count: int,
    *,
    explicit_strict: bool = False,
) -> tuple[int, float]:
    """Fail loudly when truncation exceeds ``--max-truncation-frac``.

    The guard is strict for every real (non-smoke) run -- including iso-FLOPs
    runs -- and for the prediction-producing / real-data workflow
    (``--save-predictions``, ``--run-name``, ``--require-real-data``), or
    whenever ``--max-truncation-frac`` is passed explicitly.  Only
    ``--smoke-test`` keeps the historical permissive behaviour unless one of
    those explicit strict triggers is present; ``--allow-truncation`` always
    downgrades the guard.
    """
    frac = float(truncated_count) / float(max(total_count, 1))
    if getattr(args, "allow_truncation", False):
        return truncated_count, frac
    max_frac = float(getattr(args, "max_truncation_frac", 0.005))
    strict = bool(
        not getattr(args, "smoke_test", False)
        or explicit_strict
        or getattr(args, "_explicit_truncation", False)
        or getattr(args, "save_predictions", False)
        or getattr(args, "require_real_data", False)
        or getattr(args, "run_name", None)
    )
    if strict and frac > max_frac:
        raise RuntimeError(
            f"Truncation guard tripped: {truncated_count}/{total_count} "
            f"sequences ({frac:.4%}) exceed max_seq_len={getattr(args, 'max_seq_len', '?')}, "
            f"above --max-truncation-frac={max_frac:.4%}. Increase --max-seq-len, "
            f"filter the data, raise --max-truncation-frac, or pass --allow-truncation."
        )
    return truncated_count, frac


_CUDA_OOM_HINT = (
    "CUDA out of memory. The RTX 4050 has 6 GB; reduce --batch-size "
    "(e.g. 8), --max-seq-len (e.g. 128), or --preset (e.g. tiny), enable "
    "--amp auto, or increase --grad-accum-steps to keep the effective batch."
)


def _looks_like_cuda_oom(exc: BaseException) -> bool:
    try:
        import torch

        if isinstance(exc, torch.cuda.OutOfMemoryError):
            return True
    except Exception:
        pass
    return "out of memory" in str(exc).lower() and "cuda" in str(exc).lower()


def _use_pinned_memory(device) -> bool:
    """Whether to pin host batches exactly like ``DataLoader(pin_memory=True)``."""
    return getattr(device, "type", str(device)) == "cuda"


def _pin_tensor(tensor, pin: bool):
    return tensor.pin_memory() if pin and hasattr(tensor, "pin_memory") else tensor


# ---------------------------------------------------------------------------
# Tokenizers
# ---------------------------------------------------------------------------
class GlyphTokenizer:
    """OpenSMILES glyph tokenizer used as a dependency-free fallback/control."""

    SPECIALS = ("<pad>", "<bos>", "<eos>", "<mask>", "<unk>")

    def __init__(self) -> None:
        self.token_to_id: dict[str, int] = {tok: i for i, tok in enumerate(self.SPECIALS)}
        self.id_to_token: dict[int, str] = {i: tok for tok, i in self.token_to_id.items()}
        self.pad_token_id = self.token_to_id["<pad>"]
        self.bos_token_id = self.token_to_id["<bos>"]
        self.eos_token_id = self.token_to_id["<eos>"]
        self.mask_token_id = self.token_to_id["<mask>"]
        self.unk_token_id = self.token_to_id["<unk>"]

    @staticmethod
    def tokenize(smiles: str) -> list[str]:
        if not isinstance(smiles, str):
            raise TypeError("GlyphTokenizer.tokenize expects a SMILES string")
        return SMILES_GLYPH_RE.findall(smiles)

    def encode(self, smiles: str) -> list[str]:
        return self.tokenize(smiles)

    def decode(self, tokens: Sequence[str]) -> str:
        return "".join(t for t in tokens if t not in self.SPECIALS)

    def build_vocab(self, smiles_list: Iterable[str]) -> None:
        for smi in smiles_list:
            for tok in self.tokenize(smi):
                if tok not in self.token_to_id:
                    idx = len(self.token_to_id)
                    self.token_to_id[tok] = idx
                    self.id_to_token[idx] = tok

    def convert_tokens_to_ids(self, tokens: Sequence[str]) -> list[int]:
        return [self.token_to_id.get(t, self.unk_token_id) for t in tokens]

    def convert_ids_to_tokens(self, ids: Sequence[int]) -> list[str]:
        return [self.id_to_token.get(int(i), "<unk>") for i in ids]

    @property
    def vocab_size(self) -> int:
        return len(self.token_to_id)


def _load_external_tokenizer(name: str, seed: int = 0):
    """Best-effort loader for tokenizers implemented by sibling workers.

    Resolves every supported fixed-vocab and external baseline name through
    :func:`molwarp.baselines.get_tokenizer` (``canonical``/``canonical_smiles``,
    ``rcm``, ``spectral``, ``bfs``, ``randomized``, ``adversarial``,
    ``smirk_gpe``, ``selfies``, ``atom_in_smiles``, ...).  Returns ``None`` only
    when the name is unknown or the baseline package is unavailable, in which
    case :class:`TokenCodec` falls back to the glyph tokenizer.

    ``seed`` is forwarded to :class:`RandomizedSmilesTokenizer` so the
    randomized traversal order is a deterministic function of ``--seed``.
    """
    name = str(name).strip().lower()
    if name in ("candidate", "candidate_tokenizer"):
        try:
            from molwarp.candidate_tokenizer import CandidateTokenizer  # type: ignore

            return CandidateTokenizer()
        except Exception:
            return None
    try:
        from molwarp.baselines import (  # type: ignore
            RandomizedSmilesTokenizer,
            get_tokenizer,
        )
    except Exception:
        return None
    try:
        tokenizer = get_tokenizer(name)
    except Exception:
        return None
    try:
        if isinstance(tokenizer, RandomizedSmilesTokenizer):
            tokenizer = RandomizedSmilesTokenizer(seed=int(seed))
    except Exception:
        pass
    return tokenizer


def _static_backend_vocab(backend: Any) -> list[str] | None:
    """Return a backend's closed/static vocab in deterministic sorted order.

    Supports the vocabulary surfaces exposed across the tokenizer zoo:
    a module/class/instance ``STATIC_VOCAB`` tuple, the HF-style ``_tokens``
    list, or a ``get_vocab()`` mapping.  Returns ``None`` when no bounded
    (``<= 4096`` token) static vocabulary is available.
    """
    candidate: Any = None
    for attr in ("STATIC_VOCAB", "static_vocab", "MOLWARP_STATIC_VOCAB"):
        candidate = getattr(backend, attr, None)
        if candidate:
            break
    if not candidate:
        candidate = getattr(backend, "_tokens", None)
    if not candidate:
        fn = getattr(backend, "get_vocab", None)
        if callable(fn):
            try:
                vocab = fn()
                candidate = list(vocab.keys()) if hasattr(vocab, "keys") else vocab
            except Exception:
                candidate = None
    if not candidate:
        return None
    try:
        tokens = sorted({str(tok) for tok in candidate})
    except Exception:
        return None
    if not tokens or len(tokens) > 4096:
        return None
    return tokens


class TokenCodec:
    """Uniform token-string <-> id interface over any molwarp-style tokenizer."""

    def __init__(self, tokenizer_name: str = "canonical_smiles", seed: int = 0) -> None:
        self.tokenizer_name = tokenizer_name
        self.seed = int(seed)
        self.backend = _load_external_tokenizer(tokenizer_name, seed=self.seed)
        self.is_fallback = self.backend is None
        if self.backend is None:
            self.backend = GlyphTokenizer()
        self.token_to_id: dict[str, int] = {}
        self.id_to_token: dict[int, str] = {}
        self.specials = list(GlyphTokenizer.SPECIALS)
        self._token_cache: dict[tuple[Any, ...], list[str]] = {}
        self._reset_vocab()

    def _reset_vocab(self) -> None:
        self.token_to_id = {}
        self.id_to_token = {}
        self._token_cache = {}
        for tok in self.specials:
            idx = len(self.token_to_id)
            self.token_to_id[tok] = idx
            self.id_to_token[idx] = tok

    @property
    def pad_id(self) -> int:
        return self.token_to_id["<pad>"]

    @property
    def bos_id(self) -> int:
        return self.token_to_id["<bos>"]

    @property
    def eos_id(self) -> int:
        return self.token_to_id["<eos>"]

    @property
    def mask_id(self) -> int:
        return self.token_to_id["<mask>"]

    @property
    def unk_id(self) -> int:
        return self.token_to_id["<unk>"]

    @property
    def vocab_size(self) -> int:
        return len(self.token_to_id)

    def _cache_key(self, smiles: str) -> tuple[Any, ...]:
        # Include the seed and (for randomized tokenizers) the fold so a cache
        # entry can never leak a tokenization produced for a different
        # randomized ordering.
        return (self.seed, getattr(self.backend, "fold", 0), smiles)

    def tokens(self, smiles: str) -> list[str]:
        # Cache per-(seed, fold, SMILES) tokenization so build_vocab + encode_ids
        # over the same corpus only pays the RDKit/graph traversal once.
        key = self._cache_key(smiles)
        cached = self._token_cache.get(key)
        if cached is not None:
            return list(cached)
        toks = None
        for meth in ("tokenize", "encode"):
            fn = getattr(self.backend, meth, None)
            if fn is None:
                continue
            try:
                toks = fn(smiles)
                break
            except Exception:
                continue
        if toks is None:
            toks = SMILES_GLYPH_RE.findall(smiles)
        if not toks:
            result: list[str] = []
        else:
            if isinstance(toks[0], int):
                # Backend returned ids; decode back to token strings when possible.
                try:
                    toks = self.backend.convert_ids_to_tokens(toks)
                except Exception:
                    toks = [str(t) for t in toks]
            result = [str(t) for t in toks if str(t) not in ("<bos>", "<eos>", "<pad>")]
        self._token_cache[key] = result
        return list(result)

    def build_vocab(self, smiles_list: Iterable[str]) -> None:
        self._reset_vocab()
        # Register any closed/static backend vocabulary *first* so lossless
        # tokenizers (MolWarpTokenizer's STATIC_VOCAB, fixed-vocab OpenSMILES
        # BASE_GLYPHS, ...) never map a valid validation token to <unk> merely
        # because that token did not appear in the (train-only) training split.
        # This never reads validation data, so zero-leakage is preserved.
        for tok in _static_backend_vocab(self.backend) or []:
            if tok not in self.token_to_id:
                idx = len(self.token_to_id)
                self.token_to_id[tok] = idx
                self.id_to_token[idx] = tok
        for smi in smiles_list:
            for tok in self.tokens(smi):
                if tok not in self.token_to_id:
                    idx = len(self.token_to_id)
                    self.token_to_id[tok] = idx
                    self.id_to_token[idx] = tok

    def encode_ids(self, smiles: str, add_special_tokens: bool = True) -> list[int]:
        ids = [self.token_to_id.get(t, self.unk_id) for t in self.tokens(smiles)]
        if add_special_tokens:
            return [self.bos_id] + ids + [self.eos_id]
        return ids

    def decode_ids(self, ids: Sequence[int]) -> str:
        toks = [self.id_to_token.get(int(i), "<unk>") for i in ids]
        inner = [t for t in toks if t not in self.specials]
        fn = getattr(self.backend, "decode", None)
        if fn is not None:
            try:
                return str(fn(inner))
            except Exception:
                pass
        return "".join(inner)


# ---------------------------------------------------------------------------
# Data loading and splitting
# ---------------------------------------------------------------------------
def _try_rdkit():
    try:
        from rdkit import Chem

        return Chem
    except Exception:
        return None


def _pseudo_qm9_targets(smiles: str) -> list[float]:
    """Deterministic, finite, QM9-shaped synthetic targets for smoke tests."""
    chem = _try_rdkit()
    if chem is not None:
        mol = chem.MolFromSmiles(smiles)
        if mol is not None:
            n = max(mol.GetNumHeavyAtoms(), 1)
            try:
                from rdkit.Chem import Descriptors

                mw = float(Descriptors.MolWt(mol))
                rings = float(Descriptors.RingCount(mol))
                donors = float(Descriptors.NumHDonors(mol))
                acceptors = float(Descriptors.NumHAcceptors(mol))
            except Exception:
                mw, rings, donors, acceptors = 12.0 * n, 0.0, 0.0, 0.0
            mu = 0.12 * n + 0.013 * mw + 0.05 * rings
            alpha = 1.6 * n + 0.06 * mw + 0.2 * rings
            gap = 0.18 + 0.0007 * mw + 0.02 * rings
            homo = -(0.16 + 0.003 * n + 0.01 * donors)
            lumo = homo + gap
            r2 = 95.0 + 8.0 * n + 3.0 * rings + 2.0 * donors + 2.0 * acceptors
            return [mu, alpha, gap, homo, lumo, r2]
    digest = hashlib.sha256(smiles.encode("utf-8")).digest()
    base = [b / 255.0 for b in digest[:6]]
    n = max(len(smiles), 1)
    return [
        0.1 * n + base[0],
        1.5 * n + base[1],
        0.2 + 0.5 * base[2],
        -0.2 - 0.2 * base[3],
        -0.1 + 0.2 * base[4],
        100.0 + 10.0 * n * base[5],
    ]


def _read_records(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if path.suffix in PARQUET_SUFFIXES:
        try:
            import pandas as pd  # noqa: PLC0415 - optional at import time
        except Exception as exc:  # pragma: no cover
            raise RuntimeError(
                "Reading .parquet splits requires pandas + pyarrow (`uv sync`)."
            ) from exc
        frame = pd.read_parquet(path)
        records = frame.to_dict(orient="records")
    elif path.suffix == ".jsonl":
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
    elif path.suffix in (".csv", ".tsv"):
        delim = "\t" if path.suffix == ".tsv" else ","
        with path.open("r", encoding="utf-8-sig", newline="") as fh:
            records = [dict(row) for row in csv.DictReader(fh, delimiter=delim)]
    else:
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line and not line.startswith("#"):
                    records.append({"smiles": line.split()[0]})
    return records


def _record_smiles(rec: dict[str, Any]) -> str | None:
    for key in ("canonical_smiles", "smiles", "SMILES", "smi"):
        if key in rec and rec[key]:
            return str(rec[key])
    return None


def _split_candidates(base: Path, stem: str) -> list[Path]:
    return [base / f"{stem}{suffix}" for suffix in SPLIT_SUFFIXES]


#: Dataset names whose split files live inside the shared ``processed/qm9``
#: directory under non-default split stems.  ``download_datasets.py`` writes the
#: Bemis-Murcko scaffold split as ``qm9/{train,val}.parquet`` but the stratified
#: random split as ``qm9/{train_standard,val_standard}.parquet``.
QM9_VARIANT_SPLITS: dict[str, tuple[str, str]] = {
    "qm9": ("train", "val"),
    "qm9_scaffold": ("train", "val"),
    "qm9_standard": ("train_standard", "val_standard"),
}


def _dataset_split_layout(data_root: Path, dataset: str) -> tuple[Path, str, str]:
    """Return ``(base_dir, train_stem, val_stem)`` for ``dataset``.

    ``qm9_scaffold`` resolves to ``<data>/processed/qm9/{train,val}.parquet`` and
    ``qm9_standard`` to ``<data>/processed/qm9/{train_standard,val_standard}.parquet``;
    every other dataset uses ``<data>/processed/<dataset>/{train,val}.*``.
    """
    if dataset in QM9_VARIANT_SPLITS:
        train_stem, val_stem = QM9_VARIANT_SPLITS[dataset]
        base = data_root / "processed" / "qm9"
        if not base.exists():
            base = data_root / "qm9"
        return base, train_stem, val_stem
    return data_root / "processed" / dataset, "train", "val"


def _locate_data_path(task: str, dataset_name: str = "auto") -> Path | None:
    env = os.environ.get("MOLWARP_DATA_PATH") or os.environ.get("MOLWARP_QM9_PATH")
    data_root = Path(os.environ.get("MOLWARP_DATA_DIR") or os.environ.get("DATA_DIR") or (REPO_ROOT / "data"))
    candidates: list[Path] = []
    if env:
        candidates.append(Path(env))
    if dataset_name and dataset_name not in ("auto", "AUTO"):
        base, train_stem, _val_stem = _dataset_split_layout(data_root, dataset_name)
        candidates += _split_candidates(base, train_stem)
        candidates += _split_candidates(data_root / "processed" / dataset_name, "train")
        candidates += _split_candidates(data_root / dataset_name, "train")
    if task in TASK_TARGETS:
        candidates += _split_candidates(data_root / "processed" / "qm9", "train")
        candidates += [data_root / "qm9.csv", data_root / "qm9.jsonl", data_root / "qm9.parquet"]
    candidates += [
        data_root / "smiles.txt",
        data_root / "molecules.csv",
    ]
    for path in candidates:
        if path.exists() and path.is_file():
            return path
    return None


def load_raw_data(
    task: str,
    data_path: Path | None = None,
    target_names: Sequence[str] | None = None,
    dataset_name: str = "auto",
) -> tuple[list[str], list[list[float]] | None, bool]:
    """Return ``(smiles, targets, is_synthetic)``.

    Supports ``.parquet``, ``.jsonl``, ``.csv``/``.tsv`` and plain ``.smi``
    splits.  Regression targets are read from ``target_names`` (defaulting to
    the task's canonical order) so ``--targets gap,mu,r2,u0`` works end to end.
    """
    needs_targets = task in REGRESSION_TASKS
    keys = list(target_names) if target_names else list(TASK_TARGETS.get(task, QM9_TARGETS_LOCAL))
    path = data_path if data_path is not None else _locate_data_path(task, dataset_name)
    if path is not None and path.exists():
        records = _read_records(path)
        smiles: list[str] = []
        targets: list[list[float]] = []
        for rec in records:
            smi = _record_smiles(rec)
            if not smi:
                continue
            smiles.append(smi)
            if needs_targets:
                row = []
                for key in keys:
                    val = rec.get(key, rec.get(key.upper()))
                    row.append(float(val) if val not in (None, "") else 0.0)
                targets.append(row)
        if smiles:
            # Offline-built parquet splits carry an explicit is_synthetic_targets
            # flag; honour it so --require-real-data fails closed even when the
            # synthetic target values happen to be non-zero.
            synth = any(
                _is_synthetic_flag(record.get("is_synthetic_targets", False))
                for record in records
            )
            if needs_targets and not any(any(v != 0.0 for v in row) for row in targets):
                targets = [_pseudo_qm9_targets(s) for s in smiles]
                synth = True
            return smiles, (targets if needs_targets else None), synth

    smiles = list(SYNTHETIC_SMILES)
    if needs_targets:
        return smiles, [_pseudo_qm9_targets(s) for s in smiles], True
    return smiles, None, True


def _resolve_val_path(data_path: Path | None, val_path: Path | None) -> Path | None:
    """Resolve the validation file.

    Precedence: an explicit ``--val-path`` wins; otherwise, when the training
    file is the frozen ``track_b_train.jsonl`` split, its sibling
    ``track_b_val.jsonl`` is used automatically.
    """
    if val_path is not None:
        return Path(val_path)
    if data_path is not None:
        data_path = Path(data_path)
        if data_path.name == "track_b_train.jsonl":
            sibling = data_path.with_name("track_b_val.jsonl")
            if sibling.exists():
                return sibling
    return None


def load_train_val(
    task: str,
    data_path: Path | None = None,
    val_path: Path | None = None,
    val_frac: float = 0.1,
    seed: int = 0,
    target_names: Sequence[str] | None = None,
    dataset_name: str = "auto",
) -> tuple[list[str], list[list[float]] | None, list[str], list[list[float]] | None, bool]:
    """Return ``(train_smiles, train_targets, val_smiles, val_targets, is_synthetic)``.

    When a separate validation file is available (explicit ``--val-path`` or the
    frozen ``track_b_train.jsonl``/``track_b_val.jsonl`` sibling pair), train and
    validation are loaded independently and directly with no reshuffling, which
    guarantees zero leakage and reports ``data_is_synthetic=False`` (for tasks
    that do not need target columns).  Otherwise a deterministic Bemis-Murcko
    scaffold split is applied to the single dataset.
    """
    resolved_val = _resolve_val_path(data_path, val_path)
    if data_path is not None and resolved_val is not None:
        if not Path(data_path).exists():
            raise FileNotFoundError(f"--data-path not found: {data_path}")
        if not Path(resolved_val).exists():
            raise FileNotFoundError(f"--val-path not found: {resolved_val}")
        train_s, train_t, train_synth = load_raw_data(task, data_path, target_names, dataset_name)
        val_s, val_t, val_synth = load_raw_data(task, resolved_val, target_names, dataset_name)
        return train_s, train_t, val_s, val_t, bool(train_synth or val_synth)

    smiles, targets, is_synthetic = load_raw_data(task, data_path, target_names, dataset_name)
    train_s, train_t, val_s, val_t = scaffold_split(
        smiles, targets, val_frac=val_frac, seed=seed
    )
    return train_s, train_t, val_s, val_t, is_synthetic


def _canonical(smiles: str) -> str:
    chem = _try_rdkit()
    if chem is not None:
        mol = chem.MolFromSmiles(smiles)
        if mol is not None:
            return chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    return smiles


def _murcko(smiles: str) -> str:
    chem = _try_rdkit()
    if chem is not None:
        try:
            from rdkit.Chem.Scaffolds import MurckoScaffold

            mol = chem.MolFromSmiles(smiles)
            if mol is not None:
                return MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=True)
        except Exception:
            pass
    return smiles


def scaffold_split(
    smiles: Sequence[str],
    targets: Sequence[Sequence[float]] | None,
    val_frac: float = 0.1,
    seed: int = 0,
) -> tuple[list[str], list[list[float]] | None, list[str], list[list[float]] | None]:
    """Deterministic Bemis-Murcko scaffold split with canonical deduplication."""
    seen: set[str] = set()
    unique_smiles: list[str] = []
    unique_targets: list[list[float]] = []
    for i, smi in enumerate(smiles):
        key = _canonical(smi)
        if key in seen:
            continue
        seen.add(key)
        unique_smiles.append(smi)
        if targets is not None:
            unique_targets.append(list(targets[i]))

    groups: dict[str, list[int]] = {}
    for i, smi in enumerate(unique_smiles):
        groups.setdefault(_murcko(smi), []).append(i)
    group_keys = sorted(groups)
    random.Random(seed).shuffle(group_keys)

    target_val = max(1, int(round(len(unique_smiles) * val_frac)))
    val_idx: set[int] = set()
    for key in group_keys:
        if len(val_idx) >= target_val:
            break
        val_idx.update(groups[key])
    if not val_idx or len(val_idx) == len(unique_smiles):
        rng = random.Random(seed)
        idx = list(range(len(unique_smiles)))
        rng.shuffle(idx)
        n_val = max(1, min(len(idx) - 1, target_val))
        val_idx = set(idx[:n_val])

    train_s = [s for i, s in enumerate(unique_smiles) if i not in val_idx]
    val_s = [s for i, s in enumerate(unique_smiles) if i in val_idx]
    train_t = None if targets is None else [unique_targets[i] for i in range(len(unique_smiles)) if i not in val_idx]
    val_t = None if targets is None else [unique_targets[i] for i in range(len(unique_smiles)) if i in val_idx]
    return train_s, train_t, val_s, val_t


# ---------------------------------------------------------------------------
# Training utilities
# ---------------------------------------------------------------------------
def _build_lm_examples(
    smiles: Sequence[str],
    codec: TokenCodec,
    max_seq_len: int,
    return_stats: bool = False,
):
    """Encode SMILES into ``(ids, n_heavy_atoms)`` examples.

    When ``return_stats`` is true also return the number of sequences that had
    to be truncated to ``max_seq_len`` so the caller can fail loudly.
    """
    chem = _try_rdkit()
    examples: list[tuple[list[int], int]] = []
    truncated = 0
    for smi in smiles:
        ids = codec.encode_ids(smi, add_special_tokens=True)
        if len(ids) > max_seq_len:
            ids = ids[:max_seq_len]
            ids[-1] = codec.eos_id
            truncated += 1
        heavy = 1
        if chem is not None:
            mol = chem.MolFromSmiles(smi)
            if mol is not None:
                heavy = max(mol.GetNumHeavyAtoms(), 1)
        examples.append((ids, heavy))
    if return_stats:
        return examples, truncated
    return examples


def _pad_batch(batch: Sequence[Sequence[int]], pad_id: int, pin: bool = False):
    import torch

    max_len = max(len(x) for x in batch)
    input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    attention = torch.zeros((len(batch), max_len), dtype=torch.long)
    for i, seq in enumerate(batch):
        input_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
        attention[i, : len(seq)] = 1
    # Pinned host memory mirrors ``DataLoader(pin_memory=True)`` so H2D copies
    # are async-friendly on CUDA; a no-op on CPU.
    return _pin_tensor(input_ids, pin), _pin_tensor(attention, pin)


def _iter_batches(items, batch_size: int, seed: int, shuffle: bool = True):
    idx = list(range(len(items)))
    if shuffle:
        random.Random(seed).shuffle(idx)
    for start in range(0, len(idx), batch_size):
        yield [items[i] for i in idx[start : start + batch_size]]


def _resolve_device(name: str):
    import torch

    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _set_deterministic(seed: int, device=None) -> None:
    """Seed every RNG and force deterministic kernels for reproducible runs.

    Seeds ``random``/NumPy/PyTorch, disables cuDNN autotuning and asks PyTorch
    to use deterministic algorithms (``warn_only`` so unsupported CUDA ops do
    not abort an otherwise valid run).
    """
    import torch

    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    try:
        torch.cuda.manual_seed_all(seed)
    except Exception:
        pass
    try:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:
        pass
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass


def _unk_stats(codec: "TokenCodec", smiles: Sequence[str]) -> tuple[int, float]:
    """Return ``(unk_token_count, unk_rate)`` for ``smiles`` under ``codec``."""
    total = 0
    unk = 0
    for smi in smiles:
        toks = codec.tokens(smi)
        total += len(toks)
        for tok in toks:
            if tok not in codec.token_to_id:
                unk += 1
    return unk, (float(unk) / float(total) if total else 0.0)


def _input_token_count(attention, task: str) -> int:
    """Non-padding tokens that participate in the forward pass.

    Causal LM drops the final position from its input (it is only ever a
    target), matching :func:`FLOPsAccountant.record_step` accounting.
    """
    if task == "causal_lm":
        return int(attention[:, :-1].sum().item())
    return int(attention.sum().item())


def _optimizer_step(model, optimizer, scaler, *, grad_scale: float = 1.0) -> None:
    """Apply one optimizer update with optional exact token-weighted rescaling."""
    import torch

    if scaler is not None:
        scaler.unscale_(optimizer)
    if grad_scale != 1.0:
        for param in model.parameters():
            if param.grad is not None:
                param.grad.mul_(grad_scale)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    if scaler is not None:
        scaler.step(optimizer)
        scaler.update()
    else:
        optimizer.step()
    optimizer.zero_grad(set_to_none=True)


def _token_step_stats(token_counts: Sequence[int]) -> tuple[float, float]:
    """Return ``(mean, population_std)`` for a list of per-step token counts."""
    if not token_counts:
        return 0.0, 0.0
    mean = float(sum(token_counts)) / float(len(token_counts))
    variance = sum((float(x) - mean) ** 2 for x in token_counts) / float(len(token_counts))
    return mean, math.sqrt(max(variance, 0.0))


def _build_transformer(args, vocab_size: int, task: str):
    from molwarp.models.transformer import MolWarpTransformer

    arch = args.arch
    if task in REGRESSION_TASKS:
        model_task = "qm9_intensive"
    elif arch == "causal":
        model_task = "causal_lm"
    else:
        model_task = "mlm"
    preset = args.preset
    if args.smoke_test and preset == "30m":
        preset = "tiny"
    target_names = getattr(args, "target_names", None) or list(TASK_TARGETS.get(task, QM9_TARGETS_LOCAL))
    dropout = getattr(args, "dropout", None)
    if dropout is None:
        dropout = 0.0 if args.smoke_test else 0.1
    kwargs = dict(
        vocab_size=vocab_size,
        pos_encoding=args.pos_encoding,
        arch=arch,
        task=model_task,
        dropout=float(dropout),
        freeze_encoder=args.freeze_encoder,
        num_regression_targets=len(target_names),
    )
    if args.smoke_test and preset not in MolWarpTransformer.PRESETS:
        preset = "tiny"
    model = MolWarpTransformer.from_preset(preset, **kwargs)
    if model.max_seq_len < args.max_seq_len:
        model.max_seq_len = args.max_seq_len
    return model


def _mask_mlm(ids: Sequence[int], mask_id: int, vocab_size: int, rng: random.Random):
    corrupted = list(ids)
    labels = [-100] * len(ids)
    for i, token in enumerate(ids):
        if token in (0, 1, 2):  # pad/bos/eos
            continue
        if rng.random() < 0.15:
            r = rng.random()
            if r < 0.8:
                corrupted[i] = mask_id
            elif r < 0.9:
                corrupted[i] = rng.randrange(4, max(vocab_size, 5))
            labels[i] = token
    return corrupted, labels


def _evaluate_lm(
    model,
    examples,
    codec: TokenCodec,
    task: str,
    batch_size: int,
    device,
    seed: int,
    smiles: Sequence[str] | None = None,
    amp_dtype: str = "none",
    amp_enabled: bool = False,
):
    """Return ``(val_bp_atom, total_nll, per_molecule_rows)``.

    Per-example NLL is accumulated with ``reduction="none"`` so the returned
    rows are exact (no batch-size rounding) and feed the prediction parquet.
    """
    import torch

    is_cuda = _use_pinned_memory(device)
    model.eval()
    total_bits = 0.0
    total_atoms = 0
    total_nll = 0.0
    per_mol: list[dict[str, Any]] = []
    offset = 0
    with torch.no_grad():
        for batch in _iter_batches(examples, batch_size, seed, shuffle=False):
            ids_list = [e[0] for e in batch]
            atoms = [e[1] for e in batch]
            orig_ids = [examples[offset + i][0] for i in range(len(batch))]
            input_ids, attention = _pad_batch(ids_list, codec.pad_id, pin=is_cuda)
            input_ids = input_ids.to(device)
            attention = attention.to(device)

            with _autocast_context(amp_dtype, amp_enabled):
                if task == "causal_lm":
                    inp = input_ids[:, :-1]
                    labels = input_ids[:, 1:].clone()
                    labels[attention[:, 1:] == 0] = -100
                    logits = model(inp, attention_mask=attention[:, :-1])
                else:
                    rng = random.Random(seed + offset)
                    corrupted, label_rows = [], []
                    for ids in ids_list:
                        c, lab = _mask_mlm(ids, codec.mask_id, codec.vocab_size, rng)
                        corrupted.append(c)
                        label_rows.append(lab)
                    input_ids, attention = _pad_batch(corrupted, codec.pad_id, pin=is_cuda)
                    labels, _ = _pad_batch(label_rows, -100, pin=is_cuda)
                    input_ids = input_ids.to(device)
                    attention = attention.to(device)
                    labels = labels.to(device)
                    logits = model(input_ids, attention_mask=attention)

                vocab = logits.shape[-1]
                token_losses = torch.nn.functional.cross_entropy(
                    logits.reshape(-1, vocab),
                    labels.reshape(-1),
                    ignore_index=-100,
                    reduction="none",
                ).reshape(labels.shape)
            per_example_nll = token_losses.sum(dim=1).float().cpu().tolist()

            for i, (nll, atom) in enumerate(zip(per_example_nll, atoms)):
                nll = float(nll)
                bits = nll / math.log(2.0)
                seq_len = len(orig_ids[i])
                total_nll += nll
                total_bits += bits
                total_atoms += int(atom)
                smi = smiles[offset + i] if smiles is not None else None
                per_mol.append(
                    {
                        "canonical_smiles": _canonical(smi) if smi else "",
                        "nll_total": nll,
                        "bits_per_heavy_atom": bits / max(int(atom), 1),
                        "seq_len": int(seq_len),
                        "n_heavy_atoms": int(atom),
                        "fertility": float(seq_len) / max(int(atom), 1),
                    }
                )
            offset += len(batch)

    bp_atom = total_bits / max(total_atoms, 1)
    return bp_atom, total_nll, per_mol


def _batch_flops(accountant: FLOPsAccountant, batch_size: int, seq_len: int, attention_mask) -> float:
    """Exact FLOPs that ``accountant.record_step`` will add for this batch.

    Mirrors :meth:`FLOPsAccountant.record_step` exactly (including attention-mask
    padding exclusion) so a hard ``--iso-flops`` cap can be enforced *before*
    spending compute on a step that would overshoot the budget.
    """
    probe = FLOPsAccountant(
        param_count=accountant.param_count,
        n_layers=accountant.n_layers,
        d_model=accountant.d_model,
    )
    probe.record_step(batch_size, seq_len, attention_mask)
    return probe.total_flops


def _lr_multiplier(
    step: int,
    total_steps: int,
    schedule: str = "cosine",
    warmup_frac: float = 0.05,
) -> float:
    """Return the LR scale for ``step`` (linear warmup then cosine to 0.1x).

    ``constant`` always returns ``1.0``.  Otherwise the multiplier ramps
    linearly from ``0.1`` to ``1.0`` across the warmup window and then follows a
    cosine decay from ``1.0`` down to ``0.1`` over the remaining steps.
    """
    if str(schedule) == "constant":
        return 1.0
    total_steps = max(int(total_steps), 1)
    step = max(int(step), 0)
    warmup_steps = int(round(total_steps * max(float(warmup_frac), 0.0)))
    warmup_steps = min(max(warmup_steps, 1), total_steps)
    if step < warmup_steps:
        return 0.1 + 0.9 * (step / warmup_steps)
    remaining = max(total_steps - warmup_steps, 1)
    progress = min(max((step - warmup_steps) / remaining, 0.0), 1.0)
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))


def _estimate_total_steps(args, accountant, examples, codec: "TokenCodec", task: str) -> int:
    """Estimate the LR-schedule horizon (in *optimizer* steps) for this run.

    Precedence: explicit ``--max-steps``; else ``--iso-flops`` divided by the
    FLOPs of one representative optimizer step; else a conservative 1000.
    The representative sequence length is a deterministic mean over up to 256
    examples (never just ``examples[:batch_size]``) and the estimate accounts
    for gradient accumulation / ``--batch-tokens``.
    """
    import torch

    if getattr(args, "max_steps", None) is not None:
        return max(int(args.max_steps), 1)
    iso_flops = getattr(args, "iso_flops", None)
    if not (iso_flops and iso_flops > 0 and examples):
        return 1000
    batch_size = max(1, int(getattr(args, "batch_size", 1) or 1))
    n_sample = min(len(examples), 256)
    lengths = [max(len(examples[i][0]) - (1 if task == "causal_lm" else 0), 1)
               for i in range(n_sample)]
    mean_len = max(1, int(round(sum(lengths) / float(len(lengths)))))
    tokens_per_microbatch = float(batch_size * mean_len)
    mask = torch.ones((batch_size, mean_len), dtype=torch.long)
    flops_per_microbatch = _batch_flops(accountant, batch_size, mean_len, mask)
    batch_tokens = int(getattr(args, "batch_tokens", 0) or 0)
    if batch_tokens > 0:
        micro_per_optimizer = max(
            1, int(math.ceil(float(batch_tokens) / max(tokens_per_microbatch, 1.0)))
        )
    else:
        micro_per_optimizer = resolve_grad_accum_steps(args)
    step_flops = flops_per_microbatch * max(micro_per_optimizer, 1)
    if step_flops > 0:
        return max(1, int(iso_flops / step_flops))
    return 1000


def _apply_lr(args, optimizer, step: int, total_steps: int) -> float:
    """Set the optimizer LR for ``step`` and return the applied multiplier."""
    multiplier = _lr_multiplier(
        step,
        total_steps,
        getattr(args, "lr_schedule", "cosine"),
        getattr(args, "warmup_frac", 0.05),
    )
    base_lr = float(getattr(args, "lr", 3e-4))
    for group in optimizer.param_groups:
        group["lr"] = base_lr * multiplier
    return multiplier


def train_language_model(
    args,
    codec: TokenCodec,
    train_smiles,
    val_smiles,
    device,
    capture_model: bool = False,
):
    import torch

    seed = int(getattr(args, "seed", 0))
    _set_deterministic(seed, device)

    task = "causal_lm" if args.arch == "causal" else "mlm"
    model = _build_transformer(args, codec.vocab_size, task).to(device)
    weight_decay = float(getattr(args, "weight_decay", 0.01))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=weight_decay)
    grad_accum = resolve_grad_accum_steps(args)
    batch_tokens = int(getattr(args, "batch_tokens", 0) or 0)
    amp_dtype, amp_enabled, scaler = _resolve_amp(args, device)
    is_cuda = _use_pinned_memory(device)

    train_examples, train_trunc = _build_lm_examples(
        train_smiles, codec, args.max_seq_len, return_stats=True
    )
    val_examples, val_trunc = _build_lm_examples(
        val_smiles, codec, args.max_seq_len, return_stats=True
    )
    if not train_examples or not val_examples:
        raise RuntimeError("Empty train or validation split after preprocessing")
    truncated_count, truncated_frac = check_truncation(
        args, train_trunc + val_trunc, len(train_examples) + len(val_examples)
    )
    val_unk_count, val_unk_rate = _unk_stats(codec, val_smiles)

    accountant = FLOPsAccountant.from_model(model, model.n_layers, model.d_model)
    reset_peak_vram(device)
    max_steps = args.max_steps if args.max_steps is not None else (4 if args.smoke_test else 10**9)
    total_steps = _estimate_total_steps(args, accountant, train_examples, codec, task)
    run_start = time.time()
    deadline = run_start + max(float(args.budget_sec), 1.0)
    epoch = 0
    stop_training = False
    stop_reason = "max_steps"
    microbatch_steps = 0
    optimizer_steps = 0
    window_micro = 0
    window_input_tokens = 0
    window_loss_terms = 0
    microbatch_token_counts: list[int] = []
    optimizer_token_counts: list[int] = []

    def flush_window() -> None:
        nonlocal window_micro, window_input_tokens, window_loss_terms, optimizer_steps
        if window_micro == 0:
            return
        grad_scale = 1.0
        if batch_tokens > 0 and window_loss_terms > 0:
            # Microbatches were backwarded on loss_sum / batch_tokens; rescale by
            # batch_tokens / actual_loss_terms to obtain the exact token-weighted
            # mean gradient over this window.
            grad_scale = float(batch_tokens) / float(window_loss_terms)
        _optimizer_step(model, optimizer, scaler, grad_scale=grad_scale)
        optimizer_steps += 1
        optimizer_token_counts.append(window_input_tokens)
        window_micro = 0
        window_input_tokens = 0
        window_loss_terms = 0

    model.train()
    optimizer.zero_grad(set_to_none=True)
    while not stop_training and optimizer_steps < max_steps and time.time() < deadline:
        epoch += 1
        for batch in _iter_batches(train_examples, args.batch_size, seed=seed + epoch):
            ids_list = [e[0] for e in batch]
            input_ids, attention = _pad_batch(ids_list, codec.pad_id, pin=is_cuda)
            input_ids = input_ids.to(device)
            attention = attention.to(device)

            if task == "causal_lm":
                inp = input_ids[:, :-1]
                labels = input_ids[:, 1:].clone()
                labels[attention[:, 1:] == 0] = -100
            else:
                rng = random.Random(seed + microbatch_steps)
                corrupted, label_rows = [], []
                for ids in ids_list:
                    c, lab = _mask_mlm(ids, codec.mask_id, codec.vocab_size, rng)
                    corrupted.append(c)
                    label_rows.append(lab)
                inp, attention = _pad_batch(corrupted, codec.pad_id, pin=is_cuda)
                labels, _ = _pad_batch(label_rows, -100, pin=is_cuda)
                inp = inp.to(device)
                attention = attention.to(device)
                labels = labels.to(device)

            # Causal LM predicts token t+1 from positions 0..t, so attention and
            # FLOP accounting must use the S-1 input slice, not the full mask.
            step_attention = attention[:, :-1] if task == "causal_lm" else attention
            n_input_tokens = _input_token_count(attention, task)

            # Hard iso-FLOPs cap: refuse to start a step whose exact FLOPs would
            # exceed the budget, so every arm stops at genuinely matched compute.
            if (
                args.iso_flops
                and args.iso_flops > 0
                and accountant.num_steps > 0
                and accountant.total_flops
                + _batch_flops(accountant, inp.shape[0], inp.shape[1], step_attention)
                > args.iso_flops
            ):
                stop_reason = "iso_flops"
                stop_training = True
                break

            _apply_lr(args, optimizer, optimizer_steps, total_steps)

            with _autocast_context(amp_dtype, amp_enabled):
                logits = model(inp, attention_mask=step_attention)
                loss_sum = model.lm_loss(logits, labels, reduction="sum")
            n_loss_terms = int((labels != -100).sum().item())
            denom = float(batch_tokens) if batch_tokens > 0 else float(grad_accum)
            loss = loss_sum / max(denom, 1.0)
            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            # Exact per-microbatch FLOPs accounting (matches optimizer work).
            accountant.record_step(inp.shape[0], inp.shape[1], step_attention)
            microbatch_steps += 1
            microbatch_token_counts.append(n_input_tokens)
            window_micro += 1
            window_input_tokens += n_input_tokens
            window_loss_terms += n_loss_terms

            should_flush = (
                window_input_tokens >= batch_tokens
                if batch_tokens > 0
                else window_micro >= grad_accum
            )
            if should_flush:
                flush_window()
                if optimizer_steps >= max_steps:
                    stop_reason = "max_steps"
                    stop_training = True
                    break

            if time.time() >= deadline:
                stop_reason = "wall_clock"
                stop_training = True
                break

    # Flush any partial accumulation window so no gradients are silently lost.
    flush_window()

    elapsed = time.time() - run_start
    iso_flops = getattr(args, "iso_flops", None)
    if (
        iso_flops
        and iso_flops > 0
        and not getattr(args, "smoke_test", False)
        and not getattr(args, "allow_incomplete_flops", False)
        and stop_reason in ("wall_clock", "max_steps")
        and accountant.total_flops < iso_flops
    ):
        remaining = float(iso_flops) - float(accountant.total_flops)
        raise RuntimeError(
            "Training stopped early "
            f"({stop_reason}) after {elapsed:.1f}s, {microbatch_steps} microbatch steps and "
            f"{optimizer_steps} optimizer steps before reaching the iso-FLOPs budget: "
            f"{accountant.total_flops:.3e}/{float(iso_flops):.3e} FLOPs "
            f"({remaining:.3e} remaining). Increase --budget-sec / --max-steps or pass "
            f"--allow-incomplete-flops for deliberate debugging runs."
        )

    bp_atom, val_nll, per_mol = _evaluate_lm(
        model,
        val_examples,
        codec,
        task,
        args.batch_size,
        device,
        seed,
        smiles=val_smiles,
        amp_dtype=amp_dtype,
        amp_enabled=amp_enabled,
    )
    metrics = accountant.ledger(
        task=task,
        val_metric=float(bp_atom),
        val_bp_atom=float(bp_atom),
        val_nll_nats=float(val_nll),
        wall_time_sec=float(elapsed),
        config=vars(args),
        tokenizer_name=codec.tokenizer_name,
        tokenizer_is_fallback=codec.is_fallback,
        num_train=int(len(train_examples)),
        num_val=int(len(val_examples)),
    )
    metrics["param_count"] = float(model.param_count)
    metrics["stop_reason"] = stop_reason
    metrics["amp_dtype"] = amp_dtype
    metrics["grad_accum_steps"] = int(grad_accum)
    metrics["batch_tokens"] = int(batch_tokens)
    metrics["weight_decay"] = float(weight_decay)
    metrics["lr_schedule"] = str(getattr(args, "lr_schedule", "cosine"))
    metrics["truncated_count"] = int(truncated_count)
    metrics["train_truncated_count"] = int(train_trunc)
    metrics["val_truncated_count"] = int(val_trunc)
    metrics["truncated_frac"] = float(truncated_frac)
    metrics["val_unk_token_count"] = int(val_unk_count)
    metrics["val_unk_rate"] = float(val_unk_rate)
    metrics["optimizer_steps"] = int(optimizer_steps)
    metrics["microbatch_steps"] = int(microbatch_steps)
    mean_opt, std_opt = _token_step_stats(optimizer_token_counts)
    mean_micro, _ = _token_step_stats(microbatch_token_counts)
    metrics["mean_tokens_per_optimizer_step"] = float(mean_opt)
    metrics["std_tokens_per_optimizer_step"] = float(std_opt)
    metrics["mean_tokens_per_microbatch"] = float(mean_micro)
    if getattr(args, "save_predictions", False):
        metrics["_per_mol"] = per_mol
    if capture_model:
        return metrics, model
    return metrics


def _normalize_targets(train_t: np.ndarray, val_t: np.ndarray):
    """Standardize with TRAIN-SPLIT-ONLY statistics (std clamped >= 1e-8)."""
    mean = train_t.mean(axis=0)
    std = np.maximum(train_t.std(axis=0), 1e-8)
    return (train_t - mean) / std, (val_t - mean) / std, mean, std


def train_qm9_regression(args, codec: TokenCodec, train_smiles, train_t, val_smiles, val_t, device) -> dict[str, Any]:
    import torch

    seed = int(getattr(args, "seed", 0))
    _set_deterministic(seed, device)

    task_name = str(getattr(args, "task", "qm9_intensive"))
    target_names = getattr(args, "target_names", None) or list(TASK_TARGETS.get(task_name, QM9_TARGETS_LOCAL))
    model = _build_transformer(args, codec.vocab_size, task_name).to(device)
    weight_decay = float(getattr(args, "weight_decay", 0.01))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=weight_decay)
    grad_accum = resolve_grad_accum_steps(args)
    batch_tokens = int(getattr(args, "batch_tokens", 0) or 0)
    amp_dtype, amp_enabled, scaler = _resolve_amp(args, device)
    is_cuda = _use_pinned_memory(device)

    train_examples, train_trunc = _build_lm_examples(
        train_smiles, codec, args.max_seq_len, return_stats=True
    )
    val_examples, val_trunc = _build_lm_examples(
        val_smiles, codec, args.max_seq_len, return_stats=True
    )
    if not train_examples or not val_examples:
        raise RuntimeError("Empty train or validation split after preprocessing")
    truncated_count, truncated_frac = check_truncation(
        args, train_trunc + val_trunc, len(train_examples) + len(val_examples)
    )
    val_unk_count, val_unk_rate = _unk_stats(codec, val_smiles)
    y_train = np.asarray(train_t, dtype=np.float64)
    y_val = np.asarray(val_t, dtype=np.float64)
    y_train_n, y_val_n, mean, std = _normalize_targets(y_train, y_val)
    y_train_t = torch.tensor(y_train_n, dtype=torch.float32)
    y_val_t = torch.tensor(y_val_n, dtype=torch.float32)

    accountant = FLOPsAccountant.from_model(model, model.n_layers, model.d_model)
    reset_peak_vram(device)
    max_steps = args.max_steps if args.max_steps is not None else (4 if args.smoke_test else 10**9)
    total_steps = _estimate_total_steps(args, accountant, train_examples, codec, task_name)
    run_start = time.time()
    deadline = run_start + max(float(args.budget_sec), 1.0)
    epoch = 0
    stop_training = False
    stop_reason = "max_steps"
    microbatch_steps = 0
    optimizer_steps = 0
    window_micro = 0
    window_input_tokens = 0
    window_loss_terms = 0
    microbatch_token_counts: list[int] = []
    optimizer_token_counts: list[int] = []

    def flush_window() -> None:
        nonlocal window_micro, window_input_tokens, window_loss_terms, optimizer_steps
        if window_micro == 0:
            return
        grad_scale = 1.0
        if batch_tokens > 0 and window_loss_terms > 0:
            grad_scale = float(batch_tokens) / float(window_loss_terms)
        _optimizer_step(model, optimizer, scaler, grad_scale=grad_scale)
        optimizer_steps += 1
        optimizer_token_counts.append(window_input_tokens)
        window_micro = 0
        window_input_tokens = 0
        window_loss_terms = 0

    model.train()
    optimizer.zero_grad(set_to_none=True)
    while not stop_training and optimizer_steps < max_steps and time.time() < deadline:
        epoch += 1
        for batch_idx in _iter_batches(list(range(len(train_examples))), args.batch_size, seed=seed + epoch):
            ids_list = [train_examples[i][0] for i in batch_idx]
            input_ids, attention = _pad_batch(ids_list, codec.pad_id, pin=is_cuda)
            input_ids = input_ids.to(device)
            attention = attention.to(device)
            targets = y_train_t[batch_idx].to(device)
            n_input_tokens = _input_token_count(attention, task_name)

            # Hard iso-FLOPs cap, enforced before the step is paid for.
            if (
                args.iso_flops
                and args.iso_flops > 0
                and accountant.num_steps > 0
                and accountant.total_flops
                + _batch_flops(accountant, input_ids.shape[0], input_ids.shape[1], attention)
                > args.iso_flops
            ):
                stop_reason = "iso_flops"
                stop_training = True
                break

            _apply_lr(args, optimizer, optimizer_steps, total_steps)

            with _autocast_context(amp_dtype, amp_enabled):
                pred = model(input_ids, attention_mask=attention)
                loss_sum = torch.nn.functional.mse_loss(pred, targets, reduction="sum")
            n_loss_terms = int(pred.numel())
            denom = float(batch_tokens) if batch_tokens > 0 else float(grad_accum)
            loss = loss_sum / max(denom, 1.0)
            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            accountant.record_step(input_ids.shape[0], input_ids.shape[1], attention)
            microbatch_steps += 1
            microbatch_token_counts.append(n_input_tokens)
            window_micro += 1
            window_input_tokens += n_input_tokens
            window_loss_terms += n_loss_terms

            should_flush = (
                window_input_tokens >= batch_tokens
                if batch_tokens > 0
                else window_micro >= grad_accum
            )
            if should_flush:
                flush_window()
                if optimizer_steps >= max_steps:
                    stop_reason = "max_steps"
                    stop_training = True
                    break

            if time.time() >= deadline:
                stop_reason = "wall_clock"
                stop_training = True
                break

    flush_window()

    elapsed = time.time() - run_start
    iso_flops = getattr(args, "iso_flops", None)
    if (
        iso_flops
        and iso_flops > 0
        and not getattr(args, "smoke_test", False)
        and not getattr(args, "allow_incomplete_flops", False)
        and stop_reason in ("wall_clock", "max_steps")
        and accountant.total_flops < iso_flops
    ):
        remaining = float(iso_flops) - float(accountant.total_flops)
        raise RuntimeError(
            "Training stopped early "
            f"({stop_reason}) after {elapsed:.1f}s, {microbatch_steps} microbatch steps and "
            f"{optimizer_steps} optimizer steps before reaching the iso-FLOPs budget: "
            f"{accountant.total_flops:.3e}/{float(iso_flops):.3e} FLOPs "
            f"({remaining:.3e} remaining). Increase --budget-sec / --max-steps or pass "
            f"--allow-incomplete-flops for deliberate debugging runs."
        )

    model.eval()
    preds = []
    with torch.no_grad():
        for batch in _iter_batches(list(range(len(val_examples))), args.batch_size, seed=seed, shuffle=False):
            ids_list = [val_examples[i][0] for i in batch]
            input_ids, attention = _pad_batch(ids_list, codec.pad_id, pin=is_cuda)
            input_ids = input_ids.to(device)
            attention = attention.to(device)
            with _autocast_context(amp_dtype, amp_enabled):
                out = model(input_ids, attention_mask=attention)
            preds.append(out.float().cpu().numpy())
    pred_n = np.vstack(preds)
    pred = pred_n * std + mean

    mae = np.abs(pred - y_val).mean(axis=0)
    mae_by_target = {name: float(mae[i]) for i, name in enumerate(target_names[: len(mae)])}
    std_mae = float(np.mean(np.abs(pred_n - y_val_n)))
    per_mol = []
    for i in range(len(val_examples)):
        seq_len = len(val_examples[i][0])
        heavy = int(val_examples[i][1])
        per_mol.append(
            {
                "canonical_smiles": _canonical(val_smiles[i]),
                "y_true": [float(v) for v in y_val[i]],
                "y_pred": [float(v) for v in pred[i]],
                "seq_len": int(seq_len),
                "n_heavy_atoms": heavy,
                "fertility": float(seq_len) / max(heavy, 1),
            }
        )
    metrics = accountant.ledger(
        task=task_name,
        val_metric=float(np.mean(mae)),
        val_mae=float(np.mean(mae)),
        val_mae_by_target=mae_by_target,
        val_std_mae=std_mae,
        wall_time_sec=float(elapsed),
        config=vars(args),
        tokenizer_name=codec.tokenizer_name,
        tokenizer_is_fallback=codec.is_fallback,
        num_train=int(len(train_examples)),
        num_val=int(len(val_examples)),
        target_names=list(target_names),
    )
    metrics["param_count"] = float(model.param_count)
    metrics["stop_reason"] = stop_reason
    metrics["amp_dtype"] = amp_dtype
    metrics["grad_accum_steps"] = int(grad_accum)
    metrics["batch_tokens"] = int(batch_tokens)
    metrics["weight_decay"] = float(weight_decay)
    metrics["lr_schedule"] = str(getattr(args, "lr_schedule", "cosine"))
    metrics["truncated_count"] = int(truncated_count)
    metrics["train_truncated_count"] = int(train_trunc)
    metrics["val_truncated_count"] = int(val_trunc)
    metrics["truncated_frac"] = float(truncated_frac)
    metrics["val_unk_token_count"] = int(val_unk_count)
    metrics["val_unk_rate"] = float(val_unk_rate)
    metrics["optimizer_steps"] = int(optimizer_steps)
    metrics["microbatch_steps"] = int(microbatch_steps)
    mean_opt, std_opt = _token_step_stats(optimizer_token_counts)
    mean_micro, _ = _token_step_stats(microbatch_token_counts)
    metrics["mean_tokens_per_optimizer_step"] = float(mean_opt)
    metrics["std_tokens_per_optimizer_step"] = float(std_opt)
    metrics["mean_tokens_per_microbatch"] = float(mean_micro)
    if getattr(args, "save_predictions", False):
        metrics["_per_mol"] = per_mol
    return metrics


def run_classical(args, train_smiles, train_t, val_smiles, val_t) -> dict[str, Any]:
    from molwarp.models.classical import QM9_TARGETS as CLASSICAL_TARGETS
    from molwarp.models.classical import XGBoostBaseline

    n_estimators = args.xgb_estimators or (20 if args.smoke_test else 400)
    clf = XGBoostBaseline(
        n_estimators=n_estimators,
        max_depth=3 if args.smoke_test else 6,
        n_jobs=1 if args.smoke_test else -1,
        random_state=args.seed,
    )
    t0 = time.time()
    y_train = np.asarray(train_t, dtype=np.float64)
    y_val = np.asarray(val_t, dtype=np.float64)
    target_names = getattr(args, "target_names", None) or list(CLASSICAL_TARGETS)
    target_names = list(target_names)[: y_train.shape[1]]
    y_train_n, y_val_n, mean, std = _normalize_targets(y_train, y_val)
    clf.fit(train_smiles, y_train_n)
    pred_n = clf.predict(val_smiles)
    pred = pred_n * std + mean
    mae = np.abs(pred - y_val).mean(axis=0)
    mae_by_target = {target_names[i]: float(mae[i]) for i in range(min(len(target_names), len(mae)))}
    std_mae = float(np.mean(np.abs(pred_n - y_val_n)))
    per_mol = []
    for i, smi in enumerate(val_smiles):
        toks = GlyphTokenizer.tokenize(smi)
        heavy = 1
        chem = _try_rdkit()
        if chem is not None:
            mol = chem.MolFromSmiles(smi)
            if mol is not None:
                heavy = max(mol.GetNumHeavyAtoms(), 1)
        seq_len = len(toks)
        per_mol.append(
            {
                "canonical_smiles": _canonical(smi),
                "y_true": [float(v) for v in y_val[i]],
                "y_pred": [float(v) for v in pred[i]],
                "seq_len": int(seq_len),
                "n_heavy_atoms": int(heavy),
                "fertility": float(seq_len) / max(heavy, 1),
            }
        )
    return {
        "task": "classical_xgb",
        "val_metric": float(np.mean(mae)),
        "val_mae": float(np.mean(mae)),
        "val_mae_by_target": mae_by_target,
        "val_std_mae": std_mae,
        "tokens_processed": float(
            sum(len(GlyphTokenizer.tokenize(s)) for s in train_smiles)
        ),
        "param_count": float(clf.feature_dim * len(mae)),
        "mean_seq_len": 0.0,
        "p95_seq_len": 0.0,
        "max_seq_len": 0.0,
        "total_flops": 0.0,
        "peak_vram_mb": 0.0,
        "wall_time_sec": float(time.time() - t0),
        "feature_dim": float(clf.feature_dim),
        "num_train": int(len(train_smiles)),
        "num_val": int(len(val_smiles)),
        "config": vars(args),
        "target_names": target_names,
        "amp_dtype": "none",
        "grad_accum_steps": int(resolve_grad_accum_steps(args)),
        "truncated_count": 0,
        "truncated_frac": 0.0,
        **({"_per_mol": per_mol} if getattr(args, "save_predictions", False) else {}),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="molwarp Phase 1-2 baseline trainer")
    p.add_argument("--task", choices=list(VALID_TASKS), default="causal_lm")
    p.add_argument("--tokenizer", default="canonical_smiles")
    p.add_argument("--pos-encoding", choices=["rope", "alibi", "nope"], default="rope")
    p.add_argument("--arch", choices=["causal", "mlm"], default="causal")
    p.add_argument("--iso-flops", type=float, nargs="?", const=0.0, default=None,
                   help="Optional hard FLOPs cap; flag alone/0 disables the cap.")
    p.add_argument("--budget-sec", type=float, default=300.0)
    p.add_argument("--device", default="auto")
    p.add_argument("--smoke-test", action="store_true")
    p.add_argument("--output-dir", type=Path, default=REPO_ROOT / "experiments" / "results")
    p.add_argument("--data-path", type=Path, default=None)
    p.add_argument("--val-path", type=Path, default=None,
                   help="Optional frozen validation file; loaded directly when "
                        "--data-path is also given (zero leakage).")
    p.add_argument("--data-dir", type=Path, default=None,
                   help="Data root containing processed/<dataset>/{train,val}.parquet.")
    p.add_argument("--dataset-name", default="auto",
                   help="Dataset name; resolves data/processed/<name>/{train,val}.* splits.")
    p.add_argument("--run-name", default=None, help="Explicit run name for output artifacts.")
    p.add_argument("--targets", default=None,
                   help="Comma-separated regression target override, e.g. gap,mu,r2,u0.")
    p.add_argument("--preset", default="tiny")
    p.add_argument("--max-seq-len", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=32,
                   help="Microbatch size in molecules (also the VRAM cap under --batch-tokens).")
    p.add_argument("--batch-tokens", type=int, default=None,
                   help="If set, accumulate microbatches until >= this many non-padding "
                        "training tokens before each optimizer step.")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--dropout", type=float, default=None,
                   help="Dropout probability; default 0.0 for --smoke-test else 0.1.")
    p.add_argument("--lr-schedule", choices=["cosine", "constant"], default="cosine",
                   help="Learning-rate schedule: linear warmup + cosine decay, or constant.")
    p.add_argument("--warmup-frac", type=float, default=0.05,
                   help="Fraction of total steps spent in linear warmup (0.1x -> 1.0x LR).")
    p.add_argument("--max-steps", type=int, default=None,
                   help="Optimizer-step budget (None -> iso-FLOPs / wall-clock only).")
    p.add_argument("--val-frac", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--freeze-encoder", action="store_true")
    p.add_argument("--xgb-estimators", type=int, default=None)
    # ---- 6 GB VRAM bulletproofing ----
    p.add_argument("--amp", choices=["auto", "bf16", "fp16", "none"], default="auto",
                   help="Automatic mixed precision; auto -> bf16/fp16 on CUDA, none on CPU.")
    p.add_argument("--grad-accum-steps", type=int, default=1)
    p.add_argument("--effective-batch-size", type=int, default=None,
                   help="If set, grad_accum_steps = ceil(effective_batch_size / batch_size).")
    p.add_argument("--max-truncation-frac", type=float, default=0.005,
                   help="Fail if the truncated sequence fraction exceeds this (default 0.5%%).")
    p.add_argument("--allow-truncation", action="store_true",
                   help="Downgrade the truncation guard to a warning.")
    p.add_argument("--allow-incomplete-flops", action="store_true",
                   help="Permit stopping on --budget-sec/--max-steps before reaching the "
                        "iso-FLOPs budget (deliberate debugging only).")
    p.add_argument("--require-real-data", action="store_true",
                   help="Fail loudly if the loaded data would be synthetic.")
    p.add_argument("--allow-synthetic-data", action="store_true",
                   help="Explicitly allow synthetic targets even when "
                        "--require-real-data is set (fail-closed override).")
    p.add_argument("--check-done", action="store_true",
                   help="Compute this run's config_hash, compare it to an existing "
                        "<run>.DONE.json, and exit 0 (match) / 1 (stale or absent) "
                        "without training; used by resumable drivers.")
    # ---- Deliverable 2 artifacts ----
    p.add_argument("--save-predictions", action="store_true",
                   help="Write preds_<run_name>.parquet (exact 20-column schema).")
    return p


def _run_name(args) -> str:
    explicit = getattr(args, "run_name", None)
    if explicit:
        return str(explicit)
    if args.task == "classical_xgb":
        return "classical_xgb"
    name = f"{args.task}__{args.tokenizer}__{args.pos_encoding}__{args.arch}__{args.preset}"
    if getattr(args, "freeze_encoder", False):
        name += "__frozen"
    return name


def _find_split_in_dir(base: Path, stem: str) -> Path | None:
    for suffix in SPLIT_SUFFIXES:
        candidate = base / f"{stem}{suffix}"
        if candidate.exists():
            return candidate
    return None


def _resolve_input_paths(args) -> tuple[Path | None, Path | None, str]:
    dataset = str(getattr(args, "dataset_name", "auto") or "auto")
    data_path = getattr(args, "data_path", None)
    val_path = getattr(args, "val_path", None)
    data_root = Path(
        getattr(args, "data_dir", None)
        or os.environ.get("MOLWARP_DATA_DIR")
        or os.environ.get("DATA_DIR")
        or (REPO_ROOT / "data")
    )
    if dataset not in ("auto", "AUTO"):
        base, train_stem, val_stem = _dataset_split_layout(data_root, dataset)
        if not base.exists():
            base = data_root / "processed" / dataset
            train_stem, val_stem = "train", "val"
        if not base.exists():
            base = data_root / dataset
        if data_path is None:
            data_path = _find_split_in_dir(base, train_stem)
        if val_path is None:
            val_path = _find_split_in_dir(base, val_stem)
    if dataset in ("auto", "AUTO"):
        if data_path is not None:
            dataset = Path(data_path).parent.name or "auto"
        else:
            dataset = "synthetic"
    return data_path, val_path, dataset


def _materialize_prediction_rows(args, metrics, dataset_name: str) -> list[dict[str, Any]]:
    per_mol = metrics.get("_per_mol", []) or []
    task = args.task
    target_names = list(
        metrics.get("target_names")
        or getattr(args, "target_names", None)
        or TASK_TARGETS.get(task, QM9_TARGETS_LOCAL)
    )
    total_flops = float(metrics.get("total_flops", 0.0))
    nan = float("nan")
    rows: list[dict[str, Any]] = []
    for i, pm in enumerate(per_mol):
        base = {
            "mol_id": f"{dataset_name}:val:{i}",
            "canonical_smiles": pm.get("canonical_smiles", ""),
            "dataset": dataset_name,
            "split": "val",
            "seed": int(getattr(args, "seed", 0)),
            "tokenizer": str(getattr(args, "tokenizer", "")),
            "traversal": str(getattr(args, "tokenizer", "")),
            "arch_pos_enc": str(getattr(args, "pos_encoding", "")),
            "arch_mode": str(getattr(args, "arch", "")),
            "seq_len": int(pm.get("seq_len", 0)),
            "n_heavy_atoms": int(pm.get("n_heavy_atoms", 0)),
            "fertility": float(pm.get("fertility", 0.0)),
            "total_train_flops": total_flops,
        }
        if task in LM_TASKS:
            row = dict(base)
            row.update(
                target_name="lm",
                y_true=nan,
                y_pred=nan,
                abs_error=nan,
                sq_error=nan,
                nll_total=float(pm.get("nll_total", nan)),
                bits_per_heavy_atom=float(pm.get("bits_per_heavy_atom", nan)),
            )
            rows.append(row)
        else:
            for j, target_name in enumerate(target_names):
                y_true = float(pm["y_true"][j])
                y_pred = float(pm["y_pred"][j])
                row = dict(base)
                row.update(
                    target_name=target_name,
                    y_true=y_true,
                    y_pred=y_pred,
                    abs_error=abs(y_true - y_pred),
                    sq_error=(y_true - y_pred) ** 2,
                    nll_total=nan,
                    bits_per_heavy_atom=nan,
                )
                rows.append(row)
    return rows


CONFIG_HASH_FIELDS = (
    "task",
    "dataset",
    "tokenizer",
    "pos_encoding",
    "arch",
    "targets",
    "preset",
    "iso_flops",
    "seed",
    "max_seq_len",
    "lr",
    "warmup_frac",
    "weight_decay",
    "dropout",
    "batch_tokens",
    "lr_schedule",
    "data_fingerprint",
)


def _data_fingerprint(
    data_path: str | Path | None, val_path: str | Path | None
) -> str | None:
    """Deterministic SHA-256 over the on-disk bytes of the train/val splits.

    Returns ``None`` when neither file exists so config hashes for synthetic /
    in-memory runs stay stable.  Any change to the underlying data (a rebuild)
    changes the digest and therefore invalidates stale ``DONE`` markers.
    """
    hasher = hashlib.sha256()
    found = False
    for raw_path in (data_path, val_path):
        if raw_path is None:
            continue
        path = Path(raw_path)
        if not path.exists() or not path.is_file():
            continue
        found = True
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                hasher.update(chunk)
    return hasher.hexdigest() if found else None


def compute_config_hash(args, dataset_name: str) -> str:
    """Deterministic SHA-256 over the scientific configuration of a run."""
    target_names = getattr(args, "target_names", None)
    if target_names is None:
        target_names = resolve_target_names(
            str(getattr(args, "task", "causal_lm")), getattr(args, "targets", None)
        )
    payload = {
        "task": str(getattr(args, "task", "")),
        "dataset": str(dataset_name),
        "tokenizer": str(getattr(args, "tokenizer", "")),
        "pos_encoding": str(getattr(args, "pos_encoding", "")),
        "arch": str(getattr(args, "arch", "")),
        "targets": list(target_names),
        "preset": str(getattr(args, "preset", "")),
        "iso_flops": getattr(args, "iso_flops", None),
        "seed": int(getattr(args, "seed", 0)),
        "max_seq_len": int(getattr(args, "max_seq_len", 0)),
        "lr": float(getattr(args, "lr", 0.0)),
        "warmup_frac": float(getattr(args, "warmup_frac", 0.0)),
        "weight_decay": float(getattr(args, "weight_decay", 0.01)),
        "dropout": getattr(args, "dropout", None),
        "batch_tokens": getattr(args, "batch_tokens", None),
        "lr_schedule": str(getattr(args, "lr_schedule", "cosine")),
        "data_fingerprint": _data_fingerprint(
            getattr(args, "data_path", None), getattr(args, "val_path", None)
        ),
    }
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), default=_json_default
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _done_marker_path(output_dir: str | Path, run_name: str) -> Path:
    return Path(output_dir) / f"{run_name}.DONE.json"


def resume_config_hash_matches(
    run_name: str, output_dir: str | Path, config_hash: str
) -> bool:
    """Return ``True`` when an existing DONE marker matches ``config_hash``."""
    path = _done_marker_path(output_dir, run_name)
    if not path.exists():
        return False
    try:
        done = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    stored = done.get("config_hash") if isinstance(done, dict) else None
    return bool(stored) and str(stored) == str(config_hash)


def _write_run_artifacts(args, metrics, dataset_name: str, run_name: str, wall_sec: float):
    """Write metrics JSON, optional predictions parquet and DONE marker."""
    import torch

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / f"metrics_{run_name}.json"
    compat_path = out_dir / f"{run_name}.json"

    per_mol = metrics.pop("_per_mol", None)
    metrics["run_name"] = run_name
    metrics["dataset_name"] = dataset_name
    serialized = json.dumps(metrics, indent=2, default=_json_default) + "\n"
    compat_path.write_text(serialized, encoding="utf-8")
    metrics_path.write_text(serialized, encoding="utf-8")

    preds_path: Path | None = None
    if getattr(args, "save_predictions", False):
        rows = _materialize_prediction_rows(args, {"_per_mol": per_mol, **metrics}, dataset_name)
        try:
            import pandas as pd  # noqa: PLC0415
        except Exception as exc:  # pragma: no cover
            raise RuntimeError("--save-predictions requires pandas + pyarrow (`uv sync`).") from exc
        frame = pd.DataFrame(rows, columns=list(PREDICTION_COLUMNS))
        preds_path = out_dir / f"preds_{run_name}.parquet"
        frame.to_parquet(preds_path, index=False)

    if getattr(args, "save_predictions", False) or getattr(args, "run_name", None) is not None:
        done = {
            "status": "complete",
            "run_name": run_name,
            "preds_file": str(preds_path) if preds_path is not None else None,
            "metrics_file": str(metrics_path),
            "total_train_flops": float(metrics.get("total_flops", 0.0)),
            "tokens_seen": int(float(metrics.get("tokens_processed", 0.0))),
            "peak_vram_mb": float(metrics.get("peak_vram_mb", 0.0)),
            "wall_sec": float(wall_sec),
            "timestamp": metrics.get("timestamp"),
            "config_hash": metrics.get("config_hash"),
        }
        (out_dir / f"{run_name}.DONE.json").write_text(
            json.dumps(done, indent=2, default=_json_default) + "\n", encoding="utf-8"
        )

    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    return compat_path, metrics_path, preds_path


def main(argv: Sequence[str] | None = None) -> int:
    raw_argv = list(argv) if argv is not None else sys.argv[1:]
    args = build_parser().parse_args(raw_argv)
    explicit_truncation = any(
        str(tok) == "--max-truncation-frac" or str(tok).startswith("--max-truncation-frac=")
        for tok in raw_argv
    )
    if args.smoke_test:
        args.budget_sec = min(float(args.budget_sec), 30.0)
        args.max_seq_len = min(int(args.max_seq_len), 48)
        args.batch_size = min(int(args.batch_size), 8)
        if args.max_steps is None:
            args.max_steps = 4
    if args.dropout is None:
        args.dropout = 0.0 if args.smoke_test else 0.1

    args.output_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    args.target_names = resolve_target_names(args.task, args.targets)
    data_path, val_path, dataset_name = _resolve_input_paths(args)
    args.data_path = data_path
    args.val_path = val_path
    args.dataset_name = dataset_name
    args._explicit_truncation = explicit_truncation
    config_hash = compute_config_hash(args, dataset_name)

    if getattr(args, "check_done", False):
        run_name = _run_name(args)
        matches = resume_config_hash_matches(run_name, args.output_dir, config_hash)
        return 0 if matches else 1

    train_s, train_t, val_s, val_t, is_synthetic = load_train_val(
        args.task,
        data_path,
        val_path,
        val_frac=args.val_frac,
        seed=args.seed,
        target_names=args.target_names,
        dataset_name=dataset_name,
    )
    if args.require_real_data and is_synthetic and not args.allow_synthetic_data:
        raise RuntimeError(
            "--require-real-data was set but the resolved data would be synthetic. "
            f"dataset={dataset_name!r}, data_path={data_path}. Prepare real "
            "parquet/jsonl splits under data/processed/<dataset>/ or pass "
            "--data-path + --val-path."
        )
    if args.smoke_test:
        train_s = train_s[:16]
        if train_t is not None:
            train_t = train_t[:16]
        val_s = val_s[:8]
        if val_t is not None:
            val_t = val_t[:8]

    device = _resolve_device(args.device) if args.task != "classical_xgb" else None

    import torch

    try:
        if args.task == "classical_xgb":
            if train_t is None or val_t is None:
                raise RuntimeError("classical_xgb requires a QM9-style target table")
            metrics = run_classical(args, train_s, train_t, val_s, val_t)
        else:
            codec = TokenCodec(args.tokenizer, seed=args.seed)
            codec.build_vocab(train_s)
            if args.task in REGRESSION_TASKS:
                assert train_t is not None and val_t is not None
                metrics = train_qm9_regression(args, codec, train_s, train_t, val_s, val_t, device)
            else:
                metrics = train_language_model(args, codec, train_s, val_s, device)
    except BaseException as exc:  # noqa: BLE001 - re-raise after contextualising OOM
        if _looks_like_cuda_oom(exc):
            raise RuntimeError(_CUDA_OOM_HINT) from exc
        raise

    metrics["task"] = args.task
    metrics["wall_time_sec"] = float(time.time() - t_start)
    metrics["data_is_synthetic"] = bool(is_synthetic)
    metrics["device"] = str(device) if device is not None else "cpu"
    metrics["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    metrics["dataset_name"] = dataset_name
    metrics["config_hash"] = config_hash
    metrics["target_names"] = list(args.target_names)
    metrics.setdefault("amp_dtype", "none")
    metrics.setdefault("grad_accum_steps", int(resolve_grad_accum_steps(args)))
    metrics.setdefault("truncated_count", 0)
    metrics.setdefault("train_truncated_count", 0)
    metrics.setdefault("val_truncated_count", 0)
    metrics.setdefault("truncated_frac", 0.0)
    metrics.setdefault("val_unk_token_count", 0)
    metrics.setdefault("val_unk_rate", 0.0)
    metrics.setdefault("optimizer_steps", 0)
    metrics.setdefault("microbatch_steps", 0)
    metrics.setdefault("mean_tokens_per_optimizer_step", 0.0)
    metrics.setdefault("std_tokens_per_optimizer_step", 0.0)
    metrics.setdefault("mean_tokens_per_microbatch", 0.0)
    metrics.setdefault("batch_tokens", int(getattr(args, "batch_tokens", 0) or 0))
    metrics.setdefault("weight_decay", float(getattr(args, "weight_decay", 0.01)))

    run_name = _run_name(args)
    wall_sec = float(time.time() - t_start)
    compat_path, metrics_path, preds_path = _write_run_artifacts(
        args, metrics, dataset_name, run_name, wall_sec
    )
    # ``metrics`` had internal prediction rows stripped in-place; re-read the
    # serialized metrics for the console summary so it stays JSON-clean.
    printable = json.loads(compat_path.read_text(encoding="utf-8"))
    print(json.dumps(printable, indent=2, default=_json_default))
    print(f"\nWROTE {compat_path}")
    print(f"WROTE {metrics_path}")
    if preds_path is not None:
        print(f"WROTE {preds_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
