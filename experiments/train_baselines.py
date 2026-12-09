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


def _load_external_tokenizer(name: str):
    """Best-effort loader for tokenizers implemented by sibling workers.

    Resolves every supported fixed-vocab and external baseline name through
    :func:`molwarp.baselines.get_tokenizer` (``canonical``/``canonical_smiles``,
    ``rcm``, ``spectral``, ``bfs``, ``randomized``, ``adversarial``,
    ``smirk_gpe``, ``selfies``, ``atom_in_smiles``, ...).  Returns ``None`` only
    when the name is unknown or the baseline package is unavailable, in which
    case :class:`TokenCodec` falls back to the glyph tokenizer.
    """
    name = str(name).strip().lower()
    if name in ("candidate", "candidate_tokenizer"):
        try:
            from molwarp.candidate_tokenizer import CandidateTokenizer  # type: ignore

            return CandidateTokenizer()
        except Exception:
            return None
    try:
        from molwarp.baselines import get_tokenizer  # type: ignore
    except Exception:
        return None
    try:
        return get_tokenizer(name)
    except Exception:
        return None


class TokenCodec:
    """Uniform token-string <-> id interface over any molwarp-style tokenizer."""

    def __init__(self, tokenizer_name: str = "canonical_smiles") -> None:
        self.tokenizer_name = tokenizer_name
        self.backend = _load_external_tokenizer(tokenizer_name)
        self.is_fallback = self.backend is None
        if self.backend is None:
            self.backend = GlyphTokenizer()
        self.token_to_id: dict[str, int] = {}
        self.id_to_token: dict[int, str] = {}
        self.specials = list(GlyphTokenizer.SPECIALS)
        self._reset_vocab()

    def _reset_vocab(self) -> None:
        self.token_to_id = {}
        self.id_to_token = {}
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

    def tokens(self, smiles: str) -> list[str]:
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
            return []
        if isinstance(toks[0], int):
            # Backend returned ids; decode back to token strings when possible.
            try:
                toks = self.backend.convert_ids_to_tokens(toks)
            except Exception:
                toks = [str(t) for t in toks]
        return [str(t) for t in toks if str(t) not in ("<bos>", "<eos>", "<pad>")]

    def build_vocab(self, smiles_list: Iterable[str]) -> None:
        self._reset_vocab()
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
    if path.suffix == ".jsonl":
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
    elif path.suffix in (".csv", ".tsv"):
        delim = "\t" if path.suffix == ".tsv" else ","
        with path.open("r", encoding="utf-8", newline="") as fh:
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


def _locate_data_path(task: str) -> Path | None:
    env = os.environ.get("MOLWARP_DATA_PATH") or os.environ.get("MOLWARP_QM9_PATH")
    candidates = []
    if env:
        candidates.append(Path(env))
    if task == "qm9_intensive":
        candidates += [REPO_ROOT / "data" / "qm9.csv", REPO_ROOT / "data" / "qm9.jsonl"]
    candidates += [
        REPO_ROOT / "data" / "smiles.txt",
        REPO_ROOT / "data" / "molecules.csv",
    ]
    for path in candidates:
        if path.exists() and path.is_file():
            return path
    return None


def load_raw_data(task: str, data_path: Path | None = None) -> tuple[list[str], list[list[float]] | None, bool]:
    """Return ``(smiles, targets, is_synthetic)``."""
    needs_targets = task in ("qm9_intensive", "classical_xgb")
    path = data_path if data_path is not None else _locate_data_path(task)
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
                for key in QM9_TARGETS_LOCAL:
                    val = rec.get(key, rec.get(key.upper()))
                    row.append(float(val) if val not in (None, "") else 0.0)
                targets.append(row)
        if smiles:
            synth = False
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
        train_s, train_t, train_synth = load_raw_data(task, data_path)
        val_s, val_t, val_synth = load_raw_data(task, resolved_val)
        return train_s, train_t, val_s, val_t, bool(train_synth or val_synth)

    smiles, targets, is_synthetic = load_raw_data(task, data_path)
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
def _build_lm_examples(smiles: Sequence[str], codec: TokenCodec, max_seq_len: int):
    chem = _try_rdkit()
    examples: list[tuple[list[int], int]] = []
    for smi in smiles:
        ids = codec.encode_ids(smi, add_special_tokens=True)
        if len(ids) > max_seq_len:
            ids = ids[:max_seq_len]
            ids[-1] = codec.eos_id
        heavy = 1
        if chem is not None:
            mol = chem.MolFromSmiles(smi)
            if mol is not None:
                heavy = max(mol.GetNumHeavyAtoms(), 1)
        examples.append((ids, heavy))
    return examples


def _pad_batch(batch: Sequence[Sequence[int]], pad_id: int):
    import torch

    max_len = max(len(x) for x in batch)
    input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    attention = torch.zeros((len(batch), max_len), dtype=torch.long)
    for i, seq in enumerate(batch):
        input_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
        attention[i, : len(seq)] = 1
    return input_ids, attention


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


def _build_transformer(args, vocab_size: int, task: str):
    from molwarp.models.transformer import MolWarpTransformer

    arch = args.arch
    if task == "qm9_intensive":
        model_task = "qm9_intensive"
    elif arch == "causal":
        model_task = "causal_lm"
    else:
        model_task = "mlm"
    preset = args.preset
    if args.smoke_test and preset == "30m":
        preset = "tiny"
    kwargs = dict(
        vocab_size=vocab_size,
        pos_encoding=args.pos_encoding,
        arch=arch,
        task=model_task,
        dropout=float(getattr(args, "dropout", 0.0 if args.smoke_test else 0.1)),
        freeze_encoder=args.freeze_encoder,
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


def _evaluate_lm(model, examples, codec: TokenCodec, task: str, batch_size: int, device, seed: int):
    import torch

    model.eval()
    total_bits = 0.0
    total_atoms = 0
    total_nll = 0.0
    with torch.no_grad():
        for batch in _iter_batches(examples, batch_size, seed, shuffle=False):
            ids_list = [e[0] for e in batch]
            atoms = [e[1] for e in batch]
            input_ids, attention = _pad_batch(ids_list, codec.pad_id)
            input_ids = input_ids.to(device)
            attention = attention.to(device)

            if task == "causal_lm":
                inp = input_ids[:, :-1]
                labels = input_ids[:, 1:].clone()
                labels[attention[:, 1:] == 0] = -100
                logits = model(inp, attention_mask=attention[:, :-1])
            else:
                rng = random.Random(seed)
                corrupted, label_rows = [], []
                for ids in ids_list:
                    c, lab = _mask_mlm(ids, codec.mask_id, codec.vocab_size, rng)
                    corrupted.append(c)
                    label_rows.append(lab)
                input_ids, attention = _pad_batch(corrupted, codec.pad_id)
                labels, _ = _pad_batch(label_rows, -100)
                input_ids = input_ids.to(device)
                attention = attention.to(device)
                labels = labels.to(device)
                logits = model(input_ids, attention_mask=attention)

            vocab = logits.shape[-1]
            nll = torch.nn.functional.cross_entropy(
                logits.reshape(-1, vocab), labels.reshape(-1), ignore_index=-100, reduction="sum"
            )
            total_nll += float(nll.item())
            total_bits += float(nll.item()) / math.log(2.0)
            total_atoms += int(sum(atoms))

    bp_atom = total_bits / max(total_atoms, 1)
    return bp_atom, total_nll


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


def train_language_model(
    args,
    codec: TokenCodec,
    train_smiles,
    val_smiles,
    device,
    capture_model: bool = False,
):
    import torch

    task = "causal_lm" if args.arch == "causal" else "mlm"
    model = _build_transformer(args, codec.vocab_size, task).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    train_examples = _build_lm_examples(train_smiles, codec, args.max_seq_len)
    val_examples = _build_lm_examples(val_smiles, codec, args.max_seq_len)
    if not train_examples or not val_examples:
        raise RuntimeError("Empty train or validation split after preprocessing")

    accountant = FLOPsAccountant.from_model(model, model.n_layers, model.d_model)
    reset_peak_vram(device)
    max_steps = args.max_steps if args.max_steps is not None else (4 if args.smoke_test else 10**9)
    deadline = time.time() + max(float(args.budget_sec), 1.0)
    step = 0
    epoch = 0
    stop_reason = "max_steps"
    model.train()
    while step < max_steps and time.time() < deadline:
        epoch += 1
        for batch in _iter_batches(train_examples, args.batch_size, seed=args.seed + epoch):
            ids_list = [e[0] for e in batch]
            input_ids, attention = _pad_batch(ids_list, codec.pad_id)
            input_ids = input_ids.to(device)
            attention = attention.to(device)

            if task == "causal_lm":
                inp = input_ids[:, :-1]
                labels = input_ids[:, 1:].clone()
                labels[attention[:, 1:] == 0] = -100
                logits = model(inp, attention_mask=attention[:, :-1])
            else:
                rng = random.Random(args.seed + step)
                corrupted, label_rows = [], []
                for ids in ids_list:
                    c, lab = _mask_mlm(ids, codec.mask_id, codec.vocab_size, rng)
                    corrupted.append(c)
                    label_rows.append(lab)
                inp, attention = _pad_batch(corrupted, codec.pad_id)
                labels, _ = _pad_batch(label_rows, -100)
                inp = inp.to(device)
                attention = attention.to(device)
                labels = labels.to(device)
                logits = model(inp, attention_mask=attention)

            # Hard iso-FLOPs cap: refuse to start a step whose exact FLOPs would
            # exceed the budget, so every arm stops at genuinely matched compute.
            if (
                args.iso_flops
                and args.iso_flops > 0
                and accountant.num_steps > 0
                and accountant.total_flops
                + _batch_flops(accountant, inp.shape[0], inp.shape[1], attention)
                > args.iso_flops
            ):
                stop_reason = "iso_flops"
                break

            loss = model.lm_loss(logits, labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            accountant.record_step(inp.shape[0], inp.shape[1], attention)
            step += 1
            if step >= max_steps:
                stop_reason = "max_steps"
                break
            if time.time() >= deadline:
                stop_reason = "wall_clock"
                break
        else:
            # Batch loop finished an epoch without stopping; keep training.
            continue
        break

    bp_atom, val_nll = _evaluate_lm(model, val_examples, codec, task, args.batch_size, device, args.seed)
    metrics = accountant.ledger(
        task=task,
        val_metric=float(bp_atom),
        val_bp_atom=float(bp_atom),
        val_nll_nats=float(val_nll),
        wall_time_sec=0.0,
        config=vars(args),
        tokenizer_name=codec.tokenizer_name,
        tokenizer_is_fallback=codec.is_fallback,
        num_train=int(len(train_examples)),
        num_val=int(len(val_examples)),
    )
    metrics["param_count"] = float(model.param_count)
    metrics["stop_reason"] = stop_reason
    if capture_model:
        return metrics, model
    return metrics


def _normalize_targets(train_t: np.ndarray, val_t: np.ndarray):
    mean = train_t.mean(axis=0)
    std = train_t.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    return (train_t - mean) / std, (val_t - mean) / std, mean, std


def train_qm9_regression(args, codec: TokenCodec, train_smiles, train_t, val_smiles, val_t, device) -> dict[str, Any]:
    import torch

    model = _build_transformer(args, codec.vocab_size, "qm9_intensive").to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    train_examples = _build_lm_examples(train_smiles, codec, args.max_seq_len)
    val_examples = _build_lm_examples(val_smiles, codec, args.max_seq_len)
    y_train = np.asarray(train_t, dtype=np.float64)
    y_val = np.asarray(val_t, dtype=np.float64)
    y_train_n, y_val_n, mean, std = _normalize_targets(y_train, y_val)
    y_train_t = torch.tensor(y_train_n, dtype=torch.float32)
    y_val_t = torch.tensor(y_val_n, dtype=torch.float32)

    accountant = FLOPsAccountant.from_model(model, model.n_layers, model.d_model)
    reset_peak_vram(device)
    max_steps = args.max_steps if args.max_steps is not None else (4 if args.smoke_test else 10**9)
    deadline = time.time() + max(float(args.budget_sec), 1.0)
    step = 0
    epoch = 0
    stop_reason = "max_steps"
    model.train()
    while step < max_steps and time.time() < deadline:
        epoch += 1
        for batch_idx in _iter_batches(list(range(len(train_examples))), args.batch_size, seed=args.seed + epoch):
            ids_list = [train_examples[i][0] for i in batch_idx]
            input_ids, attention = _pad_batch(ids_list, codec.pad_id)
            input_ids = input_ids.to(device)
            attention = attention.to(device)
            targets = y_train_t[batch_idx].to(device)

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
                break

            pred = model(input_ids, attention_mask=attention)
            loss = torch.nn.functional.mse_loss(pred, targets)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            accountant.record_step(input_ids.shape[0], input_ids.shape[1], attention)
            step += 1
            if step >= max_steps:
                stop_reason = "max_steps"
                break
            if time.time() >= deadline:
                stop_reason = "wall_clock"
                break
        else:
            continue
        break

    model.eval()
    preds = []
    with torch.no_grad():
        for batch in _iter_batches(list(range(len(val_examples))), args.batch_size, seed=args.seed, shuffle=False):
            ids_list = [val_examples[i][0] for i in batch]
            input_ids, attention = _pad_batch(ids_list, codec.pad_id)
            input_ids = input_ids.to(device)
            attention = attention.to(device)
            preds.append(model(input_ids, attention_mask=attention).float().cpu().numpy())
    pred_n = np.vstack(preds)
    pred = pred_n * std + mean

    mae = np.abs(pred - y_val).mean(axis=0)
    mae_by_target = {name: float(mae[i]) for i, name in enumerate(QM9_TARGETS_LOCAL)}
    metrics = accountant.ledger(
        task="qm9_intensive",
        val_metric=float(np.mean(mae)),
        val_mae=float(np.mean(mae)),
        val_mae_by_target=mae_by_target,
        wall_time_sec=0.0,
        config=vars(args),
        tokenizer_name=codec.tokenizer_name,
        tokenizer_is_fallback=codec.is_fallback,
        num_train=int(len(train_examples)),
        num_val=int(len(val_examples)),
    )
    metrics["param_count"] = float(model.param_count)
    metrics["stop_reason"] = stop_reason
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
    clf.fit(train_smiles, np.asarray(train_t, dtype=np.float64))
    pred = clf.predict(val_smiles)
    y_val = np.asarray(val_t, dtype=np.float64)
    mae = np.abs(pred - y_val).mean(axis=0)
    names = list(CLASSICAL_TARGETS)
    mae_by_target = {names[i]: float(mae[i]) for i in range(min(len(names), len(mae)))}
    return {
        "task": "classical_xgb",
        "val_metric": float(np.mean(mae)),
        "val_mae": float(np.mean(mae)),
        "val_mae_by_target": mae_by_target,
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
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="molwarp Phase 1-2 baseline trainer")
    p.add_argument("--task", choices=["causal_lm", "qm9_intensive", "classical_xgb"], default="causal_lm")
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
    p.add_argument("--preset", default="tiny")
    p.add_argument("--max-seq-len", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--val-frac", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--freeze-encoder", action="store_true")
    p.add_argument("--xgb-estimators", type=int, default=None)
    return p


def _run_name(args) -> str:
    if args.task == "classical_xgb":
        return "classical_xgb"
    name = f"{args.task}__{args.tokenizer}__{args.pos_encoding}__{args.arch}__{args.preset}"
    if getattr(args, "freeze_encoder", False):
        name += "__frozen"
    return name


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.smoke_test:
        args.budget_sec = min(float(args.budget_sec), 30.0)
        args.max_seq_len = min(int(args.max_seq_len), 48)
        args.batch_size = min(int(args.batch_size), 8)
        if args.preset == "tiny" and args.task != "classical_xgb":
            args.preset = "tiny"
        if args.max_steps is None:
            args.max_steps = 4

    args.output_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    train_s, train_t, val_s, val_t, is_synthetic = load_train_val(
        args.task,
        args.data_path,
        args.val_path,
        val_frac=args.val_frac,
        seed=args.seed,
    )
    if args.smoke_test:
        train_s = train_s[:16]
        if train_t is not None:
            train_t = train_t[:16]
        val_s = val_s[:8]
        if val_t is not None:
            val_t = val_t[:8]

    device = _resolve_device(args.device) if args.task != "classical_xgb" else None

    if args.task == "classical_xgb":
        if train_t is None or val_t is None:
            raise RuntimeError("classical_xgb requires a QM9-style target table")
        metrics = run_classical(args, train_s, train_t, val_s, val_t)
    else:
        codec = TokenCodec(args.tokenizer)
        codec.build_vocab(train_s)
        if args.task == "qm9_intensive":
            assert train_t is not None and val_t is not None
            metrics = train_qm9_regression(args, codec, train_s, train_t, val_s, val_t, device)
        else:
            metrics = train_language_model(args, codec, train_s, val_s, device)

    metrics["task"] = args.task
    metrics["wall_time_sec"] = float(time.time() - t_start)
    metrics["data_is_synthetic"] = bool(is_synthetic)
    metrics["device"] = str(device) if device is not None else "cpu"
    metrics["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%S")

    out_path = args.output_dir / f"{_run_name(args)}.json"
    out_path.write_text(json.dumps(metrics, indent=2, default=_json_default) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2, default=_json_default))
    print(f"\nWROTE {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
