#!/usr/bin/env python3
"""Act I Phase 0 verification + Phase 1(e) dataset & tokenizer leakage audit.

This script produces a structured JSON report and a human-readable Markdown
summary covering:

* SHA-256 hashes, sizes and row counts of every parquet file under
  ``data/processed/`` (it never opens ``data/locked_test/`` directly; the only
  locked-test access is an *optional* ``download_datasets.py --verify-only``
  subprocess that the caller must request explicitly with
  ``--run-verify-only``).
* QM9 eV-unit integrity: ``homo``/``lumo``/``gap`` in eV, the raw Hartree
  columns present with zero NaNs, the exact ``HARTREE_TO_EV`` ratio, and zero
  synthetic-target rows.
* Zero cross-split InChIKey *and* Bemis-Murcko scaffold overlap for the
  scaffold-disjoint datasets (``qm9_scaffold``, ``qm9_c7h10o2``, ``zinc250k``,
  ``macrocycles``); for the deliberately random ``qm9_standard`` split it
  reports InChIKey overlap (must be zero) and the scaffold overlap honestly.
* Stereoisomer preservation (``@``/``@@``/``/``/``\\`` markers and connectivity
  groups that must remain distinct rather than collapse).
* Phase 1(e) vocabulary / merge leakage: exact InChIKey and Bemis-Murcko
  scaffold overlap of ``autoresearch/splits/track_b_train.jsonl`` and
  ``src/molwarp/baselines._DEFAULT_BPE_CORPUS`` against the val splits, how many
  frozen ``_MIXED_FRAGMENTS`` and default Spe/Ape/Smirk merges occur inside the
  leaked scaffolds, and the W*/fertility delta between the default (possibly
  leaked) tokenizers and train-only refitted tokenizers on a val sample.

Usage::

    uv run --no-sync python experiments/audit_dataset_and_leakage.py \
        --data-dir data \
        --out-json experiments/results/phase1_leakage_audit.json \
        --out-md experiments/results/phase1_leakage_audit.md

Nothing in ``tests/invariants/``, ``src/molwarp/measure.py`` or
``src/molwarp/tokenizer.py`` is modified.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

HARTREE_TO_EV = 27.211386245988

# Scaffold-disjoint dataset -> (train parquet, val parquet, scaffold field).
SCAFFOLD_DATASETS: Dict[str, Tuple[str, str, str]] = {
    "qm9_scaffold": ("qm9/train.parquet", "qm9/val.parquet", "scaffold"),
    "qm9_c7h10o2": (
        "qm9_c7h10o2/train.parquet",
        "qm9_c7h10o2/val.parquet",
        "generic_scaffold",
    ),
    "zinc250k": ("zinc250k/train.parquet", "zinc250k/val.parquet", "scaffold"),
    "macrocycles": ("macrocycles/train.parquet", "macrocycles/val.parquet", "scaffold"),
}

# Deliberately random split: InChIKey overlap must be zero, scaffold overlap is
# reported honestly rather than asserted.
STANDARD_DATASETS: Dict[str, Tuple[str, str, str]] = {
    "qm9_standard": (
        "qm9/train_standard.parquet",
        "qm9/val_standard.parquet",
        "scaffold",
    ),
}

QM9_EV_FILES: Tuple[str, ...] = (
    "qm9/train.parquet",
    "qm9/val.parquet",
    "qm9/train_standard.parquet",
    "qm9/val_standard.parquet",
    "qm9_c7h10o2/train.parquet",
    "qm9_c7h10o2/val.parquet",
)

QM9_EV_COLUMNS: Tuple[str, ...] = (
    "homo",
    "lumo",
    "gap",
    "homo_ha",
    "lumo_ha",
    "gap_ha",
)

WSTAR_ARMS: Tuple[str, ...] = ("molwarp", "spe", "ape", "smirk_gpe")


# ---------------------------------------------------------------------------
# Small RDKit helpers (cached; logs blocked to keep the report clean).
# ---------------------------------------------------------------------------
_INCHIKEY_CACHE: Dict[str, str] = {}
_CANONICAL_CACHE: Dict[str, str] = {}
_SCAFFOLD_CACHE: Dict[Tuple[str, bool], str] = {}


def _rdkit():
    from rdkit import Chem, rdBase
    from rdkit.Chem import inchi
    from rdkit.Chem.Scaffolds import MurckoScaffold

    return Chem, inchi, MurckoScaffold, rdBase


def _canonical(smiles: str) -> str:
    if not isinstance(smiles, str) or not smiles:
        return ""
    cached = _CANONICAL_CACHE.get(smiles)
    if cached is not None:
        return cached
    Chem, _inchi, _murcko, rdBase = _rdkit()
    try:
        with rdBase.BlockLogs():
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                canonical = ""
            else:
                canonical = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    except Exception:  # noqa: BLE001
        canonical = ""
    _CANONICAL_CACHE[smiles] = canonical
    return canonical


def _inchikey(smiles: str) -> str:
    if not isinstance(smiles, str) or not smiles:
        return ""
    cached = _INCHIKEY_CACHE.get(smiles)
    if cached is not None:
        return cached
    Chem, inchi, _murcko, rdBase = _rdkit()
    try:
        with rdBase.BlockLogs():
            mol = Chem.MolFromSmiles(smiles)
            key = inchi.MolToInchiKey(mol) if mol is not None else ""
    except Exception:  # noqa: BLE001
        key = ""
    _INCHIKEY_CACHE[smiles] = key
    return key


def _scaffold(smiles: str, *, generic: bool = False) -> str:
    if not isinstance(smiles, str) or not smiles:
        return ""
    cache_key = (smiles, generic)
    cached = _SCAFFOLD_CACHE.get(cache_key)
    if cached is not None:
        return cached
    Chem, _inchi, MurckoScaffold, rdBase = _rdkit()
    try:
        with rdBase.BlockLogs():
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                scaffold = ""
            else:
                scaffold = MurckoScaffold.MurckoScaffoldSmiles(
                    mol=mol, includeChirality=False
                )
                if generic and scaffold:
                    scaffold_mol = Chem.MolFromSmiles(scaffold)
                    if scaffold_mol is not None:
                        scaffold = Chem.MolToSmiles(
                            MurckoScaffold.MakeScaffoldGeneric(scaffold_mol),
                            canonical=True,
                        )
    except Exception:  # noqa: BLE001
        scaffold = ""
    _SCAFFOLD_CACHE[cache_key] = scaffold
    return scaffold


def _smiles_column(frame: pd.DataFrame) -> Optional[str]:
    for column in ("canonical_smiles", "smiles", "smi"):
        if column in frame.columns:
            return column
    return None


def _smiles_list(frame: pd.DataFrame) -> List[str]:
    column = _smiles_column(frame)
    if column is None:
        return []
    values = frame[column].tolist()
    return [str(value) for value in values if isinstance(value, str) and value]


def _sample_train_smiles(
    smiles: Sequence[str], limit: int, seed: int
) -> List[str]:
    """Deterministically cap a train-only corpus to ``limit`` molecules.

    ``limit <= 0`` keeps the full split.  Sampling only ever draws from the
    caller-supplied (train) list, so zero-leakage fitting is preserved.
    """

    values = list(smiles)
    if limit and len(values) > int(limit):
        return random.Random(int(seed)).sample(values, int(limit))
    return values


def _resolve_column(frame: pd.DataFrame, preferred: str) -> Optional[str]:
    if preferred in frame.columns:
        return preferred
    for fallback in ("scaffold", "generic_scaffold"):
        if fallback in frame.columns:
            return fallback
    return None


# ---------------------------------------------------------------------------
# File / split discovery.
# ---------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_locked_path(path: Path) -> bool:
    return "locked_test" in path.as_posix().split("/")


def discover_parquet(processed_dir: Path) -> List[Path]:
    if not processed_dir.exists():
        return []
    files = [
        path
        for path in processed_dir.rglob("*.parquet")
        if path.is_file() and not _is_locked_path(path)
    ]
    return sorted(files, key=lambda p: p.relative_to(processed_dir).as_posix())


def _read_parquet(processed_dir: Path, relative: str) -> Optional[pd.DataFrame]:
    path = processed_dir / relative
    if not path.exists() or _is_locked_path(path):
        return None
    try:
        return pd.read_parquet(path)
    except Exception:  # noqa: BLE001 - report as unreadable, never crash
        return None


def file_hash_audit(processed_dir: Path) -> Dict[str, Dict[str, Any]]:
    report: Dict[str, Dict[str, Any]] = {}
    for path in discover_parquet(processed_dir):
        relative = path.relative_to(processed_dir).as_posix()
        try:
            frame = pd.read_parquet(path)
            rows: Optional[int] = int(len(frame))
            columns = list(map(str, frame.columns))
        except Exception:  # noqa: BLE001
            rows = None
            columns = []
        report[relative] = {
            "sha256": sha256_file(path),
            "bytes": int(path.stat().st_size),
            "rows": rows,
            "columns": columns,
        }
    return report


def dataset_split_sizes(processed_dir: Path) -> Dict[str, Dict[str, Any]]:
    sizes: Dict[str, Dict[str, Any]] = {}
    specs = dict(SCAFFOLD_DATASETS)
    specs.update(STANDARD_DATASETS)
    for dataset, (train_rel, val_rel, _field) in specs.items():
        entry: Dict[str, Any] = {"train_file": train_rel, "val_file": val_rel}
        for split, relative in (("train", train_rel), ("val", val_rel)):
            frame = _read_parquet(processed_dir, relative)
            entry[f"{split}_rows"] = int(len(frame)) if frame is not None else None
            entry[f"{split}_available"] = frame is not None
        sizes[dataset] = entry
    return sizes


# ---------------------------------------------------------------------------
# QM9 eV-unit audit.
# ---------------------------------------------------------------------------
def _numeric(series: pd.Series) -> np.ndarray:
    return pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)


def qm9_ev_audit(processed_dir: Path) -> Dict[str, Dict[str, Any]]:
    report: Dict[str, Dict[str, Any]] = {}
    for relative in QM9_EV_FILES:
        frame = _read_parquet(processed_dir, relative)
        entry: Dict[str, Any] = {"available": frame is not None}
        if frame is None:
            report[relative] = entry
            continue

        entry["rows"] = int(len(frame))
        required = list(QM9_EV_COLUMNS) + ["is_synthetic_targets"]
        missing = [column for column in required if column not in frame.columns]
        entry["missing_columns"] = missing
        if missing:
            entry["pass"] = False
            report[relative] = entry
            continue

        nan_counts: Dict[str, int] = {}
        for column in QM9_EV_COLUMNS:
            nan_counts[column] = int(pd.isna(frame[column]).sum())
        entry["nan_counts"] = nan_counts
        entry["has_zero_nans"] = all(count == 0 for count in nan_counts.values())

        ratio_violations: Dict[str, int] = {}
        for ev_column, ha_column in (
            ("homo", "homo_ha"),
            ("lumo", "lumo_ha"),
            ("gap", "gap_ha"),
        ):
            ev = _numeric(frame[ev_column])
            ha = _numeric(frame[ha_column])
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = ev / ha
            valid = np.isfinite(ratio)
            violations = int(
                np.count_nonzero(valid & (np.abs(ratio - HARTREE_TO_EV) > 1e-6))
            )
            invalid_denominator = int(np.count_nonzero(~valid & np.isfinite(ev)))
            ratio_violations[ev_column] = violations + invalid_denominator
        entry["ratio_violations"] = ratio_violations
        entry["hartree_ratio_exact"] = all(v == 0 for v in ratio_violations.values())

        synthetic_raw = frame["is_synthetic_targets"]
        if synthetic_raw.dtype == bool:
            synthetic_true = int(synthetic_raw.sum())
        else:
            coerced = synthetic_raw.astype(str).str.strip().str.lower()
            synthetic_true = int(coerced.isin({"true", "1", "yes"}).sum())
        entry["synthetic_target_rows"] = synthetic_true
        entry["zero_synthetic_targets"] = synthetic_true == 0

        entry["pass"] = bool(
            not missing
            and entry["has_zero_nans"]
            and entry["hartree_ratio_exact"]
            and entry["zero_synthetic_targets"]
        )
        report[relative] = entry
    return report


# ---------------------------------------------------------------------------
# Cross-split leakage audit.
# ---------------------------------------------------------------------------
def _split_key_sets(
    frame: pd.DataFrame, scaffold_field: str
) -> Tuple[set, set, set]:
    smiles = _smiles_list(frame)

    inchikeys: set = set()
    if "inchikey" in frame.columns:
        for value in frame["inchikey"].tolist():
            if isinstance(value, str) and value.strip():
                inchikeys.add(value.strip())
    for smi in smiles:
        key = _inchikey(smi)
        if key:
            inchikeys.add(key)

    scaffolds: set = set()
    column = _resolve_column(frame, scaffold_field)
    if column is not None:
        for value in frame[column].tolist():
            if isinstance(value, str) and value.strip():
                scaffolds.add(value.strip())
    else:
        generic = scaffold_field == "generic_scaffold"
        for smi in smiles:
            scaffold = _scaffold(smi, generic=generic)
            if scaffold:
                scaffolds.add(scaffold)
    return set(smiles), inchikeys, scaffolds


def cross_split_leakage(processed_dir: Path) -> Dict[str, Dict[str, Any]]:
    report: Dict[str, Dict[str, Any]] = {}
    all_specs: Dict[str, Tuple[str, str, str, bool]] = {}
    for dataset, (train_rel, val_rel, field) in SCAFFOLD_DATASETS.items():
        all_specs[dataset] = (train_rel, val_rel, field, False)
    for dataset, (train_rel, val_rel, field) in STANDARD_DATASETS.items():
        all_specs[dataset] = (train_rel, val_rel, field, True)

    for dataset, (train_rel, val_rel, field, is_random) in all_specs.items():
        train = _read_parquet(processed_dir, train_rel)
        val = _read_parquet(processed_dir, val_rel)
        entry: Dict[str, Any] = {
            "train_file": train_rel,
            "val_file": val_rel,
            "scaffold_field": field,
            "standard_random_split": bool(is_random),
            "available": train is not None and val is not None,
        }
        if train is None or val is None:
            entry["pass"] = False
            report[dataset] = entry
            continue

        train_smiles, train_keys, train_scaffolds = _split_key_sets(train, field)
        val_smiles, val_keys, val_scaffolds = _split_key_sets(val, field)

        smiles_overlap = train_smiles & val_smiles
        inchikey_overlap = train_keys & val_keys
        scaffold_overlap = train_scaffolds & val_scaffolds
        entry.update(
            {
                "train_rows": int(len(train)),
                "val_rows": int(len(val)),
                "train_unique_inchikeys": len(train_keys),
                "val_unique_inchikeys": len(val_keys),
                "canonical_smiles_overlap": len(smiles_overlap),
                "inchikey_overlap": len(inchikey_overlap),
                "scaffold_overlap": len(scaffold_overlap),
                "inchikey_overlap_examples": sorted(inchikey_overlap)[:5],
                "scaffold_overlap_examples": sorted(scaffold_overlap)[:5],
            }
        )
        if is_random:
            entry["pass"] = bool(len(inchikey_overlap) == 0)
        else:
            entry["pass"] = bool(
                len(inchikey_overlap) == 0 and len(scaffold_overlap) == 0
            )
        report[dataset] = entry
    return report


# ---------------------------------------------------------------------------
# Stereoisomer preservation audit.
# ---------------------------------------------------------------------------
def _stereo_markers(smiles: str) -> Dict[str, bool]:
    return {
        "@": "@" in smiles,
        "@@": "@@" in smiles,
        "/": "/" in smiles,
        "\\": "\\" in smiles,
    }


def stereo_audit(processed_dir: Path) -> Dict[str, Dict[str, Any]]:
    report: Dict[str, Dict[str, Any]] = {}
    specs = dict(SCAFFOLD_DATASETS)
    specs.update(STANDARD_DATASETS)

    for dataset, (train_rel, val_rel, _field) in specs.items():
        train = _read_parquet(processed_dir, train_rel)
        val = _read_parquet(processed_dir, val_rel)
        if train is None and val is None:
            report[dataset] = {"available": False}
            continue
        frames = [frame for frame in (train, val) if frame is not None]
        smiles = [smi for frame in frames for smi in _smiles_list(frame)]

        marker_counts = {"@": 0, "@@": 0, "/": 0, "\\": 0}
        for smiles_text in smiles:
            markers = _stereo_markers(smiles_text)
            for marker, present in markers.items():
                if present:
                    marker_counts[marker] += 1
        total_stereo = sum(
            1
            for smiles_text in smiles
            if any(_stereo_markers(smiles_text).values())
        )

        connectivity_groups: Dict[str, Dict[str, Any]] = {}
        for smiles_text in smiles:
            key = _inchikey(smiles_text)
            if not key:
                continue
            connectivity = key.split("-")[0]
            bucket = connectivity_groups.setdefault(
                connectivity, {"rows": 0, "full_keys": set(), "stereo_rows": 0}
            )
            bucket["rows"] += 1
            bucket["full_keys"].add(key)
            if any(_stereo_markers(smiles_text).values()):
                bucket["stereo_rows"] += 1

        multi_row_groups = [
            bucket for bucket in connectivity_groups.values() if bucket["rows"] > 1
        ]
        stereo_groups = [
            bucket for bucket in multi_row_groups if bucket["stereo_rows"] > 0
        ]
        collapsed = sum(
            bucket["rows"] - len(bucket["full_keys"]) for bucket in multi_row_groups
        )
        preserved_stereo_groups = sum(
            1 for bucket in stereo_groups if len(bucket["full_keys"]) > 1
        )

        report[dataset] = {
            "available": True,
            "rows": len(smiles),
            "stereo_rows": total_stereo,
            "marker_counts": marker_counts,
            "connectivity_groups": len(connectivity_groups),
            "multi_row_connectivity_groups": len(multi_row_groups),
            "stereo_connectivity_groups": len(stereo_groups),
            "stereo_groups_with_distinct_full_inchikeys": preserved_stereo_groups,
            "collapsed_rows": collapsed,
            "stereo_preserved": collapsed == 0,
        }
    return report


# ---------------------------------------------------------------------------
# Phase 1(e): vocabulary & merge leakage audit.
# ---------------------------------------------------------------------------
def _load_jsonl_smiles(path: Path) -> List[str]:
    smiles: List[str] = []
    if not path.exists():
        return smiles
    for line in path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text:
            continue
        try:
            record = json.loads(text)
        except ValueError:
            continue
        candidate = record.get("canonical_smiles") or record.get("smiles")
        if candidate:
            smiles.append(str(candidate))
    return smiles


def _corpus_keys(smiles: Sequence[str]) -> Tuple[set, set, List[str]]:
    canonical: List[str] = []
    keys: set = set()
    scaffolds: set = set()
    for smi in smiles:
        canon = _canonical(smi)
        if not canon:
            continue
        canonical.append(canon)
        key = _inchikey(canon)
        if key:
            keys.add(key)
        scaffold = _scaffold(canon, generic=False)
        if scaffold:
            scaffolds.add(scaffold)
    return keys, scaffolds, canonical


def vocab_merge_leakage_audit(
    processed_dir: Path,
    track_b_train_path: Path,
    sample_size: int,
    *,
    n_confs: int,
    seed: int,
    skip_wstar: bool,
    fit_on_train: bool = True,
    fit_train_limit: int = 5000,
) -> Dict[str, Any]:
    from molwarp.baselines import (
        _DEFAULT_BPE_CORPUS,
        ApeTokenizer,
        SmirkGpeTokenizer,
        SpeTokenizer,
        build_train_fitted_tokenizer,
        get_tokenizer,
    )

    try:
        from molwarp.tokenizer import _MIXED_FRAGMENTS
    except Exception:  # noqa: BLE001
        _MIXED_FRAGMENTS = ()

    track_b_smiles = _load_jsonl_smiles(track_b_train_path)
    track_b_keys, track_b_scaffolds, _ = _corpus_keys(track_b_smiles)
    default_keys, default_scaffolds, _ = _corpus_keys(list(_DEFAULT_BPE_CORPUS))

    dataset_entries: Dict[str, Dict[str, Any]] = {}
    aggregate_leaked_scaffolds: set = set()

    for dataset, (train_rel, val_rel, field) in SCAFFOLD_DATASETS.items():
        train = _read_parquet(processed_dir, train_rel)
        val = _read_parquet(processed_dir, val_rel)
        entry: Dict[str, Any] = {
            "train_file": train_rel,
            "val_file": val_rel,
            "available": val is not None,
        }
        if val is None:
            dataset_entries[dataset] = entry
            continue

        val_smiles = _smiles_list(val)
        val_keys, val_scaffolds, _ = _corpus_keys(val_smiles)
        track_b_inchikey_hits = track_b_keys & val_keys
        track_b_scaffold_hits = track_b_scaffolds & val_scaffolds
        default_inchikey_hits = default_keys & val_keys
        default_scaffold_hits = default_scaffolds & val_scaffolds
        leaked_scaffolds = (track_b_scaffolds | default_scaffolds) & val_scaffolds
        aggregate_leaked_scaffolds |= leaked_scaffolds

        entry.update(
            {
                "val_rows": int(len(val)),
                "val_unique_inchikeys": len(val_keys),
                "val_unique_scaffolds": len(val_scaffolds),
                "track_b_train_molecules": len(track_b_smiles),
                "track_b_train_inchikey_overlap": len(track_b_inchikey_hits),
                "track_b_train_scaffold_overlap": len(track_b_scaffold_hits),
                "track_b_train_inchikey_examples": sorted(track_b_inchikey_hits)[:5],
                "track_b_train_scaffold_examples": sorted(track_b_scaffold_hits)[:5],
                "default_corpus_molecules": len(_DEFAULT_BPE_CORPUS),
                "default_corpus_inchikey_overlap": len(default_inchikey_hits),
                "default_corpus_scaffold_overlap": len(default_scaffold_hits),
                "default_corpus_scaffold_examples": sorted(default_scaffold_hits)[:5],
                "leaked_scaffolds": len(leaked_scaffolds),
            }
        )
        dataset_entries[dataset] = entry

    leaked_scaffold_text = sorted(aggregate_leaked_scaffolds)

    def _in_leaked_scaffolds(token: str) -> bool:
        return any(token in scaffold for scaffold in leaked_scaffold_text)

    frozen_fragments = list(_MIXED_FRAGMENTS)
    frozen_hits = [token for token in frozen_fragments if _in_leaked_scaffolds(token)]

    default_bpe = {
        "spe": SpeTokenizer(),
        "ape": ApeTokenizer(),
        "smirk_gpe": SmirkGpeTokenizer(),
    }
    merge_entries: Dict[str, Dict[str, Any]] = {}
    for name, tokenizer in default_bpe.items():
        tokens = [left + right for (left, right) in tokenizer._merges]
        hits = [token for token in tokens if _in_leaked_scaffolds(token)]
        merge_entries[name] = {
            "merges": len(tokens),
            "merges_in_leaked_scaffolds": len(hits),
            "merge_examples": hits[:10],
        }

    if fit_on_train:
        wstar_delta = _wstar_fertility_delta(
            processed_dir=processed_dir,
            sample_size=sample_size,
            n_confs=n_confs,
            seed=seed,
            skip_wstar=skip_wstar,
            get_tokenizer=get_tokenizer,
            build_train_fitted_tokenizer=build_train_fitted_tokenizer,
            fit_train_limit=fit_train_limit,
        )
    else:
        wstar_delta = {
            "sample_size": int(sample_size),
            "arms": {},
            "fit_on_train": False,
            "skipped": True,
        }

    return {
        "track_b_train_file": str(track_b_train_path),
        "track_b_train_molecules": len(track_b_smiles),
        "track_b_train_unique_inchikeys": len(track_b_keys),
        "track_b_train_unique_scaffolds": len(track_b_scaffolds),
        "default_corpus_molecules": len(_DEFAULT_BPE_CORPUS),
        "default_corpus_unique_inchikeys": len(default_keys),
        "default_corpus_unique_scaffolds": len(default_scaffolds),
        "datasets": dataset_entries,
        "aggregate_leaked_scaffolds": len(aggregate_leaked_scaffolds),
        "frozen_mixed_fragments": {
            "total": len(frozen_fragments),
            "in_leaked_scaffolds": len(frozen_hits),
            "examples": frozen_hits[:20],
        },
        "default_bpe_merges": merge_entries,
        "wstar_fertility_delta": wstar_delta,
    }


def _mean(values: Sequence[float]) -> Optional[float]:
    if not values:
        return None
    return float(sum(values) / len(values))


def _wstar_fertility_delta(
    processed_dir: Path,
    sample_size: int,
    n_confs: int,
    seed: int,
    skip_wstar: bool,
    get_tokenizer,
    build_train_fitted_tokenizer,
    fit_train_limit: int = 5000,
) -> Dict[str, Any]:
    from molwarp.measure import compute_distortion

    Chem, _inchi, _murcko, _rdBase = _rdkit()
    report: Dict[str, Any] = {
        "sample_size": int(sample_size),
        "fit_train_limit": int(fit_train_limit),
        "arms": {},
    }
    conformer_cache: Dict[Any, Any] = {}

    for dataset, (train_rel, val_rel, _field) in SCAFFOLD_DATASETS.items():
        train = _read_parquet(processed_dir, train_rel)
        val = _read_parquet(processed_dir, val_rel)
        entry: Dict[str, Any] = {"available": train is not None and val is not None}
        if train is None or val is None:
            report["arms"][dataset] = entry
            continue

        train_smiles = _sample_train_smiles(
            _smiles_list(train), fit_train_limit, seed
        )
        val_smiles = _smiles_list(val)
        if len(val_smiles) > int(sample_size):
            sampled = random.Random(seed).sample(val_smiles, int(sample_size))
        else:
            sampled = list(val_smiles)
        molecules = []
        for smi in sampled:
            mol = Chem.MolFromSmiles(smi)
            if mol is not None:
                molecules.append((smi, mol))
        entry["sample_molecules"] = len(molecules)

        arm_results: Dict[str, Any] = {}
        for arm in WSTAR_ARMS:
            try:
                default_tokenizer = get_tokenizer(arm)
                refit_tokenizer = build_train_fitted_tokenizer(arm, train_smiles)
            except Exception as exc:  # noqa: BLE001
                arm_results[arm] = {"error": str(exc)}
                continue

            default_fert: List[float] = []
            refit_fert: List[float] = []
            default_w: List[float] = []
            refit_w: List[float] = []
            for smi, mol in molecules:
                heavy = int(mol.GetNumHeavyAtoms())
                if heavy <= 0:
                    continue
                try:
                    default_tokens = default_tokenizer.encode(mol)
                    refit_tokens = refit_tokenizer.encode(mol)
                except Exception:  # noqa: BLE001
                    continue
                default_fert.append(len(default_tokens) / heavy)
                refit_fert.append(len(refit_tokens) / heavy)
                if skip_wstar:
                    continue
                try:
                    default_metrics = compute_distortion(
                        mol,
                        default_tokens,
                        n_confs=n_confs,
                        seed=seed,
                        conformer_cache=conformer_cache,
                    )
                    refit_metrics = compute_distortion(
                        mol,
                        refit_tokens,
                        n_confs=n_confs,
                        seed=seed,
                        conformer_cache=conformer_cache,
                    )
                    default_w.append(float(default_metrics["molwarp_distortion_W"]))
                    refit_w.append(float(refit_metrics["molwarp_distortion_W"]))
                except Exception:  # noqa: BLE001
                    continue

            default_fertility = _mean(default_fert)
            refit_fertility = _mean(refit_fert)
            default_wstar = _mean(default_w)
            refit_wstar = _mean(refit_w)
            arm_results[arm] = {
                "default_vocab_size": int(default_tokenizer.vocab_size),
                "refit_vocab_size": int(refit_tokenizer.vocab_size),
                "default_fertility": default_fertility,
                "refit_fertility": refit_fertility,
                "fertility_delta_default_minus_refit": (
                    None
                    if default_fertility is None or refit_fertility is None
                    else default_fertility - refit_fertility
                ),
                "default_wstar": default_wstar,
                "refit_wstar": refit_wstar,
                "wstar_delta_default_minus_refit": (
                    None
                    if default_wstar is None or refit_wstar is None
                    else default_wstar - refit_wstar
                ),
                "wstar_skipped": bool(skip_wstar),
            }
        entry["arms"] = arm_results
        report["arms"][dataset] = entry
    return report


# ---------------------------------------------------------------------------
# Optional locked-test verification via the canonical subprocess.
# ---------------------------------------------------------------------------
def run_verify_only_subprocess(data_dir: Path) -> Dict[str, Any]:
    script = REPO_ROOT / "experiments" / "download_datasets.py"
    command = [
        sys.executable,
        str(script),
        "--data-dir",
        str(data_dir),
        "--verify-only",
    ]
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=False,
        )
        return {
            "command": command,
            "returncode": int(completed.returncode),
            "stdout": completed.stdout.strip(),
            "stderr": completed.stderr.strip(),
            "pass": completed.returncode == 0,
        }
    except Exception as exc:  # noqa: BLE001
        return {"command": command, "error": str(exc), "pass": False}


# ---------------------------------------------------------------------------
# Report assembly.
# ---------------------------------------------------------------------------
def build_report(
    data_dir: Path,
    *,
    sample_size: int = 200,
    n_confs: int = 3,
    seed: int = 42,
    skip_wstar: bool = False,
    run_verify_only: bool = False,
    fit_on_train: bool = True,
    fit_train_limit: int = 5000,
) -> Dict[str, Any]:
    processed_dir = data_dir / "processed"
    processed_available = processed_dir.exists()
    track_b_train_path = REPO_ROOT / "autoresearch" / "splits" / "track_b_train.jsonl"

    report: Dict[str, Any] = {
        "generated_by": "experiments/audit_dataset_and_leakage.py",
        "repo_root": str(REPO_ROOT),
        "data_dir": str(data_dir),
        "processed_dir": str(processed_dir),
        "processed_dir_exists": processed_available,
        "constants": {
            "HARTREE_TO_EV": HARTREE_TO_EV,
            "locked_test_read_directly": False,
        },
        "config": {
            "sample_size": int(sample_size),
            "w3d_n_confs": int(n_confs),
            "seed": int(seed),
            "skip_wstar": bool(skip_wstar),
            "fit_on_train": bool(fit_on_train),
            "fit_train_limit": int(fit_train_limit),
        },
        "file_hashes": file_hash_audit(processed_dir),
        "dataset_split_sizes": dataset_split_sizes(processed_dir),
        "qm9_ev_units": qm9_ev_audit(processed_dir),
        "cross_split_leakage": cross_split_leakage(processed_dir),
        "stereoisomer_preservation": stereo_audit(processed_dir),
        "vocab_merge_leakage": vocab_merge_leakage_audit(
            processed_dir,
            track_b_train_path,
            sample_size,
            n_confs=n_confs,
            seed=seed,
            skip_wstar=skip_wstar,
            fit_on_train=fit_on_train,
            fit_train_limit=fit_train_limit,
        ),
    }

    if run_verify_only:
        report["verify_only_subprocess"] = run_verify_only_subprocess(data_dir)

    statuses: List[bool] = []
    if processed_available:
        statuses.extend(
            entry.get("pass", False) for entry in report["qm9_ev_units"].values()
        )
        statuses.extend(
            entry.get("pass", False)
            for entry in report["cross_split_leakage"].values()
        )
        statuses.extend(
            entry.get("stereo_preserved", False)
            for entry in report["stereoisomer_preservation"].values()
        )
        if "verify_only_subprocess" in report:
            statuses.append(bool(report["verify_only_subprocess"].get("pass")))
        report["overall_status"] = "PASS" if statuses and all(statuses) else "FAIL"
    else:
        report["overall_status"] = "NO_DATA"

    return report


def _format_optional(value: Optional[float]) -> str:
    return "n/a" if value is None else f"{value:.6f}"


def render_markdown(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# Phase 0/1(e) dataset & leakage audit")
    lines.append("")
    lines.append(f"- Status: **{report.get('overall_status')}**")
    lines.append(f"- Data dir: `{report.get('data_dir')}`")
    lines.append(f"- Processed dir present: `{report.get('processed_dir_exists')}`")
    lines.append(f"- HARTREE_TO_EV: `{HARTREE_TO_EV}`")
    lines.append("- Direct locked-test reads: **none**")
    lines.append("")

    lines.append("## File hashes & split sizes")
    lines.append("")
    lines.append("| file | rows | bytes | sha256 |")
    lines.append("| --- | ---: | ---: | --- |")
    for relative, entry in report.get("file_hashes", {}).items():
        lines.append(
            f"| `{relative}` | {entry.get('rows')} | {entry.get('bytes')} | "
            f"`{entry.get('sha256')}` |"
        )
    if not report.get("file_hashes"):
        lines.append("| _no parquet files found_ | - | - | - |")
    lines.append("")

    lines.append("## QM9 eV-unit integrity")
    lines.append("")
    lines.append("| file | rows | zero NaNs | ratio exact | synthetic rows | pass |")
    lines.append("| --- | ---: | :---: | :---: | ---: | :---: |")
    for relative, entry in report.get("qm9_ev_units", {}).items():
        if not entry.get("available"):
            lines.append(f"| `{relative}` | n/a | n/a | n/a | n/a | n/a |")
            continue
        lines.append(
            f"| `{relative}` | {entry.get('rows')} | {entry.get('has_zero_nans')} | "
            f"{entry.get('hartree_ratio_exact')} | {entry.get('synthetic_target_rows')} | "
            f"{entry.get('pass')} |"
        )
    lines.append("")

    lines.append("## Cross-split leakage")
    lines.append("")
    lines.append("| dataset | train | val | InChIKey overlap | scaffold overlap | random | pass |")
    lines.append("| --- | ---: | ---: | ---: | ---: | :---: | :---: |")
    for dataset, entry in report.get("cross_split_leakage", {}).items():
        lines.append(
            f"| {dataset} | {entry.get('train_rows')} | {entry.get('val_rows')} | "
            f"{entry.get('inchikey_overlap')} | {entry.get('scaffold_overlap')} | "
            f"{entry.get('standard_random_split')} | {entry.get('pass')} |"
        )
    lines.append("")

    lines.append("## Stereoisomer preservation")
    lines.append("")
    lines.append("| dataset | rows | stereo rows | groups | collapsed | pass |")
    lines.append("| --- | ---: | ---: | ---: | ---: | :---: |")
    for dataset, entry in report.get("stereoisomer_preservation", {}).items():
        lines.append(
            f"| {dataset} | {entry.get('rows')} | {entry.get('stereo_rows')} | "
            f"{entry.get('connectivity_groups')} | {entry.get('collapsed_rows')} | "
            f"{entry.get('stereo_preserved')} |"
        )
    lines.append("")

    vocab = report.get("vocab_merge_leakage", {})
    lines.append("## Phase 1(e) vocabulary & merge leakage")
    lines.append("")
    lines.append(
        f"- Track B train molecules: {vocab.get('track_b_train_molecules')} "
        f"({vocab.get('track_b_train_unique_scaffolds')} unique scaffolds)"
    )
    lines.append(
        f"- Default BPE corpus molecules: {vocab.get('default_corpus_molecules')} "
        f"({vocab.get('default_corpus_unique_scaffolds')} unique scaffolds)"
    )
    lines.append("")
    lines.append("| dataset | val rows | TrackB InChIKey | TrackB scaffold | default InChIKey | default scaffold | leaked scaffolds |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for dataset, entry in vocab.get("datasets", {}).items():
        lines.append(
            f"| {dataset} | {entry.get('val_rows')} | "
            f"{entry.get('track_b_train_inchikey_overlap')} | "
            f"{entry.get('track_b_train_scaffold_overlap')} | "
            f"{entry.get('default_corpus_inchikey_overlap')} | "
            f"{entry.get('default_corpus_scaffold_overlap')} | "
            f"{entry.get('leaked_scaffolds')} |"
        )
    frozen = vocab.get("frozen_mixed_fragments", {})
    lines.append("")
    lines.append(
        f"- Frozen `_MIXED_FRAGMENTS` in leaked scaffolds: "
        f"{frozen.get('in_leaked_scaffolds')}/{frozen.get('total')}"
    )
    for name, entry in vocab.get("default_bpe_merges", {}).items():
        lines.append(
            f"- Default `{name}` merges in leaked scaffolds: "
            f"{entry.get('merges_in_leaked_scaffolds')}/{entry.get('merges')}"
        )
    lines.append("")

    wstar = vocab.get("wstar_fertility_delta", {})
    lines.append("## W* / fertility delta (default vs train-only refit)")
    lines.append("")
    lines.append("| dataset | arm | fertility default | fertility refit | Δfertility | W* default | W* refit | ΔW* |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for dataset, entry in wstar.get("arms", {}).items():
        arms = entry.get("arms", {})
        if not arms:
            lines.append(f"| {dataset} | _n/a_ | - | - | - | - | - | - |")
            continue
        for arm, result in arms.items():
            if "error" in result:
                lines.append(f"| {dataset} | {arm} | _error_ | - | - | - | - | - |")
                continue
            lines.append(
                f"| {dataset} | {arm} | "
                f"{_format_optional(result.get('default_fertility'))} | "
                f"{_format_optional(result.get('refit_fertility'))} | "
                f"{_format_optional(result.get('fertility_delta_default_minus_refit'))} | "
                f"{_format_optional(result.get('default_wstar'))} | "
                f"{_format_optional(result.get('refit_wstar'))} | "
                f"{_format_optional(result.get('wstar_delta_default_minus_refit'))} |"
            )
    lines.append("")

    if "verify_only_subprocess" in report:
        verify = report["verify_only_subprocess"]
        lines.append("## `download_datasets.py --verify-only` subprocess")
        lines.append("")
        lines.append(f"- Command: `{' '.join(verify.get('command', []))}`")
        lines.append(f"- Return code: `{verify.get('returncode')}`")
        lines.append(f"- Pass: `{verify.get('pass')}`")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


# ---------------------------------------------------------------------------
# CLI.
# ---------------------------------------------------------------------------
def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Audit processed datasets and tokenizer vocabulary/merge leakage."
    )
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data")
    parser.add_argument(
        "--out-json",
        type=Path,
        default=REPO_ROOT / "experiments" / "results" / "phase1_leakage_audit.json",
    )
    parser.add_argument(
        "--out-md",
        type=Path,
        default=REPO_ROOT / "experiments" / "results" / "phase1_leakage_audit.md",
    )
    parser.add_argument("--sample-size", type=int, default=200)
    parser.add_argument("--w3d-n-confs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--skip-wstar",
        action="store_true",
        help="Skip the conformer-based W* delta (fertility is still computed).",
    )
    parser.add_argument(
        "--fit-on-train",
        dest="fit_on_train",
        action="store_true",
        default=True,
        help=(
            "Fit the MolWarp/BPE counterfactuals strictly on each dataset's "
            "train.parquet for the W* delta (default; zero leakage)."
        ),
    )
    parser.add_argument(
        "--no-fit-on-train",
        dest="fit_on_train",
        action="store_false",
        help="Skip the train-only refit (and hence the W* default-vs-refit delta).",
    )
    parser.add_argument(
        "--fit-train-limit",
        type=int,
        default=5000,
        help=(
            "Max train molecules used when fitting refits (deterministic seed "
            "sampling). 0 = full train split (ZINC250k: 198k molecules)."
        ),
    )
    parser.add_argument(
        "--run-verify-only",
        action="store_true",
        help=(
            "Optionally run experiments/download_datasets.py --verify-only as a "
            "subprocess (the only permitted locked-test access path)."
        ),
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    report = build_report(
        Path(args.data_dir),
        sample_size=args.sample_size,
        n_confs=args.w3d_n_confs,
        seed=args.seed,
        skip_wstar=args.skip_wstar,
        run_verify_only=args.run_verify_only,
        fit_on_train=args.fit_on_train,
        fit_train_limit=args.fit_train_limit,
    )

    out_json = Path(args.out_json)
    out_md = Path(args.out_md)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(report, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    out_md.write_text(render_markdown(report), encoding="utf-8")

    print(
        f"[audit_dataset_and_leakage] status={report['overall_status']} "
        f"files={len(report['file_hashes'])} "
        f"processed={report['processed_dir_exists']} "
        f"json={out_json} md={out_md}"
    )
    return 0 if report["overall_status"] in {"PASS", "NO_DATA"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
