#!/usr/bin/env python3
"""Act II Phase 4 kill-test suite for ``W_v2`` and the MolWarpV2 tokenizers.

Modes
-----
``cpu_benchmark``
    Evaluate 16 tokenizers on QM9, ZINC250k and macrocycles with one shared
    3D Boltzmann distance matrix per molecule.  Report bootstrap CIs plus the
    KC1 (fertility orthogonality), KC2 (9 counterexamples) and KC4 (bijection)
    kill criteria.

``lm_killtest``
    Carve a deterministic Bemis-Murcko scaffold-disjoint 90/10 split strictly
    from ``train.parquet`` and train 11 tokenizers under an identical iso-FLOPs
    budget, seed and batch-token size.

``metric_validity``
    Test whether ``W_v2`` predicts downstream ``val_bp_atom`` / MAE beyond
    ``fertility`` + ``seq_len`` on archived Wave-1 runs, Stage 2 MAE runs and
    freshly produced Phase 4 LM runs, with KC3 partial-correlation and LOTO
    checks.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
EXPERIMENTS_DIR = REPO_ROOT / "experiments"
for _path in (SRC_DIR, EXPERIMENTS_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from rdkit import Chem, rdBase  # noqa: E402
from rdkit.Chem import inchi  # noqa: E402

from molwarp import baselines, measure, measure_v2  # noqa: E402
from molwarp.measure import (  # noqa: E402
    _aligned_r_bar,
    _heavy_local_graph,
    compute_boltzmann_3d_distances,
    molwarp_distortion_W as molwarp_distortion_W_star,
)
from molwarp.measure_v2 import (  # noqa: E402
    align_atoms_to_tokens_v2,
    compute_three_pillars,
    molwarp_distortion_W_v2,
)
from molwarp.opensmiles import (  # noqa: E402
    BaseMolWarpTokenizer,
    _lex_glyphs,
    canonical_smiles,
)
from molwarp.tokenizer_v2 import (  # noqa: E402
    decode_lifo_ring_glyphs,
    encode_lifo_ring_glyphs,
)

import phase2_metric_validity as p2metric  # noqa: E402
import phase5_hparam_search as ph  # noqa: E402
import train_baselines as tb  # noqa: E402

DEFAULT_DATA_DIR = REPO_ROOT / "data"
DEFAULT_OUT_DIR = REPO_ROOT / "experiments" / "results" / "phase4"
DEFAULT_ARCHIVE_DIR = REPO_ROOT / "experiments" / "results_archive_prefix"
DEFAULT_PHASE2_DIR = REPO_ROOT / "experiments" / "results" / "phase2"

CPU_TOKENIZERS: tuple[str, ...] = (
    "canonical",
    "randomized",
    "molwarp",
    "molwarp_train_fitted",
    "molwarp_v2",
    "molwarp_v2_glyph",
    "length_matched_control",
    "bpe",
    "spe",
    "ape",
    "smirk_gpe",
    "atom_in_smiles",
    "selfies",
    "safe",
    "t_smiles",
    "frag_smiles",
)

LM_TOKENIZERS: tuple[str, ...] = (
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

SOTA_BASELINES: tuple[str, ...] = (
    "atom_in_smiles",
    "selfies",
    "safe",
    "smirk_gpe",
    "spe",
    "ape",
)

DATASET_SPECS: dict[str, tuple[str, ...]] = {
    "qm9": ("val.parquet",),
    "zinc250k": ("val.parquet",),
    "macrocycles": ("val.parquet", "all.parquet"),
}

CPU_METRICS: tuple[str, ...] = (
    "W_v2",
    "F_2d",
    "R_route",
    "C_ring",
    "F_3d",
    "psi_collapse",
    "peak_vs",
    "M_mem",
    "M_spec",
    "M_info",
    "W_star",
    "fertility",
    "seq_len",
    "ms_per_mol",
    "bijection_rate",
    "unk_rate",
)

METRIC_PREDICTORS: tuple[str, ...] = (
    "W_v2",
    "F_2d",
    "R_route",
    "C_ring",
    "M_mem",
    "M_spec",
    "M_info",
    "W_star",
    "fertility",
    "seq_len",
    "norm_edge_span",
    "norm_bandwidth",
)

BASE_CONTROLS: tuple[str, ...] = ("fertility", "seq_len")

UNK_LITERALS = {
    "[unk]",
    "<unk>",
    "unk",
    "<unknown>",
    "[unknown]",
    "<mask>",
    "[mask]",
}

_ATOM_GLYPH_RE = re.compile(r"^(?:\[|Br|Cl|se|as|te|[A-Z][a-z]?|[bcnops]|\*)$")
_BOND_GLYPHS = frozenset({"-", "=", "#", ":", "$", "/", "\\"})
_FRAG_SPLIT_RE = re.compile(r"(?=\()|(?=\.)")

_WORKER_TOKENIZERS: dict[str, Any] = {}
_WORKER_CONFIG: dict[str, Any] = {}


class TSmilesTokenizer(BaseMolWarpTokenizer):
    """Bijective tree-flavoured SMILES tokenizer (bond + following atom unit)."""

    name = "t_smiles"

    def _lex(self, smiles: str) -> list[str]:
        glyphs = _lex_glyphs(smiles)
        out: list[str] = []
        i = 0
        while i < len(glyphs):
            glyph = glyphs[i]
            if (
                glyph in _BOND_GLYPHS
                and i + 1 < len(glyphs)
                and _ATOM_GLYPH_RE.match(glyphs[i + 1])
            ):
                out.append(glyph + glyphs[i + 1])
                i += 2
                continue
            out.append(glyph)
            i += 1
        return out


class FragSmilesTokenizer(BaseMolWarpTokenizer):
    """Bijective fragment-level SMILES tokenizer (large multi-atom tokens)."""

    name = "frag_smiles"

    def _lex(self, smiles: str) -> list[str]:
        return [part for part in _FRAG_SPLIT_RE.split(smiles) if part]


def _is_unk(token: Any) -> bool:
    lowered = str(token).strip().lower()
    return lowered in UNK_LITERALS or ("unk" in lowered and len(lowered) <= 12)


def _call_encode(tokenizer: Any, mol: Chem.Mol, smiles: str) -> list[str]:
    try:
        return list(tokenizer.encode(mol))
    except Exception:  # noqa: BLE001 - accept str-only tokenizers
        return list(tokenizer.encode(smiles))


def _call_decode(tokenizer: Any, tokens: list[str]) -> str:
    decoded = tokenizer.decode(tokens)
    if isinstance(decoded, str):
        return decoded
    return Chem.MolToSmiles(decoded, isomericSmiles=True, canonical=True)


def _canonical(smiles: str) -> str | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def _attach_conformer(mol: Chem.Mol, coords: np.ndarray | None) -> Chem.Mol:
    if coords is None or coords.shape[0] != mol.GetNumAtoms():
        return mol
    conformer = Chem.Conformer(mol.GetNumAtoms())
    for index, position in enumerate(coords):
        conformer.SetAtomPosition(index, [float(value) for value in position])
    mol = Chem.Mol(mol)
    mol.RemoveAllConformers()
    mol.AddConformer(conformer, assignId=True)
    return mol


# ---------------------------------------------------------------------------
# Data discovery / loading
# ---------------------------------------------------------------------------


def resolve_dataset_dir(data_dir: Path | str, dataset: str) -> Path:
    data_dir = Path(data_dir)
    for candidate in (data_dir / dataset, data_dir / "processed" / dataset):
        if candidate.is_dir():
            return candidate
    return data_dir / "processed" / dataset


def dataset_train_path(data_dir: Path | str, dataset: str) -> Path:
    directory = resolve_dataset_dir(data_dir, dataset)
    for candidate in (directory / "train.parquet", directory / "train_standard.parquet"):
        if candidate.exists():
            return candidate
    return directory / "train.parquet"


def _read_parquet(path: Path) -> Any:
    import pandas as pd

    return pd.read_parquet(path)


def _smiles_column(frame: Any) -> str:
    for column in ("canonical_smiles", "smiles", "SMILES", "smiles_canonical"):
        if column in frame.columns:
            return column
    raise KeyError(f"No SMILES column in columns {list(frame.columns)}")


def _load_coords(dataset_dir: Path) -> dict[str, np.ndarray]:
    path = dataset_dir / "coords_3d.npz"
    if not path.exists():
        return {}
    try:
        archive = np.load(path, allow_pickle=True)
    except Exception:  # noqa: BLE001
        return {}
    return {str(key): np.asarray(archive[key], dtype=np.float64) for key in archive.files}


def load_dataset_molecules(
    data_dir: Path | str,
    dataset: str,
    *,
    max_mols: int = 2000,
    seed: int = 42,
) -> list[dict[str, Any]]:
    dataset_dir = resolve_dataset_dir(data_dir, dataset)
    stems = DATASET_SPECS.get(dataset, ("val.parquet",))
    frames = []
    for stem in stems:
        path = dataset_dir / stem
        if path.exists():
            frames.append(_read_parquet(path))
        if frames and max_mols is not None:
            if sum(len(frame) for frame in frames) >= max_mols:
                break
    if not frames:
        raise FileNotFoundError(f"No parquet files for {dataset!r} under {dataset_dir}")

    import pandas as pd

    frame = pd.concat(frames, ignore_index=True)
    column = _smiles_column(frame)
    coords = _load_coords(dataset_dir)
    id_column = "mol_id" if "mol_id" in frame.columns else None
    seen: set[str] = set()
    molecules: list[dict[str, Any]] = []
    for row_index, row in frame.iterrows():
        smiles = row.get(column)
        if not isinstance(smiles, str) or not smiles:
            continue
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            continue
        canonical = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        if canonical in seen:
            continue
        seen.add(canonical)
        mol_id = str(row.get(id_column)) if id_column is not None else str(row_index)
        coords_array = coords.get(mol_id)
        if coords_array is not None and coords_array.shape[0] != mol.GetNumAtoms():
            coords_array = None
        molecules.append(
            {
                "dataset": dataset,
                "mol_id": mol_id,
                "smiles": smiles,
                "canonical_smiles": canonical,
                "coords": coords_array,
            }
        )

    if max_mols is not None and len(molecules) > int(max_mols):
        rng = np.random.default_rng(int(seed))
        indices = np.sort(rng.choice(len(molecules), size=int(max_mols), replace=False))
        molecules = [molecules[int(index)] for index in indices]
    return molecules


def load_train_corpus(
    data_dir: Path | str,
    dataset: str,
    *,
    limit: int = 5000,
    seed: int = 42,
) -> list[str] | None:
    path = dataset_train_path(data_dir, dataset)
    if not path.exists():
        return None
    frame = _read_parquet(path)
    column = _smiles_column(frame)
    seen: set[str] = set()
    corpus: list[str] = []
    for value in frame[column].dropna().tolist():
        text = str(value)
        if text in seen:
            continue
        seen.add(text)
        corpus.append(text)
    if limit and len(corpus) > int(limit):
        corpus = random.Random(int(seed)).sample(corpus, int(limit))
    return corpus or None


# ---------------------------------------------------------------------------
# Tokenizer construction
# ---------------------------------------------------------------------------

_CORPUS_FITTED = frozenset(
    {"molwarp_v2", "molwarp_train_fitted", "length_matched_control", "bpe", "spe", "ape", "smirk_gpe"}
)


def build_tokenizer(name: str, corpus: Sequence[str] | None = None, seed: int = 42) -> Any:
    key = re.sub(r"[\s\-]+", "_", str(name).strip().lower())
    fit_corpus = list(corpus or [])

    if key == "molwarp_train_fitted":
        if fit_corpus:
            return baselines.build_train_fitted_tokenizer("molwarp", fit_corpus)
        return baselines.get_tokenizer("molwarp")
    if key == "length_matched_control":
        used = fit_corpus or list(baselines._default_bpe_corpus())
        tokenizer, _info = ph._build_backend(key, used, int(seed))
        return tokenizer
    if key == "bpe":
        used = fit_corpus or list(baselines._default_bpe_corpus())
        return baselines._BPETokenizer(vocab_limit=512, corpus=used, name="bpe")
    if key == "t_smiles":
        return TSmilesTokenizer()
    if key == "frag_smiles":
        return FragSmilesTokenizer()
    if key in _CORPUS_FITTED and fit_corpus:
        return baselines.get_tokenizer(name, corpus=fit_corpus)
    return baselines.get_tokenizer(name)


def fit_support(name: str) -> str:
    key = re.sub(r"[\s\-]+", "_", str(name).strip().lower())
    return "corpus" if key in _CORPUS_FITTED else "default"


# ---------------------------------------------------------------------------
# Shared 3D geometry + feature computation
# ---------------------------------------------------------------------------


def prepare_molecule_data(
    smiles: str,
    coords: np.ndarray | None,
    *,
    n_confs: int = 1,
    seed: int = 42,
    conformer_cache: dict[Any, Any] | None = None,
) -> dict[str, Any] | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    canonical = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    with rdBase.BlockLogs():
        reference_key = inchi.MolToInchiKey(mol)
    mol3d = _attach_conformer(mol, coords)
    cache = conformer_cache if conformer_cache is not None else {}
    try:
        ensemble = compute_boltzmann_3d_distances(
            mol3d, n_confs=int(n_confs), seed=int(seed), conformer_cache=cache
        )
    except Exception:  # noqa: BLE001 - degrade to topological fallback
        ensemble = None
    heavy, _local, edges, ring, bond_order, dist_2d = _heavy_local_graph(mol)
    r_bar = (
        _aligned_r_bar(ensemble, heavy)
        if ensemble is not None
        else np.zeros((len(heavy), len(heavy)), dtype=np.float64)
    )
    return {
        "mol": mol,
        "canonical_smiles": canonical,
        "reference_key": reference_key,
        "heavy": heavy,
        "edges": edges,
        "ring": ring,
        "bond_order": bond_order,
        "dist_2d": dist_2d,
        "r_bar": r_bar,
        "ensemble": ensemble,
    }


def _edge_2d_metrics(
    heavy: Sequence[int],
    edges: np.ndarray,
    ring: np.ndarray,
    token_index: Sequence[int],
    num_tokens: int,
) -> dict[str, float]:
    n = len(heavy)
    if n < 2 or edges is None or len(edges) == 0 or num_tokens <= 1:
        return {
            "norm_edge_span": 0.0,
            "norm_bandwidth": 0.0,
            "ring_closure_stretch": 0.0,
        }
    spans = [
        abs(int(token_index[heavy[int(a)]]) - int(token_index[heavy[int(b)]]))
        for a, b in edges
    ]
    norm_edge_span = sum(spans) / (len(edges) * (num_tokens - 1))
    norm_bandwidth = max(spans) / (num_tokens - 1)
    ring_spans = [span for span, flag in zip(spans, ring) if bool(flag)]
    ring_closure = (
        sum(ring_spans) / (len(ring_spans) * (num_tokens - 1)) if ring_spans else 0.0
    )
    return {
        "norm_edge_span": float(min(1.0, max(0.0, norm_edge_span))),
        "norm_bandwidth": float(min(1.0, max(0.0, norm_bandwidth))),
        "ring_closure_stretch": float(min(1.0, max(0.0, ring_closure))),
    }


def features_for_tokens(data: dict[str, Any], tokens: Sequence[str]) -> dict[str, float]:
    mol = data["mol"]
    heavy = data["heavy"]
    edges = data["edges"]
    ring = data["ring"]
    r_bar = data["r_bar"]
    token_list = [str(token) for token in tokens]
    num_tokens = len(token_list)
    n = len(heavy)

    try:
        alignment = align_atoms_to_tokens_v2(mol, token_list)
    except Exception:  # noqa: BLE001 - fall back to the frozen v1 aligner
        alignment = measure.align_atoms_to_tokens(mol, token_list)
    token_index = alignment["token_index"]
    atom_index = alignment["atom_index"]
    token_pos = [float(token_index[atom]) for atom in heavy]
    order_pos = [int(atom_index[atom]) for atom in heavy]

    zero = {
        "W_v2": 0.0,
        "F_2d": 0.0,
        "R_route": 0.0,
        "C_ring": 0.0,
        "F_3d": 0.0,
        "psi_collapse": 0.0,
        "peak_vs": 0.0,
        "M_mem": 0.0,
        "M_spec": 0.0,
        "M_info": 0.0,
        "W_star": 0.0,
        "conformer_3d_valid": 0.0,
    }
    result = dict(zero)
    try:
        v2 = molwarp_distortion_W_v2(
            mol,
            token_list,
            atom_token_pos=token_pos,
            atom_order_pos=order_pos,
            r_bar_all=r_bar,
        )
        result.update({key: float(v2.get(key, 0.0)) for key in (
            "W_v2",
            "F_2d",
            "R_route",
            "C_ring",
            "F_3d",
            "psi_collapse",
            "peak_vs",
            "conformer_3d_valid",
        )})
    except Exception:  # noqa: BLE001
        pass
    try:
        pillars = compute_three_pillars(
            mol,
            token_list,
            atom_token_pos=token_pos,
            atom_order_pos=order_pos,
            r_bar_all=r_bar,
        )
        result["M_mem"] = float(pillars.get("M_mem", 0.0))
        result["M_spec"] = float(pillars.get("M_spec", 0.0))
        result["M_info"] = float(pillars.get("M_info", 0.0))
    except Exception:  # noqa: BLE001
        pass
    try:
        star = molwarp_distortion_W_star(
            mol, token_list, atom_token_pos=token_pos, r_bar_all=r_bar
        )
        result["W_star"] = float(star.get("molwarp_distortion_W", 0.0))
    except Exception:  # noqa: BLE001
        pass

    result.update(_edge_2d_metrics(heavy, edges, ring, token_index, num_tokens))
    result["seq_len"] = float(num_tokens)
    result["fertility"] = float(num_tokens / max(n, 1))
    return result


def _mean(values: Iterable[float]) -> float:
    array = np.asarray([float(value) for value in values], dtype=np.float64)
    array = array[np.isfinite(array)]
    return float(np.mean(array)) if array.size else float("nan")


def mean_feature_rows(rows: Sequence[dict[str, Any]], keys: Sequence[str]) -> dict[str, float]:
    return {
        key: _mean(row.get(key, float("nan")) for row in rows)
        for key in keys
    }


# ---------------------------------------------------------------------------
# Bootstrap / correlations
# ---------------------------------------------------------------------------


def bootstrap_ci(
    values: Iterable[float],
    *,
    n_bootstrap: int = 1000,
    seed: int = 42,
    confidence: float = 0.95,
) -> dict[str, float]:
    array = np.asarray([float(value) for value in values], dtype=np.float64)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return {"mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}
    point = float(np.mean(array))
    if array.size == 1 or n_bootstrap <= 0 or np.allclose(array, array[0]):
        return {"mean": point, "ci_low": point, "ci_high": point}
    rng = np.random.default_rng(int(seed))
    indices = rng.integers(0, array.size, size=(int(n_bootstrap), array.size))
    means = np.empty(int(n_bootstrap), dtype=np.float64)
    chunk = 256
    for start in range(0, int(n_bootstrap), chunk):
        stop = min(start + chunk, int(n_bootstrap))
        means[start:stop] = np.mean(array[indices[start:stop]], axis=1)
    alpha = (1.0 - confidence) / 2.0
    low, high = np.percentile(means, [100.0 * alpha, 100.0 * (1.0 - alpha)])
    return {"mean": point, "ci_low": float(low), "ci_high": float(high)}


def _pearson(x: Sequence[float], y: Sequence[float]) -> float:
    from scipy.stats import pearsonr

    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(xa) & np.isfinite(ya)
    xa, ya = xa[mask], ya[mask]
    if xa.size < 3 or np.std(xa) == 0.0 or np.std(ya) == 0.0:
        return 0.0
    value, _ = pearsonr(xa, ya)
    return float(value) if np.isfinite(value) else 0.0


def _spearman(x: Sequence[float], y: Sequence[float]) -> float:
    from scipy.stats import spearmanr

    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(xa) & np.isfinite(ya)
    xa, ya = xa[mask], ya[mask]
    if xa.size < 3 or np.std(xa) == 0.0 or np.std(ya) == 0.0:
        return 0.0
    value, _ = spearmanr(xa, ya)
    return float(value) if np.isfinite(value) else 0.0


def _kendall(x: Sequence[float], y: Sequence[float]) -> float:
    from scipy.stats import kendalltau

    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(xa) & np.isfinite(ya)
    xa, ya = xa[mask], ya[mask]
    if xa.size < 3 or np.std(xa) == 0.0 or np.std(ya) == 0.0:
        return 0.0
    value, _ = kendalltau(xa, ya)
    return float(value) if np.isfinite(value) else 0.0


def _rank(values: Iterable[float]) -> np.ndarray:
    from scipy.stats import rankdata

    return rankdata(np.asarray(list(values), dtype=np.float64), method="average")


def _control_columns(controls: Any) -> list[np.ndarray]:
    if controls is None:
        return []
    if isinstance(controls, np.ndarray):
        if controls.ndim <= 1:
            return [np.asarray(controls, dtype=np.float64).reshape(-1)]
        return [np.asarray(controls[:, i], dtype=np.float64) for i in range(controls.shape[1])]
    return [np.asarray(column, dtype=np.float64).reshape(-1) for column in controls]


def _clean_arrays(
    y: Iterable[float], x: Iterable[float], controls: Any
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y_array = np.asarray(list(y), dtype=np.float64)
    x_array = np.asarray(list(x), dtype=np.float64)
    columns = _control_columns(controls)
    control_matrix = (
        np.column_stack(columns)
        if columns
        else np.empty((y_array.size, 0), dtype=np.float64)
    )
    mask = np.isfinite(y_array) & np.isfinite(x_array)
    if control_matrix.size:
        mask &= np.isfinite(control_matrix).all(axis=1)
    return y_array[mask], x_array[mask], control_matrix[mask]


def rank_residualize(values: Iterable[float], controls: Any) -> np.ndarray:
    ranked = _rank(values)
    columns = _control_columns(controls)
    if not columns:
        return ranked - np.mean(ranked)
    design = np.column_stack(
        [np.ones(ranked.size)] + [_rank(column) for column in columns]
    )
    coefficients, *_ = np.linalg.lstsq(design, ranked, rcond=None)
    return ranked - design @ coefficients


def partial_spearman(
    y: Iterable[float], x: Iterable[float], controls: Any = None
) -> float:
    y_clean, x_clean, control_matrix = _clean_arrays(y, x, controls)
    if y_clean.size < 3:
        return 0.0
    return _pearson(
        rank_residualize(y_clean, control_matrix if control_matrix.size else None),
        rank_residualize(x_clean, control_matrix if control_matrix.size else None),
    )


def partial_kendall(
    y: Iterable[float], x: Iterable[float], controls: Any = None
) -> float:
    y_clean, x_clean, control_matrix = _clean_arrays(y, x, controls)
    if y_clean.size < 3:
        return 0.0
    return _kendall(
        rank_residualize(y_clean, control_matrix if control_matrix.size else None),
        rank_residualize(x_clean, control_matrix if control_matrix.size else None),
    )


def _bootstrap_partial_ci(
    function: Any,
    y: np.ndarray,
    x: np.ndarray,
    controls: np.ndarray,
    *,
    n_bootstrap: int,
    seed: int,
    confidence: float = 0.95,
) -> tuple[float, float]:
    if y.size < 3 or n_bootstrap <= 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(int(seed))
    stats = np.empty(int(n_bootstrap), dtype=np.float64)
    for index in range(int(n_bootstrap)):
        sample = rng.integers(0, y.size, size=y.size)
        try:
            stats[index] = function(
                y[sample],
                x[sample],
                controls[sample] if controls.size else None,
            )
        except Exception:  # noqa: BLE001
            stats[index] = np.nan
    stats = stats[np.isfinite(stats)]
    if stats.size == 0:
        return float("nan"), float("nan")
    alpha = (1.0 - confidence) / 2.0
    low, high = np.percentile(stats, [100.0 * alpha, 100.0 * (1.0 - alpha)])
    return float(low), float(high)


def correlation_report(
    y: Iterable[float],
    x: Iterable[float],
    controls: Any = None,
    *,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    y_clean, x_clean, control_matrix = _clean_arrays(y, x, controls)
    report: dict[str, float] = {
        "n": float(y_clean.size),
        "pearson": _pearson(x_clean, y_clean),
        "spearman": _spearman(x_clean, y_clean),
        "kendall": _kendall(x_clean, y_clean),
        "partial_spearman": float("nan"),
        "partial_kendall": float("nan"),
        "partial_spearman_ci_low": float("nan"),
        "partial_spearman_ci_high": float("nan"),
        "partial_kendall_ci_low": float("nan"),
        "partial_kendall_ci_high": float("nan"),
    }
    if control_matrix.size:
        report["partial_spearman"] = partial_spearman(y_clean, x_clean, control_matrix)
        report["partial_kendall"] = partial_kendall(y_clean, x_clean, control_matrix)
        low, high = _bootstrap_partial_ci(
            partial_spearman, y_clean, x_clean, control_matrix, n_bootstrap=n_bootstrap, seed=seed
        )
        report["partial_spearman_ci_low"] = low
        report["partial_spearman_ci_high"] = high
        low, high = _bootstrap_partial_ci(
            partial_kendall, y_clean, x_clean, control_matrix, n_bootstrap=n_bootstrap, seed=seed + 1
        )
        report["partial_kendall_ci_low"] = low
        report["partial_kendall_ci_high"] = high
    return report


def _linear_fit_predict(
    x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray
) -> np.ndarray:
    design = np.column_stack([np.ones(x_train.shape[0]), x_train])
    test_design = np.column_stack([np.ones(x_test.shape[0]), x_test])
    coefficients, *_ = np.linalg.lstsq(design, y_train, rcond=None)
    return test_design @ coefficients


def loto_cv(
    frame: Any,
    *,
    group_column: str,
    target_column: str,
    feature_columns: Sequence[str],
) -> dict[str, float]:
    import pandas as pd

    data = frame.dropna(subset=[target_column, group_column]).copy()
    for column in feature_columns:
        if column not in data.columns:
            return {"r2": float("nan"), "spearman": float("nan"), "n": 0.0, "n_groups": 0.0}
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data = data.dropna(subset=list(feature_columns))
    if data.empty:
        return {"r2": float("nan"), "spearman": float("nan"), "n": 0.0, "n_groups": 0.0}

    groups = list(pd.unique(data[group_column]))
    predictions = np.full(len(data), np.nan, dtype=np.float64)
    targets = data[target_column].to_numpy(dtype=np.float64)
    for group in groups:
        test_mask = (data[group_column] == group).to_numpy()
        train_mask = ~test_mask
        if not np.any(train_mask) or not np.any(test_mask):
            continue
        train = data[train_mask]
        test = data[test_mask]
        prediction = _linear_fit_predict(
            train[list(feature_columns)].to_numpy(dtype=np.float64),
            train[target_column].to_numpy(dtype=np.float64),
            test[list(feature_columns)].to_numpy(dtype=np.float64),
        )
        predictions[test_mask] = prediction

    valid = np.isfinite(predictions)
    if not np.any(valid):
        return {"r2": float("nan"), "spearman": float("nan"), "n": 0.0, "n_groups": float(len(groups))}
    residual_sum = float(np.sum((targets[valid] - predictions[valid]) ** 2))
    total_sum = float(np.sum((targets[valid] - np.mean(targets[valid])) ** 2))
    r2 = 1.0 - residual_sum / total_sum if total_sum > 0.0 else float("nan")
    return {
        "r2": float(r2),
        "spearman": _spearman(predictions[valid], targets[valid]),
        "n": float(np.sum(valid)),
        "n_groups": float(len(groups)),
    }


def analyze_metric_table(
    rows: Sequence[dict[str, Any]],
    *,
    label: str,
    target_column: str,
    predictors: Sequence[str] = METRIC_PREDICTORS,
    base_controls: Sequence[str] = BASE_CONTROLS,
    group_column: str = "tokenizer",
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    import pandas as pd

    frame = pd.DataFrame(rows)
    result: dict[str, Any] = {
        "label": label,
        "target": target_column,
        "n_rows": int(len(frame)),
        "n_tokenizers": int(frame[group_column].nunique()) if group_column in frame else 0,
        "correlations": {},
        "loto": {},
    }
    if frame.empty or target_column not in frame.columns:
        result["kc3"] = {"passed": False, "reason": "no rows"}
        return result

    frame[target_column] = pd.to_numeric(frame[target_column], errors="coerce")
    for column in set(predictors) | set(base_controls):
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")

    available_controls = [column for column in base_controls if column in frame.columns]
    for predictor in predictors:
        if predictor not in frame.columns:
            continue
        controls = [column for column in available_controls if column != predictor]
        valid = frame.dropna(subset=[target_column, predictor] + controls)
        controls_data = (
            valid[controls].to_numpy(dtype=np.float64) if controls else None
        )
        result["correlations"][predictor] = correlation_report(
            valid[target_column].to_numpy(dtype=np.float64),
            valid[predictor].to_numpy(dtype=np.float64),
            controls_data,
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
        result["loto"][predictor] = loto_cv(
            frame,
            group_column=group_column,
            target_column=target_column,
            feature_columns=tuple(controls) + (predictor,),
        )

    base_loto = loto_cv(
        frame,
        group_column=group_column,
        target_column=target_column,
        feature_columns=tuple(available_controls),
    ) if available_controls else {"r2": float("nan"), "spearman": float("nan"), "n": 0.0, "n_groups": 0.0}
    result["loto_base"] = base_loto
    result["kc3"] = kc3_check(result["correlations"], result["loto"])
    return result


def kc3_check(
    correlations: dict[str, dict[str, float]],
    loto: dict[str, dict[str, float]],
    competitors: Sequence[str] = (
        "W_star",
        "fertility",
        "seq_len",
        "norm_edge_span",
        "norm_bandwidth",
    ),
) -> dict[str, Any]:
    w_report = correlations.get("W_v2")
    if not w_report:
        return {"passed": False, "reason": "W_v2 missing", "comparisons": {}}
    w_partial = w_report.get("partial_spearman", float("nan"))
    w_low = w_report.get("partial_spearman_ci_low", float("nan"))
    w_loto = loto.get("W_v2", {}).get("spearman", float("nan"))
    comparisons: dict[str, Any] = {}
    all_better = True
    for name in competitors:
        other_report = correlations.get(name, {})
        other_partial = other_report.get("partial_spearman", float("nan"))
        other_loto = loto.get(name, {}).get("spearman", float("nan"))
        better_partial = (
            math.isfinite(w_partial)
            and (not math.isfinite(other_partial) or w_partial > other_partial)
        )
        better_loto = (
            math.isfinite(w_loto)
            and (not math.isfinite(other_loto) or w_loto > other_loto)
        )
        comparisons[name] = {
            "W_v2_partial_spearman": float(w_partial),
            "other_partial_spearman": float(other_partial),
            "beats_partial": bool(better_partial),
            "W_v2_loto_spearman": float(w_loto),
            "other_loto_spearman": float(other_loto),
            "beats_loto": bool(better_loto),
        }
        all_better = all_better and better_partial and better_loto
    passed = bool(
        math.isfinite(w_low)
        and w_low > 0.0
        and all_better
    )
    return {
        "passed": passed,
        "W_v2_partial_spearman": float(w_partial),
        "W_v2_partial_spearman_ci_low": float(w_low),
        "W_v2_loto_spearman": float(w_loto),
        "comparisons": comparisons,
    }


# ---------------------------------------------------------------------------
# CPU benchmark
# ---------------------------------------------------------------------------


def evaluate_molecule(
    molecule: dict[str, Any],
    tokenizers: dict[str, Any],
    *,
    n_confs: int = 1,
    seed: int = 42,
    conformer_cache: dict[Any, Any] | None = None,
) -> list[dict[str, Any]]:
    cache = conformer_cache if conformer_cache is not None else {}
    data = prepare_molecule_data(
        molecule["smiles"],
        molecule.get("coords"),
        n_confs=n_confs,
        seed=seed,
        conformer_cache=cache,
    )
    if data is None:
        return []

    rows: list[dict[str, Any]] = []
    for name, tokenizer in tokenizers.items():
        row: dict[str, Any] = {
            "dataset": molecule.get("dataset"),
            "mol_id": molecule.get("mol_id"),
            "canonical_smiles": data["canonical_smiles"],
            "tokenizer": name,
            "n_heavy_atoms": int(data["mol"].GetNumHeavyAtoms()),
        }
        started = time.perf_counter()
        try:
            tokens = _call_encode(tokenizer, data["mol"], molecule["smiles"])
            decoded = _call_decode(tokenizer, tokens)
        except Exception as exc:  # noqa: BLE001
            row.update({"error": str(exc), "bijection_ok": False})
            rows.append(row)
            continue
        row["ms_per_mol"] = (time.perf_counter() - started) * 1000.0
        row["seq_len"] = float(len(tokens))
        row["unk_count"] = float(sum(1 for token in tokens if _is_unk(token)))
        row["unk_rate"] = float(row["unk_count"] / max(len(tokens), 1))
        row["fertility"] = float(len(tokens) / max(len(data["heavy"]), 1))

        decoded_mol = Chem.MolFromSmiles(decoded)
        with rdBase.BlockLogs():
            decoded_key = (
                inchi.MolToInchiKey(decoded_mol) if decoded_mol is not None else None
            )
        decoded_canonical = (
            Chem.MolToSmiles(decoded_mol, canonical=True, isomericSmiles=True)
            if decoded_mol is not None
            else None
        )
        row["bijection_ok"] = bool(
            decoded_key is not None
            and decoded_key == data["reference_key"]
            and decoded_canonical == data["canonical_smiles"]
        )

        try:
            row.update(features_for_tokens(data, tokens))
        except Exception as exc:  # noqa: BLE001
            row["feature_error"] = str(exc)
        for metric in CPU_METRICS:
            if metric in row:
                continue
            row[metric] = float("nan")
        rows.append(row)
    return rows


def _worker_init(
    tokenizer_specs: Sequence[tuple[str, Sequence[str] | None]], n_confs: int, seed: int
) -> None:
    _WORKER_TOKENIZERS.clear()
    for name, corpus in tokenizer_specs:
        _WORKER_TOKENIZERS[name] = build_tokenizer(name, corpus, seed=seed)
    _WORKER_CONFIG.clear()
    _WORKER_CONFIG.update({"n_confs": int(n_confs), "seed": int(seed)})


def _worker_evaluate(molecule: dict[str, Any]) -> list[dict[str, Any]]:
    return evaluate_molecule(
        molecule,
        _WORKER_TOKENIZERS,
        n_confs=_WORKER_CONFIG["n_confs"],
        seed=_WORKER_CONFIG["seed"],
    )


def summarize_dataset(
    rows: Sequence[dict[str, Any]],
    *,
    dataset: str,
    n_bootstrap: int,
    seed: int,
    fit_notes: dict[str, str],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    by_tokenizer: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_tokenizer.setdefault(str(row["tokenizer"]), []).append(row)

    summaries: list[dict[str, Any]] = []
    for name, group in sorted(by_tokenizer.items()):
        summary: dict[str, Any] = {
            "dataset": dataset,
            "tokenizer": name,
            "n_molecules": len(group),
            "n_errors": int(sum(1 for row in group if row.get("error"))),
            "fit": fit_notes.get(name, "unknown"),
        }
        bijection_values = [1.0 if row.get("bijection_ok") else 0.0 for row in group]
        bijection_ci = bootstrap_ci(
            bijection_values, n_bootstrap=n_bootstrap, seed=seed
        )
        summary["bijection_rate_mean"] = bijection_ci["mean"]
        summary["bijection_rate_ci_low"] = bijection_ci["ci_low"]
        summary["bijection_rate_ci_high"] = bijection_ci["ci_high"]
        for metric in CPU_METRICS:
            if metric == "bijection_rate":
                continue
            values = [float(row.get(metric, float("nan"))) for row in group]
            ci = bootstrap_ci(values, n_bootstrap=n_bootstrap, seed=seed)
            summary[f"{metric}_mean"] = ci["mean"]
            summary[f"{metric}_ci_low"] = ci["ci_low"]
            summary[f"{metric}_ci_high"] = ci["ci_high"]
        summaries.append(summary)

    payload = {
        "dataset": dataset,
        "n_molecules": len({row.get("mol_id") for row in rows}),
        "n_rows": len(rows),
        "n_bootstrap": int(n_bootstrap),
        "seed": int(seed),
        "tokenizers": summaries,
    }
    return payload, summaries


def _write_dataset_csv(path: Path, summaries: Sequence[dict[str, Any]]) -> None:
    if not summaries:
        return
    columns: list[str] = []
    for summary in summaries:
        for key in summary:
            if key not in columns:
                columns.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(summaries)


def check_kc1(
    dataset_summaries: Sequence[dict[str, Any]]
) -> dict[str, Any]:
    results: dict[str, Any] = {"datasets": {}, "pooled": {}, "passed": True}
    pooled: list[dict[str, Any]] = []
    for payload in dataset_summaries:
        summaries = payload.get("tokenizers", [])
        pooled.extend(summaries)
        for predictor in ("W_v2", "W_star"):
            key = "W_v2_mean" if predictor == "W_v2" else "W_star_mean"
            xs = [float(row.get(key, float("nan"))) for row in summaries]
            ys = [float(row.get("fertility_mean", float("nan"))) for row in summaries]
            pearson = _pearson(xs, ys)
            spearman = _spearman(xs, ys)
            passed = bool(abs(pearson) < 0.70 and abs(spearman) < 0.70)
            results["datasets"].setdefault(payload["dataset"], {})[predictor] = {
                "pearson": pearson,
                "spearman": spearman,
                "passed": passed,
            }
            if predictor == "W_v2":
                results["passed"] = results["passed"] and passed

    for predictor in ("W_v2", "W_star"):
        key = "W_v2_mean" if predictor == "W_v2" else "W_star_mean"
        xs = [float(row.get(key, float("nan"))) for row in pooled]
        ys = [float(row.get("fertility_mean", float("nan"))) for row in pooled]
        pearson = _pearson(xs, ys)
        spearman = _spearman(xs, ys)
        passed = bool(abs(pearson) < 0.70 and abs(spearman) < 0.70)
        results["pooled"][predictor] = {
            "pearson": pearson,
            "spearman": spearman,
            "passed": passed,
        }
        if predictor == "W_v2":
            results["passed"] = results["passed"] and passed
    return results


def check_kc4(dataset_summaries: Sequence[dict[str, Any]]) -> dict[str, Any]:
    targets = ("molwarp_v2", "molwarp_v2_glyph")
    results: dict[str, Any] = {"datasets": {}, "passed": True}
    for payload in dataset_summaries:
        dataset = payload["dataset"]
        by_name = {row["tokenizer"]: row for row in payload.get("tokenizers", [])}
        results["datasets"][dataset] = {}
        for name in targets:
            row = by_name.get(name)
            rate = float(row.get("bijection_rate_mean", float("nan"))) if row else float("nan")
            passed = bool(math.isclose(rate, 1.0, rel_tol=0.0, abs_tol=1e-12))
            results["datasets"][dataset][name] = {
                "bijection_rate": rate,
                "passed": passed,
            }
            results["passed"] = results["passed"] and passed
    return results


def run_cpu_benchmark(
    *,
    data_dir: Path | str = DEFAULT_DATA_DIR,
    out_dir: Path | str = DEFAULT_OUT_DIR,
    datasets: Sequence[str] = ("qm9", "zinc250k", "macrocycles"),
    max_mols: int = 2000,
    fit_train_limit: int = 5000,
    n_bootstrap: int = 1000,
    seed: int = 42,
    n_confs: int = 1,
    workers: int = 0,
) -> dict[str, Any]:
    data_dir = Path(data_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset_payloads: list[dict[str, Any]] = []
    all_summaries: list[dict[str, Any]] = []
    for dataset in datasets:
        try:
            molecules = load_dataset_molecules(
                data_dir, dataset, max_mols=max_mols, seed=seed
            )
        except FileNotFoundError as exc:
            print(f"[phase4_cpu] skipping {dataset}: {exc}")
            continue
        if not molecules:
            print(f"[phase4_cpu] skipping {dataset}: no parseable molecules")
            continue

        corpus = load_train_corpus(
            data_dir, dataset, limit=fit_train_limit, seed=seed
        )
        tokenizer_names = list(CPU_TOKENIZERS)
        fit_notes = {
            name: (
                "corpus"
                if corpus is not None and fit_support(name) == "corpus"
                else "default"
            )
            for name in tokenizer_names
        }
        tokenizer_specs = [
            (name, corpus if fit_notes[name] == "corpus" else None)
            for name in tokenizer_names
        ]
        print(
            f"[phase4_cpu] {dataset}: {len(molecules)} molecules, "
            f"{len(tokenizer_specs)} tokenizers, n_confs={n_confs}, "
            f"train_corpus={len(corpus) if corpus else 0}"
        )
        started = time.perf_counter()
        all_rows: list[dict[str, Any]] = []
        if int(workers) <= 0:
            workers = min(os.cpu_count() or 1, 8) if len(molecules) >= 64 else 1
        if int(workers) <= 1:
            tokenizers = {
                name: build_tokenizer(name, fit_corpus, seed=seed)
                for name, fit_corpus in tokenizer_specs
            }
            cache: dict[Any, Any] = {}
            for molecule in molecules:
                all_rows.extend(
                    evaluate_molecule(
                        molecule,
                        tokenizers,
                        n_confs=n_confs,
                        seed=seed,
                        conformer_cache=cache,
                    )
                )
        else:
            with ProcessPoolExecutor(
                max_workers=int(workers),
                initializer=_worker_init,
                initargs=(tokenizer_specs, n_confs, seed),
            ) as pool:
                for result in pool.map(_worker_evaluate, molecules, chunksize=1):
                    all_rows.extend(result)
        print(
            f"[phase4_cpu] {dataset}: finished {len(all_rows)} rows in "
            f"{time.perf_counter() - started:.1f}s"
        )

        payload, summaries = summarize_dataset(
            all_rows,
            dataset=dataset,
            n_bootstrap=n_bootstrap,
            seed=seed,
            fit_notes=fit_notes,
        )
        dataset_payloads.append(payload)
        all_summaries.extend(summaries)
        csv_path = out_dir / f"{dataset}_phase4_benchmark.csv"
        _write_dataset_csv(csv_path, summaries)
        print(f"[phase4_cpu] wrote {csv_path}")

    counterexamples = run_counterexamples()
    kc1 = check_kc1(dataset_payloads)
    kc4 = check_kc4(dataset_payloads)
    payload: dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "mode": "cpu_benchmark",
        "data_dir": str(data_dir),
        "datasets": list(datasets),
        "max_mols": int(max_mols),
        "fit_train_limit": int(fit_train_limit),
        "n_bootstrap": int(n_bootstrap),
        "seed": int(seed),
        "n_confs": int(n_confs),
        "tokenizers": list(CPU_TOKENIZERS),
        "dataset_summaries": dataset_payloads,
        "kc1_fertility_orthogonality": kc1,
        "kc2_counterexamples": counterexamples,
        "kc4_bijection_stereo": kc4,
    }
    json_path = out_dir / "phase4_cpu_killtests.json"
    md_path = out_dir / "phase4_cpu_killtests.md"
    json_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    md_path.write_text(_cpu_markdown(payload), encoding="utf-8")
    print(f"[phase4_cpu] wrote {json_path}")
    print(f"[phase4_cpu] wrote {md_path}")
    return payload


def _cpu_markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# Phase 4 CPU Kill-Tests",
        "",
        f"Generated: {payload['generated_at']}",
        "",
        "## Kill criteria",
        "",
        f"- KC1 fertility orthogonality: **{'PASS' if payload['kc1_fertility_orthogonality']['passed'] else 'FAIL'}**",
        f"- KC2 counterexamples: **{payload['kc2_counterexamples']['n_passed']}/{payload['kc2_counterexamples']['n_total']} PASS**",
        f"- KC4 bijection & stereo: **{'PASS' if payload['kc4_bijection_stereo']['passed'] else 'FAIL'}**",
        "",
    ]
    for dataset in payload["dataset_summaries"]:
        lines.extend(
            [
                f"## {dataset['dataset']} ({dataset['n_molecules']} molecules)",
                "",
                "| tokenizer | W_v2 | F_2d | F_3d | W_star | fertility | seq_len | bijection | unk |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in dataset["tokenizers"]:
            lines.append(
                "| {} | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {:.1f} | {:.4f} | {:.5f} |".format(
                    row["tokenizer"],
                    row.get("W_v2_mean", float("nan")),
                    row.get("F_2d_mean", float("nan")),
                    row.get("F_3d_mean", float("nan")),
                    row.get("W_star_mean", float("nan")),
                    row.get("fertility_mean", float("nan")),
                    row.get("seq_len_mean", float("nan")),
                    row.get("bijection_rate_mean", float("nan")),
                    row.get("unk_rate_mean", float("nan")),
                )
            )
        lines.append("")
    lines.extend(["## KC2 counterexamples", "", "| check | result | detail |", "| --- | ---: | --- |"])
    for check in payload["kc2_counterexamples"]["checks"]:
        lines.append(
            f"| {check['name']} | {'PASS' if check['passed'] else 'FAIL'} | {check['detail']} |"
        )
    lines.append("")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# KC2 counterexamples
# ---------------------------------------------------------------------------


def _mol(smiles: str) -> Chem.Mol:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"invalid SMILES {smiles!r}")
    return mol


def _zero_rbar(mol: Chem.Mol) -> np.ndarray:
    n = mol.GetNumHeavyAtoms()
    return np.zeros((n, n), dtype=np.float64)


def _w_v2(
    smiles: str,
    tokens: Sequence[str],
    *,
    r_bar: np.ndarray | None = None,
    atom_order_pos: Sequence[int] | None = None,
) -> dict[str, float]:
    mol = _mol(smiles)
    if r_bar is None:
        r_bar = _zero_rbar(mol)
    return molwarp_distortion_W_v2(
        mol,
        list(tokens),
        atom_order_pos=atom_order_pos,
        r_bar_all=r_bar,
        n_confs=1,
    )


def _relabel_ring_digits(smiles: str, mapping: dict[str, str]) -> str:
    out: list[str] = []
    in_bracket = False
    for char in smiles:
        if char == "[":
            in_bracket = True
        elif char == "]":
            in_bracket = False
            out.append(char)
            continue
        if not in_bracket and char in mapping:
            out.append(mapping[char])
        else:
            out.append(char)
    return "".join(out)


def _replay_lifo(tokens: Sequence[str]) -> dict[str, Any]:
    stack: list[str] = []
    depths: list[int] = []
    invalid = False
    max_depth = 0
    for token in tokens:
        if token == "<RO>":
            stack.append(token)
        elif token.startswith("<RC:") and token.endswith(">"):
            depth = int(token[4:-1])
            max_depth = max(max_depth, depth)
            depths.append(depth)
            if depth < 0 or depth >= len(stack):
                invalid = True
                break
            stack.pop(stack.index(stack[-1 - depth]))
    invalid = invalid or bool(stack)
    return {"depths": depths, "max_depth": max_depth, "invalid": invalid}


def run_counterexamples() -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    def add(name: str, passed: bool, detail: str) -> None:
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    try:
        mol = _mol("C1CCCCC1")
        canonical = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        clean = _w_v2(canonical, list(canonical))
        collapsed = _w_v2(canonical, [canonical])
        passed = (
            collapsed["m_max"] == 6.0
            and collapsed["psi_collapse"] > 0.0
            and collapsed["W_v2"] > clean["W_v2"]
            and math.isclose(
                collapsed["W_v2"] - clean["W_v2"],
                collapsed["psi_collapse"],
                rel_tol=0.0,
                abs_tol=1e-12,
            )
        )
        add("A(i) whole-mol collapse", passed, f"psi={collapsed['psi_collapse']:.6f}")
    except Exception as exc:  # noqa: BLE001
        add("A(i) whole-mol collapse", False, str(exc))

    try:
        clean = _w_v2("C1CCCCC1", list("C1CCCCC1"))
        stretched = _w_v2("C1CCCCC1", list("C%99CCCCC%99"))
        passed = (
            stretched["C_ring"] > clean["C_ring"]
            and stretched["W_v2"] > clean["W_v2"]
            and math.isclose(stretched["F_2d"], clean["F_2d"], abs_tol=1e-12)
            and math.isclose(stretched["R_route"], clean["R_route"], abs_tol=1e-12)
        )
        add("A(ii) stretched ring", passed, f"C_ring {clean['C_ring']:.4f}->{stretched['C_ring']:.4f}")
    except Exception as exc:  # noqa: BLE001
        add("A(ii) stretched ring", False, str(exc))

    try:
        mol = _mol("C1CCCCC1")
        tokens = encode_lifo_ring_glyphs(Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True))
        ensemble = compute_boltzmann_3d_distances(mol, n_confs=1, seed=42)
        r_bar = np.asarray(ensemble["mean_distances"], dtype=np.float64)
        angstrom = _w_v2("C1CCCCC1", tokens, r_bar=r_bar)
        nanometre = _w_v2("C1CCCCC1", tokens, r_bar=r_bar * 0.1)
        passed = (
            abs(angstrom["W_v2"] - nanometre["W_v2"]) < 1e-12
            and abs(angstrom["F_3d"] - nanometre["F_3d"]) < 1e-12
            and angstrom["conformer_3d_valid"] == 1.0
            and nanometre["conformer_3d_valid"] == 1.0
        )
        add("A(iii) Angstrom->nm rescaling", passed, f"|dW|={abs(angstrom['W_v2']-nanometre['W_v2']):.2e}")
    except Exception as exc:  # noqa: BLE001
        add("A(iii) Angstrom->nm rescaling", False, str(exc))

    try:
        mol = _mol("CCCC")
        failed = _w_v2("CCCC", list("CCCC"), r_bar=np.zeros((4, 4), dtype=np.float64))
        passed = (
            failed["conformer_3d_valid"] == 0.0
            and failed["F_3d"] > 0.0
            and math.isclose(failed["F_3d"], 0.25, abs_tol=1e-12)
        )
        add("A(iii) 3D failure fallback", passed, f"F_3d={failed['F_3d']:.4f}")
    except Exception as exc:  # noqa: BLE001
        add("A(iii) 3D failure fallback", False, str(exc))

    try:
        clean = _w_v2("CCCC", list("CCCC"))
        inflated = _w_v2("CCCC", ["C", "-", "C", "-", "C", "-", "C"])
        padded = _w_v2("CCCC", ["[PAD]", "C", "C", "C", "C"])
        passed = all(
            abs(other["W_v2"] - clean["W_v2"]) < 1e-12
            for other in (inflated, padded)
        )
        add("B(i) syntax inflation", passed, f"|dW|={abs(inflated['W_v2']-clean['W_v2']):.2e}")
    except Exception as exc:  # noqa: BLE001
        add("B(i) syntax inflation", False, str(exc))

    try:
        clean = _w_v2("CCCCC", list("CCCCC"))
        compressed_linear = _w_v2("CCCCC", ["CC", "CC", "C"])
        compressed_nonlocal = _w_v2(
            "CCCCC", ["CC", "CC", "C"], atom_order_pos=[0, 2, 4, 1, 3]
        )
        passed = (
            math.isclose(compressed_linear["W_v2"], clean["W_v2"], abs_tol=1e-12)
            and compressed_nonlocal["F_2d"] > clean["F_2d"]
            and compressed_nonlocal["W_v2"] > clean["W_v2"]
            and compressed_nonlocal["psi_collapse"] == 0.0
        )
        add("B(ii) clean linear vs compressed non-local", passed, f"dF_2d={compressed_nonlocal['F_2d']-clean['F_2d']:.4f}")
    except Exception as exc:  # noqa: BLE001
        add("B(ii) clean linear vs compressed non-local", False, str(exc))

    try:
        smiles = "C1CC2CCC1CC2"
        mol = _mol(smiles)
        canonical = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        lifo_tokens = encode_lifo_ring_glyphs(canonical)
        lifo = _w_v2(canonical, lifo_tokens)
        permutations = [
            {"1": "3", "2": "4"},
            {"1": "7", "2": "3"},
            {"1": "9", "2": "8"},
        ]
        comparisons = []
        for mapping in permutations:
            permuted = _relabel_ring_digits(canonical, mapping)
            if _canonical(permuted) != canonical:
                raise ValueError(f"ring relabel changed molecule: {permuted}")
            absolute = _w_v2(permuted, list(permuted))
            comparisons.append(absolute)
        passed = (
            all(math.isclose(lifo["F_2d"], row["F_2d"], abs_tol=1e-12) for row in comparisons)
            and all(lifo["C_ring"] <= row["C_ring"] for row in comparisons)
            and all(lifo["W_v2"] <= row["W_v2"] for row in comparisons)
            and any(lifo["C_ring"] < row["C_ring"] for row in comparisons)
        )
        add(
            "C(i) LIFO vs arbitrary ring-digit permutation",
            passed,
            f"C_ring LIFO={lifo['C_ring']:.4f} -> abs={[round(r['C_ring'], 4) for r in comparisons]}",
        )
    except Exception as exc:  # noqa: BLE001
        add("C(i) LIFO vs arbitrary ring-digit permutation", False, str(exc))

    try:
        nested_smiles = "C1CCC2CCCCC2C1"
        nested = encode_lifo_ring_glyphs(nested_smiles)
        crossing = encode_lifo_ring_glyphs("C12CCCCC1CCCCC2")
        nested_replay = _replay_lifo(nested)
        crossing_replay = _replay_lifo(crossing)
        nested_w = _w_v2(nested_smiles, nested)
        crossing_w = _w_v2("C12CCCCC1CCCCC2", crossing)
        passed = (
            not nested_replay["invalid"]
            and not crossing_replay["invalid"]
            and nested_replay["max_depth"] == 0
            and crossing_replay["max_depth"] >= 1
            and _canonical(decode_lifo_ring_glyphs(nested)) == _canonical(nested_smiles)
            and _canonical(decode_lifo_ring_glyphs(crossing))
            == _canonical("C12CCCCC1CCCCC2")
            and crossing_w["C_ring"] > nested_w["C_ring"]
        )
        add(
            "C(ii) crossing-ring stack depth monotonicity",
            passed,
            f"max depth {nested_replay['max_depth']}->{crossing_replay['max_depth']}",
        )
    except Exception as exc:  # noqa: BLE001
        add("C(ii) crossing-ring stack depth monotonicity", False, str(exc))

    try:
        clean = _w_v2("CCC", list("CCC"))
        two_atom = _w_v2("CCC", ["CC", "C"])
        three_atom = _w_v2("CCC", ["CCC"])
        passed = (
            two_atom["psi_collapse"] == 0.0
            and math.isclose(two_atom["W_v2"], clean["W_v2"], abs_tol=1e-12)
            and three_atom["m_max"] == 3.0
            and three_atom["psi_collapse"] == 1.0
            and three_atom["W_v2"] > clean["W_v2"]
            and math.isclose(
                three_atom["W_v2"] - clean["W_v2"],
                three_atom["psi_collapse"],
                abs_tol=1e-12,
            )
        )
        add(
            "C(iii) 3-atom BPE collapse anti-gaming",
            passed,
            f"psi(3 atoms)={three_atom['psi_collapse']:.4f}",
        )
    except Exception as exc:  # noqa: BLE001
        add("C(iii) 3-atom BPE collapse anti-gaming", False, str(exc))

    n_passed = sum(1 for check in checks if check["passed"])
    return {
        "checks": checks,
        "n_passed": int(n_passed),
        "n_total": len(checks),
        "all_passed": bool(n_passed == len(checks) == 9),
    }


# ---------------------------------------------------------------------------
# LM kill-test
# ---------------------------------------------------------------------------

LM_FEATURE_KEYS: tuple[str, ...] = (
    "W_v2",
    "F_2d",
    "R_route",
    "C_ring",
    "F_3d",
    "psi_collapse",
    "M_mem",
    "M_spec",
    "M_info",
    "W_star",
    "fertility",
    "seq_len",
    "norm_edge_span",
    "norm_bandwidth",
)


def _tokenizer_feature_means(
    tokenizer: Any,
    val_data: Sequence[dict[str, Any]],
) -> dict[str, float]:
    rows: list[dict[str, float]] = []
    for item in val_data:
        try:
            tokens = _call_encode(tokenizer, item["mol"], item["canonical_smiles"])
            rows.append(features_for_tokens(item, tokens))
        except Exception:  # noqa: BLE001
            continue
    return mean_feature_rows(rows, LM_FEATURE_KEYS)


def _lm_beats(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    by_name = {row["tokenizer"]: row for row in rows}
    v2 = by_name.get("molwarp_v2", {}).get("val_bp_atom", float("nan"))
    glyph = by_name.get("molwarp_v2_glyph", {}).get("val_bp_atom", float("nan"))

    def beats(name: str) -> bool:
        other = by_name.get(name, {}).get("val_bp_atom", float("nan"))
        return bool(math.isfinite(v2) and math.isfinite(other) and v2 < other)

    sota = {name: beats(name) for name in SOTA_BASELINES}
    canonical = by_name.get("canonical", {})
    glyph_row = by_name.get("molwarp_v2_glyph", {})
    glyph_fertility = float(glyph_row.get("fertility", float("nan")))
    canonical_fertility = float(canonical.get("fertility", float("nan")))
    fertility_matched = bool(
        math.isfinite(glyph_fertility)
        and math.isfinite(canonical_fertility)
        and abs(glyph_fertility - canonical_fertility)
        <= 0.05 * max(abs(canonical_fertility), 1e-9)
    )
    return {
        "v2_beats_v1": beats("molwarp_v1"),
        "v2_beats_canonical": beats("canonical"),
        "v2_beats_length_matched_control": beats("length_matched_control"),
        "v2_beats_all_sota": bool(sota) and all(sota.values()),
        "v2_beats_sota": sota,
        "glyph_beats_canonical": bool(
            math.isfinite(glyph)
            and math.isfinite(canonical.get("val_bp_atom", float("nan")))
            and glyph < canonical["val_bp_atom"]
        ),
        "glyph_canonical_fertility_matched": fertility_matched,
        "glyph_beats_canonical_matched": bool(
            math.isfinite(glyph)
            and math.isfinite(canonical.get("val_bp_atom", float("nan")))
            and glyph < canonical["val_bp_atom"]
            and fertility_matched
        ),
        "glyph_fertility": glyph_fertility,
        "canonical_fertility": canonical_fertility,
    }


def run_lm_killtest(
    *,
    data_dir: Path | str = DEFAULT_DATA_DIR,
    out_dir: Path | str = DEFAULT_OUT_DIR,
    datasets: Sequence[str] = ("qm9", "zinc250k", "macrocycles"),
    max_train_mols: int = 2000,
    max_val_mols: int = 400,
    fit_train_limit: int = 5000,
    seed: int = 42,
    preset: str = "tiny",
    device: str = "auto",
    iso_flops: float = 1.5e11,
    batch_tokens: int = 1024,
    micro_batch_size: int = 16,
    n_confs: int = 1,
    max_steps: int | None = None,
    lr: float = 1e-3,
) -> dict[str, Any]:
    data_dir = Path(data_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch_device = tb._resolve_device(str(device))

    all_rows: list[dict[str, Any]] = []
    dataset_payloads: list[dict[str, Any]] = []
    for dataset in datasets:
        train_path = dataset_train_path(data_dir, dataset)
        if not train_path.exists():
            print(f"[phase4_lm] skipping {dataset}: missing {train_path}")
            continue
        smiles = ph.load_dataset_train_smiles(train_path)
        if not smiles:
            print(f"[phase4_lm] skipping {dataset}: no valid train molecules")
            continue
        tune_train, tune_val = ph.carve_tuning_split(smiles, val_fraction=0.1, seed=int(seed))
        tune_train = tune_train[: max(int(max_train_mols), 1)]
        tune_val = tune_val[: max(int(max_val_mols), 1)]
        if not tune_train or not tune_val:
            print(f"[phase4_lm] skipping {dataset}: empty tuning split")
            continue
        fit_corpus = tune_train[: max(int(fit_train_limit), 1)]

        val_data = []
        for smiles_value in tune_val:
            item = prepare_molecule_data(
                smiles_value, None, n_confs=n_confs, seed=seed
            )
            if item is not None:
                val_data.append(item)

        print(
            f"[phase4_lm] {dataset}: tune_train={len(tune_train)} "
            f"tune_val={len(tune_val)} tokenizers={len(LM_TOKENIZERS)}"
        )
        rows: list[dict[str, Any]] = []
        for name in LM_TOKENIZERS:
            started = time.perf_counter()
            codec, info = ph.make_codec(name, fit_corpus, tune_train, seed=int(seed))
            fertility = ph.tokenizer_fertility(codec, tune_train)
            val_unk_count, val_unk_rate = tb._unk_stats(codec, tune_val)
            metrics = ph.train_and_evaluate(
                codec,
                tune_train,
                tune_val,
                preset=str(preset),
                device=torch_device,
                iso_flops=float(iso_flops) if iso_flops and iso_flops > 0 else None,
                seed=int(seed),
                lr=float(lr),
                warmup_frac=ph.DEFAULT_WARMUP,
                weight_decay=ph.DEFAULT_WEIGHT_DECAY,
                dropout=ph.DEFAULT_DROPOUT,
                batch_tokens=int(batch_tokens),
                micro_batch_size=int(micro_batch_size),
                max_steps=max_steps,
            )
            features = _tokenizer_feature_means(codec.backend, val_data)
            row: dict[str, Any] = {
                "dataset": dataset,
                "tokenizer": name,
                "val_bp_atom": float(metrics["val_bp_atom"]),
                "fertility": float(features.get("fertility", fertility)),
                "seq_len": float(features.get("seq_len", float("nan"))),
                "norm_edge_span": float(features.get("norm_edge_span", float("nan"))),
                "norm_bandwidth": float(features.get("norm_bandwidth", float("nan"))),
                "vocab_size": int(metrics["vocab_size"]),
                "total_flops": float(metrics["total_flops"]),
                "optimizer_steps": int(metrics["optimizer_steps"]),
                "mean_tokens_per_step": float(metrics["mean_tokens_per_step"]),
                "val_unk_count": int(val_unk_count),
                "val_unk_rate": float(val_unk_rate),
                "stop_reason": str(metrics["stop_reason"]),
                "tune_train_size": len(tune_train),
                "tune_val_size": len(tune_val),
                "fit_corpus_size": len(fit_corpus),
                "fitted_on": info.get("fitted_on", "unknown"),
                "wall_seconds": time.perf_counter() - started,
            }
            for key in LM_FEATURE_KEYS:
                row[key] = float(features.get(key, float("nan")))
            rows.append(row)
            all_rows.append(row)
            print(
                f"[phase4_lm]   {name}: val_bp_atom={row['val_bp_atom']:.4f} "
                f"steps={row['optimizer_steps']} flops={row['total_flops']:.3e}"
            )

        beats = _lm_beats(rows)
        payload = {
            "dataset": dataset,
            "n_train": len(tune_train),
            "n_val": len(tune_val),
            "beats": beats,
            "runs": rows,
        }
        dataset_payloads.append(payload)
        csv_path = out_dir / f"{dataset}_phase4_lm_killtest.csv"
        _write_lm_csv(csv_path, rows)
        print(f"[phase4_lm] wrote {csv_path}")

    combined_beats: dict[str, Any] = {}
    for payload in dataset_payloads:
        combined_beats[payload["dataset"]] = payload["beats"]
    result = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "mode": "lm_killtest",
        "data_dir": str(data_dir),
        "datasets": list(datasets),
        "tokenizers": list(LM_TOKENIZERS),
        "preset": str(preset),
        "device": str(device),
        "iso_flops": float(iso_flops),
        "batch_tokens": int(batch_tokens),
        "micro_batch_size": int(micro_batch_size),
        "seed": int(seed),
        "max_steps": max_steps,
        "dataset_summaries": dataset_payloads,
        "beats": combined_beats,
        "rows": all_rows,
    }
    json_path = out_dir / "phase4_lm_killtest.json"
    md_path = out_dir / "phase4_lm_killtest.md"
    json_path.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    md_path.write_text(_lm_markdown(result), encoding="utf-8")
    print(f"[phase4_lm] wrote {json_path}")
    print(f"[phase4_lm] wrote {md_path}")
    return result


def _write_lm_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    if not rows:
        return
    columns: list[str] = []
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _lm_markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# Phase 4 Head-to-Head LM Kill-Test",
        "",
        f"Generated: {payload['generated_at']}",
        "",
        f"Preset `{payload['preset']}`, iso-FLOPs `{payload['iso_flops']:.3e}`, "
        f"batch tokens `{payload['batch_tokens']}`, seed `{payload['seed']}`.",
        "",
    ]
    for dataset in payload["dataset_summaries"]:
        lines.extend(
            [
                f"## {dataset['dataset']}",
                "",
                "| tokenizer | val_bp_atom | fertility | seq_len | W_v2 | W_star | steps | FLOPs |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in dataset["runs"]:
            lines.append(
                "| {} | {:.4f} | {:.4f} | {:.1f} | {:.4f} | {:.4f} | {} | {:.3e} |".format(
                    row["tokenizer"],
                    row["val_bp_atom"],
                    row["fertility"],
                    row["seq_len"],
                    row["W_v2"],
                    row["W_star"],
                    row["optimizer_steps"],
                    row["total_flops"],
                )
            )
        beats = dataset["beats"]
        lines.extend(
            [
                "",
                f"- v2 beats v1: **{beats['v2_beats_v1']}**",
                f"- v2 beats canonical: **{beats['v2_beats_canonical']}**",
                f"- v2 beats length-matched control: **{beats['v2_beats_length_matched_control']}**",
                f"- v2 beats every SOTA baseline: **{beats['v2_beats_all_sota']}**",
                f"- glyph beats canonical: **{beats['glyph_beats_canonical']}** "
                f"(fertility matched: {beats['glyph_canonical_fertility_matched']})",
                "",
            ]
        )
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Metric validity
# ---------------------------------------------------------------------------


def _feature_map_from_rows(rows: Sequence[dict[str, Any]]) -> dict[str, dict[str, float]]:
    by_tokenizer: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_tokenizer.setdefault(str(row.get("tokenizer")), []).append(row)
    keys = tuple(METRIC_PREDICTORS) + ("W_v2", "W_star")
    return {
        name: mean_feature_rows(group, keys)
        for name, group in by_tokenizer.items()
    }


def _archive_table(
    causal_rows: Sequence[dict[str, Any]],
    feature_map: dict[str, dict[str, float]],
    w_map: dict[str, float],
    *,
    target_column: str = "val_bp_atom",
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for run in causal_rows:
        tokenizer = str(run.get("tokenizer"))
        merged: dict[str, Any] = {
            "tokenizer": tokenizer,
            "arch_pos_enc": run.get("arch_pos_enc"),
            "arch_mode": run.get("arch_mode"),
            target_column: run.get(target_column),
        }
        features = feature_map.get(tokenizer, {})
        for key in METRIC_PREDICTORS:
            merged[key] = features.get(key, float("nan"))
        if not math.isfinite(float(merged.get("W_star", float("nan")))):
            merged["W_star"] = w_map.get(tokenizer, float("nan"))
        rows.append(merged)
    return rows


def _stage2_table(
    stage2_rows: Sequence[dict[str, Any]],
    feature_map: dict[str, dict[str, float]],
    w_map: dict[str, float],
    *,
    target_column: str = "mae",
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in stage2_rows:
        tokenizer = str(row.get("tokenizer"))
        merged: dict[str, Any] = {
            "tokenizer": tokenizer,
            "arch_pos_enc": row.get("arch_pos_enc"),
            "arch_mode": row.get("arch_mode"),
            "fertility": row.get("fertility"),
            "seq_len": row.get("seq_len"),
            "norm_edge_span": row.get("norm_edge_span"),
            "norm_bandwidth": row.get("norm_bandwidth"),
            target_column: row.get(target_column),
        }
        features = feature_map.get(tokenizer, {})
        for key in METRIC_PREDICTORS:
            if key in merged:
                continue
            merged[key] = features.get(key, float("nan"))
        if not math.isfinite(float(merged.get("W_star", float("nan")))):
            merged["W_star"] = w_map.get(tokenizer, float("nan"))
        rows.append(merged)
    return rows


def run_metric_validity(
    *,
    data_dir: Path | str = DEFAULT_DATA_DIR,
    out_dir: Path | str = DEFAULT_OUT_DIR,
    archive_dir: Path | str = DEFAULT_ARCHIVE_DIR,
    phase2_dir: Path | str = DEFAULT_PHASE2_DIR,
    datasets: Sequence[str] = ("qm9", "zinc250k", "macrocycles"),
    n_bootstrap: int = 1000,
    seed: int = 42,
    lm_rows: Sequence[dict[str, Any]] | None = None,
    lm_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if lm_rows is None:
        lm_payload = run_lm_killtest(
            data_dir=data_dir,
            out_dir=out_dir,
            datasets=datasets,
            seed=seed,
            **(lm_kwargs or {}),
        )
        lm_rows = lm_payload["rows"]

    archive_dir = Path(archive_dir)
    causal_rows = p2metric.load_causal_lm_runs(archive_dir)
    stage2 = p2metric._read_stage2(archive_dir)
    stage2_rows = p2metric._stage2_tokenizer_aggregate(stage2)
    w_map = p2metric.load_phase2_w_map(phase2_dir)
    feature_map = _feature_map_from_rows(lm_rows)

    archived_val = _archive_table(causal_rows, feature_map, w_map, target_column="val_bp_atom")
    archived_mae = _stage2_table(stage2_rows, feature_map, w_map, target_column="mae")
    fresh_rows = [dict(row) for row in lm_rows]

    analyses = {
        "archived_wave1_val_bp_atom": analyze_metric_table(
            archived_val,
            label="Archived Wave-1 causal-LM runs",
            target_column="val_bp_atom",
            n_bootstrap=n_bootstrap,
            seed=seed,
        ),
        "archived_stage2_mae": analyze_metric_table(
            archived_mae,
            label="Archived Stage 2 MAE runs",
            target_column="mae",
            n_bootstrap=n_bootstrap,
            seed=seed,
        ),
        "fresh_phase4_val_bp_atom": analyze_metric_table(
            fresh_rows,
            label="Fresh Phase 4 LM kill-test runs",
            target_column="val_bp_atom",
            n_bootstrap=n_bootstrap,
            seed=seed,
        ),
    }
    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "mode": "metric_validity",
        "data_dir": str(data_dir),
        "archive_dir": str(archive_dir),
        "phase2_dir": str(phase2_dir),
        "datasets": list(datasets),
        "n_bootstrap": int(n_bootstrap),
        "seed": int(seed),
        "n_archived_runs": len(causal_rows),
        "n_stage2_rows": len(stage2_rows),
        "n_fresh_runs": len(fresh_rows),
        "kc3": {key: analysis.get("kc3", {}) for key, analysis in analyses.items()},
        "analyses": analyses,
    }
    json_path = out_dir / "phase4_metric_validity.json"
    md_path = out_dir / "phase4_metric_validity.md"
    json_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    md_path.write_text(_metric_markdown(payload), encoding="utf-8")
    print(f"[phase4_metric] wrote {json_path}")
    print(f"[phase4_metric] wrote {md_path}")
    return payload


def _metric_markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# Phase 4 Metric Validity",
        "",
        f"Generated: {payload['generated_at']}",
        "",
        f"Archived runs: {payload['n_archived_runs']}; "
        f"Stage 2 rows: {payload['n_stage2_rows']}; "
        f"fresh Phase 4 runs: {payload['n_fresh_runs']}.",
        "",
    ]
    for key, analysis in payload["analyses"].items():
        lines.extend(
            [
                f"## {analysis['label']} (target `{analysis['target']}`)",
                "",
                f"- rows: {analysis['n_rows']}, tokenizers: {analysis['n_tokenizers']}",
                f"- KC3: **{'PASS' if analysis.get('kc3', {}).get('passed') else 'FAIL'}**",
                "",
                "| predictor | Spearman | partial Spearman [95% CI] | LOTO R^2 | LOTO Spearman |",
                "| --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for predictor, report in analysis["correlations"].items():
            loto = analysis["loto"].get(predictor, {})
            lines.append(
                "| {} | {:.3f} | {:.3f} [{:.3f}, {:.3f}] | {:.3f} | {:.3f} |".format(
                    predictor,
                    report.get("spearman", float("nan")),
                    report.get("partial_spearman", float("nan")),
                    report.get("partial_spearman_ci_low", float("nan")),
                    report.get("partial_spearman_ci_high", float("nan")),
                    loto.get("r2", float("nan")),
                    loto.get("spearman", float("nan")),
                )
            )
        lines.append("")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("cpu_benchmark", "lm_killtest", "metric_validity", "all"),
        default="all",
    )
    parser.add_argument(
        "--datasets",
        default="qm9,zinc250k,macrocycles",
        help="Comma-separated dataset names.",
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--max-mols", type=int, default=2000)
    parser.add_argument("--fit-train-limit", type=int, default=5000)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--preset", choices=("tiny", "10m"), default="tiny")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--iso-flops", type=float, default=1.5e11)
    parser.add_argument("--batch-tokens", type=int, default=1024)
    parser.add_argument("--micro-batch-size", type=int, default=16)
    parser.add_argument("--max-train-mols", type=int, default=2000)
    parser.add_argument("--max-val-mols", type=int, default=400)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--n-confs", type=int, default=1)
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="CPU benchmark workers; 0 = auto.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Optional LM optimizer-step cap (used by tests).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    datasets = tuple(part.strip() for part in str(args.datasets).split(",") if part.strip())
    mode = str(args.mode)
    try:
        if mode in ("cpu_benchmark", "all"):
            run_cpu_benchmark(
                data_dir=args.data_dir,
                out_dir=args.out_dir,
                datasets=datasets,
                max_mols=int(args.max_mols),
                fit_train_limit=int(args.fit_train_limit),
                n_bootstrap=int(args.n_boot),
                seed=int(args.seed),
                n_confs=int(args.n_confs),
                workers=int(args.workers),
            )
        if mode in ("lm_killtest", "all"):
            lm_payload = run_lm_killtest(
                data_dir=args.data_dir,
                out_dir=args.out_dir,
                datasets=datasets,
                max_train_mols=int(args.max_train_mols),
                max_val_mols=int(args.max_val_mols),
                fit_train_limit=int(args.fit_train_limit),
                seed=int(args.seed),
                preset=str(args.preset),
                device=str(args.device),
                iso_flops=float(args.iso_flops),
                batch_tokens=int(args.batch_tokens),
                micro_batch_size=int(args.micro_batch_size),
                n_confs=int(args.n_confs),
                max_steps=args.max_steps,
            )
        else:
            lm_payload = None
        if mode in ("metric_validity", "all"):
            run_metric_validity(
                data_dir=args.data_dir,
                out_dir=args.out_dir,
                datasets=datasets,
                n_bootstrap=int(args.n_boot),
                seed=int(args.seed),
                lm_rows=lm_payload["rows"] if lm_payload is not None else None,
                lm_kwargs={
                    "max_train_mols": int(args.max_train_mols),
                    "max_val_mols": int(args.max_val_mols),
                    "fit_train_limit": int(args.fit_train_limit),
                    "preset": str(args.preset),
                    "device": str(args.device),
                    "iso_flops": float(args.iso_flops),
                    "batch_tokens": int(args.batch_tokens),
                    "micro_batch_size": int(args.micro_batch_size),
                    "n_confs": int(args.n_confs),
                    "max_steps": args.max_steps,
                },
            )
    except Exception as exc:  # noqa: BLE001
        sys.stderr.write(f"[phase4] ERROR: {exc}\n")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
