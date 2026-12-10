#!/usr/bin/env python3
"""Phase 2 CPU benchmark of all 13 molwarp tokenizers on processed datasets.

For every dataset under ``data/processed/<name>/`` (QM9, ZINC250k and the
macrocycle stress set) this script deterministically samples up to
``--max-mols`` molecules (default 2000, ``--seed 42``), runs all 13 tokenizers
and records, **per molecule**:

W*, W*_2D, W*_3D, fertility, seq_len, ms_per_mol, bijection_ok, unk_count,
norm_edge_span, norm_bandwidth, boltzmann_3d_distortion, ring_closure_stretch,
norm_cutwidth, spearman_2d and conformer_3d_valid.

Heavy-atom graphs and the Boltzmann 3D distance matrix are computed **once per
molecule** and shared across every tokenizer (the expensive ETKDGv3 work is not
repeated 13 times).  QM9 DFT coordinates (``coords_3d.npz``) are used when
present; otherwise ``n_confs`` deterministic ETKDGv3 conformers are generated.

Every aggregate metric gets a 1,000-resample bootstrap 95% CI over molecules.
Outputs:

* ``experiments/results/phase2/<dataset>_phase2_benchmark.csv`` (+ JSON)
* ``experiments/results/phase2/phase2_summary.json``
* ``experiments/results/stage4_tokenizer_benchmark.csv`` (CI columns +
  ``beats_molwarp_v1_on_W`` flag)
"""

from __future__ import annotations

import argparse
import csv
import importlib
import inspect
import json
import math
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rdkit import Chem, rdBase  # noqa: E402
from rdkit.Chem import inchi  # noqa: E402

DEFAULT_DATA_ROOT = REPO_ROOT / "data" / "processed"
DEFAULT_OUT_DIR = REPO_ROOT / "experiments" / "results" / "phase2"
STAGE4_PATH = REPO_ROOT / "experiments" / "results" / "stage4_tokenizer_benchmark.csv"

TOKENIZER_NAMES: tuple[str, ...] = (
    "canonical",
    "rcm",
    "spectral",
    "bfs",
    "randomized",
    "adversarial",
    "smirk_gpe",
    "spe",
    "ape",
    "atom_in_smiles",
    "selfies",
    "safe",
    "molwarp",
)

#: Extra arm added only under ``--fit-on-train``: a closed ``<=512`` MolWarp
#: tokenizer whose fragment vocabulary is mined strictly from ``train.parquet``.
#: It is reported *alongside* the frozen ``molwarp`` v1 arm (never replacing it)
#: so Stage 4 ``beats_molwarp_v1_on_W`` deltas remain meaningful.
TRAIN_FITTED_MOLWARP_NAME = "molwarp_train_fitted"

#: Dataset -> list of parquet stems, in priority order.  ``macrocycles`` adds
#: ``all.parquet`` so the panel can still reach ``--max-mols`` when the val
#: split is tiny.
DATASET_SPECS: dict[str, tuple[str, ...]] = {
    "qm9": ("val.parquet",),
    "zinc250k": ("val.parquet",),
    "macrocycles": ("val.parquet", "all.parquet"),
}

MOLECULE_METRICS: tuple[str, ...] = (
    "molwarp_distortion_W",
    "molwarp_w_2d",
    "molwarp_w_3d",
    "fertility",
    "seq_len",
    "ms_per_mol",
    "unk_count",
    "norm_edge_span",
    "norm_bandwidth",
    "boltzmann_3d_distortion",
    "ring_closure_stretch",
    "norm_cutwidth",
    "spearman_2d",
    "conformer_3d_valid",
    "atom_norm_bandwidth",
)

UNK_LITERALS = {"[unk]", "<unk>", "unk", "<unknown>", "[unknown]", "<mask>", "[mask]"}

_WORKER_TOKENIZERS: dict[str, Any] = {}
_WORKER_CONFIG: dict[str, Any] = {}


# ---------------------------------------------------------------------------
# Tokenizer construction / (optional) train-only fitting
# ---------------------------------------------------------------------------


def _tokenizer_class(name: str) -> type:
    baselines = importlib.import_module("molwarp.baselines")
    registry = getattr(baselines, "_TOKENIZER_REGISTRY", None)
    if isinstance(registry, dict) and name in registry:
        return registry[name]
    return type(baselines.get_tokenizer(name))


def _accepts_corpus(cls: type) -> bool:
    try:
        signature = inspect.signature(cls.__init__)
    except (TypeError, ValueError):
        return False
    parameter = signature.parameters.get("corpus")
    return parameter is not None and parameter.kind in (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    )


def build_tokenizer(name: str, corpus: Sequence[str] | None = None) -> Any:
    """Instantiate ``name``, fitting strictly on ``corpus`` when supported."""

    if name == TRAIN_FITTED_MOLWARP_NAME:
        baselines = importlib.import_module("molwarp.baselines")
        return baselines.build_train_fitted_tokenizer("molwarp", list(corpus or ()))
    cls = _tokenizer_class(name)
    if corpus is not None and _accepts_corpus(cls):
        try:
            return cls(corpus=list(corpus))
        except Exception:  # noqa: BLE001 - graceful fallback to default fit
            pass
    return cls()


def fit_support(name: str) -> str:
    """Return a human-readable note on whether ``--fit-on-train`` applied."""

    if name == TRAIN_FITTED_MOLWARP_NAME:
        return "corpus"
    return "corpus" if _accepts_corpus(_tokenizer_class(name)) else "default"


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------


def _read_parquet(path: Path) -> Any:
    import pandas as pd

    return pd.read_parquet(path)


def _smiles_column(frame: Any) -> str:
    for column in ("canonical_smiles", "smiles", "SMILES", "smiles_canonical"):
        if column in frame.columns:
            return column
    raise KeyError(f"No SMILES column found in parquet columns {list(frame.columns)}")


def load_train_corpus(
    data_root: Path | str,
    dataset: str,
    *,
    limit: int = 5000,
    seed: int = 42,
) -> list[str] | None:
    """Load ``<dataset>/train.parquet`` canonical SMILES for fitting only.

    Always reads ``train.parquet`` (never val/test), deduplicates and — when
    ``limit > 0`` and the split is larger — deterministically subsamples exactly
    ``limit`` molecules with ``random.Random(seed)``.  ``limit=0`` uses the full
    train split.  This keeps ``--fit-on-train`` under ~15 s even for ZINC250k's
    198k training molecules while remaining strictly leakage-free.
    """

    path = Path(data_root) / dataset / "train.parquet"
    if not path.exists():
        return None
    frame = _read_parquet(path)
    column = _smiles_column(frame)
    smiles = [str(value) for value in frame[column].dropna().tolist()]
    seen: set[str] = set()
    corpus: list[str] = []
    for value in smiles:
        if value in seen:
            continue
        seen.add(value)
        corpus.append(value)
    if limit and len(corpus) > int(limit):
        corpus = random.Random(int(seed)).sample(corpus, int(limit))
    return corpus or None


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
    data_root: Path | str,
    dataset: str,
    *,
    max_mols: int = 2000,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Deterministically sample molecules from ``<data_root>/<dataset>``."""

    data_root = Path(data_root)
    dataset_dir = data_root / dataset
    stems = DATASET_SPECS.get(dataset, ("val.parquet",))
    frames = []
    for stem in stems:
        path = dataset_dir / stem
        if path.exists():
            frames.append(_read_parquet(path))
        if frames and max_mols is not None:
            # Keep reading if earlier parquet files are tiny (macrocycle val).
            if sum(len(frame) for frame in frames) >= max_mols:
                break
    if not frames:
        raise FileNotFoundError(
            f"No parquet files for dataset {dataset!r} under {dataset_dir}"
        )

    import pandas as pd

    frame = pd.concat(frames, ignore_index=True)
    column = _smiles_column(frame)
    seen: set[str] = set()
    molecules: list[dict[str, Any]] = []
    coords = _load_coords(dataset_dir)
    id_column = "mol_id" if "mol_id" in frame.columns else None
    for row_index, row in frame.iterrows():
        smiles = row.get(column)
        if not isinstance(smiles, str) or not smiles:
            continue
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            continue
        canonical = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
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

    if max_mols is not None and len(molecules) > max_mols:
        rng = np.random.default_rng(seed)
        indices = np.sort(rng.choice(len(molecules), size=max_mols, replace=False))
        molecules = [molecules[int(index)] for index in indices]
    return molecules


# ---------------------------------------------------------------------------
# Per-molecule evaluation
# ---------------------------------------------------------------------------


def _attach_conformer(mol: Chem.Mol, coords: np.ndarray | None) -> Chem.Mol:
    if coords is None:
        return mol
    if coords.shape[0] != mol.GetNumAtoms():
        return mol
    conformer = Chem.Conformer(mol.GetNumAtoms())
    for index, position in enumerate(coords):
        conformer.SetAtomPosition(index, [float(value) for value in position])
    mol = Chem.Mol(mol)
    mol.RemoveAllConformers()
    mol.AddConformer(conformer, assignId=True)
    return mol


def _call_encode(tokenizer: Any, mol: Chem.Mol, smiles: str) -> list[str]:
    try:
        tokens = tokenizer.encode(mol)
    except Exception:  # noqa: BLE001 - accept str-only tokenizers
        tokens = tokenizer.encode(smiles)
    return list(tokens)


def _call_decode(tokenizer: Any, tokens: list[str]) -> str:
    decoded = tokenizer.decode(tokens)
    if isinstance(decoded, str):
        return decoded
    return Chem.MolToSmiles(decoded, isomericSmiles=True, canonical=True)


def _is_unk(token: Any) -> bool:
    lowered = str(token).strip().lower()
    return lowered in UNK_LITERALS or ("unk" in lowered and len(lowered) <= 12)


def evaluate_molecule(
    molecule: dict[str, Any],
    tokenizers: dict[str, Any],
    *,
    n_confs: int = 3,
    seed: int = 42,
    conformer_cache: dict[Any, Any] | None = None,
) -> list[dict[str, Any]]:
    """Evaluate every tokenizer on one molecule with a shared 3D cache."""

    measure = importlib.import_module("molwarp.measure")
    mol = Chem.MolFromSmiles(molecule["smiles"])
    if mol is None:
        return []
    canonical = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)

    # Compute the expected InChIKey from the *original 2D* molecule **before**
    # attaching any ``coords_3d.npz`` conformer.  Those stored coordinates are
    # heavy-atom-only (no explicit H); grafting them onto a 2D mol makes RDKit's
    # 3D stereo perception lose tetrahedral ``@``/``@@`` centres, which would
    # spuriously deflate ``bijection_rate`` (e.g. QM9 0.4315).  The decoded
    # token SMILES are re-parsed in 2D, so the reference must be 2D as well.
    with rdBase.BlockLogs():
        reference_key = inchi.MolToInchiKey(mol)

    mol = _attach_conformer(mol, molecule.get("coords"))

    cache = conformer_cache if conformer_cache is not None else {}
    # Pre-compute the Boltzmann ensemble once for this molecule.  Subsequent
    # compute_distortion calls hit the cache instead of re-running ETKDGv3.
    try:
        measure.compute_boltzmann_3d_distances(
            mol, n_confs=n_confs, seed=seed, conformer_cache=cache
        )
    except Exception:  # noqa: BLE001 - evaluation degrades to 2D-only
        pass

    # Heavy graph is identical for every tokenizer -> build it once.
    heavy, _local, edges, ring, bond_order, dist_2d = measure._heavy_local_graph(mol)

    rows: list[dict[str, Any]] = []
    for name, tokenizer in tokenizers.items():
        row: dict[str, Any] = {
            "dataset": molecule.get("dataset"),
            "mol_id": molecule.get("mol_id"),
            "canonical_smiles": canonical,
            "tokenizer": name,
            "n_heavy_atoms": int(mol.GetNumHeavyAtoms()),
        }
        started = time.perf_counter()
        try:
            tokens = _call_encode(tokenizer, mol, molecule["smiles"])
            decoded = _call_decode(tokenizer, tokens)
        except Exception as exc:  # noqa: BLE001 - never kill the sweep
            row.update({"error": str(exc), "bijection_ok": False})
            rows.append(row)
            continue
        row["ms_per_mol"] = (time.perf_counter() - started) * 1000.0

        decoded_mol = Chem.MolFromSmiles(decoded)
        with rdBase.BlockLogs():
            decoded_key = (
                inchi.MolToInchiKey(decoded_mol) if decoded_mol is not None else None
            )
        decoded_canonical = (
            Chem.MolToSmiles(decoded_mol, isomericSmiles=True, canonical=True)
            if decoded_mol is not None
            else None
        )
        row["bijection_ok"] = bool(
            decoded_key is not None
            and decoded_key == reference_key
            and decoded_canonical == canonical
        )
        row["smiles_roundtrip_ok"] = bool(decoded_canonical == canonical)
        row["unk_count"] = float(sum(1 for token in tokens if _is_unk(token)))
        row["seq_len"] = float(len(tokens))

        try:
            metrics = measure.compute_distortion(
                mol, tokens, n_confs=n_confs, seed=seed, conformer_cache=cache
            )
        except Exception as exc:  # noqa: BLE001
            row["error"] = str(exc)
            metrics = {}

        # Re-derive W* through the exact finite-array kernel from the shared
        # graph / 3D distance matrix, proving the cache is used correctly.
        try:
            alignment = measure.align_atoms_to_tokens(mol, tokens)
            token_pos = np.asarray(
                [alignment["token_index"][atom] for atom in heavy], dtype=np.float64
            )
            ensemble = measure.compute_boltzmann_3d_distances(
                mol, n_confs=n_confs, seed=seed, conformer_cache=cache
            )
            r_bar = measure._aligned_r_bar(ensemble, heavy)
            exact = measure._molwarp_w_from_arrays(
                len(heavy),
                len(tokens),
                token_pos,
                edges,
                ring,
                bond_order,
                dist_2d,
                r_bar,
                measure.MOLWARP_W_BETA,
                measure.MOLWARP_W_RHO,
                measure.MOLWARP_W_LAM,
            )
        except Exception:  # noqa: BLE001
            exact = None

        if exact is not None:
            row["molwarp_distortion_W"] = float(exact["molwarp_distortion_W"])
            row["molwarp_w_2d"] = float(exact["molwarp_w_2d"])
            row["molwarp_w_3d"] = float(exact["molwarp_w_3d"])
        else:
            row["molwarp_distortion_W"] = float(
                metrics.get("molwarp_distortion_W", 0.0)
            )
            row["molwarp_w_2d"] = float(metrics.get("molwarp_w_2d", 0.0))
            row["molwarp_w_3d"] = float(metrics.get("molwarp_w_3d", 0.0))

        for key in MOLECULE_METRICS:
            if key in row:
                continue
            row[key] = float(metrics.get(key, 0.0))
        row["fertility"] = float(metrics.get("fertility", len(tokens) / max(1, len(heavy))))
        row["atom_norm_bandwidth"] = float(metrics.get("atom_norm_bandwidth", 0.0))
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Multiprocessing plumbing
# ---------------------------------------------------------------------------


def _worker_init(
    tokenizer_specs: Sequence[tuple[str, Sequence[str] | None]],
    n_confs: int,
    seed: int,
) -> None:
    _WORKER_TOKENIZERS.clear()
    for name, corpus in tokenizer_specs:
        _WORKER_TOKENIZERS[name] = build_tokenizer(name, corpus)
    _WORKER_CONFIG.clear()
    _WORKER_CONFIG.update({"n_confs": int(n_confs), "seed": int(seed)})


def _worker_evaluate(molecule: dict[str, Any]) -> list[dict[str, Any]]:
    return evaluate_molecule(
        molecule,
        _WORKER_TOKENIZERS,
        n_confs=_WORKER_CONFIG["n_confs"],
        seed=_WORKER_CONFIG["seed"],
    )


# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------


def bootstrap_ci(
    values: Iterable[float],
    *,
    n_bootstrap: int = 1000,
    seed: int = 42,
    confidence: float = 0.95,
) -> dict[str, float]:
    """Percentile bootstrap CI of the mean over molecules."""

    array = np.asarray([float(v) for v in values], dtype=np.float64)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return {"mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}
    point = float(np.mean(array))
    if array.size == 1 or n_bootstrap <= 0 or np.allclose(array, array[0]):
        return {"mean": point, "ci_low": point, "ci_high": point}
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, array.size, size=(int(n_bootstrap), array.size))
    means = np.empty(int(n_bootstrap), dtype=np.float64)
    chunk = 256
    for start in range(0, int(n_bootstrap), chunk):
        stop = min(start + chunk, int(n_bootstrap))
        means[start:stop] = np.mean(array[indices[start:stop]], axis=1)
    alpha = (1.0 - confidence) / 2.0
    low, high = np.percentile(means, [100.0 * alpha, 100.0 * (1.0 - alpha)])
    return {"mean": point, "ci_low": float(low), "ci_high": float(high)}


# ---------------------------------------------------------------------------
# Aggregation / output
# ---------------------------------------------------------------------------


NUMERIC_METRICS: tuple[str, ...] = (
    "molwarp_distortion_W",
    "molwarp_w_2d",
    "molwarp_w_3d",
    "fertility",
    "seq_len",
    "ms_per_mol",
    "unk_count",
    "norm_edge_span",
    "norm_bandwidth",
    "boltzmann_3d_distortion",
    "ring_closure_stretch",
    "norm_cutwidth",
    "spearman_2d",
    "conformer_3d_valid",
    "atom_norm_bandwidth",
)


def summarize_dataset(
    rows: Sequence[dict[str, Any]],
    *,
    dataset: str,
    n_bootstrap: int = 1000,
    seed: int = 42,
    fit_notes: dict[str, str] | None = None,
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
            "bijection_rate": float(np.mean([bool(r.get("bijection_ok")) for r in group])),
            "smiles_roundtrip_rate": float(
                np.mean([bool(r.get("smiles_roundtrip_ok")) for r in group])
            ),
            "n_errors": int(sum(1 for r in group if r.get("error"))),
            "fit": (fit_notes or {}).get(name, "unknown"),
        }
        bijection_ci = bootstrap_ci(
            [1.0 if r.get("bijection_ok") else 0.0 for r in group],
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
        smiles_ci = bootstrap_ci(
            [1.0 if r.get("smiles_roundtrip_ok") else 0.0 for r in group],
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
        summary["bijection_rate_ci_low"] = bijection_ci["ci_low"]
        summary["bijection_rate_ci_high"] = bijection_ci["ci_high"]
        summary["smiles_roundtrip_rate_ci_low"] = smiles_ci["ci_low"]
        summary["smiles_roundtrip_rate_ci_high"] = smiles_ci["ci_high"]
        total_tokens = sum(float(r.get("seq_len", 0.0)) for r in group)
        total_unk = sum(float(r.get("unk_count", 0.0)) for r in group)
        summary["unk_rate"] = (total_unk / total_tokens) if total_tokens else 0.0
        for metric in NUMERIC_METRICS:
            values = [float(r.get(metric, float("nan"))) for r in group]
            ci = bootstrap_ci(values, n_bootstrap=n_bootstrap, seed=seed)
            summary[f"{metric}_mean"] = ci["mean"]
            summary[f"{metric}_ci_low"] = ci["ci_low"]
            summary[f"{metric}_ci_high"] = ci["ci_high"]
        summaries.append(summary)

    payload = {
        "dataset": dataset,
        "n_molecules": len({r.get("mol_id") for r in rows}),
        "n_rows": len(rows),
        "n_bootstrap": int(n_bootstrap),
        "seed": int(seed),
        "tokenizers": summaries,
    }
    return payload, summaries


def _write_dataset_csv(path: Path, summaries: Sequence[dict[str, Any]]) -> None:
    if not summaries:
        return
    columns = list(summaries[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(summaries)


def write_stage4(
    all_summaries: Sequence[dict[str, Any]], path: Path
) -> Path:
    """Regenerate the Stage 4 benchmark with CI columns and W* flags."""

    reference: dict[str, float] = {}
    for row in all_summaries:
        if row["tokenizer"] == "molwarp":
            reference[row["dataset"]] = float(
                row.get("molwarp_distortion_W_mean", float("nan"))
            )

    columns = [
        "dataset",
        "tokenizer",
        "n_molecules",
        "fit",
        "molwarp_distortion_W_mean",
        "molwarp_distortion_W_ci_low",
        "molwarp_distortion_W_ci_high",
        "molwarp_w_2d_mean",
        "molwarp_w_3d_mean",
        "fertility_mean",
        "seq_len_mean",
        "ms_per_mol_mean",
        "bijection_rate",
        "bijection_rate_ci_low",
        "bijection_rate_ci_high",
        "unk_rate",
        "norm_edge_span_mean",
        "norm_bandwidth_mean",
        "boltzmann_3d_distortion_mean",
        "ring_closure_stretch_mean",
        "norm_cutwidth_mean",
        "spearman_2d_mean",
        "conformer_3d_valid_mean",
        "beats_molwarp_v1_on_W",
        "delta_W_vs_molwarp_v1",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in all_summaries:
            baseline = reference.get(row["dataset"], float("nan"))
            value = float(row.get("molwarp_distortion_W_mean", float("nan")))
            row = dict(row)
            row["beats_molwarp_v1_on_W"] = bool(
                math.isfinite(value)
                and math.isfinite(baseline)
                and value < baseline
            )
            row["delta_W_vs_molwarp_v1"] = (
                value - baseline if math.isfinite(value) and math.isfinite(baseline) else float("nan")
            )
            writer.writerow(row)
    return path


def run(
    *,
    data_root: Path | str = DEFAULT_DATA_ROOT,
    out_dir: Path | str = DEFAULT_OUT_DIR,
    datasets: Sequence[str] = ("qm9", "zinc250k", "macrocycles"),
    max_mols: int = 2000,
    seed: int = 42,
    fit_on_train: bool = False,
    fit_train_limit: int = 5000,
    n_confs: int = 3,
    n_bootstrap: int = 1000,
    workers: int | None = None,
    stage4_path: Path | str = STAGE4_PATH,
) -> dict[str, Any]:
    data_root = Path(data_root)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_summaries: list[dict[str, Any]] = []
    dataset_payloads: list[dict[str, Any]] = []
    for dataset in datasets:
        try:
            molecules = load_dataset_molecules(
                data_root, dataset, max_mols=max_mols, seed=seed
            )
        except FileNotFoundError as exc:
            print(f"[phase2_cpu] skipping {dataset}: {exc}")
            continue
        if not molecules:
            print(f"[phase2_cpu] skipping {dataset}: no parseable molecules")
            continue

        corpus = (
            load_train_corpus(
                data_root, dataset, limit=fit_train_limit, seed=seed
            )
            if fit_on_train
            else None
        )
        tokenizer_names = list(TOKENIZER_NAMES)
        # Report the train-only fitted MolWarp variant *alongside* the frozen
        # ``molwarp`` v1 arm so Stage 4 deltas remain anchored to the frozen
        # baseline.  Only added when a real train corpus is available.
        if fit_on_train and corpus is not None:
            tokenizer_names.append(TRAIN_FITTED_MOLWARP_NAME)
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
            f"[phase2_cpu] {dataset}: {len(molecules)} molecules, "
            f"{len(tokenizer_specs)} tokenizers, n_confs={n_confs}, "
            f"fit_on_train={fit_on_train}, "
            f"train_corpus={len(corpus) if corpus else 0}"
        )
        started = time.perf_counter()
        all_rows: list[dict[str, Any]] = []
        if workers is None:
            workers = 0
        if int(workers) <= 0:
            # Auto: use CPU cores for realistic benchmarks, but stay serial for
            # tiny smoke fixtures so process start-up does not dominate.
            workers = min(os.cpu_count() or 1, 8) if len(molecules) >= 64 else 1
        if int(workers) <= 1:
            tokenizers = {
                name: build_tokenizer(name, fit_corpus)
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
            f"[phase2_cpu] {dataset}: finished {len(all_rows)} rows in "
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

        csv_path = out_dir / f"{dataset}_phase2_benchmark.csv"
        json_path = out_dir / f"{dataset}_phase2_benchmark.json"
        _write_dataset_csv(csv_path, summaries)
        json_path.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(f"[phase2_cpu] wrote {csv_path}")
        print(f"[phase2_cpu] wrote {json_path}")

    stage4 = write_stage4(all_summaries, Path(stage4_path))
    summary_payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "data_root": str(data_root),
        "datasets": list(datasets),
        "max_mols": max_mols,
        "seed": seed,
        "fit_on_train": bool(fit_on_train),
        "fit_train_limit": int(fit_train_limit),
        "n_confs": n_confs,
        "n_bootstrap": n_bootstrap,
        "tokenizers": sorted({row["tokenizer"] for row in all_summaries}),
        "dataset_summaries": dataset_payloads,
        "stage4_csv": str(stage4),
    }
    summary_path = out_dir / "phase2_summary.json"
    summary_path.write_text(
        json.dumps(summary_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"[phase2_cpu] wrote {summary_path}")
    print(f"[phase2_cpu] wrote {stage4}")
    return summary_payload


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--datasets",
        default="qm9,zinc250k,macrocycles",
        help="Comma-separated dataset names.",
    )
    parser.add_argument("--max-mols", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--fit-on-train",
        action="store_true",
        help="Fit corpus-accepting baselines strictly on <dataset>/train.parquet.",
    )
    parser.add_argument(
        "--fit-train-limit",
        type=int,
        default=5000,
        help=(
            "Max train molecules used for --fit-on-train fitting (deterministic "
            "seed sampling). 0 = full train split (ZINC250k: 198k molecules)."
        ),
    )
    parser.add_argument("--n-confs", type=int, default=3)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="ProcessPool workers; 0 = auto (CPU cores, serial for tiny inputs).",
    )
    parser.add_argument("--stage4-path", type=Path, default=STAGE4_PATH)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    datasets = tuple(part.strip() for part in args.datasets.split(",") if part.strip())
    try:
        run(
            data_root=args.data_root,
            out_dir=args.out_dir,
            datasets=datasets,
            max_mols=args.max_mols,
            seed=args.seed,
            fit_on_train=args.fit_on_train,
            fit_train_limit=args.fit_train_limit,
            n_confs=args.n_confs,
            n_bootstrap=args.bootstrap,
            workers=args.workers,
            stage4_path=args.stage4_path,
        )
    except Exception as exc:  # noqa: BLE001
        sys.stderr.write(f"[phase2_cpu] ERROR: {exc}\n")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
