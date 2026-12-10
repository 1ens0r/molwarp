#!/usr/bin/env python3
"""Deterministic, resumable, zero-leakage molecular dataset downloader.

This module builds the standardized benchmark suite used by ``molwarp``:

* ``data/processed/qm9/``            -- full QM9 with DFT 3D coordinates.
* ``data/processed/qm9_c7h10o2/``    -- the C7H10O2 constitutional-isomer family.
* ``data/processed/zinc250k/``       -- ZINC250k with structural tags.
* ``data/processed/macrocycles/``    -- high-distortion / macrocycle stress subset.

All held-out test splits are written **only** under ``data/locked_test/`` and their
SHA256 digests are recorded in ``data/processed/manifest.json``.  The frozen
``autoresearch/splits/`` directory is never touched unless
``--overwrite-autoresearch-splits`` is passed explicitly.

Scientific contract
-------------------
1. Standardise to canonical isomeric SMILES and deduplicate by canonical SMILES,
   full InChIKey **and** the 14-character InChIKey connectivity block.
2. Split strictly by whole Bemis--Murcko scaffold groups (acyclic molecules fall
   back to per-molecule groups so the split stays balanced, while the C7H10O2
   family falls back to Murcko *generic* scaffolds / Butina clusters).  No
   identical ring skeleton, canonical SMILES or InChIKey may straddle splits.
3. Preserve the exact DFT 3D heavy-atom coordinates aligned 1-to-1 with the
   RDKit canonical atom order.  Atom counts and atomic numbers are verified for
   every molecule before coordinates are accepted.
4. Keep raw Hartree columns (``homo_ha``, ``lumo_ha``, ``gap_ha``) **and** eV
   columns (``homo``, ``lumo``, ``gap``) with the conversion constant recorded
   in ``manifest.json``.

``--offline`` builds a complete, schema-valid, deterministic dataset entirely
from a bundled corpus of real organic molecules (no network), which is what the
CPU/CI test-suite exercises.  ``--smoke`` caps each dataset at a small number of
molecules.  ``--verify-only`` re-checks SHA256 digests and zero-leakage.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import random
import re
import shutil
import sys
import tarfile
import time
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem, DataStructs, inchi, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.ML.Cluster import Butina

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
LOCKED_DIR = DATA_DIR / "locked_test"
AUTORESEARCH_SPLITS_DIR = REPO_ROOT / "autoresearch" / "splits"

HARTREE_TO_EV = 27.211386245988
MACROCYCLE_RING_SIZE = 12
DEFAULT_SEED = 42
BOLTZMANN_KCAL_PER_MOL_K = 0.001987204259
TEMPERATURE_K = 298.15

QM9_URL = "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/gdb9.tar.gz"
QM9_UNCHARACTERIZED_URL = "https://ndownloader.figshare.com/files/3195404"
ZINC250K_URL = (
    "https://raw.githubusercontent.com/aspuru-guzik-group/chemical_vae/"
    "master/models/zinc_properties/250k_rndm_zinc_drugs_clean_3.csv"
)

QM9_TARGET_COLUMNS = [
    "mu",
    "alpha",
    "homo",
    "lumo",
    "gap",
    "r2",
    "u0",
    "u298",
    "h298",
    "g298",
    "cv",
    "zpve",
]
INTENSIVE_3D_ELECTRONIC = ["mu", "alpha", "homo", "lumo", "gap", "r2"]
EXTENSIVE_LOCAL_ADDITIVE = ["u0", "u298", "h298", "g298", "cv", "zpve"]

TARGET_UNITS = {
    "mu": "Debye",
    "alpha": "Bohr^3",
    "homo": "eV",
    "lumo": "eV",
    "gap": "eV",
    "r2": "Bohr^2",
    "u0": "Hartree",
    "u298": "Hartree",
    "h298": "Hartree",
    "g298": "Hartree",
    "cv": "cal/(mol*K)",
    "zpve": "Hartree",
    "homo_ha": "Hartree",
    "lumo_ha": "Hartree",
    "gap_ha": "Hartree",
}

# CSV column aliases (lower-cased) for the 12 QM9 targets.
TARGET_ALIASES = {
    "mu": ("mu",),
    "alpha": ("alpha",),
    "homo": ("homo",),
    "lumo": ("lumo",),
    "gap": ("gap",),
    "r2": ("r2",),
    "u0": ("u0",),
    "u298": ("u", "u298"),
    "h298": ("h", "h298"),
    "g298": ("g", "g298"),
    "cv": ("cv",),
    "zpve": ("zpve",),
}

QM9_PARQUET_COLUMNS = [
    "mol_id",
    "name",
    "source",
    "smiles",
    "canonical_smiles",
    "inchikey",
    "inchikey_connectivity",
    "formula",
    "n_heavy_atoms",
    "scaffold",
    "generic_scaffold",
    "atomic_numbers",
    "mu",
    "alpha",
    "homo",
    "lumo",
    "gap",
    "r2",
    "u0",
    "u298",
    "h298",
    "g298",
    "cv",
    "zpve",
    "homo_ha",
    "lumo_ha",
    "gap_ha",
    "is_synthetic_targets",
]

ZINC_PARQUET_COLUMNS = [
    "mol_id",
    "smiles",
    "canonical_smiles",
    "inchikey",
    "formula",
    "n_heavy_atoms",
    "n_rings",
    "max_ring_size",
    "is_macrocycle",
    "is_bridged_or_spiro",
    "canon_dfs_max_bond_span",
    "canon_dfs_avg_bond_span",
    "scaffold",
    "generic_scaffold",
]

MACRO_PARQUET_COLUMNS = ZINC_PARQUET_COLUMNS + [
    "parent_split",
    "selection_reason",
]


# ---------------------------------------------------------------------------
# Bundled offline corpus (real organic molecules, no network)
# ---------------------------------------------------------------------------

# 32 distinct constitutional isomers with molecular formula C7H10O2.
OFFLINE_C7H10O2 = (
    "C#CC(=O)OC(C)(C)C",
    "C#CC(=O)OC(C)CC",
    "C#CC(=O)OCC(C)C",
    "C#CC(=O)OCCCC",
    "C#CC(C)CCC(=O)O",
    "C#CCC(C)CC(=O)O",
    "C#CCCC(C)C(=O)O",
    "C=C1CC(=O)CC(C)O1",
    "C=CC(=O)OC(C)C=C",
    "C=CC(=O)OC=CCC",
    "C=CC(=O)OCC(=C)C",
    "C=CC(=O)OCC=CC",
    "C=CC=CCOC(C)=O",
    "C=CCC(=O)OC=CC",
    "C=CCCC(=O)OC=C",
    "C=CCCC=CC(=O)O",
    "C=CCCOC(=O)C=C",
    "C=CCOC(=O)C=CC",
    "C=COC(=O)C=CCC",
    "CC1=CC(=O)CC(C)O1",
    "CC1=CC(=O)CC(O)C1",
    "CC1=CC(O)CCC1=O",
    "CC1=CCC(=O)OC1C",
    "CC1=CCC(C)OC1=O",
    "CC1=CCC(O)CC1=O",
    "CC1C(=O)CCCC1=O",
    "CC1C=CCCOC1=O",
    "CC1CC(=O)CC(=O)C1",
    "CC1CC(=O)CC=C1O",
    "CC1CCC(=O)C(=O)C1",
    "CC=CC=COC(C)=O",
    "CCC#CC(=O)OCC",
)

# Drug-like / heteroaromatic / natural-product small molecules.
OFFLINE_DRUG_LIKE = (
    "CC(=O)Oc1ccccc1C(=O)O",
    "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
    "CC(=O)Nc1ccc(O)cc1",
    "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
    "COc1ccc2cc(ccc2c1)C(C)C(=O)O",
    "CN1C(=O)CN=C(c2ccccc2)c2cc(Cl)ccc21",
    "CN(C)C(=N)NC(=N)N",
    "CCCc1nn(C)c2c1nc([nH]c2=O)-c1cc(ccc1OCC)S(=O)(=O)N1CCN(C)CC1",
    "O=C(O)c1cn(C2CC2)c2cc(N3CCNCC3)c(F)cc2c1=O",
    "CNCCC(c1ccccc1)Oc1ccc(C(F)(F)F)cc1",
    "OC(=O)Cc1ccccc1Nc1c(Cl)cccc1Cl",
    "COc1ccc2c(c1)c(CC(=O)O)c(C)n2C(=O)c1ccc(Cl)cc1",
    "Cc1ccc(cc1)c1cc(nn1-c1ccc(cc1)S(N)(=O)=O)C(F)(F)F",
    "CCOC(=O)C1=C(COCCN)NC(C)=C(C1c1ccccc1Cl)C(=O)OC",
    "COC(=O)C1=C(C)NC(C)=C(C1c1ccccc1[N+](=O)[O-])C(=O)OC",
    "CC(C)NCC(O)COc1cccc2ccccc12",
    "CC(C)NCC(O)COc1ccc(CC(N)=O)cc1",
    "Cn1c(=O)c2[nH]cnc2n(C)c1=O",
    "CN1CCC[C@H]1c1cccnc1",
    "NCCc1ccc(O)c(O)c1",
    "NCCc1c[nH]c2ccc(O)cc12",
    "NCCc1c[nH]cn1",
    "COc1cc(C=O)ccc1O",
    "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12",
    "Oc1ccc(/C=C/c2cc(O)cc(O)c2)cc1",
    "O=C(O)c1ccccc1O",
    "NC(=O)c1cccnc1",
    "c1ccc2[nH]ccc2c1",
    "c1ccc2ncccc2c1",
    "c1ccc2ccccc2c1",
    "c1ccc2cc3ccccc3cc2c1",
    "c1cc2ccc3cccc4ccc(c1)c2c34",
    "O=C1NS(=O)(=O)c2ccccc21",
    "O=c1ccc2ccccc2o1",
    "OC(=O)CN(CCN(CC(=O)O)CC(=O)O)CC(=O)O",
    # Explicit enantiomer pairs: identical 14-char InChIKey connectivity block,
    # distinct full InChIKey.  These must survive deduplication and stay in the
    # same split so stereoisomers can never straddle train/val/test.
    "C[C@H](N)C(=O)O",
    "C[C@@H](N)C(=O)O",
    "C[C@H](O)C(=O)O",
    "C[C@@H](O)C(=O)O",
)

# Macrocycles, bridged / spiro / cage polycycles.
OFFLINE_MACRO_BRIDGED = (
    "C1CCCCCCCCCCC1",
    "C1CCCCCCCCCCCCC1",
    "C1CCCCCCCCCCCCCCCCC1",
    "C1COCCOCCOCCO1",
    "C1COCCOCCOCCOCCOCCO1",
    "C1C2CC3CC1CC(C2)C3",
    "OC1C2CC3CC1CC(C2)C3",
    "CC1(C)C2CCC1(C)C(=O)C2",
    "C1CC2CCC1C2",
    "C1CC2CCC1CC2",
    "C1CN2CCC1CC2",
    "C1CN2CCN1CC2",
    "CN1C2CCC1CC2",
    "C12C3C4C1C5C2C3C45",
    "C1CC2(CC1)CCCC2",
    "C1CCC2CCCCC2C1",
    "C1CCC2(CC1)CCCC2",
    "O=C1CCCCCCCCCCCCCC1",
)


def offline_corpus() -> list[tuple[str, str]]:
    """Return ``(smiles, source)`` pairs for the bundled offline corpus."""
    entries: list[tuple[str, str]] = []
    entries.extend((s, "offline_c7h10o2") for s in OFFLINE_C7H10O2)
    entries.extend((s, "offline_drug_like") for s in OFFLINE_DRUG_LIKE)
    entries.extend((s, "offline_macro_bridged") for s in OFFLINE_MACRO_BRIDGED)
    return entries


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class DatasetConfig:
    data_dir: Path = field(default_factory=lambda: DATA_DIR)
    smoke: bool = False
    offline: bool = False
    generate_conformers: bool = False
    overwrite_autoresearch_splits: bool = False
    seed: int = DEFAULT_SEED
    smoke_limit: int = 500
    conformers: int = 10
    butina_cutoff: float = 0.4
    fp_radius: int = 2
    fp_bits: int = 2048
    network_timeout: float = 60.0
    max_retries: int = 3
    autoresearch_splits_dir: Path | None = None

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def locked_dir(self) -> Path:
        return self.data_dir / "locked_test"

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def autoresearch_dir(self) -> Path:
        return self.autoresearch_splits_dir or AUTORESEARCH_SPLITS_DIR


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------


def ha_to_ev(value: float) -> float:
    """Convert an energy in Hartree to electron-volts (``None``-safe)."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return float("nan")
    return float(value) * HARTREE_TO_EV


def _to_float(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _extract_int(value) -> int | None:
    """Extract a stable integer molecule id from a name/index cell."""
    if value is None:
        return None
    if isinstance(value, (int, np.integer)):
        return int(value)
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none"}:
        return None
    numbers = re.findall(r"\d+", text)
    if not numbers:
        return None
    return int(numbers[-1])


def safe_inchikey(mol) -> str:
    try:
        return inchi.MolToInchiKey(mol)
    except Exception:  # noqa: BLE001 - unsupported atoms / InChI failure
        return ""


def sha256_file(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_npz_deterministic(path: Path, arrays: dict[str, np.ndarray]) -> None:
    """Write an ``.npz`` archive with fixed zip timestamps (byte-stable)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name in sorted(arrays):
            buffer = io.BytesIO()
            np.lib.format.write_array(buffer, np.ascontiguousarray(arrays[name]))
            info = zipfile.ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(info, buffer.getvalue())


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    if not Path(path).exists():
        return {}
    with np.load(path) as handle:
        return {key: handle[key] for key in handle.files}


# ---------------------------------------------------------------------------
# Downloader (stdlib only, atomic + resumable)
# ---------------------------------------------------------------------------


def download_file(
    url: str,
    dest: Path,
    *,
    max_retries: int = 3,
    timeout: float = 60.0,
) -> Path:
    """Download ``url`` to ``dest`` atomically, skipping if it already exists."""
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    last_error: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as response, part.open(
                "wb"
            ) as handle:
                shutil.copyfileobj(response, handle)
            if part.stat().st_size == 0:
                raise RuntimeError(f"empty download for {url}")
            part.replace(dest)  # atomic on the same filesystem
            return dest
        except Exception as exc:  # noqa: BLE001 - retried below
            last_error = exc
            if part.exists():
                part.unlink()
            if attempt < max_retries:
                time.sleep(2**attempt)
    raise RuntimeError(f"failed to download {url}: {last_error}")


def _extract_int_tokens(text: str) -> list[int]:
    return [int(tok) for tok in re.findall(r"\d+", text)]


def parse_uncharacterized(path: Path) -> set[int]:
    """Parse the QM9 ``uncharacterized.txt`` file into a set of molecule ids.

    The file is a whitespace/line table whose data rows end in a molecule id
    (e.g. ``gdb 359``); header rows without digits are ignored.
    """
    ids: set[int] = set()
    path = Path(path)
    if not path.exists():
        return ids
    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            numbers = _extract_int_tokens(stripped)
            if numbers:
                ids.add(numbers[-1])
    return ids


def filter_uncharacterized(
    molecule_ids: Iterable[int], uncharacterized: set[int]
) -> tuple[list[int], list[int]]:
    """Split ids into ``(kept, dropped)`` given the uncharacterized set."""
    kept: list[int] = []
    dropped: list[int] = []
    for molecule_id in molecule_ids:
        if molecule_id in uncharacterized:
            dropped.append(molecule_id)
        else:
            kept.append(molecule_id)
    return kept, dropped


# ---------------------------------------------------------------------------
# Chemistry helpers
# ---------------------------------------------------------------------------


def murcko_scaffold(mol, *, generic: bool = False) -> str:
    try:
        smiles = MurckoScaffold.MurckoScaffoldSmiles(
            mol=mol, includeChirality=False
        )
    except Exception:  # noqa: BLE001 - odd inputs yield no scaffold
        return ""
    if generic and smiles:
        try:
            scaffold_mol = Chem.MolFromSmiles(smiles)
            if scaffold_mol is not None:
                smiles = Chem.MolToSmiles(
                    MurckoScaffold.MakeScaffoldGeneric(scaffold_mol)
                )
        except Exception:  # noqa: BLE001 - fall back to the non-generic scaffold
            pass
    return smiles


def canonical_dfs_bond_spans(mol) -> list[int]:
    """Return DFS bond spans under a deterministic canonical-traversal order.

    Atoms are ordered by ``Chem.CanonicalRankAtoms``; a depth-first traversal
    visits the lowest-ranked start atom and always expands the lowest-ranked
    neighbour first.  For every bond the span is the absolute difference of the
    discovery indices of its endpoints.
    """
    n_atoms = mol.GetNumAtoms()
    if n_atoms == 0:
        return []
    ranks = list(Chem.CanonicalRankAtoms(mol, breakTies=True))
    order: dict[int, int] = {}
    visited = [False] * n_atoms
    for start in sorted(range(n_atoms), key=lambda idx: ranks[idx]):
        if visited[start]:
            continue
        stack = [start]
        while stack:
            atom = stack.pop()
            if visited[atom]:
                continue
            visited[atom] = True
            order[atom] = len(order)
            neighbours = [
                nb.GetIdx()
                for nb in mol.GetAtomWithIdx(atom).GetNeighbors()
                if not visited[nb.GetIdx()]
            ]
            neighbours.sort(key=lambda idx: ranks[idx], reverse=True)
            stack.extend(neighbours)
    spans: list[int] = []
    for bond in mol.GetBonds():
        begin = bond.GetBeginAtomIdx()
        end = bond.GetEndAtomIdx()
        if begin in order and end in order:
            spans.append(abs(order[begin] - order[end]))
    return spans


def is_bridged_or_spiro(mol) -> bool:
    rings = [set(ring) for ring in mol.GetRingInfo().AtomRings()]
    for first in range(len(rings)):
        for second in range(first + 1, len(rings)):
            shared = rings[first] & rings[second]
            if len(shared) == 1:  # spiro atom
                return True
            if len(shared) == 2:  # fused (bonded) vs bridged (bare bridgeheads)
                left, right = tuple(shared)
                if mol.GetBondBetweenAtoms(left, right) is None:
                    return True
            elif len(shared) >= 3:
                return True
    return False


def structural_tags(mol) -> dict:
    ring_info = mol.GetRingInfo()
    rings = [tuple(ring) for ring in ring_info.AtomRings()]
    max_ring_size = max((len(ring) for ring in rings), default=0)
    spans = canonical_dfs_bond_spans(mol)
    return {
        "n_heavy_atoms": int(mol.GetNumHeavyAtoms()),
        "n_rings": len(rings),
        "max_ring_size": int(max_ring_size),
        "is_macrocycle": bool(max_ring_size >= MACROCYCLE_RING_SIZE),
        "is_bridged_or_spiro": bool(is_bridged_or_spiro(mol)),
        "canon_dfs_max_bond_span": int(max(spans)) if spans else 0,
        "canon_dfs_avg_bond_span": float(np.mean(spans)) if spans else 0.0,
    }


def canonicalize_mol_with_coords(mol) -> tuple[object, np.ndarray | None, str, list[int]]:
    """Canonicalise atom order and reorder any attached 3D coordinates to match.

    Returns ``(canonical_mol, heavy_coords, canonical_smiles, atomic_numbers)``.
    ``heavy_coords[k]`` corresponds to atom ``k`` of ``canonical_mol`` (heavy
    atoms only).  Coordinates are ``None`` when the input has no conformer.
    """
    positions = None
    if mol.GetNumConformers() > 0:
        positions = np.asarray(mol.GetConformer().GetPositions(), dtype=np.float64)
    heavy_indices = [atom.GetIdx() for atom in mol.GetAtoms() if atom.GetAtomicNum() > 1]
    try:
        no_h = Chem.RemoveHs(Chem.Mol(mol))
    except Exception:  # noqa: BLE001 - fall back to the input graph
        no_h = Chem.Mol(mol)
    n_atoms = no_h.GetNumAtoms()
    ranks = list(Chem.CanonicalRankAtoms(no_h, breakTies=True))
    order = sorted(range(n_atoms), key=lambda idx: ranks[idx])
    canonical = Chem.RenumberAtoms(no_h, order)
    coords = None
    if positions is not None and len(heavy_indices) == n_atoms:
        heavy_positions = positions[heavy_indices]
        coords = np.asarray(heavy_positions[order], dtype=np.float64)
    atomic_numbers = [atom.GetAtomicNum() for atom in canonical.GetAtoms()]
    smiles = Chem.MolToSmiles(canonical, isomericSmiles=True, canonical=True)
    return canonical, coords, smiles, atomic_numbers


def _verify_alignment(
    molecule_id: int,
    atomic_numbers: Sequence[int],
    coords: np.ndarray | None,
    reference_smiles: str | None,
) -> None:
    n_atoms = len(atomic_numbers)
    if coords is not None and coords.shape != (n_atoms, 3):
        raise RuntimeError(
            f"coordinate/atom misalignment for molecule {molecule_id}: "
            f"coords {coords.shape} vs {n_atoms} heavy atoms"
        )
    if not reference_smiles:
        return
    reference = Chem.MolFromSmiles(reference_smiles)
    if reference is None:
        return
    reference_numbers = [atom.GetAtomicNum() for atom in reference.GetAtoms()]
    if reference.GetNumAtoms() != n_atoms:
        raise RuntimeError(
            f"atom-count mismatch for molecule {molecule_id}: SDF={n_atoms} "
            f"CSV SMILES={reference.GetNumAtoms()}"
        )
    if sorted(reference_numbers) != sorted(atomic_numbers):
        raise RuntimeError(
            f"atomic-number mismatch for molecule {molecule_id}: SDF={atomic_numbers} "
            f"CSV SMILES={reference_numbers}"
        )


# ---------------------------------------------------------------------------
# 3D embedding / conformers
# ---------------------------------------------------------------------------

_EMBED_CACHE: dict[tuple[str, int], np.ndarray] = {}


def _embed_heavy_coords(mol, seed: int) -> np.ndarray:
    key = (Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True), int(seed))
    if key in _EMBED_CACHE:
        return _EMBED_CACHE[key].copy()
    n_heavy = mol.GetNumAtoms()
    with_h = Chem.AddHs(Chem.Mol(mol))
    params = AllChem.ETKDGv3()
    params.randomSeed = int(seed)
    params.numThreads = 1
    conformer_id = AllChem.EmbedMolecule(with_h, params)
    if conformer_id < 0:
        params.useRandomCoords = True
        conformer_id = AllChem.EmbedMolecule(with_h, params)
    if conformer_id < 0:
        AllChem.Compute2DCoords(with_h)
    try:
        if AllChem.MMFFHasAllMoleculeParams(with_h):
            AllChem.MMFFOptimizeMolecule(with_h, maxIters=200)
        elif AllChem.UFFHasAllMoleculeParams(with_h):
            AllChem.UFFOptimizeMolecule(with_h, maxIters=200)
    except Exception:  # noqa: BLE001 - unoptimised coordinates are still valid
        pass
    positions = np.asarray(with_h.GetConformer().GetPositions(), dtype=np.float64)
    coords = np.round(positions[:n_heavy], 6)
    _EMBED_CACHE[key] = coords
    return coords.copy()


def generate_conformer_ensemble(
    mol, n_confs: int = 10, seed: int = DEFAULT_SEED
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """ETKDGv3 + MMFF94s multi-conformer Boltzmann ensemble (deterministic)."""
    with_h = Chem.AddHs(Chem.Mol(mol))
    params = AllChem.ETKDGv3()
    params.randomSeed = int(seed)
    params.numThreads = 1
    conformer_ids = list(AllChem.EmbedMultipleConfs(with_h, numConfs=n_confs, params=params))
    if not conformer_ids:
        params.useRandomCoords = True
        conformer_ids = list(
            AllChem.EmbedMultipleConfs(with_h, numConfs=n_confs, params=params)
        )
    if not conformer_ids:
        return None
    energies = [0.0] * len(conformer_ids)
    try:
        if AllChem.MMFFHasAllMoleculeParams(with_h):
            results = AllChem.MMFFOptimizeMoleculeConfs(with_h, maxIters=200, numThreads=1)
            energies = [energy for _converged, energy in results]
        elif AllChem.UFFHasAllMoleculeParams(with_h):
            results = AllChem.UFFOptimizeMoleculeConfs(with_h, maxIters=200, numThreads=1)
            energies = [energy for _converged, energy in results]
    except Exception:  # noqa: BLE001 - fall back to unoptimised energies
        pass
    energy_array = np.asarray(energies, dtype=np.float64)
    energy_min = float(np.min(energy_array))
    kt = BOLTZMANN_KCAL_PER_MOL_K * TEMPERATURE_K
    weights = np.exp(-(energy_array - energy_min) / kt)
    total = float(np.sum(weights))
    weights = weights / total if total > 0 else np.full_like(weights, 1.0 / len(weights))
    coords = np.asarray(
        [with_h.GetConformer(cid).GetPositions() for cid in conformer_ids],
        dtype=np.float64,
    )
    return coords, weights, energy_array


# ---------------------------------------------------------------------------
# Splitting
# ---------------------------------------------------------------------------


def _scaffold_group_key(record: dict) -> str:
    scaffold = record.get("scaffold", "")
    if scaffold:
        return "scaffold:" + scaffold
    return "acyclic:" + record["canonical_smiles"]


def _generic_group_key(record: dict, cluster_of: dict[int, int]) -> str:
    generic = record.get("generic_scaffold", "")
    if generic:
        return "generic:" + generic
    return "cluster:%04d" % cluster_of.get(int(record["mol_id"]), int(record["mol_id"]))


def _scaffold_connectivity_group_keys(records: Sequence[dict]) -> list[str]:
    """Union-find group keys over Bemis-Murcko scaffold + InChIKey connectivity.

    Records that share either a scaffold or a 14-character InChIKey connectivity
    block are forced into a single group.  This keeps stereoisomers and other
    connectivity-isomers of the same skeleton in the same train/val/test split
    instead of letting them leak across splits.
    """

    n_records = len(records)
    parent = list(range(n_records))

    def find(index: int) -> int:
        root = index
        while parent[root] != root:
            root = parent[root]
        while parent[index] != root:
            parent[index], index = root, parent[index]
        return root

    def union(first: int, second: int) -> None:
        root_first = find(first)
        root_second = find(second)
        if root_first != root_second:
            parent[root_second] = root_first

    seen_scaffold: dict[str, int] = {}
    seen_connectivity: dict[str, int] = {}
    for index, record in enumerate(records):
        scaffold_key = _scaffold_group_key(record)
        if scaffold_key in seen_scaffold:
            union(index, seen_scaffold[scaffold_key])
        else:
            seen_scaffold[scaffold_key] = index
        connectivity = _normalize_leakage_value(record.get("inchikey_connectivity", ""))
        if connectivity:
            if connectivity in seen_connectivity:
                union(index, seen_connectivity[connectivity])
            else:
                seen_connectivity[connectivity] = index

    members: dict[int, list[int]] = {}
    for index in range(n_records):
        members.setdefault(find(index), []).append(index)

    key_of_index = [""] * n_records
    for indices in members.values():
        representative = min(records[index]["canonical_smiles"] for index in indices)
        group_key = "group:" + representative
        for index in indices:
            key_of_index[index] = group_key
    return key_of_index


def _butina_cluster_map(records: Sequence[dict], config: DatasetConfig) -> dict[int, int]:
    if not records:
        return {}
    if hasattr(AllChem, "GetMorganGenerator"):
        generator = AllChem.GetMorganGenerator(
            radius=config.fp_radius, fpSize=config.fp_bits
        )
        fingerprints = [
            generator.GetFingerprint(Chem.MolFromSmiles(rec["canonical_smiles"]))
            for rec in records
        ]
    else:  # pragma: no cover - very old RDKit
        fingerprints = [
            AllChem.GetMorganFingerprintAsBitVect(
                Chem.MolFromSmiles(rec["canonical_smiles"]),
                config.fp_radius,
                nBits=config.fp_bits,
            )
            for rec in records
        ]
    if len(fingerprints) <= 1:
        return {int(rec["mol_id"]): 0 for rec in records}
    distances: list[float] = []
    for index in range(1, len(fingerprints)):
        similarities = DataStructs.BulkTanimotoSimilarity(
            fingerprints[index], fingerprints[:index]
        )
        distances.extend(1.0 - similarity for similarity in similarities)
    clusters = Butina.ClusterData(
        distances, len(fingerprints), config.butina_cutoff, isDistData=True
    )
    cluster_of: dict[int, int] = {}
    for cluster_id, cluster in enumerate(clusters):
        for position in cluster:
            cluster_of[int(records[int(position)]["mol_id"])] = cluster_id
    return cluster_of


def group_train_val_test(
    records: Sequence[dict],
    group_key_fn,
    fractions: tuple[float, float, float] = (0.8, 0.1, 0.1),
) -> tuple[list[int], dict[str, int]]:
    """Assign whole groups to train/val/test, targeting the split fractions."""
    n_records = len(records)
    groups: dict[str, list[int]] = {}
    for index, record in enumerate(records):
        groups.setdefault(group_key_fn(record), []).append(index)
    ordered = sorted(
        groups.items(),
        key=lambda item: (
            -len(item[1]),
            min(records[i]["canonical_smiles"] for i in item[1]),
            str(item[0]),
        ),
    )
    targets = [fraction * n_records for fraction in fractions]
    counts = [0, 0, 0]
    assignment = [0] * n_records
    owner: dict[str, int] = {}
    for key, indices in ordered:
        split = max(range(3), key=lambda s: (targets[s] - counts[s], -s))
        owner[key] = split
        counts[split] += len(indices)
        for index in indices:
            assignment[index] = split
    if n_records >= 3:
        for split in range(3):
            if counts[split] != 0:
                continue
            donors = [
                candidate
                for candidate in range(3)
                if sum(1 for value in owner.values() if value == candidate) > 1
            ]
            if not donors:
                continue
            donor = max(donors, key=lambda candidate: counts[candidate])
            movable = [(len(indices), key) for key, indices in ordered if owner[key] == donor]
            _size, key = min(movable)
            counts[donor] -= len(groups[key])
            counts[split] += len(groups[key])
            owner[key] = split
            for index in groups[key]:
                assignment[index] = split
    names = ("train", "val", "test")
    return assignment, {name: counts[i] for i, name in enumerate(names)}


def random_train_val_test(
    n_records: int,
    seed: int = DEFAULT_SEED,
    fractions: tuple[float, float, float] = (110 / 130, 10 / 130, 10 / 130),
    exact: tuple[int, int, int] | None = None,
) -> tuple[list[int], dict[str, int]]:
    indices = list(range(n_records))
    random.Random(seed).shuffle(indices)
    if exact is not None and n_records >= sum(exact):
        n_train, n_val, n_test = exact
    else:
        n_train = int(round(n_records * fractions[0]))
        n_val = int(round(n_records * fractions[1]))
        n_train = max(0, min(n_train, n_records))
        n_val = max(0, min(n_val, n_records - n_train))
        n_test = n_records - n_train - n_val
    assignment = [0] * n_records
    for position in indices[:n_train]:
        assignment[position] = 0
    for position in indices[n_train : n_train + n_val]:
        assignment[position] = 1
    for position in indices[n_train + n_val :]:
        assignment[position] = 2
    return assignment, {"train": n_train, "val": n_val, "test": n_test}


SPLIT_NAMES = ("train", "val", "test")


def _select(records: Sequence[dict], assignment: Sequence[int], split: int) -> list[dict]:
    selected = [record for record, value in zip(records, assignment) if value == split]
    return sorted(selected, key=lambda record: int(record["mol_id"]))


def _normalize_leakage_value(value: object) -> str:
    """Return a canonical non-empty identifier or ``""`` for missing values.

    Guards against ``NaN``/``None``/``NA`` being stringified to ``"nan"``/
    ``"None"`` and then colliding across splits (a false-positive leak).
    """

    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    text = str(value).strip()
    if text.lower() in {"", "nan", "none", "null", "<na>", "nat"}:
        return ""
    return text


def _resolve_relative(data_dir: Path, relative: str) -> Path:
    """Join a manifest-relative path, tolerating ``/`` or ``\\`` separators."""

    parts = [part for part in str(relative).replace("\\", "/").split("/") if part]
    return Path(data_dir).joinpath(*parts)


def split_leakage(
    splits: dict[str, Sequence[dict]],
    fields: Sequence[str] = ("canonical_smiles", "inchikey", "scaffold"),
) -> dict[str, int]:
    """Count pairwise overlaps across train/val/test for each identifier field."""
    result: dict[str, int] = {}
    for field in fields:
        value_sets = {}
        for name in SPLIT_NAMES:
            values = {
                _normalize_leakage_value(record.get(field, ""))
                for record in splits.get(name, [])
            }
            values.discard("")
            value_sets[name] = values
        for first_index, first in enumerate(SPLIT_NAMES):
            for second in SPLIT_NAMES[first_index + 1 :]:
                result[f"{field}:{first}|{second}"] = len(
                    value_sets[first] & value_sets[second]
                )
    return result


def assert_zero_leakage(
    splits: dict[str, Sequence[dict]],
    fields: Sequence[str] = ("canonical_smiles", "inchikey", "scaffold"),
    label: str = "dataset",
) -> dict[str, int]:
    overlaps = split_leakage(splits, fields)
    offenders = {key: value for key, value in overlaps.items() if value}
    if offenders:
        raise RuntimeError(f"LEAKAGE DETECTED in {label}: {offenders}")
    return overlaps


# ---------------------------------------------------------------------------
# QM9 CSV / SDF loading
# ---------------------------------------------------------------------------


def load_qm9_csv(path: Path) -> tuple[dict[int, dict], dict[int, str], dict]:
    """Load the QM9 target table, returning ``(targets_by_id, smiles_by_id, meta)``."""
    frame = pd.read_csv(path)
    lower_columns = {str(column).strip().lower(): column for column in frame.columns}

    index_column = None
    for candidate in ("index", "molecule name", "molecule", "mol_id", "id", "name"):
        if candidate in lower_columns:
            index_column = lower_columns[candidate]
            break
    if index_column is None:
        first = frame.columns[0]
        if str(first).lower().startswith("unnamed") or frame[first].dtype == object:
            index_column = first

    target_columns: dict[str, object] = {}
    for target, aliases in TARGET_ALIASES.items():
        for alias in aliases:
            if alias in lower_columns:
                target_columns[target] = lower_columns[alias]
                break
    missing = [target for target in QM9_TARGET_COLUMNS if target not in target_columns]
    if missing:
        raise ValueError(f"QM9 CSV missing target columns: {missing}")

    smiles_column = None
    for alias in ("smiles", "smiles_gdb9", "canonical_smiles", "smi"):
        if alias in lower_columns:
            smiles_column = lower_columns[alias]
            break

    targets_by_id: dict[int, dict] = {}
    smiles_by_id: dict[int, str] = {}
    for position, (_, row) in enumerate(frame.iterrows()):
        if index_column is not None:
            molecule_id = _extract_int(row[index_column])
        else:
            molecule_id = position + 1
        if molecule_id is None:
            molecule_id = position + 1
        if molecule_id in targets_by_id:
            continue
        raw = {
            target: _to_float(row[column]) for target, column in target_columns.items()
        }
        # Raw gdb9.sdf.csv stores homo/lumo/gap in Hartree, whereas the canonical
        # ``homo``/``lumo``/``gap`` targets are declared in eV (see TARGET_UNITS
        # and ``_synthetic_targets``).  Preserve the raw values in the ``*_ha``
        # columns and convert the eV columns so offline and real QM9 agree.
        for orbital in ("homo", "lumo", "gap"):
            if orbital in raw:
                hartree = raw[orbital]
                raw[f"{orbital}_ha"] = hartree
                raw[orbital] = ha_to_ev(hartree)
        targets_by_id[molecule_id] = raw
        if smiles_column is not None:
            smiles = str(row[smiles_column]).strip()
            if smiles and smiles.lower() != "nan":
                smiles_by_id[molecule_id] = smiles
    meta = {
        "index_column": None if index_column is None else str(index_column),
        "smiles_column": None if smiles_column is None else str(smiles_column),
        "target_columns": {target: str(column) for target, column in target_columns.items()},
        "rows": int(len(targets_by_id)),
    }
    return targets_by_id, smiles_by_id, meta


def _ensure_qm9_raw(config: DatasetConfig) -> tuple[Path, Path, Path]:
    raw = config.raw_dir
    raw.mkdir(parents=True, exist_ok=True)
    sdf_path = raw / "gdb9.sdf"
    csv_path = raw / "gdb9.sdf.csv"
    uncharacterized_path = raw / "uncharacterized.txt"
    if not sdf_path.exists() or not csv_path.exists():
        archive = download_file(
            QM9_URL,
            raw / "gdb9.tar.gz",
            max_retries=config.max_retries,
            timeout=config.network_timeout,
        )
        with tarfile.open(archive, "r:gz") as tar:
            members = {Path(member.name).name: member for member in tar.getmembers()}
            for name in ("gdb9.sdf", "gdb9.sdf.csv"):
                if name not in members:
                    raise RuntimeError(f"{name} not found inside {archive}")
                handle = tar.extractfile(members[name])
                if handle is None:
                    raise RuntimeError(f"could not extract {name} from {archive}")
                payload = handle.read()
                part = (raw / name).with_name(name + ".part")
                part.write_bytes(payload)
                part.replace(raw / name)
    if not uncharacterized_path.exists():
        download_file(
            QM9_UNCHARACTERIZED_URL,
            uncharacterized_path,
            max_retries=config.max_retries,
            timeout=config.network_timeout,
        )
    return sdf_path, csv_path, uncharacterized_path


def _synthetic_targets(molecule_id: int, seed: int) -> dict:
    """Deterministic, realistic, non-zero QM9-style targets for offline builds."""
    rng = random.Random(int(seed) * 100003 + int(molecule_id))
    homo_ha = round(rng.uniform(-0.40, -0.08), 6)
    gap_ha = round(rng.uniform(0.08, 0.35), 6)
    lumo_ha = round(homo_ha + gap_ha, 6)
    u0 = round(rng.uniform(-520.0, -320.0), 6)
    u298 = round(u0 + rng.uniform(0.004, 0.020), 6)
    h298 = round(u298 + rng.uniform(0.002, 0.015), 6)
    g298 = round(h298 - rng.uniform(0.020, 0.080), 6)
    return {
        "mu": round(rng.uniform(0.3, 5.0), 4),
        "alpha": round(rng.uniform(25.0, 150.0), 4),
        "homo": ha_to_ev(homo_ha),
        "lumo": ha_to_ev(lumo_ha),
        "gap": ha_to_ev(gap_ha),
        "r2": round(rng.uniform(30.0, 180.0), 4),
        "u0": u0,
        "u298": u298,
        "h298": h298,
        "g298": g298,
        "cv": round(rng.uniform(10.0, 60.0), 4),
        "zpve": round(rng.uniform(0.05, 0.25), 6),
        "homo_ha": homo_ha,
        "lumo_ha": lumo_ha,
        "gap_ha": gap_ha,
    }


def _record_from_molecule(
    molecule_id: int,
    name: str,
    source: str,
    canonical_mol,
    coords: np.ndarray | None,
    canonical_smiles: str,
    atomic_numbers: Sequence[int],
    targets: dict,
    reference_smiles: str | None = None,
    is_synthetic_targets: bool = False,
) -> dict:
    _verify_alignment(molecule_id, atomic_numbers, coords, reference_smiles)
    inchikey = safe_inchikey(canonical_mol)
    connectivity = inchikey.split("-")[0] if inchikey else ""
    record = {
        "mol_id": int(molecule_id),
        "name": str(name),
        "source": str(source),
        "smiles": str(reference_smiles or canonical_smiles),
        "canonical_smiles": canonical_smiles,
        "inchikey": inchikey,
        "inchikey_connectivity": connectivity,
        "formula": rdMolDescriptors.CalcMolFormula(canonical_mol),
        "n_heavy_atoms": int(canonical_mol.GetNumAtoms()),
        "scaffold": murcko_scaffold(canonical_mol, generic=False),
        "generic_scaffold": murcko_scaffold(canonical_mol, generic=True),
        "atomic_numbers": ",".join(str(number) for number in atomic_numbers),
        "coords": coords,
        "is_synthetic_targets": bool(is_synthetic_targets),
    }
    for target in QM9_TARGET_COLUMNS + ["homo_ha", "lumo_ha", "gap_ha"]:
        record[target] = float(targets.get(target, float("nan")))
    return record


def _deduplicate_qm9(records: Sequence[dict]) -> tuple[list[dict], int]:
    """Deduplicate by canonical SMILES *or* full InChIKey, never connectivity.

    A record is dropped when **either** its canonical SMILES **or** its full
    InChIKey has already been seen.  Keying on canonical SMILES removes exact
    structural repeats, while keying on the *full* InChIKey (normalised via
    :func:`_normalize_leakage_value` so missing values never collide) also
    removes tautomer/resonance forms that canonicalise to different SMILES but
    share the same complete InChIKey.

    Crucially, we deliberately do **not** deduplicate on the 14-character
    InChIKey connectivity block: distinct stereoisomers share that prefix but
    differ in the second block of the full InChIKey and in their isomeric
    canonical SMILES, so they must be preserved (and later kept in the same
    split by :func:`_scaffold_connectivity_group_keys`).
    """

    seen_smiles: set[str] = set()
    seen_inchikey: set[str] = set()
    unique: list[dict] = []
    duplicates = 0
    for record in sorted(records, key=lambda item: int(item["mol_id"])):
        smiles = record["canonical_smiles"]
        inchikey = _normalize_leakage_value(record.get("inchikey", ""))
        if smiles in seen_smiles or (inchikey and inchikey in seen_inchikey):
            duplicates += 1
            continue
        seen_smiles.add(smiles)
        if inchikey:
            seen_inchikey.add(inchikey)
        unique.append(record)
    return unique, duplicates


def build_offline_qm9_records(config: DatasetConfig) -> tuple[list[dict], dict]:
    records: list[dict] = []
    invalid = 0
    for position, (smiles, source) in enumerate(offline_corpus(), start=1):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            invalid += 1
            continue
        canonical_mol, _unused, canonical_smiles, atomic_numbers = (
            canonicalize_mol_with_coords(mol)
        )
        coords = _embed_heavy_coords(canonical_mol, config.seed)
        targets = _synthetic_targets(position, config.seed)
        record = _record_from_molecule(
            position,
            f"offline_{position:04d}",
            source,
            canonical_mol,
            coords,
            canonical_smiles,
            atomic_numbers,
            targets,
            reference_smiles=smiles,
            is_synthetic_targets=True,
        )
        records.append(record)
    unique, duplicates = _deduplicate_qm9(records)
    stats = {
        "mode": "offline",
        "raw_parsed": len(records),
        "invalid": invalid,
        "dropped_uncharacterized": 0,
        "uncharacterized_total": 0,
        "duplicates_removed": duplicates,
        "final": len(unique),
        "c7h10o2_raw": sum(1 for record in records if record["formula"] == "C7H10O2"),
        "c7h10o2_sanitized": sum(
            1 for record in unique if record["formula"] == "C7H10O2"
        ),
    }
    return unique, stats


def load_qm9_records(config: DatasetConfig) -> tuple[list[dict], dict]:
    if config.offline:
        return build_offline_qm9_records(config)

    sdf_path, csv_path, uncharacterized_path = _ensure_qm9_raw(config)
    targets_by_id, smiles_by_id, csv_meta = load_qm9_csv(csv_path)
    uncharacterized = parse_uncharacterized(uncharacterized_path)

    supplier = Chem.SDMolSupplier(str(sdf_path), removeHs=False)
    records: list[dict] = []
    stats = {
        "mode": "online",
        "raw_parsed": 0,
        "invalid": 0,
        "dropped_uncharacterized": 0,
        "uncharacterized_total": len(uncharacterized),
        "duplicates_removed": 0,
        "final": 0,
        "c7h10o2_raw": 0,
        "c7h10o2_sanitized": 0,
        "missing_targets": 0,
        "missing_conformer": 0,
        "connectivity_mismatch": 0,
        "csv": csv_meta,
    }
    seen_ids: list[int] = []
    for position, mol in enumerate(supplier):
        if mol is None:
            stats["invalid"] += 1
            continue
        stats["raw_parsed"] += 1
        if mol.HasProp("_Name"):
            name = mol.GetProp("_Name")
        else:
            name = str(position + 1)
        molecule_id = _extract_int(name)
        if molecule_id is None:
            molecule_id = position + 1
        seen_ids.append(molecule_id)
        if molecule_id in uncharacterized:
            stats["dropped_uncharacterized"] += 1
            continue
        targets = targets_by_id.get(molecule_id)
        if targets is None:
            stats["missing_targets"] += 1
            continue
        reference_smiles = smiles_by_id.get(molecule_id)
        try:
            canonical_mol, coords, canonical_smiles, atomic_numbers = (
                canonicalize_mol_with_coords(mol)
            )
        except Exception:  # noqa: BLE001 - skip unparseable/odd entries
            stats["invalid"] += 1
            continue
        if coords is None:
            stats["missing_conformer"] += 1
            continue
        formula = rdMolDescriptors.CalcMolFormula(canonical_mol)
        if formula == "C7H10O2":
            stats["c7h10o2_raw"] += 1
        if reference_smiles:
            reference = Chem.MolFromSmiles(reference_smiles)
            if reference is not None and Chem.MolToSmiles(
                reference, isomericSmiles=False
            ) != Chem.MolToSmiles(canonical_mol, isomericSmiles=False):
                stats["connectivity_mismatch"] += 1
        record = _record_from_molecule(
            molecule_id,
            name,
            f"qm9:{sdf_path.name}",
            canonical_mol,
            coords,
            canonical_smiles,
            atomic_numbers,
            targets,
            reference_smiles=reference_smiles,
        )
        records.append(record)

    if seen_ids and targets_by_id:
        overlap = len(set(seen_ids) & set(targets_by_id))
        if overlap == 0:
            raise RuntimeError(
                "QM9 SDF names did not join to any CSV index; refusing to risk "
                "silently misaligning targets."
            )

    unique, duplicates = _deduplicate_qm9(records)
    stats["duplicates_removed"] = duplicates
    stats["final"] = len(unique)
    stats["c7h10o2_sanitized"] = sum(
        1 for record in unique if record["formula"] == "C7H10O2"
    )
    return unique, stats


# ---------------------------------------------------------------------------
# ZINC250k
# ---------------------------------------------------------------------------


def _zinc_record(molecule_id: int, smiles: str, source: str, canonical_mol, canonical_smiles: str) -> dict:
    tags = structural_tags(canonical_mol)
    record = {
        "mol_id": int(molecule_id),
        "smiles": smiles,
        "canonical_smiles": canonical_smiles,
        "inchikey": safe_inchikey(canonical_mol),
        "formula": rdMolDescriptors.CalcMolFormula(canonical_mol),
        "scaffold": murcko_scaffold(canonical_mol, generic=False),
        "generic_scaffold": murcko_scaffold(canonical_mol, generic=True),
        "source": source,
        "coords": None,
    }
    record.update(tags)
    return record


def _finalize_zinc(records: Sequence[dict]) -> tuple[list[dict], dict]:
    seen_smiles: set[str] = set()
    seen_inchikey: set[str] = set()
    seen_connectivity: set[str] = set()
    unique: list[dict] = []
    duplicates = 0
    for record in sorted(records, key=lambda item: item["canonical_smiles"]):
        smiles = record["canonical_smiles"]
        inchikey = record["inchikey"]
        connectivity = inchikey.split("-")[0] if inchikey else ""
        if (
            smiles in seen_smiles
            or (inchikey and inchikey in seen_inchikey)
            or (connectivity and connectivity in seen_connectivity)
        ):
            duplicates += 1
            continue
        seen_smiles.add(smiles)
        if inchikey:
            seen_inchikey.add(inchikey)
        if connectivity:
            seen_connectivity.add(connectivity)
        unique.append(record)
    for new_id, record in enumerate(unique, start=1):
        record["mol_id"] = new_id
    stats = {"raw_parsed": len(records), "duplicates_removed": duplicates, "final": len(unique)}
    return unique, stats


def load_zinc_records(config: DatasetConfig, qm9_records: Sequence[dict]) -> tuple[list[dict], dict]:
    if config.offline:
        candidates = [(record["canonical_smiles"], record["source"]) for record in qm9_records]
        raw_records = qm9_records
        stats_extra = {"mode": "offline"}
    else:
        raw = config.raw_dir
        raw.mkdir(parents=True, exist_ok=True)
        csv_path = download_file(
            ZINC250K_URL,
            raw / "zinc250k.csv",
            max_retries=config.max_retries,
            timeout=config.network_timeout,
        )
        frame = pd.read_csv(csv_path)
        lower_columns = {str(column).strip().lower(): column for column in frame.columns}
        smiles_column = None
        for alias in ("smiles", "canonical_smiles", "smi"):
            if alias in lower_columns:
                smiles_column = lower_columns[alias]
                break
        if smiles_column is None:
            smiles_column = frame.columns[0]
        candidates = [
            (str(value).strip(), "zinc250k") for value in frame[smiles_column].tolist()
        ]
        raw_records = []
        stats_extra = {"mode": "online"}

    raw_parsed: list[dict] = []
    invalid = 0
    for smiles, source in candidates:
        if not smiles or smiles.lower() == "nan":
            invalid += 1
            continue
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            invalid += 1
            continue
        canonical_mol, _unused, canonical_smiles, _numbers = canonicalize_mol_with_coords(mol)
        raw_parsed.append(
            _zinc_record(0, smiles, source, canonical_mol, canonical_smiles)
        )
    unique, stats = _finalize_zinc(raw_parsed)
    stats.update(stats_extra)
    stats["invalid"] = invalid
    stats["raw_parsed"] = len(raw_parsed)
    return unique, stats


# ---------------------------------------------------------------------------
# Writers
# ---------------------------------------------------------------------------


def _records_to_frame(records: Sequence[dict], columns: Sequence[str]) -> pd.DataFrame:
    rows = [{column: record.get(column) for column in columns} for record in records]
    frame = pd.DataFrame(rows, columns=list(columns))
    if "mol_id" in frame.columns and not frame.empty:
        frame = frame.sort_values("mol_id").reset_index(drop=True)
    return frame


def write_parquet(records: Sequence[dict], path: Path, columns: Sequence[str]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = _records_to_frame(records, columns)
    frame.to_parquet(path, index=False)
    return path


def _maybe_smoke(records: Sequence[dict], config: DatasetConfig) -> list[dict]:
    if config.smoke and len(records) > config.smoke_limit:
        return list(records[: config.smoke_limit])
    return list(records)


def _write_qm9_outputs(
    config: DatasetConfig, records: Sequence[dict], stats: dict, produced: list[Path]
) -> dict:
    qm9_dir = config.processed_dir / "qm9"
    qm9_dir.mkdir(parents=True, exist_ok=True)
    records = _maybe_smoke(records, config)

    coords_arrays = {
        str(int(record["mol_id"])): np.asarray(record["coords"], dtype=np.float64)
        for record in records
        if record.get("coords") is not None
    }
    coords_path = qm9_dir / "coords_3d.npz"
    _write_npz_deterministic(coords_path, coords_arrays)
    produced.append(coords_path)

    scaffold_keys = _scaffold_connectivity_group_keys(records)
    scaffold_key_by_id = {
        id(record): scaffold_keys[index] for index, record in enumerate(records)
    }
    scaffold_assignment, scaffold_counts = group_train_val_test(
        records, lambda record: scaffold_key_by_id[id(record)]
    )
    standard_assignment, standard_counts = random_train_val_test(
        len(records),
        seed=config.seed,
        exact=(110000, 10000, 10000),
    )

    splits_meta: dict[str, dict] = {}
    for split_name, split_index in (("train", 0), ("val", 1), ("test", 2)):
        selected = _select(records, scaffold_assignment, split_index)
        if split_name == "test":
            path = config.locked_dir / "qm9_scaffold_test_locked.parquet"
        else:
            path = qm9_dir / f"{split_name}.parquet"
        write_parquet(selected, path, QM9_PARQUET_COLUMNS)
        produced.append(path)
    splits_meta["scaffold"] = {
        "counts": scaffold_counts,
        "files": {
            "train": "processed/qm9/train.parquet",
            "val": "processed/qm9/val.parquet",
            "test": "locked_test/qm9_scaffold_test_locked.parquet",
        },
        "scaffold_field": "scaffold",
        "leakage_fields": [
            "canonical_smiles",
            "inchikey",
            "inchikey_connectivity",
            "scaffold",
        ],
    }

    for split_name, split_index in (("train", 0), ("val", 1), ("test", 2)):
        selected = _select(records, standard_assignment, split_index)
        if split_name == "test":
            path = config.locked_dir / "qm9_standard_test_locked.parquet"
        else:
            path = qm9_dir / f"{split_name}_standard.parquet"
        write_parquet(selected, path, QM9_PARQUET_COLUMNS)
        produced.append(path)
    splits_meta["standard"] = {
        "counts": standard_counts,
        "files": {
            "train": "processed/qm9/train_standard.parquet",
            "val": "processed/qm9/val_standard.parquet",
            "test": "locked_test/qm9_standard_test_locked.parquet",
        },
        "scaffold_field": "scaffold",
        "leakage_fields": ["canonical_smiles", "inchikey"],
    }

    return {
        "splits": splits_meta,
        "counts": stats,
        "target_columns": QM9_TARGET_COLUMNS,
        "target_groups": {
            "intensive_3d_electronic": INTENSIVE_3D_ELECTRONIC,
            "extensive_local_additive": EXTENSIVE_LOCAL_ADDITIVE,
        },
        "units": TARGET_UNITS,
        "hartree_to_ev": HARTREE_TO_EV,
        "coords_file": "processed/qm9/coords_3d.npz",
        "is_synthetic_targets": bool(config.offline),
    }


def assert_formula(records: Sequence[dict], expected: str) -> None:
    offenders = [record["mol_id"] for record in records if record.get("formula") != expected]
    if offenders:
        raise RuntimeError(
            f"formula mismatch (expected {expected}) for molecules: {offenders[:10]}"
        )


def _write_c7h10o2_outputs(
    config: DatasetConfig, records: Sequence[dict], stats: dict, produced: list[Path]
) -> dict:
    subset = [record for record in records if record.get("formula") == "C7H10O2"]
    subset = _maybe_smoke(subset, config)
    assert_formula(subset, "C7H10O2")

    directory = config.processed_dir / "qm9_c7h10o2"
    directory.mkdir(parents=True, exist_ok=True)
    coords_arrays = {
        str(int(record["mol_id"])): np.asarray(record["coords"], dtype=np.float64)
        for record in subset
        if record.get("coords") is not None
    }
    coords_path = directory / "coords_3d.npz"
    _write_npz_deterministic(coords_path, coords_arrays)
    produced.append(coords_path)

    cluster_of = _butina_cluster_map(subset, config)
    assignment, counts = group_train_val_test(
        subset, lambda record: _generic_group_key(record, cluster_of)
    )
    for split_name, split_index in (("train", 0), ("val", 1), ("test", 2)):
        selected = _select(subset, assignment, split_index)
        if split_name == "test":
            path = config.locked_dir / "qm9_c7h10o2_test_locked.parquet"
        else:
            path = directory / f"{split_name}.parquet"
        write_parquet(selected, path, QM9_PARQUET_COLUMNS)
        produced.append(path)

    return {
        "splits": {
            "scaffold": {
                "counts": counts,
                "files": {
                    "train": "processed/qm9_c7h10o2/train.parquet",
                    "val": "processed/qm9_c7h10o2/val.parquet",
                    "test": "locked_test/qm9_c7h10o2_test_locked.parquet",
                },
                "scaffold_field": "generic_scaffold",
                "leakage_fields": [
                    "canonical_smiles",
                    "inchikey",
                    "generic_scaffold",
                ],
            }
        },
        "counts": {
            "raw": int(stats.get("c7h10o2_raw", len(subset))),
            "sanitized": int(stats.get("c7h10o2_sanitized", len(subset))),
            "used": len(subset),
        },
        "formula_expected": "C7H10O2",
        "coords_file": "processed/qm9_c7h10o2/coords_3d.npz",
        "is_synthetic_targets": bool(config.offline),
    }


def _top_decile_threshold(values: Sequence[float]) -> float:
    if not values:
        return math.inf
    return float(np.quantile(np.asarray(values, dtype=np.float64), 0.9))


def _write_zinc_outputs(
    config: DatasetConfig, records: Sequence[dict], stats: dict, produced: list[Path]
) -> dict:
    directory = config.processed_dir / "zinc250k"
    directory.mkdir(parents=True, exist_ok=True)

    assignment, counts = group_train_val_test(records, _scaffold_group_key)
    for record, split_value in zip(records, assignment):
        record["split"] = SPLIT_NAMES[split_value]
    for split_name, split_index in (("train", 0), ("val", 1), ("test", 2)):
        selected = _select(records, assignment, split_index)
        if split_name == "test":
            path = config.locked_dir / "zinc250k_test_locked.parquet"
        else:
            path = directory / f"{split_name}.parquet"
        write_parquet(selected, path, ZINC_PARQUET_COLUMNS)
        produced.append(path)

    return {
        "splits": {
            "scaffold": {
                "counts": counts,
                "files": {
                    "train": "processed/zinc250k/train.parquet",
                    "val": "processed/zinc250k/val.parquet",
                    "test": "locked_test/zinc250k_test_locked.parquet",
                },
                "scaffold_field": "scaffold",
                "leakage_fields": ["canonical_smiles", "inchikey", "scaffold"],
            }
        },
        "counts": stats,
        "structural_tags": [
            "n_heavy_atoms",
            "n_rings",
            "max_ring_size",
            "is_macrocycle",
            "is_bridged_or_spiro",
            "canon_dfs_max_bond_span",
            "canon_dfs_avg_bond_span",
        ],
    }


def _write_macrocycle_outputs(
    config: DatasetConfig, zinc_records: Sequence[dict], produced: list[Path]
) -> dict:
    directory = config.processed_dir / "macrocycles"
    directory.mkdir(parents=True, exist_ok=True)

    spans = [record["canon_dfs_max_bond_span"] for record in zinc_records]
    threshold = _top_decile_threshold(spans)
    selected: list[dict] = []
    for record in zinc_records:
        reasons = []
        if record.get("is_macrocycle"):
            reasons.append("macrocycle")
        if record.get("is_bridged_or_spiro"):
            reasons.append("bridged_or_spiro")
        if record.get("canon_dfs_max_bond_span", 0) >= threshold and threshold != math.inf:
            reasons.append("top_decile_dfs_span")
        if not reasons:
            continue
        copy = dict(record)
        copy["parent_split"] = record.get("split", "train")
        copy["selection_reason"] = ",".join(reasons)
        selected.append(copy)

    for split_name in SPLIT_NAMES:
        subset = sorted(
            [record for record in selected if record["parent_split"] == split_name],
            key=lambda record: int(record["mol_id"]),
        )
        if split_name == "test":
            path = config.locked_dir / "macrocycles_test_locked.parquet"
        else:
            path = directory / f"{split_name}.parquet"
        write_parquet(subset, path, MACRO_PARQUET_COLUMNS)
        produced.append(path)

    all_path = directory / "all.parquet"
    write_parquet(
        sorted(selected, key=lambda record: int(record["mol_id"])),
        all_path,
        MACRO_PARQUET_COLUMNS,
    )
    produced.append(all_path)

    counts = {
        name: sum(1 for record in selected if record["parent_split"] == name)
        for name in SPLIT_NAMES
    }
    return {
        "splits": {
            "parent": {
                "counts": counts,
                "files": {
                    "train": "processed/macrocycles/train.parquet",
                    "val": "processed/macrocycles/val.parquet",
                    "test": "locked_test/macrocycles_test_locked.parquet",
                },
                "scaffold_field": "scaffold",
                "leakage_fields": ["canonical_smiles", "inchikey", "scaffold"],
                "parent_split_field": "parent_split",
            }
        },
        "all_file": "processed/macrocycles/all.parquet",
        "counts": {
            **counts,
            "total": len(selected),
            "top_decile_span_threshold": None if threshold == math.inf else float(threshold),
        },
        "selection": ["macrocycle", "bridged_or_spiro", "top_decile_dfs_span"],
    }


def _conformer_count(config: DatasetConfig) -> int:
    if config.smoke or config.offline:
        return max(1, min(int(config.conformers), 4))
    return max(1, int(config.conformers))


def _write_conformers(
    config: DatasetConfig, records: Sequence[dict], path: Path, produced: list[Path]
) -> dict:
    existing = _load_npz(path)
    n_confs = _conformer_count(config)
    generated = 0
    failed = 0
    skipped = 0
    for record in records:
        key = f"{int(record['mol_id'])}__coords"
        if key in existing:
            skipped += 1
            continue
        mol = Chem.MolFromSmiles(record["canonical_smiles"])
        if mol is None:
            failed += 1
            continue
        ensemble = generate_conformer_ensemble(mol, n_confs=n_confs, seed=config.seed)
        if ensemble is None:
            failed += 1
            continue
        coords, weights, energies = ensemble
        molecule_key = int(record["mol_id"])
        existing[f"{molecule_key}__coords"] = coords
        existing[f"{molecule_key}__weights"] = weights
        existing[f"{molecule_key}__energies"] = energies
        generated += 1
    _write_npz_deterministic(path, existing)
    produced.append(path)
    attempted = generated + failed
    return {
        "file": path.relative_to(config.data_dir).as_posix(),
        "conformers_per_molecule": n_confs,
        "generated": generated,
        "skipped_cached": skipped,
        "failed": failed,
        "failure_rate": (failed / attempted) if attempted else 0.0,
    }


# ---------------------------------------------------------------------------
# Autoresearch split hand-off (opt-in only)
# ---------------------------------------------------------------------------


def _maybe_write_autoresearch_splits(
    config: DatasetConfig, qm9_dir: Path, scaffold_assignment=None, records=None
) -> list[str]:
    """Optionally refresh ``autoresearch/splits`` -- only when explicitly asked."""
    if not config.overwrite_autoresearch_splits or records is None or scaffold_assignment is None:
        return []
    out_dir = Path(config.autoresearch_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    val = _select(records, scaffold_assignment, 1)
    target = out_dir / "qm9_scaffold_val.smi"
    target.write_text(
        "# molwarp QM9 Bemis-Murcko validation split (canonical isomeric SMILES)\n"
        + "\n".join(record["canonical_smiles"] for record in val)
        + "\n",
        encoding="utf-8",
    )
    return [str(target)]


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def _collect_sha(config: DatasetConfig, produced: Sequence[Path]) -> dict[str, str]:
    result: dict[str, str] = {}
    for path in produced:
        path = Path(path)
        try:
            relative = path.relative_to(config.data_dir).as_posix()
        except ValueError:
            relative = Path(path).as_posix()
        result[relative] = sha256_file(path)
    return dict(sorted(result.items()))


def run(config: DatasetConfig) -> dict:
    """Build every dataset and return the written manifest."""
    config.processed_dir.mkdir(parents=True, exist_ok=True)
    config.locked_dir.mkdir(parents=True, exist_ok=True)
    produced: list[Path] = []

    qm9_records, qm9_stats = load_qm9_records(config)
    zinc_records, zinc_stats = load_zinc_records(config, qm9_records)
    zinc_used = _maybe_smoke(zinc_records, config)

    datasets: dict[str, dict] = {}
    datasets["qm9"] = _write_qm9_outputs(config, qm9_records, qm9_stats, produced)
    datasets["qm9_c7h10o2"] = _write_c7h10o2_outputs(
        config, qm9_records, qm9_stats, produced
    )
    datasets["zinc250k"] = _write_zinc_outputs(config, zinc_used, zinc_stats, produced)
    datasets["macrocycles"] = _write_macrocycle_outputs(config, zinc_used, produced)

    if config.generate_conformers:
        zinc_val = [record for record in zinc_used if record.get("split") == "val"]
        span_threshold = _top_decile_threshold(
            [record["canon_dfs_max_bond_span"] for record in zinc_used]
        )
        macro_records = [
            record
            for record in zinc_used
            if record.get("is_macrocycle")
            or record.get("is_bridged_or_spiro")
            or (
                span_threshold != math.inf
                and record["canon_dfs_max_bond_span"] >= span_threshold
            )
        ]
        datasets["zinc250k"]["conformers"] = _write_conformers(
            config,
            zinc_val,
            config.processed_dir / "zinc250k" / "conformers.npz",
            produced,
        )
        datasets["macrocycles"]["conformers"] = _write_conformers(
            config,
            macro_records,
            config.processed_dir / "macrocycles" / "conformers.npz",
            produced,
        )

    files = _collect_sha(config, produced)
    locked = {
        name: digest
        for name, digest in files.items()
        if name.startswith("locked_test/")
    }
    manifest = {
        "schema_version": 1,
        "generated_by": "experiments/download_datasets.py",
        "mode": {
            "offline": bool(config.offline),
            "smoke": bool(config.smoke),
            "seed": int(config.seed),
        },
        "constants": {"HARTREE_TO_EV": HARTREE_TO_EV},
        "is_synthetic_targets": bool(config.offline),
        "target_groups": {
            "intensive_3d_electronic": INTENSIVE_3D_ELECTRONIC,
            "extensive_local_additive": EXTENSIVE_LOCAL_ADDITIVE,
        },
        "target_units": TARGET_UNITS,
        "datasets": datasets,
        "locked_test": locked,
        "files": files,
        "autoresearch_splits": [],
    }

    if config.overwrite_autoresearch_splits:
        smoke_records = _maybe_smoke(qm9_records, config)
        scaffold_keys = _scaffold_connectivity_group_keys(smoke_records)
        scaffold_key_by_id = {
            id(record): scaffold_keys[index]
            for index, record in enumerate(smoke_records)
        }
        scaffold_assignment, _counts = group_train_val_test(
            smoke_records, lambda record: scaffold_key_by_id[id(record)]
        )
        manifest["autoresearch_splits"] = _maybe_write_autoresearch_splits(
            config,
            config.processed_dir / "qm9",
            scaffold_assignment,
            smoke_records,
        )

    for name, entry in datasets.items():
        for split_name, split in entry.get("splits", {}).items():
            files_map = split["files"]
            train = _read_records_from_parquet(_resolve_relative(config.data_dir, files_map["train"]))
            val = _read_records_from_parquet(_resolve_relative(config.data_dir, files_map["val"]))
            test = _read_records_from_parquet(_resolve_relative(config.data_dir, files_map["test"]))
            assert_zero_leakage(
                {"train": train, "val": val, "test": test},
                split.get("leakage_fields", ["canonical_smiles", "inchikey"]),
                label=f"{name}:{split_name}",
            )

    manifest_path = config.processed_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def _read_records_from_parquet(path: Path) -> list[dict]:
    frame = pd.read_parquet(path)
    return frame.to_dict(orient="records")


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------


def verify_only(config: DatasetConfig) -> dict:
    """Verify every SHA256 digest and assert zero leakage across all splits."""
    manifest_path = config.processed_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    digest_errors: list[str] = []
    files = manifest.get("files", {})
    for relative, expected in files.items():
        path = _resolve_relative(config.data_dir, relative)
        if not path.exists():
            digest_errors.append(f"missing: {relative}")
            continue
        actual = sha256_file(path)
        if actual != expected:
            digest_errors.append(f"sha256 mismatch: {relative}")
    if digest_errors:
        raise RuntimeError("SHA256 verification failed: " + "; ".join(digest_errors))

    leakage_report: dict[str, dict[str, int]] = {}
    for name, entry in manifest.get("datasets", {}).items():
        for split_name, split in entry.get("splits", {}).items():
            files_map = split["files"]
            splits = {
                split_key: _read_records_from_parquet(
                    _resolve_relative(config.data_dir, relative)
                )
                for split_key, relative in files_map.items()
            }
            overlaps = assert_zero_leakage(
                splits,
                split.get("leakage_fields", ["canonical_smiles", "inchikey"]),
                label=f"{name}:{split_name}",
            )
            leakage_report[f"{name}:{split_name}"] = overlaps

    return {
        "verified_files": len(files),
        "locked_test_files": sorted(manifest.get("locked_test", {})),
        "leakage": leakage_report,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download and build zero-leakage molwarp molecular datasets."
    )
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--smoke", action="store_true", help="Cap each dataset (~500 molecules).")
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Build the deterministic offline corpus (no network).",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify SHA256 digests and zero train/val/test leakage, then exit.",
    )
    parser.add_argument(
        "--generate-conformers",
        action="store_true",
        help="Generate ETKDGv3 + MMFF94s conformer ensembles for ZINC val + macrocycles.",
    )
    parser.add_argument(
        "--overwrite-autoresearch-splits",
        action="store_true",
        help="Opt in to refreshing autoresearch/splits (never done by default).",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--smoke-limit", type=int, default=500)
    parser.add_argument("--conformers", type=int, default=10)
    parser.add_argument("--butina-cutoff", type=float, default=0.4)
    parser.add_argument("--fp-radius", type=int, default=2)
    parser.add_argument("--fp-bits", type=int, default=2048)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    config = DatasetConfig(
        data_dir=args.data_dir,
        smoke=args.smoke,
        offline=args.offline,
        generate_conformers=args.generate_conformers,
        overwrite_autoresearch_splits=args.overwrite_autoresearch_splits,
        seed=args.seed,
        smoke_limit=args.smoke_limit,
        conformers=args.conformers,
        butina_cutoff=args.butina_cutoff,
        fp_radius=args.fp_radius,
        fp_bits=args.fp_bits,
    )
    try:
        if args.verify_only:
            report = verify_only(config)
            print(
                f"[download_datasets] verified {report['verified_files']} files; "
                f"locked={len(report['locked_test_files'])}; leakage=0"
            )
            return 0
        manifest = run(config)
    except Exception as exc:  # noqa: BLE001
        sys.stderr.write(f"[download_datasets] ERROR: {exc}\n")
        return 1

    mode = "offline" if config.offline else "online"
    print(f"[download_datasets] mode={mode} smoke={config.smoke} seed={config.seed}")
    for name, entry in manifest["datasets"].items():
        for split_name, split in entry.get("splits", {}).items():
            counts = split["counts"]
            print(
                f"[download_datasets] {name}:{split_name} "
                f"train={counts['train']} val={counts['val']} test={counts['test']}"
            )
    print(
        f"[download_datasets] wrote {manifest['files'].__len__()} files; "
        f"locked_test={len(manifest['locked_test'])}; "
        f"manifest={config.processed_dir / 'manifest.json'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
