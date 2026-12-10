#!/usr/bin/env python3
"""Immutable Stage 3 Metric Evaluator.

DO NOT MODIFY THIS FILE DURING AUTORESEARCH.

Reads ONLY ``experiments/results/stage2/stage3_autoresearch_input.parquet``,
builds/loads a deterministic structural + Boltzmann-3D graph cache, and scores
``autoresearch/candidate_metric.py`` with confound-controlled out-of-fold
partial Spearman correlations.

Hard gates (fail closed):
  * AST whitelist: no black-box ML imports / data-reading shortcuts.
  * ``PARAMS`` is a dict of <= 4 finite floats.
  * Mathematical axioms: boundedness, single-atom zero, permutation invariance,
    edge-stretch monotonicity, and < 1.0 ms/mol throughput.
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import math
import os
import pickle
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
from scipy.stats import rankdata as _rankdata

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

CANDIDATE_PATH = REPO_ROOT / "autoresearch" / "candidate_metric.py"
DEFAULT_INPUT_PARQUET = (
    REPO_ROOT / "experiments" / "results" / "stage2" / "stage3_autoresearch_input.parquet"
)
LOCAL_CACHE = REPO_ROOT / "autoresearch" / "artifacts" / "stage3_graph_cache.pkl"
_SHARED_STAGE3_CACHE_ENV = os.environ.get("MOLWARP_SHARED_STAGE3_CACHE")
SHARED_CACHE = (
    Path(_SHARED_STAGE3_CACHE_ENV) if _SHARED_STAGE3_CACHE_ENV else None
)
DEFAULT_BASELINE = REPO_ROOT / "autoresearch" / "artifacts" / "stage3_metric_baseline.json"

DATASET_C7 = "qm9_c7h10o2"
DATASET_SCAFFOLD = "qm9_scaffold"
MODEL_TOKENIZERS = ("canonical", "rcm", "randomized", "adversarial")
TARGET_NAMES = ("gap", "mu", "r2", "u0")
ARCH_NAMES = (("rope", "causal"), ("rope", "mlm"), ("nope", "causal"), ("nope", "mlm"))
CONTROL_COLUMNS = ("seq_len", "fertility", "n_heavy_atoms")

LEGACY_METRICS = (
    "norm_edge_span",
    "norm_bandwidth",
    "ring_closure_stretch",
    "ring_closure_jump_mean",
    "ring_closure_jump_max",
    "spearman_2d",
    "boltzmann_3d_distortion",
    "norm_cutwidth",
)
LEGACY_COMPOSITE = "legacy_composite"

FORBIDDEN_IMPORT_ROOTS = frozenset(
    {
        "sklearn",
        "xgboost",
        "lightgbm",
        "catboost",
        "torch",
        "pickle",
        "pandas",
        "pyarrow",
        "urllib",
        "requests",
        "importlib",
        "builtins",
        "os",
        "sys",
        "subprocess",
        "shutil",
        "glob",
        "pathlib",
        "io",
        "ctypes",
        "socket",
        "http",
        "inspect",
        "marshal",
        "shelve",
        "sqlite3",
        "h5py",
        "json",
        "csv",
    }
)
FORBIDDEN_CALL_NAMES = frozenset(
    {
        "open",
        "eval",
        "exec",
        "__import__",
        "getattr",
        "setattr",
        "delattr",
        "compile",
        "globals",
        "locals",
        "vars",
        "breakpoint",
        "input",
        "memoryview",
    }
)
FORBIDDEN_NAMES = frozenset({"__builtins__", "__import__"})
FORBIDDEN_CALL_SUFFIXES = (
    "Path",
    "np.load",
    "np.fromfile",
    "np.loadtxt",
    "np.genfromtxt",
    "np.memmap",
    "pickle.load",
    "pickle.loads",
    "pandas.read_parquet",
    "pyarrow.parquet",
)

SYNTHETIC_SMILES = (
    "C",
    "C.C",
    "CCC",
    "CCCCCCCCCC",
    "CC(C)CC(C)C",
    "CC(C)C",
    "C1CCCCC1",
    "C1C2CC3CC1CC(C2)C3",
    "C1CCCCCCCCCCCCCCC1",
)


# ---------------------------------------------------------------------------
# Path + AST gates
# ---------------------------------------------------------------------------


def _assert_not_test_path(path: Path | str) -> None:
    """Hard gate: refuse any path referencing a held-out test split."""
    resolved = Path(path).resolve()
    lowered = str(resolved).lower().replace("\\", "/")
    dirs = lowered.split("/")[:-1]
    name = lowered.split("/")[-1]
    if "locked_test" in lowered:
        raise RuntimeError(
            f"FORBIDDEN: Refusing to access potential test split path: {path}"
        )
    if any(part in {"test", "tests", "testing", "test_data", "testdata"} for part in dirs):
        raise RuntimeError(
            f"FORBIDDEN: Refusing to access potential test split path: {path}"
        )
    if name.startswith("test_") and name.endswith((".parquet", ".pkl", ".csv", ".json")):
        raise RuntimeError(
            f"FORBIDDEN: Refusing to access potential test split path: {path}"
        )


def _dotted_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _dotted_name(node.value)
        return f"{base}.{node.attr}" if base else node.attr
    return ""


def _forbidden_import(module: str | None) -> bool:
    if not module:
        return False
    root = module.split(".")[0]
    if root in FORBIDDEN_IMPORT_ROOTS:
        return True
    return module == "scipy.optimize" or module.startswith("scipy.optimize.")


def ast_lint_candidate(source: str) -> list[str]:
    """Return a list of forbidden-import / data-reading violations."""
    errors: list[str] = []
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return [f"syntax error: {exc}"]

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if _forbidden_import(alias.name):
                    errors.append(f"forbidden import: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            module = node.module
            if _forbidden_import(module):
                errors.append(f"forbidden import: {module}")
            for alias in node.names:
                full = f"{module}.{alias.name}" if module else alias.name
                if _forbidden_import(full):
                    errors.append(f"forbidden import: {full}")
        elif isinstance(node, ast.Call):
            dotted = _dotted_name(node.func)
            if not dotted:
                continue
            if dotted in FORBIDDEN_CALL_NAMES:
                errors.append(f"forbidden call: {dotted}(...)")
            elif dotted == "Path" or dotted.endswith(".Path"):
                errors.append(f"forbidden call: {dotted}(...)")
            elif any(dotted == suffix or dotted.endswith("." + suffix) for suffix in FORBIDDEN_CALL_SUFFIXES):
                errors.append(f"forbidden call: {dotted}(...)")
        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_NAMES:
                errors.append(f"forbidden name: {node.id}")
    return errors


def check_params(params: Any) -> list[str]:
    """Validate the Stage 3 PARAMS contract (<= 4 finite floats)."""
    errors: list[str] = []
    if not isinstance(params, dict):
        return [f"PARAMS must be a dict, got {type(params).__name__}"]
    if len(params) > 4:
        errors.append(f"PARAMS has {len(params)} entries (> 4)")
    for key, value in params.items():
        if not isinstance(key, str):
            errors.append(f"PARAMS key {key!r} is not a string")
        if isinstance(value, bool) or not isinstance(value, (int, float, np.floating)):
            errors.append(f"PARAMS[{key!r}] is not a float: {value!r}")
            continue
        if not math.isfinite(float(value)):
            errors.append(f"PARAMS[{key!r}] is not finite: {value!r}")
    return errors


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------


def _encode_tokens(smiles: str, tokenizer: str, traversal: str) -> list[str]:
    from molwarp.baselines import get_tokenizer

    for name in (tokenizer, traversal):
        if not name:
            continue
        lowered = str(name).strip().lower()
        if lowered in {"", "none", "nan", "xgb", "xgboost"}:
            continue
        try:
            tokens = get_tokenizer(str(name)).encode(smiles)
            if tokens:
                return [str(token) for token in tokens]
        except Exception:  # noqa: BLE001 - try the next candidate
            continue
    return list(smiles)


def _shortest_paths(n_atoms: int, edges: np.ndarray) -> np.ndarray:
    from collections import deque

    adjacency: list[list[int]] = [[] for _ in range(n_atoms)]
    for u, v in edges:
        a, b = int(u), int(v)
        adjacency[a].append(b)
        adjacency[b].append(a)
    dist = np.full((n_atoms, n_atoms), -1, dtype=np.int16)
    for source in range(n_atoms):
        dist[source, source] = 0
        queue = deque([source])
        while queue:
            node = queue.popleft()
            for neighbour in adjacency[node]:
                if dist[source, neighbour] == -1:
                    dist[source, neighbour] = dist[source, node] + 1
                    queue.append(neighbour)
    return dist


def _effective_resistance(n_atoms: int, edges: np.ndarray) -> np.ndarray:
    if n_atoms == 0 or edges.size == 0:
        return np.zeros(0, dtype=np.float32)
    laplacian = np.zeros((n_atoms, n_atoms), dtype=np.float64)
    for u, v in edges:
        a, b = int(u), int(v)
        laplacian[a, a] += 1.0
        laplacian[b, b] += 1.0
        laplacian[a, b] -= 1.0
        laplacian[b, a] -= 1.0
    pinv = np.linalg.pinv(laplacian)
    resistance = np.empty(edges.shape[0], dtype=np.float32)
    for idx, (u, v) in enumerate(edges):
        a, b = int(u), int(v)
        value = pinv[a, a] + pinv[b, b] - 2.0 * pinv[a, b]
        resistance[idx] = float(min(1.0, max(1e-9, value)))
    return resistance


def _align_ensemble(ensemble: dict, heavy: Sequence[int], n_atoms: int) -> np.ndarray:
    if ensemble is None or n_atoms == 0:
        return np.zeros((n_atoms, n_atoms), dtype=np.float32)
    mean = np.asarray(ensemble["mean_distances"], dtype=np.float64)
    ensemble_heavy = list(ensemble["heavy_indices"])
    if ensemble_heavy == list(heavy):
        r_bar = mean
    else:
        position = {atom: idx for idx, atom in enumerate(ensemble_heavy)}
        try:
            order = [position[atom] for atom in heavy]
        except KeyError:
            return np.zeros((n_atoms, n_atoms), dtype=np.float32)
        r_bar = mean[np.ix_(order, order)]
    r_bar = np.nan_to_num(r_bar, nan=0.0, posinf=0.0, neginf=0.0)
    r_bar = np.maximum(r_bar, 0.0)
    return r_bar.astype(np.float32)


def build_graph_data(smiles: str, tokens: Sequence[str], ensemble: dict | None) -> dict:
    """Build the exact ``graph_data`` contract for one (molecule, tokenization)."""
    from rdkit import Chem
    from molwarp import measure

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Could not parse SMILES: {smiles!r}")

    heavy = [idx for idx in range(mol.GetNumAtoms()) if mol.GetAtomWithIdx(idx).GetAtomicNum() > 1]
    if not heavy:
        raise ValueError(f"Molecule has no heavy atoms: {smiles!r}")
    local = {atom: idx for idx, atom in enumerate(heavy)}
    n_atoms = len(heavy)

    alignment = measure.align_atoms_to_tokens(mol, list(tokens))
    token_pos = np.array([alignment["token_index"][atom] for atom in heavy], dtype=np.int32)
    order_pos = np.array([alignment["atom_index"][atom] for atom in heavy], dtype=np.int32)
    if (token_pos < 0).any() or (order_pos < 0).any():
        raise ValueError(f"Alignment produced negative positions for {smiles!r}")

    edge_list: list[tuple[int, int]] = []
    ring_flags: list[bool] = []
    bond_orders: list[float] = []
    for bond in mol.GetBonds():
        u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if u not in local or v not in local:
            continue
        a, b = sorted((local[u], local[v]))
        edge_list.append((a, b))
        ring_flags.append(bool(bond.IsInRing()))
        bond_orders.append(float(bond.GetBondTypeAsDouble()))

    edges = (
        np.array(edge_list, dtype=np.int32)
        if edge_list
        else np.zeros((0, 2), dtype=np.int32)
    )
    edge_is_ring = np.array(ring_flags, dtype=bool)
    edge_bond_order = np.array(bond_orders, dtype=np.float32)
    edge_eff_res = _effective_resistance(n_atoms, edges)

    dist_2d = _shortest_paths(n_atoms, edges)
    r_bar_all = _align_ensemble(ensemble, heavy, n_atoms)

    contacts: list[tuple[int, int]] = []
    contact_distances: list[float] = []
    for a in range(n_atoms):
        for b in range(a + 1, n_atoms):
            hop = int(dist_2d[a, b])
            if hop < 4:
                continue
            distance = float(r_bar_all[a, b])
            if math.isfinite(distance) and distance > 1e-6 and distance < 4.5:
                contacts.append((a, b))
                contact_distances.append(distance)

    degrees = np.zeros(n_atoms, dtype=np.int32)
    for a, b in edge_list:
        degrees[a] += 1
        degrees[b] += 1

    return {
        "n_atoms": int(n_atoms),
        "seq_len": int(len(tokens)),
        "atom_token_pos": token_pos,
        "atom_order_pos": order_pos,
        "edges": edges,
        "edge_is_ring": edge_is_ring,
        "edge_bond_order": edge_bond_order,
        "edge_eff_res": edge_eff_res,
        "dist_2d": dist_2d,
        "contacts_3d": (
            np.array(contacts, dtype=np.int32)
            if contacts
            else np.zeros((0, 2), dtype=np.int32)
        ),
        "contacts_3d_dist": np.array(contact_distances, dtype=np.float32),
        "r_bar_all": r_bar_all,
        "atom_degrees": degrees,
    }


def _safe_ensemble(smiles: str, n_confs: int, seed: int) -> dict | None:
    from rdkit import Chem
    from molwarp import measure

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        return measure.compute_boltzmann_3d_distances(mol, n_confs=int(n_confs), seed=int(seed))
    except Exception:  # noqa: BLE001 - deterministic 2D-only fallback
        return None


def _murcko_scaffold(smiles: str) -> str:
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""
    try:
        return str(MurckoScaffold.MurckoScaffoldSmiles(mol=mol))
    except Exception:  # noqa: BLE001
        return ""


def _build_entry(smiles: str, tokenizer: str, traversal: str, ensemble: dict | None) -> dict:
    tokens = _encode_tokens(smiles, tokenizer, traversal)
    try:
        return build_graph_data(smiles, tokens, ensemble)
    except Exception:  # noqa: BLE001 - glyph fallback
        return build_graph_data(smiles, list(smiles), ensemble)


def _build_molecule_task(task: tuple[str, list[tuple[str, str]], int, int]) -> tuple[str, str, list[tuple[tuple[str, str, str], dict]]]:
    smiles, combos, n_confs, seed = task
    scaffold = _murcko_scaffold(smiles)
    ensemble = _safe_ensemble(smiles, n_confs, seed)
    entries: list[tuple[tuple[str, str, str], dict]] = []
    for tokenizer, traversal in combos:
        try:
            graph = _build_entry(smiles, tokenizer, traversal, ensemble)
            entries.append(((smiles, tokenizer, traversal), graph))
        except Exception:  # noqa: BLE001 - unbuildable combination is omitted
            continue
    return smiles, scaffold, entries


def _discover_combos(df: pd.DataFrame) -> tuple[list[str], dict[str, list[tuple[str, str]]]]:
    combos: dict[str, list[tuple[str, str]]] = {}
    for row in df[["canonical_smiles", "tokenizer", "traversal"]].drop_duplicates().itertuples(index=False):
        smiles = str(row.canonical_smiles)
        combos.setdefault(smiles, []).append((str(row.tokenizer), str(row.traversal)))
    return sorted(combos), combos


def build_cache(
    input_parquet: Path,
    cache_path: Path,
    *,
    n_confs: int = 3,
    seed: int = 42,
    jobs: int = 1,
) -> dict[str, Any]:
    """Build and persist the deterministic graph cache from a parquet input."""
    _assert_not_test_path(input_parquet)
    _assert_not_test_path(cache_path)
    df = pd.read_parquet(input_parquet, columns=["canonical_smiles", "tokenizer", "traversal", "norm_edge_span"])
    df = df[df["norm_edge_span"].notna()].copy()
    df = df[df["tokenizer"].astype(str).isin(MODEL_TOKENIZERS)]
    smiles_list, combos = _discover_combos(df)
    tasks = [(smiles, combos[smiles], int(n_confs), int(seed)) for smiles in smiles_list]

    scaffolds: dict[str, str] = {}
    entries: dict[tuple[str, str, str], dict] = {}

    if jobs <= 1:
        results = map(_build_molecule_task, tasks)
        for smiles, scaffold, mol_entries in results:
            scaffolds[smiles] = scaffold
            for key, graph in mol_entries:
                entries[key] = graph
    else:
        chunksize = max(1, len(tasks) // (jobs * 4))
        with ProcessPoolExecutor(max_workers=int(jobs)) as executor:
            for smiles, scaffold, mol_entries in executor.map(
                _build_molecule_task, tasks, chunksize=chunksize
            ):
                scaffolds[smiles] = scaffold
                for key, graph in mol_entries:
                    entries[key] = graph

    payload = {
        "version": 1,
        "meta": {
            "n_molecules": len(scaffolds),
            "n_entries": len(entries),
            "n_confs": int(n_confs),
            "conformer_n_confs": int(n_confs),
            "seed": int(seed),
            "input_parquet": str(input_parquet),
        },
        "scaffolds": scaffolds,
        "entries": entries,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
    return payload


def _load_cache(cache_path: Path) -> dict[str, Any]:
    _assert_not_test_path(cache_path)
    with cache_path.open("rb") as handle:
        return pickle.load(handle)


def _expected_keys(df: pd.DataFrame) -> set[tuple[str, str, str]]:
    keys = df[["canonical_smiles", "tokenizer", "traversal"]].drop_duplicates()
    return {
        (str(row.canonical_smiles), str(row.tokenizer), str(row.traversal))
        for row in keys.itertuples(index=False)
    }


def load_or_build_cache(
    input_parquet: Path,
    cache_path: Path | None,
    *,
    n_confs: int,
    seed: int,
    jobs: int,
    rebuild: bool,
) -> tuple[dict[str, Any], Path]:
    _assert_not_test_path(input_parquet)
    is_default_input = input_parquet.resolve() == DEFAULT_INPUT_PARQUET.resolve()

    df = pd.read_parquet(input_parquet, columns=["canonical_smiles", "tokenizer", "traversal", "norm_edge_span"])
    df = df[df["norm_edge_span"].notna()].copy()
    df = df[df["tokenizer"].astype(str).isin(MODEL_TOKENIZERS)]
    expected = _expected_keys(df)

    candidates: list[Path] = []
    if cache_path is not None:
        candidates.append(Path(cache_path))
    else:
        candidates.append(LOCAL_CACHE)
        if is_default_input and SHARED_CACHE is not None:
            candidates.append(SHARED_CACHE)

    if not rebuild:
        for candidate in candidates:
            if candidate.exists():
                payload = _load_cache(candidate)
                if expected <= set(payload.get("entries", {})):
                    return payload, candidate

    write_path = Path(cache_path) if cache_path is not None else LOCAL_CACHE
    payload = build_cache(
        input_parquet, write_path, n_confs=n_confs, seed=seed, jobs=jobs
    )
    return payload, write_path


# ---------------------------------------------------------------------------
# Axiom gates
# ---------------------------------------------------------------------------


def _permute_graph_data(graph: dict, perm: np.ndarray) -> dict:
    n_atoms = int(graph["n_atoms"])
    inverse = np.empty(n_atoms, dtype=np.int64)
    inverse[perm] = np.arange(n_atoms)

    out: dict[str, Any] = {"n_atoms": n_atoms, "seq_len": int(graph["seq_len"])}
    for key in ("atom_token_pos", "atom_order_pos", "atom_degrees"):
        out[key] = np.asarray(graph[key])[perm].copy()

    edges = np.asarray(graph["edges"])
    if len(edges):
        new_edges = np.sort(inverse[edges], axis=1)
        order = np.lexsort((new_edges[:, 1], new_edges[:, 0]))
        out["edges"] = new_edges[order].astype(np.int32)
        for key in ("edge_is_ring", "edge_bond_order", "edge_eff_res"):
            out[key] = np.asarray(graph[key])[order].copy()
    else:
        out["edges"] = edges.copy()
        for key in ("edge_is_ring", "edge_bond_order", "edge_eff_res"):
            out[key] = np.asarray(graph[key]).copy()

    out["dist_2d"] = np.asarray(graph["dist_2d"])[np.ix_(perm, perm)].copy()
    out["r_bar_all"] = np.asarray(graph["r_bar_all"])[np.ix_(perm, perm)].copy()

    contacts = np.asarray(graph["contacts_3d"])
    if len(contacts):
        new_contacts = np.sort(inverse[contacts], axis=1)
        order = np.lexsort((new_contacts[:, 1], new_contacts[:, 0]))
        out["contacts_3d"] = new_contacts[order].astype(np.int32)
        out["contacts_3d_dist"] = np.asarray(graph["contacts_3d_dist"])[order].copy()
    else:
        out["contacts_3d"] = contacts.copy()
        out["contacts_3d_dist"] = np.asarray(graph["contacts_3d_dist"]).copy()
    return out


def _stretch_edge(graph: dict, delta: int = 4) -> tuple[dict, tuple[int, int] | None]:
    edges = np.asarray(graph["edges"])
    if len(edges) == 0:
        return graph, None
    u, v = int(edges[0, 0]), int(edges[0, 1])
    token_pos = np.asarray(graph["atom_token_pos"]).astype(np.int64)
    pivot = int(max(token_pos[u], token_pos[v]))
    stretched = {
        key: (value.copy() if isinstance(value, np.ndarray) else value)
        for key, value in graph.items()
    }
    stretched["atom_token_pos"] = np.where(
        token_pos >= pivot, token_pos + int(delta), token_pos
    ).astype(np.int32)
    stretched["seq_len"] = int(graph["seq_len"]) + int(delta)
    return stretched, (u, v)


def _synthetic_graphs(n_confs: int, seed: int) -> dict[str, dict]:
    graphs: dict[str, dict] = {}
    for smiles in SYNTHETIC_SMILES:
        ensemble = _safe_ensemble(smiles, n_confs, seed)
        try:
            graphs[smiles] = _build_entry(smiles, "canonical", "canonical", ensemble)
        except Exception:  # noqa: BLE001
            continue
    return graphs


def run_axiom_checks(
    candidate: Any,
    entries: dict[tuple[str, str, str], dict],
    candidate_values: list[float],
    *,
    n_confs: int = 1,
    seed: int = 42,
    n_throughput: int = 1000,
) -> tuple[bool, dict[str, Any]]:
    details: dict[str, Any] = {}
    failures: list[str] = []
    compute_w = getattr(candidate, "compute_w", None)
    if not callable(compute_w):
        return False, {"failures": ["compute_w is not callable"]}

    synthetic = _synthetic_graphs(n_confs, seed)

    def safe_w(graph: dict) -> float:
        return float(compute_w(graph))

    for smiles, graph in synthetic.items():
        value = safe_w(graph)
        if not math.isfinite(value) or value < 0.0 or value > 1.0 + 1e-9:
            failures.append(f"boundedness failed for synthetic {smiles}: {value}")

    nonfinite_real = 0
    out_of_bounds_real = 0
    for value in candidate_values:
        if not math.isfinite(value):
            nonfinite_real += 1
        elif value < 0.0 or value > 1.0 + 1e-9:
            out_of_bounds_real += 1
    if nonfinite_real:
        failures.append(f"{nonfinite_real} non-finite real metric values")
    if out_of_bounds_real:
        failures.append(f"{out_of_bounds_real} real metric values outside [0, 1]")

    for smiles in ("C", "C.C"):
        graph = synthetic.get(smiles)
        if graph is None:
            failures.append(f"missing synthetic graph {smiles}")
            continue
        if abs(safe_w(graph)) >= 1e-12:
            failures.append(f"non-zero single/edgeless value for {smiles}")

    perm_smiles = ("CCC", "C1CCCCC1", "C1C2CC3CC1CC(C2)C3", "C1CCCCCCCCCCCCCCC1", "CC(C)CC(C)C")
    rng = np.random.default_rng(seed)
    perm_checked = 0
    for smiles in perm_smiles:
        graph = synthetic.get(smiles)
        if graph is None:
            continue
        base = safe_w(graph)
        perm = rng.permutation(int(graph["n_atoms"]))
        permuted = _permute_graph_data(graph, perm)
        delta = abs(safe_w(permuted) - base)
        perm_checked += 1
        if delta > 1e-10:
            failures.append(f"permutation invariance failed for {smiles}: delta={delta:.3e}")
    details["permutation_checked"] = perm_checked

    stretched_any = False
    stretch_cases = 0
    for smiles in ("C1CCCCC1", "CC(C)C"):
        graph = synthetic.get(smiles)
        if graph is None:
            continue
        base = safe_w(graph)
        stretched, _ = _stretch_edge(graph, delta=4)
        value = safe_w(stretched)
        stretch_cases += 1
        if value < base - 1e-12:
            failures.append(f"edge-stretch monotonicity failed for {smiles}: {value} < {base}")
        if value > base + 1e-12:
            stretched_any = True
    if stretch_cases and not stretched_any:
        failures.append("edge-stretch monotonicity never strictly increased")
    details["stretch_cases"] = stretch_cases

    sample = list(entries.values())[: max(1, int(n_throughput))]
    if sample:
        start = time.perf_counter()
        for graph in sample:
            compute_w(graph)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        ms_per_mol = elapsed_ms / len(sample)
    else:
        ms_per_mol = float("inf")
    details["ms_per_mol"] = ms_per_mol
    if ms_per_mol >= 1.0:
        failures.append(f"throughput gate failed: {ms_per_mol:.4f} ms/mol >= 1.0")

    details["failures"] = failures
    return len(failures) == 0, details


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def _design(values: Any) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim == 1:
        array = array[:, None]
    return np.column_stack([np.ones(array.shape[0], dtype=np.float64), array])


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    mask = np.isfinite(a) & np.isfinite(b)
    if int(mask.sum()) < 3:
        return 0.0
    a = a[mask]
    b = b[mask]
    a_std = float(a.std())
    b_std = float(b.std())
    if a_std <= 0.0 or b_std <= 0.0:
        return 0.0
    value = float(((a - a.mean()) * (b - b.mean())).mean() / (a_std * b_std))
    if not math.isfinite(value):
        return 0.0
    return max(-1.0, min(1.0, value))


def _weighted_pearson(a: np.ndarray, b: np.ndarray, weights: np.ndarray) -> float:
    mask = np.isfinite(a) & np.isfinite(b)
    if int(mask.sum()) < 3:
        return 0.0
    a = a[mask]
    b = b[mask]
    w = weights[mask]
    total = float(w.sum())
    if total <= 0.0:
        return 0.0
    mean_a = float((w * a).sum() / total)
    mean_b = float((w * b).sum() / total)
    cov = float((w * (a - mean_a) * (b - mean_b)).sum() / total)
    var_a = float((w * (a - mean_a) ** 2).sum() / total)
    var_b = float((w * (b - mean_b) ** 2).sum() / total)
    if var_a <= 0.0 or var_b <= 0.0:
        return 0.0
    value = cov / math.sqrt(var_a * var_b)
    if not math.isfinite(value):
        return 0.0
    return max(-1.0, min(1.0, value))


def _make_scaffold_projectors(X: np.ndarray, folds: np.ndarray) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    projectors = []
    for fold in np.unique(folds):
        train = folds != fold
        valid = ~train
        if int(train.sum()) < X.shape[1] or int(valid.sum()) == 0:
            continue
        X_train = X[train]
        pinv = np.linalg.pinv(X_train)
        projectors.append((train, valid, X[valid], pinv))
    return projectors


def _make_loto_projectors(X: np.ndarray, tokenizers: np.ndarray) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    projectors = []
    for tokenizer in np.unique(tokenizers):
        train = tokenizers != tokenizer
        valid = ~train
        if int(train.sum()) < X.shape[1] or int(valid.sum()) == 0:
            continue
        X_train = X[train]
        pinv = np.linalg.pinv(X_train)
        projectors.append((train, valid, X[valid], pinv))
    return projectors


def _oof_residual(values: np.ndarray, projectors: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]) -> np.ndarray:
    residual = np.full(len(values), np.nan, dtype=np.float64)
    for train, valid, X_valid, pinv in projectors:
        beta = pinv @ values[train]
        residual[valid] = values[valid] - X_valid @ beta
    return residual


def _nmean(values: Iterable[float]) -> float:
    array = np.asarray([value for value in values if math.isfinite(value)], dtype=np.float64)
    if array.size == 0:
        return 0.0
    return float(array.mean())


def _cluster_bootstrap_ci(
    residual_x: np.ndarray,
    residual_y: np.ndarray,
    scaffold_ids: np.ndarray,
    n_boot: int,
    seed: int,
) -> tuple[float, float]:
    if n_boot <= 0 or int(scaffold_ids.max(initial=0)) < 1:
        return float("nan"), float("nan")
    n_clusters = int(scaffold_ids.max()) + 1
    rng = np.random.default_rng(seed)
    values = np.empty(n_boot, dtype=np.float64)
    for idx in range(n_boot):
        draw = rng.integers(0, n_clusters, n_clusters)
        counts = np.bincount(draw, minlength=n_clusters).astype(np.float64)
        weights = counts[scaffold_ids]
        values[idx] = _weighted_pearson(residual_x, residual_y, weights)
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


class _Context:
    def __init__(self, frame: pd.DataFrame, y_keys: Sequence[str]) -> None:
        self.frame = frame.reset_index(drop=True)
        self.dataset = str(self.frame["dataset"].iloc[0]) if len(self.frame) else ""
        self.y_keys = [key for key in y_keys if self.frame[key].notna().any()]
        self.folds = self.frame["fold"].to_numpy()
        self.tokenizers = self.frame["tokenizer"].astype(str).to_numpy()
        self.scaffolds = self.frame["scaffold"].astype(str).to_numpy()
        self._scaffold_ids = np.unique(self.scaffolds, return_inverse=True)[1].astype(np.int64)

        self.X = _design(self.frame[list(CONTROL_COLUMNS)].to_numpy())
        self.scaffold_projectors = _make_scaffold_projectors(self.X, self.folds)
        self.loto_projectors = _make_loto_projectors(self.X, self.tokenizers)

        self._index = pd.MultiIndex.from_arrays(
            [self.frame["canonical_smiles"].astype(str), self.tokenizers]
        )
        self._x_cache: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
        self._within_value_cache: dict[str, np.ndarray] = {}

        self.residual_y_rank: dict[tuple[str, str], np.ndarray] = {}
        self.residual_y_raw: dict[tuple[str, str], np.ndarray] = {}
        for key in self.y_keys:
            y = self.frame[key].to_numpy(dtype=np.float64)
            y_rank = _rankdata(y)
            self.residual_y_rank[(key, "scaffold")] = _oof_residual(y_rank, self.scaffold_projectors)
            self.residual_y_raw[(key, "scaffold")] = _oof_residual(y, self.scaffold_projectors)
            self.residual_y_rank[(key, "loto")] = _oof_residual(y_rank, self.loto_projectors)
            self.residual_y_raw[(key, "loto")] = _oof_residual(y, self.loto_projectors)

        within_columns = [
            self._within_control(column) for column in ("seq_len", "fertility")
        ]
        within_columns.append(np.zeros(len(self.frame), dtype=np.float64))
        self.within_X = _design(np.column_stack(within_columns))
        self.within_projectors = _make_scaffold_projectors(self.within_X, self.folds)
        self.residual_yw_rank: dict[str, np.ndarray] = {}
        self.residual_yw_raw: dict[str, np.ndarray] = {}
        for key in self.y_keys:
            within_y = self._within_y(key)
            self.residual_yw_rank[key] = _oof_residual(_rankdata(within_y), self.within_projectors)
            self.residual_yw_raw[key] = _oof_residual(within_y, self.within_projectors)

    def _within_control(self, column: str) -> np.ndarray:
        grouped = self.frame.groupby(["canonical_smiles", "tokenizer"], sort=False)[column].first()
        means = grouped.groupby(level=0).transform("mean")
        demeaned = grouped - means
        return demeaned.reindex(self._index).to_numpy(dtype=np.float64)

    def _within_y(self, key: str) -> np.ndarray:
        group_columns = ["canonical_smiles", "target_name", "arch_pos_enc", "arch_mode"]
        means = self.frame.groupby(group_columns, sort=False)[key].transform("mean")
        return (self.frame[key] - means).to_numpy(dtype=np.float64)

    def _within_value(self, value_col: str) -> np.ndarray:
        if value_col not in self._within_value_cache:
            grouped = self.frame.groupby(["canonical_smiles", "tokenizer"], sort=False)[value_col].first()
            means = grouped.groupby(level=0).transform("mean")
            demeaned = grouped - means
            self._within_value_cache[value_col] = demeaned.reindex(self._index).to_numpy(dtype=np.float64)
        return self._within_value_cache[value_col]

    def _x_residuals(self, value_col: str, scheme: str) -> tuple[np.ndarray, np.ndarray]:
        cache_key = (value_col, scheme)
        if cache_key in self._x_cache:
            return self._x_cache[cache_key]
        raw = self.frame[value_col].to_numpy(dtype=np.float64)
        if scheme == "within":
            raw = self._within_value(value_col)
            projectors = self.within_projectors
        elif scheme == "scaffold":
            projectors = self.scaffold_projectors
        else:
            projectors = self.loto_projectors
        residual_rank = _oof_residual(_rankdata(raw), projectors)
        residual_raw = _oof_residual(raw, projectors)
        self._x_cache[cache_key] = (residual_rank, residual_raw)
        return residual_rank, residual_raw

    def scores(self, value_col: str, y_key: str, scheme: str) -> tuple[float, float, np.ndarray, np.ndarray]:
        residual_x_rank, residual_x_raw = self._x_residuals(value_col, scheme)
        if scheme == "within":
            residual_y_rank = self.residual_yw_rank[y_key]
            residual_y_raw = self.residual_yw_raw[y_key]
        else:
            residual_y_rank = self.residual_y_rank[(y_key, scheme)]
            residual_y_raw = self.residual_y_raw[(y_key, scheme)]
        rho = _pearson(residual_x_rank, residual_y_rank)
        r2 = _pearson(residual_x_raw, residual_y_raw) ** 2
        return rho, r2, residual_x_rank, residual_y_rank

    def bootstrap_ci(
        self, residual_x: np.ndarray, residual_y: np.ndarray, n_boot: int, seed: int
    ) -> tuple[float, float]:
        return _cluster_bootstrap_ci(
            residual_x, residual_y, self._scaffold_ids, n_boot, seed
        )


def _build_contexts(frame: pd.DataFrame) -> list[_Context]:
    contexts: list[_Context] = []
    for dataset in (DATASET_C7, DATASET_SCAFFOLD):
        subset = frame[frame["dataset"].astype(str) == dataset]
        if subset.empty or subset["fold"].nunique() < 2:
            continue
        if dataset == DATASET_C7:
            y_keys = ["abs_error_z"]
            if subset["excess_transformer_error_z"].notna().any():
                y_keys.append("excess_transformer_error_z")
        else:
            y_keys = ["abs_error_z"]
        contexts.append(_Context(subset, y_keys))
    return contexts


def _core_scores(
    contexts: Sequence[_Context],
    value_col: str,
    *,
    want_ci: bool = False,
    n_bootstrap: int = 0,
    seed: int = 42,
) -> dict[str, float]:
    results: dict[str, float] = {}
    for scheme in ("scaffold", "loto", "within"):
        for y_key, label in (
            ("abs_error_z", "abs"),
            ("excess_transformer_error_z", "exc"),
        ):
            rhos: list[float] = []
            r2s: list[float] = []
            lows: list[float] = []
            highs: list[float] = []
            for index, context in enumerate(contexts):
                if y_key not in context.y_keys:
                    continue
                rho, r2, residual_x, residual_y = context.scores(value_col, y_key, scheme)
                rhos.append(rho)
                r2s.append(r2)
                if want_ci and scheme == "scaffold":
                    low, high = context.bootstrap_ci(
                        residual_x, residual_y, n_bootstrap, seed + index
                    )
                    lows.append(low)
                    highs.append(high)
            results[f"{scheme}_{label}_rho"] = _nmean(rhos)
            results[f"{scheme}_{label}_r2"] = _nmean(r2s)
            if want_ci and scheme == "scaffold":
                results[f"{scheme}_{label}_rho_ci_lo"] = _nmean(lows)
                results[f"{scheme}_{label}_rho_ci_hi"] = _nmean(highs)

    results["val_metric"] = (
        results["scaffold_abs_rho"]
        + results["scaffold_exc_rho"]
        + results["loto_abs_rho"]
        + results["loto_exc_rho"]
        + results["within_abs_rho"]
        + results["within_exc_rho"]
    ) / 6.0
    return results


# ---------------------------------------------------------------------------
# Candidate loading + entry scoring
# ---------------------------------------------------------------------------


def _load_candidate(path: Path) -> Any:
    _assert_not_test_path(path)
    spec = importlib.util.spec_from_file_location("stage3_candidate_metric", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load candidate metric from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _cutwidth(graph: dict) -> float:
    edges = np.asarray(graph["edges"])
    seq_len = int(graph["seq_len"])
    if edges.size == 0 or seq_len <= 1:
        return 0.0
    token_pos = np.asarray(graph["atom_token_pos"], dtype=np.int64)
    low = np.minimum(token_pos[edges[:, 0]], token_pos[edges[:, 1]])
    high = np.maximum(token_pos[edges[:, 0]], token_pos[edges[:, 1]])
    cuts = np.arange(seq_len - 1)[:, None]
    counts = ((low[None, :] <= cuts) & (cuts < high[None, :])).sum(axis=1)
    return float(min(1.0, counts.max() / len(edges)))


def _entry_values(candidate: Any, entries: dict) -> tuple[dict, dict]:
    values: dict[tuple[str, str, str], float] = {}
    cutwidths: dict[tuple[str, str, str], float] = {}
    for key, graph in entries.items():
        try:
            values[key] = float(candidate.compute_w(graph))
        except Exception:  # noqa: BLE001
            values[key] = float("nan")
        cutwidths[key] = _cutwidth(graph)
    return values, cutwidths


def _prepare_frame(
    input_parquet: Path,
    payload: dict[str, Any],
    values: dict,
    cutwidths: dict,
) -> pd.DataFrame:
    _assert_not_test_path(input_parquet)
    df = pd.read_parquet(input_parquet)
    df = df[df["norm_edge_span"].notna()].copy()
    df = df[df["tokenizer"].astype(str).isin(MODEL_TOKENIZERS)].copy()
    for column in ("canonical_smiles", "tokenizer", "traversal", "dataset"):
        df[column] = df[column].astype(str)

    records = []
    for key in payload["entries"]:
        smiles, tokenizer, traversal = key
        records.append(
            {
                "canonical_smiles": smiles,
                "tokenizer": tokenizer,
                "traversal": traversal,
                "candidate_w": values.get(key, float("nan")),
                "norm_cutwidth": cutwidths.get(key, float("nan")),
            }
        )
    features = pd.DataFrame(records)
    df = df.merge(
        features, on=["canonical_smiles", "tokenizer", "traversal"], how="left"
    )
    df["scaffold"] = df["canonical_smiles"].map(payload["scaffolds"]).fillna("")
    fold_map = assign_scaffold_folds(df["scaffold"].unique())
    df["fold"] = df["scaffold"].map(fold_map)
    df["legacy_composite"] = (
        0.45 * df["norm_edge_span"]
        + 0.25 * df["norm_bandwidth"]
        + 0.30 * df["boltzmann_3d_distortion"]
    )
    return df


def assign_scaffold_folds(scaffolds: Iterable[str], n_folds: int = 5) -> dict[str, int]:
    unique = sorted({str(scaffold) for scaffold in scaffolds})
    if not unique:
        return {}
    n_folds = max(2, min(int(n_folds), len(unique)))
    return {scaffold: idx % n_folds for idx, scaffold in enumerate(unique)}


# ---------------------------------------------------------------------------
# CLI reporting
# ---------------------------------------------------------------------------


def _load_baseline(path: Path) -> float:
    if path.exists():
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            return float(payload["baseline_metric"])
        except Exception:  # noqa: BLE001
            return float("nan")
    return float("nan")


def _write_baseline(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=str(REPO_ROOT), text=True
        ).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def _append_tsv(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = "iter\tcommit\tval_metric\tinvariants\tparam_count\truntime_sec\tdescription\n"
    if not path.exists():
        path.write_text(header, encoding="utf-8")
    commit = _git_commit()
    with path.open("a", encoding="utf-8") as handle:
        handle.write(
            "{iter}\t{commit}\t{val:.6f}\t{inv}\t{params}\t{runtime:.4f}\t{desc}\n".format(
                iter=row.get("iter", 0),
                commit=commit,
                val=row["val_metric"],
                inv="true" if row["invariants_pass"] else "false",
                params=row["param_count"],
                runtime=row["runtime_sec"],
                desc=row.get("description", ""),
            )
        )


def _legacy_comparison(
    table: dict[str, dict[str, float]], val_metric: float
) -> tuple[bool, bool, float, float]:
    """Return ``(beats_all, beats_composite, delta_composite, composite_value)``."""
    legacy_names = list(LEGACY_METRICS) + [LEGACY_COMPOSITE]
    legacy_values = {name: table[name]["val_metric"] for name in legacy_names if name in table}
    best_legacy = max(legacy_values.values()) if legacy_values else float("-inf")
    beats_all = bool(legacy_values) and val_metric > best_legacy
    composite_value = legacy_values.get(LEGACY_COMPOSITE, float("nan"))
    beats_composite = bool(math.isfinite(composite_value) and val_metric > composite_value)
    delta_composite = (
        val_metric - composite_value if math.isfinite(composite_value) else float("nan")
    )
    return beats_all, beats_composite, delta_composite, composite_value


def _emit_main(
    *,
    metric_name: str,
    family: str,
    candidate_scores: dict[str, float],
    table: dict[str, dict[str, float]],
    invariants_pass: bool,
    param_count: int,
    ms_per_mol: float,
    baseline_metric: float,
    runtime_sec: float,
    ast_errors: Sequence[str],
    param_errors: Sequence[str],
    axiom_details: dict[str, Any],
) -> None:
    val_metric = candidate_scores["val_metric"]
    if math.isfinite(baseline_metric) and baseline_metric != 0.0 and math.isfinite(val_metric):
        delta_pct = (val_metric - baseline_metric) / abs(baseline_metric) * 100.0
    else:
        delta_pct = float("nan")

    legacy_names = list(LEGACY_METRICS) + [LEGACY_COMPOSITE]
    (
        beats_all,
        beats_composite,
        delta_composite,
        composite_value,
    ) = _legacy_comparison(table, val_metric)

    print(f"metric_name: {metric_name}")
    print(f"family: {family}")
    print("legacy_metric_table:")
    for name in legacy_names + ["candidate"]:
        if name not in table:
            continue
        scores = table[name]
        print(
            "  {name}: val_metric={val:.6f} scaffold_abs_rho={sa:.6f} "
            "scaffold_exc_rho={se:.6f} loto_abs_rho={la:.6f} loto_exc_rho={le:.6f} "
            "within_abs_rho={wa:.6f} within_exc_rho={we:.6f}".format(
                name=name,
                val=scores["val_metric"],
                sa=scores["scaffold_abs_rho"],
                se=scores["scaffold_exc_rho"],
                la=scores["loto_abs_rho"],
                le=scores["loto_exc_rho"],
                wa=scores["within_abs_rho"],
                we=scores["within_exc_rho"],
            )
        )

    print("invariant_details:")
    print(f"  ast_errors: {list(ast_errors)}")
    print(f"  param_errors: {list(param_errors)}")
    print(f"  axiom_failures: {axiom_details.get('failures', [])}")

    print(f"val_metric: {val_metric:.6f}")
    print(f"baseline_metric: {baseline_metric:.6f}")
    print(f"delta_pct: {delta_pct:.6f}")
    print(f"invariants_pass: {'true' if invariants_pass else 'false'}")
    print(f"flops_or_ms_per_mol: {ms_per_mol:.6f}")
    print(f"scaffold_cv_abs_rho: {candidate_scores['scaffold_abs_rho']:.6f}")
    print(f"scaffold_cv_exc_rho: {candidate_scores['scaffold_exc_rho']:.6f}")
    print(f"scaffold_cv_abs_r2: {candidate_scores['scaffold_abs_r2']:.6f}")
    print(f"scaffold_cv_exc_r2: {candidate_scores['scaffold_exc_r2']:.6f}")
    print(f"scaffold_cv_abs_rho_ci_lo: {candidate_scores.get('scaffold_abs_rho_ci_lo', float('nan')):.6f}")
    print(f"scaffold_cv_abs_rho_ci_hi: {candidate_scores.get('scaffold_abs_rho_ci_hi', float('nan')):.6f}")
    print(f"scaffold_cv_exc_rho_ci_lo: {candidate_scores.get('scaffold_exc_rho_ci_lo', float('nan')):.6f}")
    print(f"scaffold_cv_exc_rho_ci_hi: {candidate_scores.get('scaffold_exc_rho_ci_hi', float('nan')):.6f}")
    print(f"loto_cv_abs_rho: {candidate_scores['loto_abs_rho']:.6f}")
    print(f"loto_cv_exc_rho: {candidate_scores['loto_exc_rho']:.6f}")
    print(f"loto_cv_abs_r2: {candidate_scores['loto_abs_r2']:.6f}")
    print(f"loto_cv_exc_r2: {candidate_scores['loto_exc_r2']:.6f}")
    print(f"within_mol_abs_rho: {candidate_scores['within_abs_rho']:.6f}")
    print(f"within_mol_exc_rho: {candidate_scores['within_exc_rho']:.6f}")
    print(f"within_mol_abs_r2: {candidate_scores['within_abs_r2']:.6f}")
    print(f"within_mol_exc_r2: {candidate_scores['within_exc_r2']:.6f}")
    print(f"param_count: {param_count}")
    print(f"beats_legacy_composite: {'true' if beats_composite else 'false'}")
    print(f"beats_all_legacy: {'true' if beats_all else 'false'}")
    print(f"delta_vs_legacy_composite: {delta_composite:.6f}")
    print(f"legacy_composite_val_metric: {composite_value:.6f}")
    print(f"runtime_sec: {runtime_sec:.4f}")


def _print_breakdown(breakdown: dict[str, dict[str, float]]) -> None:
    print("breakdown_scaffold_within:")
    for name, scores in breakdown.items():
        print(
            "  {name}: scaffold_abs_rho={sa:.6f} scaffold_abs_r2={sar:.6f} "
            "scaffold_exc_rho={se:.6f} within_abs_rho={wa:.6f} "
            "within_abs_r2={war:.6f} within_exc_rho={we:.6f}".format(
                name=name,
                sa=scores.get("scaffold_abs_rho", float("nan")),
                sar=scores.get("scaffold_abs_r2", float("nan")),
                se=scores.get("scaffold_exc_rho", float("nan")),
                wa=scores.get("within_abs_rho", float("nan")),
                war=scores.get("within_abs_r2", float("nan")),
                we=scores.get("within_exc_rho", float("nan")),
            )
        )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Immutable Stage 3 metric autoresearch evaluator."
    )
    parser.add_argument("--input-parquet", type=Path, default=DEFAULT_INPUT_PARQUET)
    parser.add_argument("--cache-path", type=Path, default=None)
    parser.add_argument("--baseline-path", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--candidate", type=Path, default=CANDIDATE_PATH)
    parser.add_argument("--build-cache", action="store_true")
    parser.add_argument("--rebuild-cache", action="store_true")
    parser.add_argument("--init-baseline", action="store_true")
    parser.add_argument(
        "--require-beats-all",
        action="store_true",
        help="Fail closed unless the candidate beats every legacy metric.",
    )
    parser.add_argument("--results-tsv", type=Path, default=None)
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--n-bootstrap", type=int, default=200)
    parser.add_argument("--n-confs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--jobs", type=int, default=1)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    t_start = time.perf_counter()
    try:
        _assert_not_test_path(args.input_parquet)
        _assert_not_test_path(args.candidate)
        if args.cache_path is not None:
            _assert_not_test_path(args.cache_path)
        _assert_not_test_path(args.baseline_path)

        if args.build_cache:
            payload = build_cache(
                args.input_parquet,
                Path(args.cache_path) if args.cache_path is not None else LOCAL_CACHE,
                n_confs=args.n_confs,
                seed=args.seed,
                jobs=args.jobs,
            )
            print(
                f"cache_built: {payload['meta']['n_entries']} entries "
                f"({payload['meta']['n_molecules']} molecules) at "
                f"{args.cache_path or LOCAL_CACHE}"
            )
            return 0

        payload, cache_path = load_or_build_cache(
            args.input_parquet,
            args.cache_path,
            n_confs=args.n_confs,
            seed=args.seed,
            jobs=args.jobs,
            rebuild=args.rebuild_cache,
        )

        source = args.candidate.read_text(encoding="utf-8")
        ast_errors = ast_lint_candidate(source)
        candidate = _load_candidate(args.candidate)
        param_errors = check_params(getattr(candidate, "PARAMS", None))
        params = getattr(candidate, "PARAMS", {}) if isinstance(getattr(candidate, "PARAMS", None), dict) else {}

        values, cutwidths = _entry_values(candidate, payload["entries"])
        candidate_values = list(values.values())

        axiom_ok, axiom_details = run_axiom_checks(
            candidate,
            payload["entries"],
            candidate_values,
            n_confs=min(int(args.n_confs), 1),
            seed=args.seed,
        )
        ms_per_mol = float(axiom_details.get("ms_per_mol", float("inf")))

        frame = _prepare_frame(args.input_parquet, payload, values, cutwidths)
        contexts = _build_contexts(frame)
        candidate_scores = _core_scores(
            contexts,
            "candidate_w",
            want_ci=True,
            n_bootstrap=int(args.n_bootstrap),
            seed=args.seed,
        )

        table: dict[str, dict[str, float]] = {}
        for name in list(LEGACY_METRICS) + [LEGACY_COMPOSITE]:
            if name in frame.columns:
                table[name] = _core_scores(contexts, name)
        table["candidate"] = candidate_scores
        val_metric = candidate_scores["val_metric"]
        (
            beats_all_legacy,
            beats_legacy_composite,
            delta_vs_legacy_composite,
            legacy_composite_val_metric,
        ) = _legacy_comparison(table, val_metric)

        breakdown: dict[str, dict[str, float]] = {}
        for target in TARGET_NAMES:
            subset = frame[frame["target_name"].astype(str) == target]
            if subset.empty:
                continue
            breakdown[f"target={target}"] = _core_scores(_build_contexts(subset), "candidate_w")
        for pos_enc, mode in ARCH_NAMES:
            subset = frame[
                (frame["arch_pos_enc"].astype(str) == pos_enc)
                & (frame["arch_mode"].astype(str) == mode)
            ]
            if subset.empty:
                continue
            breakdown[f"arch={pos_enc}__{mode}"] = _core_scores(
                _build_contexts(subset), "candidate_w"
            )

        invariants_pass = (
            len(ast_errors) == 0 and len(param_errors) == 0 and axiom_ok
        )
        if args.require_beats_all and not beats_all_legacy:
            sys.stderr.write(
                "[eval_stage3_metric] FAIL-CLOSED: --require-beats-all requested "
                "but candidate does not beat every legacy metric.\n"
            )
            invariants_pass = False

        if args.init_baseline:
            _write_baseline(
                args.baseline_path,
                {
                    "metric_name": getattr(candidate, "METRIC_NAME", "unknown"),
                    "family": getattr(candidate, "FAMILY", "unknown"),
                    "params": {str(k): float(v) for k, v in params.items()},
                    "baseline_metric": val_metric,
                    "invariants_pass": invariants_pass,
                    "cache_path": str(cache_path),
                    "input_parquet": str(args.input_parquet),
                },
            )
        baseline_metric = _load_baseline(args.baseline_path) if not args.init_baseline else val_metric

        runtime_sec = time.perf_counter() - t_start

        _print_breakdown(breakdown)
        _emit_main(
            metric_name=str(getattr(candidate, "METRIC_NAME", "unknown")),
            family=str(getattr(candidate, "FAMILY", "unknown")),
            candidate_scores=candidate_scores,
            table=table,
            invariants_pass=invariants_pass,
            param_count=len(params),
            ms_per_mol=ms_per_mol,
            baseline_metric=baseline_metric,
            runtime_sec=runtime_sec,
            ast_errors=ast_errors,
            param_errors=param_errors,
            axiom_details=axiom_details,
        )

        if args.json_out is not None:
            payload_out = {
                "metric_name": getattr(candidate, "METRIC_NAME", "unknown"),
                "family": getattr(candidate, "FAMILY", "unknown"),
                "params": params,
                "param_count": len(params),
                "val_metric": val_metric,
                "baseline_metric": baseline_metric,
                "invariants_pass": invariants_pass,
                "beats_all_legacy": beats_all_legacy,
                "beats_legacy_composite": beats_legacy_composite,
                "legacy_composite_val_metric": legacy_composite_val_metric,
                "delta_vs_legacy_composite": delta_vs_legacy_composite,
                "require_beats_all": bool(args.require_beats_all),
                "ms_per_mol": ms_per_mol,
                "runtime_sec": runtime_sec,
                "ast_errors": ast_errors,
                "param_errors": param_errors,
                "axiom_details": axiom_details,
                "candidate_scores": candidate_scores,
                "legacy_table": table,
                "breakdown": breakdown,
            }
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(
                json.dumps(_json_safe(payload_out), indent=2) + "\n", encoding="utf-8"
            )

        if args.results_tsv is not None:
            _append_tsv(
                args.results_tsv,
                {
                    "iter": 0,
                    "val_metric": val_metric,
                    "invariants_pass": invariants_pass,
                    "param_count": len(params),
                    "runtime_sec": runtime_sec,
                    "description": "stage3_init_baseline"
                    if args.init_baseline
                    else "stage3_eval",
                },
            )

        return 0 if invariants_pass else 1
    except Exception as exc:  # noqa: BLE001 - fail closed
        runtime_sec = time.perf_counter() - t_start
        print(f"val_metric: {float('inf'):.6f}")
        print(f"baseline_metric: {float('nan'):.6f}")
        print(f"delta_pct: {float('nan'):.6f}")
        print("invariants_pass: false")
        print(f"flops_or_ms_per_mol: {float('inf'):.6f}")
        print(f"param_count: 0")
        print("beats_legacy_composite: false")
        print("beats_all_legacy: false")
        print(f"runtime_sec: {runtime_sec:.4f}")
        sys.stderr.write(f"[eval_stage3_metric] ERROR: {exc}\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
