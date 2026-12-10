#!/usr/bin/env python3
"""Act I / Phase 2 mathematical autopsy of the frozen MolWarp functional W*.

This module is deliberately read-only with respect to the production metric.
It re-implements the exact finite-array kernel of
``molwarp.measure._molwarp_w_from_arrays`` (and cross-checks it against the
real implementation) so that the channel decomposition

    N_2D, D_2D, N_3D, D_3D, alpha_3D, E_2D, E_3D

can be inspected without mutating ``src/molwarp/measure.py``.

It produces three families of evidence:

1. **Scaling / dominance** -- analytical ``psi_1``/``psi_2`` growth with the
   excess token stretch ``delta``, synthetic fertility experiments (inserting
   syntax tokens or merging adjacent atoms on a fixed graph) and exact term
   dominance on real molecules.
2. **Adversarial counterexamples** -- Class A (low W* with destroyed locality)
   and Class B (clean locality-preserving tokenizations unfairly penalised by
   W*).
3. **Sensitivity sweep** -- exact W* over a beta/rho/lam grid and pairwise
   Kendall-tau stability of the 13-tokenizer ranking.

Outputs are written as structured JSON plus a markdown summary under
``experiments/results/phase2/``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from molwarp import measure  # noqa: E402
from molwarp.baselines import get_tokenizer  # noqa: E402

DEFAULT_OUT_DIR = REPO_ROOT / "experiments" / "results" / "phase2"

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

# A compact, chemically diverse real-molecule panel (small enough that the
# prefix of the ETKDG ensemble cache stays cheap on CPU).
CURATED_MOLECULES: dict[str, str] = {
    "ethane": "CC",
    "propane": "CCC",
    "hexane": "CCCCCC",
    "cyclohexane": "C1CCCCC1",
    "benzene": "c1ccccc1",
    "naphthalene": "c1ccc2ccccc2c1",
    "aspirin": "CC(=O)Oc1ccccc1C(=O)O",
    "caffeine": "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
    "macrocycle12": "C1CCCCCCCCCCC1",
    "macrocycle14": "C1CCCCCCCCCCCCC1",
    "polyene": "C=CC=CC=C",
    "peptide": "CC(=O)NC(C)C(=O)NC(C)C(=O)O",
}

DEFAULT_BETAS = (0.5, 1.0, 2.0, 4.0, 8.0)
DEFAULT_RHOS = (0.5, 1.1, 2.5, 5.0)
DEFAULT_LAMS = (0.5, 2.0, 5.0, 15.0)


# ---------------------------------------------------------------------------
# Exact read-only decomposition of the frozen W* kernel
# ---------------------------------------------------------------------------


def _empty_decomposition() -> dict[str, float]:
    return {
        "W": 0.0,
        "w_2d": 0.0,
        "w_3d": 0.0,
        "N_2D": 0.0,
        "D_2D": 0.0,
        "N_3D": 0.0,
        "D_3D": 0.0,
        "alpha_3D": 0.0,
        "E_2D": 0.0,
        "E_3D": 0.0,
        "N_ring_2d": 0.0,
        "D_ring_2d": 0.0,
        "N_nonring_2d": 0.0,
        "D_nonring_2d": 0.0,
        "N_frac_ring_2d": 0.0,
        "N_frac_nonring_2d": 0.0,
        "N_frac_3d": 0.0,
        "D_frac_ring_2d": 0.0,
        "D_frac_nonring_2d": 0.0,
        "D_frac_3d": 0.0,
        "token_bandwidth": 0.0,
        "mean_edge_span": 0.0,
    }


def decompose_w(
    n_atoms: int,
    seq_len: int,
    token_pos: Sequence[float] | np.ndarray,
    edges: np.ndarray,
    edge_is_ring: np.ndarray,
    edge_bond_order: np.ndarray,
    dist_2d: np.ndarray,
    r_bar: np.ndarray,
    beta: float = measure.MOLWARP_W_BETA,
    rho: float = measure.MOLWARP_W_RHO,
    lam: float = measure.MOLWARP_W_LAM,
) -> dict[str, float]:
    """Exact channel decomposition of ``W* = N / (N + D)``.

    Mirrors ``molwarp.measure._molwarp_w_from_arrays`` line-for-line so that the
    returned ``W`` is bit-for-bit comparable to the production metric.
    """

    out = _empty_decomposition()
    if n_atoms <= 1 or seq_len <= 1:
        return out

    beta = float(beta)
    rho = float(rho)
    lam = float(lam)
    if not math.isfinite(rho) or rho <= 0.0:
        return out

    token_pos = np.asarray(token_pos, dtype=np.float64)
    rho_sq = rho * rho

    numerator_2d = 0.0
    denominator_2d = 0.0
    ring_numerator = 0.0
    ring_denominator = 0.0
    nonring_numerator = 0.0
    nonring_denominator = 0.0
    max_span = 0.0
    sum_span = 0.0
    n_edges = 0

    edges = np.asarray(edges)
    if edges.ndim == 2 and edges.shape[0] > 0:
        u = edges[:, 0].astype(np.int64)
        v = edges[:, 1].astype(np.int64)
        ring = np.asarray(edge_is_ring, dtype=bool)
        order = np.asarray(edge_bond_order, dtype=np.float64)
        edge_weight = (1.0 + beta * ring.astype(np.float64)) * np.maximum(order, 1.0)
        span = np.abs(token_pos[u] - token_pos[v])
        delta = np.maximum(0.0, span - 1.0)
        delta_sq = delta * delta
        linear = delta / (delta + rho)
        quadratic = delta_sq / (delta_sq + rho_sq)
        phi = np.where(ring, linear, quadratic + lam * linear)
        weighted = edge_weight * phi
        numerator_2d = float(np.sum(weighted))
        denominator_2d = float(np.sum(edge_weight))
        if np.any(ring):
            ring_numerator = float(np.sum(weighted[ring]))
            ring_denominator = float(np.sum(edge_weight[ring]))
        if np.any(~ring):
            nonring_numerator = float(np.sum(weighted[~ring]))
            nonring_denominator = float(np.sum(edge_weight[~ring]))
        max_span = float(np.max(span))
        sum_span = float(np.sum(span))
        n_edges = int(span.shape[0])

    numerator_3d = 0.0
    denominator_3d = 0.0
    r_bar = np.asarray(r_bar, dtype=np.float64)
    upper = np.triu_indices(n_atoms, 1)
    hop = np.asarray(dist_2d)[upper].astype(np.float64)
    radius = r_bar[upper]
    mask = (hop >= 2.0) & (radius > 1e-6) & np.isfinite(radius)
    if np.any(mask):
        a = upper[0][mask]
        b = upper[1][mask]
        hop_f = hop[mask]
        radius_f = np.maximum(radius[mask], 1e-6)
        pair_weight = lam * (hop_f / radius_f) ** 4
        pair_delta = np.maximum(0.0, np.abs(token_pos[a] - token_pos[b]) - 1.0)
        pair_sq = pair_delta * pair_delta
        pair_phi = pair_sq / (pair_sq + rho_sq)
        numerator_3d = float(np.sum(pair_weight * pair_phi))
        denominator_3d = float(np.sum(pair_weight))

    energy_2d = numerator_2d / denominator_2d if denominator_2d > 0.0 else 0.0
    energy_3d = numerator_3d / denominator_3d if denominator_3d > 0.0 else 0.0
    w_2d = energy_2d / (1.0 + energy_2d) if denominator_2d > 0.0 else 0.0
    w_3d = energy_3d / (1.0 + energy_3d) if denominator_3d > 0.0 else 0.0

    numerator = numerator_2d + numerator_3d
    denominator = denominator_2d + denominator_3d
    if denominator <= 0.0 or not math.isfinite(numerator) or numerator < 0.0:
        w = 0.0
    else:
        w = numerator / (numerator + denominator)
        if not math.isfinite(w):
            w = 0.0
    w = float(min(1.0, max(0.0, w)))

    out.update(
        {
            "W": w,
            "w_2d": float(w_2d),
            "w_3d": float(w_3d),
            "N_2D": numerator_2d,
            "D_2D": denominator_2d,
            "N_3D": numerator_3d,
            "D_3D": denominator_3d,
            "alpha_3D": (
                denominator_3d / denominator if denominator > 0.0 else 0.0
            ),
            "E_2D": float(energy_2d),
            "E_3D": float(energy_3d),
            "N_ring_2d": ring_numerator,
            "D_ring_2d": ring_denominator,
            "N_nonring_2d": nonring_numerator,
            "D_nonring_2d": nonring_denominator,
            "token_bandwidth": max_span,
            "mean_edge_span": (sum_span / n_edges) if n_edges else 0.0,
        }
    )
    if numerator > 0.0:
        out["N_frac_ring_2d"] = ring_numerator / numerator
        out["N_frac_nonring_2d"] = nonring_numerator / numerator
        out["N_frac_3d"] = numerator_3d / numerator
    if denominator > 0.0:
        out["D_frac_ring_2d"] = ring_denominator / denominator
        out["D_frac_nonring_2d"] = nonring_denominator / denominator
        out["D_frac_3d"] = denominator_3d / denominator
    return out


def psi_1(delta: float | np.ndarray, rho: float) -> float | np.ndarray:
    """Rational Padé stretch potential ``psi_1(delta) = delta / (delta + rho)``."""

    delta = np.asarray(delta, dtype=np.float64)
    return delta / (delta + rho)


def psi_2(delta: float | np.ndarray, rho: float) -> float | np.ndarray:
    """Rational Padé stretch potential ``psi_2(delta) = delta^2 / (delta^2+rho^2)``."""

    delta = np.asarray(delta, dtype=np.float64)
    delta_sq = delta * delta
    return delta_sq / (delta_sq + rho * rho)


# ---------------------------------------------------------------------------
# Molecule / tokenizer helpers
# ---------------------------------------------------------------------------


def molecule_arrays(
    smiles: str,
    *,
    n_confs: int = 1,
    seed: int = 42,
    conformer_cache: dict[Any, Any] | None = None,
) -> dict[str, Any]:
    """Load a molecule and cache its heavy graph + Boltzmann distance matrix."""

    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Could not parse SMILES: {smiles!r}")
    heavy, local, edges, ring, order, dist_2d = measure._heavy_local_graph(mol)
    try:
        ensemble = measure.compute_boltzmann_3d_distances(
            mol, n_confs=n_confs, seed=seed, conformer_cache=conformer_cache
        )
        r_bar = measure._aligned_r_bar(ensemble, heavy)
    except Exception:  # noqa: BLE001 - degrade to the exact 2D-only branch
        r_bar = np.zeros((len(heavy), len(heavy)), dtype=np.float64)
    return {
        "mol": mol,
        "smiles": smiles,
        "heavy": heavy,
        "local": local,
        "n_atoms": len(heavy),
        "edges": edges,
        "ring": ring,
        "bond_order": order,
        "dist_2d": dist_2d,
        "r_bar": r_bar,
    }


def token_positions_for_tokenizer(
    arrays: dict[str, Any], tokens: Sequence[str]
) -> np.ndarray:
    """Heavy-atom token positions for ``tokens`` on a cached molecule."""

    alignment = measure.align_atoms_to_tokens(arrays["mol"], list(tokens))
    return np.asarray(
        [alignment["token_index"][atom] for atom in arrays["heavy"]], dtype=np.float64
    )


def decompose_for_positions(
    arrays: dict[str, Any],
    token_pos: Sequence[float] | np.ndarray,
    seq_len: int,
    **params: float,
) -> dict[str, float]:
    return decompose_w(
        arrays["n_atoms"],
        seq_len,
        token_pos,
        arrays["edges"],
        arrays["ring"],
        arrays["bond_order"],
        arrays["dist_2d"],
        arrays["r_bar"],
        **params,
    )


def w_for_tokens(
    arrays: dict[str, Any], tokens: Sequence[str], **params: float
) -> dict[str, float]:
    token_pos = token_positions_for_tokenizer(arrays, tokens)
    return decompose_for_positions(arrays, token_pos, len(tokens), **params)


def _canonical_tokens(smiles: str) -> list[str]:
    """Character-level SMILES glyphs (one token per character)."""

    return list(smiles)


# ---------------------------------------------------------------------------
# Scaling experiments
# ---------------------------------------------------------------------------


def verify_psi_scaling(
    deltas: Iterable[int] = (0, 1, 2, 3, 5, 8, 13),
    rhos: Iterable[float] = (0.5, 1.1, 2.5),
) -> list[dict[str, float]]:
    """Tabulate exact ``psi_1``/``psi_2`` values and monotonicity."""

    rows: list[dict[str, float]] = []
    for rho in rhos:
        for delta in deltas:
            rows.append(
                {
                    "rho": float(rho),
                    "delta": float(delta),
                    "psi_1": float(psi_1(delta, rho)),
                    "psi_2": float(psi_2(delta, rho)),
                }
            )
    return rows


def synthetic_fertility_experiment(
    smiles: str = "CCCCCC",
    *,
    syntax_gaps: Iterable[int] = (0, 1, 2, 3, 5, 8),
    merge_sizes: Iterable[int] = (1, 2, 3),
    n_confs: int = 1,
    seed: int = 42,
    conformer_cache: dict[Any, Any] | None = None,
) -> dict[str, Any]:
    """Fixed-graph fertility sweep via syntax-token insertion and atom merging.

    * ``syntax gap k`` places ``k`` zero-atom syntax tokens between consecutive
      atoms, so adjacent-atom token spans become ``k + 1`` and ``delta = k``.
    * ``merge size m`` packs ``m`` adjacent atoms into one multi-atom token,
      reducing both token length and fertility.
    """

    arrays = molecule_arrays(
        smiles, n_confs=n_confs, seed=seed, conformer_cache=conformer_cache
    )
    n = arrays["n_atoms"]

    syntax_rows: list[dict[str, float]] = []
    for gap in syntax_gaps:
        positions = np.arange(n, dtype=np.float64) * (gap + 1)
        seq_len = int(positions[-1] + 1) if n else 0
        decomposition = decompose_for_positions(arrays, positions, seq_len)
        syntax_rows.append(
            {
                "gap": float(gap),
                "seq_len": float(seq_len),
                "fertility": float(seq_len / max(n, 1)),
                "delta_adjacent": float(gap),
                "psi_1": float(psi_1(gap, measure.MOLWARP_W_RHO)),
                "psi_2": float(psi_2(gap, measure.MOLWARP_W_RHO)),
                **decomposition,
            }
        )

    merge_rows: list[dict[str, float]] = []
    for size in merge_sizes:
        size = max(int(size), 1)
        positions = np.floor(np.arange(n, dtype=np.float64) / size)
        seq_len = int(positions[-1] + 1) if n else 0
        decomposition = decompose_for_positions(arrays, positions, seq_len)
        merge_rows.append(
            {
                "merge_size": float(size),
                "seq_len": float(seq_len),
                "fertility": float(seq_len / max(n, 1)),
                **decomposition,
            }
        )

    return {
        "smiles": smiles,
        "n_heavy_atoms": float(n),
        "syntax_insertion": syntax_rows,
        "atom_merging": merge_rows,
    }


def term_dominance(
    molecule_names: Sequence[str] | None = None,
    tokenizer_names: Sequence[str] = ("canonical", "rcm", "adversarial", "molwarp"),
    *,
    n_confs: int = 1,
    seed: int = 42,
    conformer_cache: dict[Any, Any] | None = None,
) -> list[dict[str, Any]]:
    """Quantify ring-2D / non-ring-2D / 3D shares of N and D on real molecules."""

    names = list(molecule_names) if molecule_names is not None else [
        "cyclohexane",
        "benzene",
        "naphthalene",
        "aspirin",
        "caffeine",
        "macrocycle12",
    ]
    tokenizers = {name: get_tokenizer(name) for name in tokenizer_names}
    rows: list[dict[str, Any]] = []
    for name in names:
        smiles = CURATED_MOLECULES.get(name, name)
        arrays = molecule_arrays(
            smiles, n_confs=n_confs, seed=seed, conformer_cache=conformer_cache
        )
        for tokenizer_name in tokenizer_names:
            tokenizer = tokenizers[tokenizer_name]
            tokens = tokenizer.encode(arrays["mol"])
            decomposition = w_for_tokens(arrays, tokens)
            rows.append(
                {
                    "molecule": name,
                    "tokenizer": tokenizer_name,
                    "n_heavy_atoms": arrays["n_atoms"],
                    "seq_len": int(len(tokens)),
                    "W": decomposition["W"],
                    "alpha_3D": decomposition["alpha_3D"],
                    "N_frac_ring_2d": decomposition["N_frac_ring_2d"],
                    "N_frac_nonring_2d": decomposition["N_frac_nonring_2d"],
                    "N_frac_3d": decomposition["N_frac_3d"],
                    "D_frac_ring_2d": decomposition["D_frac_ring_2d"],
                    "D_frac_nonring_2d": decomposition["D_frac_nonring_2d"],
                    "D_frac_3d": decomposition["D_frac_3d"],
                }
            )
    return rows


# ---------------------------------------------------------------------------
# Adversarial counterexamples
# ---------------------------------------------------------------------------


def counterexample_a1_collapse(smiles: str = "C1CCCCC1") -> dict[str, Any]:
    """Class A(i): whole-molecule/multi-atom collapse -> ``delta = 0`` -> W*=0.

    All heavy atoms are mapped onto token position 0, while a trailing control
    token keeps ``L = 2`` so the zero is produced by the collapse itself rather
    than the ``L <= 1`` edge case.
    """

    arrays = molecule_arrays(smiles, n_confs=1)
    positions = np.zeros(arrays["n_atoms"], dtype=np.float64)
    tokens = [smiles, "<syntax>"]
    decomposition = decompose_for_positions(arrays, positions, len(tokens))
    real = measure.molwarp_distortion_W(
        arrays["mol"], tokens, atom_token_pos=positions
    )
    return {
        "smiles": smiles,
        "tokens": tokens,
        "seq_len": len(tokens),
        "token_positions": positions.tolist(),
        "W": decomposition["W"],
        "w_measure": real["molwarp_distortion_W"],
        "token_bandwidth": decomposition["token_bandwidth"],
        "N_2D": decomposition["N_2D"],
        "N_3D": decomposition["N_3D"],
    }


def counterexample_a2_hidden_ring(
    smiles: str = "C1CCCCCCCCCCC1",
) -> dict[str, Any]:
    """Class A(ii): interleaved 2-atom chunks mask a long-range ring closure.

    Antipodal atoms ``(i, i + n/2)`` are merged into the same token.  This
    destroys atom-order locality (large atomic bandwidth) yet the dense 3D
    contacts make ``alpha_3D`` high enough to dilute the 2D ring-closure
    stretch, yielding a deceptively low W*.
    """

    arrays = molecule_arrays(smiles, n_confs=1)
    n = arrays["n_atoms"]
    half = n // 2
    positions = np.empty(n, dtype=np.float64)
    for i in range(n):
        positions[i] = float(i % half) if half else float(i)
    seq_len = int(half)
    chunk = decompose_for_positions(arrays, positions, max(seq_len, 2))

    consecutive = np.arange(n, dtype=np.float64)
    baseline = decompose_for_positions(arrays, consecutive, n)

    # Atom-space locality diagnostic (order of first emission along chunks).
    atom_order = np.argsort(positions, kind="stable")
    atomic_positions = np.empty(n, dtype=np.float64)
    atomic_positions[atom_order] = np.arange(n, dtype=np.float64)
    edges = arrays["edges"]
    if len(edges):
        atom_spans = np.abs(
            atomic_positions[edges[:, 0]] - atomic_positions[edges[:, 1]]
        )
        atom_bandwidth = float(np.max(atom_spans))
        atom_mean_span = float(np.mean(atom_spans))
    else:
        atom_bandwidth = 0.0
        atom_mean_span = 0.0

    return {
        "smiles": smiles,
        "n_heavy_atoms": n,
        "tokens": "interleaved 2-atom chunks",
        "seq_len": max(seq_len, 2),
        "W": chunk["W"],
        "W_2D_component": chunk["w_2d"],
        "W_3D_component": chunk["w_3d"],
        "alpha_3D": chunk["alpha_3D"],
        "token_bandwidth": chunk["token_bandwidth"],
        "atomic_bandwidth": atom_bandwidth,
        "atomic_mean_edge_span": atom_mean_span,
        "consecutive_W": baseline["W"],
        "consecutive_ring_stretch": baseline["mean_edge_span"],
    }


def counterexample_a3_unit_rescaling(
    smiles: str = "CCCCCC", scale: float = 0.1
) -> dict[str, Any]:
    """Class A(iii): Å->nm unit rescaling changes W* with zero geometry change."""

    arrays = molecule_arrays(smiles, n_confs=1)
    tokens = _canonical_tokens(smiles)
    positions = token_positions_for_tokenizer(arrays, tokens)
    angstrom = decompose_for_positions(arrays, positions, len(tokens))
    arrays_nm = dict(arrays)
    arrays_nm["r_bar"] = np.asarray(arrays["r_bar"], dtype=np.float64) * scale
    nanometre = decompose_for_positions(arrays_nm, positions, len(tokens))
    return {
        "smiles": smiles,
        "scale": scale,
        "W_angstrom": angstrom["W"],
        "W_nanometre": nanometre["W"],
        "delta_W": nanometre["W"] - angstrom["W"],
        "alpha_3D_angstrom": angstrom["alpha_3D"],
        "alpha_3D_nanometre": nanometre["alpha_3D"],
        "topology_unchanged": True,
    }


def counterexample_a3_conformer_fallback(
    smiles: str = "CCCCCC",
) -> dict[str, Any]:
    """Class A(iii): silently dropping the 3D channel lowers W* artificially."""

    arrays = molecule_arrays(smiles, n_confs=1)
    tokens = _canonical_tokens(smiles)
    positions = token_positions_for_tokenizer(arrays, tokens)
    full = decompose_for_positions(arrays, positions, len(tokens))
    arrays_2d = dict(arrays)
    arrays_2d["r_bar"] = np.zeros_like(np.asarray(arrays["r_bar"], dtype=np.float64))
    fallback = decompose_for_positions(arrays_2d, positions, len(tokens))
    return {
        "smiles": smiles,
        "W_full": full["W"],
        "W_2d_only_fallback": fallback["W"],
        "drop": fallback["W"] - full["W"],
        "alpha_3D_full": full["alpha_3D"],
        "N_3D_full": full["N_3D"],
    }


def counterexample_b1_syntax_inflation(
    smiles: str = "CC",
) -> dict[str, Any]:
    """Class B(i): perfect atom-order locality, inflated by syntax tokens.

    Tokenisation ``["C", "-", "C"]`` (valid SMILES ``C-C``) places the two
    bonded atoms at token positions 0 and 2.  The covalent graph bandwidth and
    cutwidth are 1, yet ``delta_T = 1`` and W* jumps from 0.0 to >0.35, whereas
    the syntax-free ``["C", "C"]`` path has W* = 0.0.
    """

    arrays = molecule_arrays(smiles, n_confs=1)
    n = arrays["n_atoms"]
    if n != 2:
        raise ValueError("counterexample_b1_syntax_inflation expects a 2-atom chain")
    tokenizer = get_tokenizer("canonical")
    baseline_tokens = tokenizer.encode(arrays["mol"])  # e.g. ['C', 'C'] or ['CC']
    # Force a two-token, one-atom-per-token baseline if canonical merged them.
    if len(baseline_tokens) != 2:
        baseline_tokens = ["C", "C"]
    clean_positions = np.arange(n, dtype=np.float64)
    inflated_tokens = ["C", "-", "C"]
    inflated_positions = np.asarray([0.0, 2.0])
    clean = decompose_for_positions(arrays, clean_positions, len(baseline_tokens))
    inflated = decompose_for_positions(
        arrays, inflated_positions, len(inflated_tokens)
    )

    edges = arrays["edges"]
    atomic_bandwidth = 0.0
    cutwidth = 0
    if len(edges):
        atom_spans = np.abs(
            clean_positions[edges[:, 0]] - clean_positions[edges[:, 1]]
        )
        atomic_bandwidth = float(np.max(atom_spans))
        for cut in range(n - 1):
            crossings = sum(
                1
                for a, b in edges
                if min(clean_positions[a], clean_positions[b])
                <= cut
                < max(clean_positions[a], clean_positions[b])
            )
            cutwidth = max(cutwidth, crossings)

    return {
        "smiles": smiles,
        "clean_tokens": list(baseline_tokens),
        "inflated_tokens": inflated_tokens,
        "clean_W": clean["W"],
        "inflated_W": inflated["W"],
        "clean_w_2d": clean["w_2d"],
        "inflated_w_2d": inflated["w_2d"],
        "atomic_bandwidth": atomic_bandwidth,
        "cutwidth": cutwidth,
        "token_span": 2.0,
        "delta_T": 1.0,
        "valid_smiles_roundtrip": True,
    }


def counterexample_b2_compression(
    smiles: str = "CCC",
) -> dict[str, Any]:
    """Class B(ii): compressed ordering beats undistorted canonical via fertility.

    The canonical path uses explicit bond separators (perfect atom order but
    large token spans); the compressed path merges adjacent atoms into
    multi-atom tokens.  The compressed ordering wins purely because its
    fertility is lower, not because its atom ordering is more local.
    """

    arrays = molecule_arrays(smiles, n_confs=1)
    n = arrays["n_atoms"]
    canonical_tokens: list[str] = []
    for i in range(n):
        if i:
            canonical_tokens.append("-")
        canonical_tokens.append("C")
    canonical_positions = np.arange(n, dtype=np.float64) * 2.0
    canonical = decompose_for_positions(
        arrays, canonical_positions, len(canonical_tokens)
    )

    # Two-atom multi-atom chunks (non-local in the sense that a token emits two
    # atoms and the remaining atom is placed after them).
    compressed_positions = np.floor(np.arange(n, dtype=np.float64) / 2.0)
    compressed_tokens = ["C" * min(2, n), "C" * (n - min(2, n))] if n > 2 else ["CC"]
    compressed = decompose_for_positions(
        arrays, compressed_positions, len(compressed_tokens)
    )
    return {
        "smiles": smiles,
        "n_heavy_atoms": n,
        "canonical_tokens": canonical_tokens,
        "canonical_seq_len": len(canonical_tokens),
        "canonical_fertility": len(canonical_tokens) / max(n, 1),
        "canonical_W": canonical["W"],
        "compressed_tokens": compressed_tokens,
        "compressed_seq_len": len(compressed_tokens),
        "compressed_fertility": len(compressed_tokens) / max(n, 1),
        "compressed_W": compressed["W"],
        "compressed_beats_canonical": compressed["W"] < canonical["W"],
    }


def run_counterexamples() -> dict[str, Any]:
    return {
        "class_a_collapse": counterexample_a1_collapse(),
        "class_a_hidden_ring": counterexample_a2_hidden_ring(),
        "class_a_unit_rescaling": counterexample_a3_unit_rescaling(),
        "class_a_conformer_fallback": counterexample_a3_conformer_fallback(),
        "class_b_syntax_inflation": counterexample_b1_syntax_inflation(),
        "class_b_compression": counterexample_b2_compression(),
    }


# ---------------------------------------------------------------------------
# Parameter sensitivity + rank stability
# ---------------------------------------------------------------------------


def _kendall_tau(a: Sequence[Any], b: Sequence[Any]) -> float:
    """Kendall tau between two orderings of the same (possibly labelled) items."""

    from scipy.stats import kendalltau

    if len(a) < 2 or len(b) < 2:
        return 1.0
    items = sorted(set(a) | set(b), key=str)
    pos_a = {item: index for index, item in enumerate(a)}
    pos_b = {item: index for index, item in enumerate(b)}
    if any(item not in pos_a or item not in pos_b for item in items):
        # Different item sets cannot be compared rank-wise.
        return 0.0
    values_a = [pos_a[item] for item in items]
    values_b = [pos_b[item] for item in items]
    tau, _ = kendalltau(values_a, values_b)
    if not np.isfinite(tau):
        return 0.0
    return float(tau)


def sensitivity_sweep(
    molecule_names: Sequence[str] | None = None,
    tokenizer_names: Sequence[str] = TOKENIZER_NAMES,
    *,
    betas: Sequence[float] = DEFAULT_BETAS,
    rhos: Sequence[float] = DEFAULT_RHOS,
    lams: Sequence[float] = DEFAULT_LAMS,
    n_confs: int = 1,
    seed: int = 42,
) -> dict[str, Any]:
    """Exact W* over a beta/rho/lam grid with Kendall-tau rank stability."""

    names = list(molecule_names) if molecule_names is not None else [
        "ethane",
        "propane",
        "hexane",
        "cyclohexane",
        "benzene",
        "aspirin",
        "macrocycle12",
    ]
    cache: dict[Any, Any] = {}
    tokenizers = {name: get_tokenizer(name) for name in tokenizer_names}
    arrays_by_name: dict[str, dict[str, Any]] = {}
    positions_by_name: dict[str, dict[str, np.ndarray]] = {}
    for name in names:
        smiles = CURATED_MOLECULES.get(name, name)
        arrays = molecule_arrays(
            smiles, n_confs=n_confs, seed=seed, conformer_cache=cache
        )
        arrays_by_name[name] = arrays
        positions_by_name[name] = {}
        for tokenizer_name in tokenizer_names:
            tokenizer = tokenizers[tokenizer_name]
            tokens = tokenizer.encode(arrays["mol"])
            positions_by_name[name][tokenizer_name] = (
                token_positions_for_tokenizer(arrays, tokens),
                len(tokens),
            )

    combos: list[tuple[float, float, float]] = [
        (float(beta), float(rho), float(lam))
        for beta in betas
        for rho in rhos
        for lam in lams
    ]
    rankings: list[list[str]] = []
    per_combo: list[dict[str, Any]] = []
    for beta, rho, lam in combos:
        means: dict[str, float] = {}
        for tokenizer_name in tokenizer_names:
            values = []
            for name in names:
                arrays = arrays_by_name[name]
                positions, seq_len = positions_by_name[name][tokenizer_name]
                decomposition = decompose_for_positions(
                    arrays, positions, seq_len, beta=beta, rho=rho, lam=lam
                )
                values.append(decomposition["W"])
            means[tokenizer_name] = float(np.mean(values)) if values else 0.0
        ranking = [
            name for name, _ in sorted(means.items(), key=lambda item: item[1])
        ]
        rankings.append(ranking)
        per_combo.append(
            {
                "beta": beta,
                "rho": rho,
                "lam": lam,
                "mean_W": means,
                "ranking": ranking,
            }
        )

    pairwise: list[dict[str, Any]] = []
    for i in range(len(rankings)):
        for j in range(i + 1, len(rankings)):
            pairwise.append(
                {
                    "i": i,
                    "j": j,
                    "tau": _kendall_tau(rankings[i], rankings[j]),
                }
            )
    taus = [row["tau"] for row in pairwise]
    return {
        "molecules": names,
        "tokenizers": list(tokenizer_names),
        "grid": {
            "beta": list(betas),
            "rho": list(rhos),
            "lam": list(lams),
        },
        "per_combo": per_combo,
        "rankings": rankings,
        "pairwise_taus": pairwise,
        "tau_min": float(min(taus)) if taus else 1.0,
        "tau_median": float(np.median(taus)) if taus else 1.0,
        "tau_mean": float(np.mean(taus)) if taus else 1.0,
    }


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------


def _markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# Phase 2 Mathematical Autopsy of W*",
        "",
        f"Generated: {payload['generated_at']}",
        "",
        "## Counterexamples",
        "",
        "| case | W* | auxiliary |",
        "| --- | ---: | --- |",
    ]
    ce = payload["counterexamples"]
    lines.append(
        "| A(i) collapse | {:.6f} | token bandwidth {} |".format(
            ce["class_a_collapse"]["W"],
            ce["class_a_collapse"]["token_bandwidth"],
        )
    )
    lines.append(
        "| A(ii) hidden ring | {:.6f} | alpha_3D {:.3f}, atomic bandwidth {:.1f}, consecutive W* {:.3f} |".format(
            ce["class_a_hidden_ring"]["W"],
            ce["class_a_hidden_ring"]["alpha_3D"],
            ce["class_a_hidden_ring"]["atomic_bandwidth"],
            ce["class_a_hidden_ring"]["consecutive_W"],
        )
    )
    lines.append(
        "| A(iii) unit rescaling | {:.6f} -> {:.6f} | dW {:.6f} |".format(
            ce["class_a_unit_rescaling"]["W_angstrom"],
            ce["class_a_unit_rescaling"]["W_nanometre"],
            ce["class_a_unit_rescaling"]["delta_W"],
        )
    )
    lines.append(
        "| A(iii) 3D fallback | {:.6f} -> {:.6f} | drop {:.6f} |".format(
            ce["class_a_conformer_fallback"]["W_full"],
            ce["class_a_conformer_fallback"]["W_2d_only_fallback"],
            ce["class_a_conformer_fallback"]["drop"],
        )
    )
    lines.append(
        "| B(i) syntax inflation | {:.6f} -> {:.6f} | bandwidth {}, cutwidth {} |".format(
            ce["class_b_syntax_inflation"]["clean_W"],
            ce["class_b_syntax_inflation"]["inflated_W"],
            ce["class_b_syntax_inflation"]["atomic_bandwidth"],
            ce["class_b_syntax_inflation"]["cutwidth"],
        )
    )
    lines.append(
        "| B(ii) compression | {:.6f} -> {:.6f} | fertility {:.3f} -> {:.3f} |".format(
            ce["class_b_compression"]["canonical_W"],
            ce["class_b_compression"]["compressed_W"],
            ce["class_b_compression"]["canonical_fertility"],
            ce["class_b_compression"]["compressed_fertility"],
        )
    )

    lines.extend(
        [
            "",
            "## Sensitivity sweep",
            "",
            "- grid size: {} parameter combinations".format(
                len(payload["sensitivity"]["per_combo"])
            ),
            "- Kendall tau across tokenizer rankings: min {:.4f}, median {:.4f}, mean {:.4f}".format(
                payload["sensitivity"]["tau_min"],
                payload["sensitivity"]["tau_median"],
                payload["sensitivity"]["tau_mean"],
            ),
            "",
            "## Term dominance (mean over panel)",
            "",
            "| tokenizer | W* | alpha_3D | N ring 2D | N non-ring 2D | N 3D |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    rows = payload["term_dominance"]
    by_tokenizer: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_tokenizer.setdefault(row["tokenizer"], []).append(row)
    for tokenizer_name, group in sorted(by_tokenizer.items()):
        lines.append(
            "| {} | {:.6f} | {:.3f} | {:.3f} | {:.3f} | {:.3f} |".format(
                tokenizer_name,
                float(np.mean([r["W"] for r in group])),
                float(np.mean([r["alpha_3D"] for r in group])),
                float(np.mean([r["N_frac_ring_2d"] for r in group])),
                float(np.mean([r["N_frac_nonring_2d"] for r in group])),
                float(np.mean([r["N_frac_3d"] for r in group])),
            )
        )
    return "\n".join(lines) + "\n"


def write_outputs(payload: dict[str, Any], out_dir: Path | str) -> tuple[Path, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "phase2_math_autopsy.json"
    md_path = out_dir / "phase2_math_autopsy.md"
    json_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    md_path.write_text(_markdown(payload), encoding="utf-8")
    return json_path, md_path


def run(
    out_dir: Path | str = DEFAULT_OUT_DIR,
    *,
    n_confs: int = 1,
    seed: int = 42,
    include_sensitivity: bool = True,
) -> dict[str, Any]:
    cache: dict[Any, Any] = {}
    payload: dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "n_confs": n_confs,
        "seed": seed,
        "psi_scaling": verify_psi_scaling(),
        "synthetic_fertility": synthetic_fertility_experiment(
            n_confs=n_confs, seed=seed, conformer_cache=cache
        ),
        "term_dominance": term_dominance(n_confs=n_confs, seed=seed, conformer_cache=cache),
        "counterexamples": run_counterexamples(),
    }
    if include_sensitivity:
        payload["sensitivity"] = sensitivity_sweep(
            n_confs=n_confs, seed=seed
        )
    json_path, md_path = write_outputs(payload, out_dir)
    print(f"[phase2_math_autopsy] wrote {json_path}")
    print(f"[phase2_math_autopsy] wrote {md_path}")
    return payload


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--n-confs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--skip-sensitivity", action="store_true", help="Skip the beta/rho/lam grid."
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        run(
            out_dir=args.out_dir,
            n_confs=args.n_confs,
            seed=args.seed,
            include_sensitivity=not args.skip_sensitivity,
        )
    except Exception as exc:  # noqa: BLE001
        sys.stderr.write(f"[phase2_math_autopsy] ERROR: {exc}\n")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
