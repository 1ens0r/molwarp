"""Act II Phases 3-4: fertility-orthogonal, scale-invariant MolWarp ``W_v2``.

This module is strictly additive: the frozen Stage 3/4 implementation in
:mod:`molwarp.measure` is preserved untouched.  It implements the unified
functional derived in ``docs/MATH_AUTOPSY_AND_REDESIGN.md``:

    W_v2 = F_2d + R_route + C_ring + gamma_3d * F_3d + psi_collapse

where

* ``F_2d`` is the excess causal covalent-frontier load (Pillar A),
* ``R_route`` is the Markov-blanket attachment-routing code length,
* ``C_ring`` is the ring-register aliasing / stack-crossing cost,
* ``F_3d`` is the dimensionless scale-free 3D steric active frontier, and
* ``psi_collapse`` is the anti-degeneracy penalty for ``>2``-atom collapse.

The atom-to-token aligner :func:`align_atoms_to_tokens_v2` understands standard
SMILES, SELFIES, SAFE-style dot-separated fragments and the Act II LIFO
Ring-Stack glyph stream (``<RO>`` / ``<RC:k>``, including merged subwords),
which it decodes with :func:`molwarp.tokenizer_v2.decode_lifo_ring_glyphs`.

All public metric values are finite non-negative floats.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any, Sequence

import numpy as np
from rdkit import Chem, rdBase

from .measure import (
    _SPECIAL_TOKENS,
    _aligned_r_bar,
    _as_mol,
    _build_token_spans,
    _heavy_local_graph,
    _is_selfies_control,
    _match_parsed_to_input,
    _normalise_tokens as _measure_normalise_tokens,
    _scan_smiles_atom_offsets,
    _token_indices_from_char_offsets,
    compute_boltzmann_3d_distances,
)
from .tokenizer_v2 import (
    _SPECIAL_TOKEN_SET as _LIFO_SPECIAL_TOKEN_SET,
    count_heavy_atoms_in_token,
    decode_lifo_ring_glyphs,
)

__all__ = [
    "align_atoms_to_tokens_v2",
    "frontier_profile",
    "molwarp_distortion_W_v2",
    "compute_three_pillars",
]

_RC_RE = re.compile(r"<RC:(\d+)>")
_LIFO_MARKERS = ("<RO>", "<RC:")
_SELFIES_RING_RE = re.compile(
    r"\[(?:[=#/\\-]{0,2}Ring\d+|Expl=Ring\d+)\]"
)

# Default coupling / cutoff constants from the Act II derivation.
GAMMA_3D = 0.25
KAPPA_3D = 3.0
TORSION_FALLBACK_WEIGHT = 0.25


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _normalise(tokens: Sequence[str] | str) -> list[str]:
    return _measure_normalise_tokens(tokens)


def _has_lifo_glyphs(tokens: Sequence[str]) -> bool:
    return any(marker in token for token in tokens for marker in _LIFO_MARKERS)


def _parse_smiles(text: str) -> Chem.Mol | None:
    if not text:
        return None
    try:
        with rdBase.BlockLogs():
            return Chem.MolFromSmiles(text)
    except Exception:  # noqa: BLE001 - an invalid candidate is skipped
        return None


def _v2_specials() -> set[str]:
    return set(_SPECIAL_TOKENS) | set(_LIFO_SPECIAL_TOKEN_SET)


def _lifo_atom_token_indices(tokens: Sequence[str]) -> list[int]:
    """Map every decoded atom, in emission order, onto its emitting token.

    Ring control glyphs emit zero atoms; merged subwords emit as many atoms as
    their expanded glyphs contain.  Because :func:`decode_lifo_ring_glyphs`
    only rewrites ring labels (which carry no atoms), the atom order of the
    decoded SMILES is exactly the order of atom glyphs in the token stream.
    """

    specials = _v2_specials()
    atom_tokens: list[int] = []
    for token_index, token in enumerate(tokens):
        if token == "" or token in specials:
            continue
        count = count_heavy_atoms_in_token(token)
        atom_tokens.extend([token_index] * int(count))
    return atom_tokens


def _selfies_atom_token_indices(
    tokens: Sequence[str], num_atoms: int
) -> list[int]:
    specials = _v2_specials()
    emitting = [
        idx
        for idx, token in enumerate(tokens)
        if token not in specials
        and token != ""
        and not _is_selfies_control(token)
    ]
    if len(emitting) == num_atoms:
        return emitting
    if num_atoms <= 0:
        return []
    last = max(len(tokens) - 1, 0)
    return [
        min(last, int(i * len(tokens) / max(num_atoms, 1)))
        for i in range(num_atoms)
    ]


def _resolve_positions(
    values: Sequence[float] | np.ndarray | None,
    mol: Chem.Mol,
    heavy: Sequence[int],
    default: Sequence[float],
    name: str,
) -> list[float]:
    if values is None:
        return [float(value) for value in default]
    array = np.asarray(values)
    if array.ndim != 1:
        raise ValueError(f"{name} must be a 1-D sequence.")
    if array.shape[0] == mol.GetNumAtoms() and array.shape[0] != len(heavy):
        return [float(array[atom]) for atom in heavy]
    if array.shape[0] == len(heavy):
        return [float(value) for value in array]
    raise ValueError(
        f"{name} length must equal the heavy-atom count or the total atom count."
    )


def _resolve_emission_ranks(
    values: Sequence[float] | np.ndarray | None,
    mol: Chem.Mol,
    heavy: Sequence[int],
    default: Sequence[float],
) -> list[int]:
    positions = _resolve_positions(values, mol, heavy, default, "atom_order_pos")
    ranks = [int(round(value)) if math.isfinite(value) else -1 for value in positions]
    n = len(ranks)
    if n and sorted(ranks) != list(range(n)):
        raise ValueError(
            "atom_order_pos must be a bijection of the heavy atoms onto "
            "0..n-1 (unique emission ranks)."
        )
    return ranks


# ---------------------------------------------------------------------------
# Section 2: deterministic atom <-> token alignment (v2)
# ---------------------------------------------------------------------------


def align_atoms_to_tokens_v2(
    mol: Chem.Mol | str, tokens: Sequence[str] | str
) -> dict[str, Any]:
    """Deterministically align heavy atoms to token positions and ranks.

    Supports standard SMILES, SELFIES, SAFE-style fragment sequences, and the
    LIFO Ring-Stack glyph stream.  The returned schema mirrors the frozen
    :func:`molwarp.measure.align_atoms_to_tokens` so callers can swap it in:

    ``atom_to_token`` / ``atom_to_token_index`` / ``token_index`` are indexed by
    the input RDKit atom index and give the emitting token position;
    ``atom_to_rank`` / ``atom_index`` give the heavy-atom emission rank (``pi``).
    """

    mol = _as_mol(mol)
    token_list = _normalise(tokens)
    num_tokens = len(token_list)

    attempts: list[tuple[str, str, Chem.Mol, list[int]]] = []

    if _has_lifo_glyphs(token_list):
        decoded = decode_lifo_ring_glyphs(token_list)
        parsed = _parse_smiles(decoded)
        if parsed is not None:
            attempts.append(
                ("lifo", decoded, parsed, _lifo_atom_token_indices(token_list))
            )
    else:
        reconstructed, spans = _build_token_spans(token_list)
        parsed = _parse_smiles(reconstructed)
        if parsed is not None:
            offsets = _scan_smiles_atom_offsets(reconstructed)
            if len(offsets) == parsed.GetNumAtoms():
                atom_indices = _token_indices_from_char_offsets(offsets, spans)
                attempts.append(
                    ("smiles", reconstructed, parsed, atom_indices)
                )

        joined = "".join(
            token for token in token_list if token not in _SPECIAL_TOKENS and token
        )
        try:
            import selfies as _selfies  # imported lazily

            decoded = _selfies.decoder(joined)
            parsed = _parse_smiles(decoded)
            if parsed is not None:
                attempts.append(
                    (
                        "selfies",
                        decoded,
                        parsed,
                        _selfies_atom_token_indices(token_list, parsed.GetNumAtoms()),
                    )
                )
        except Exception:  # noqa: BLE001 - not a SELFIES stream
            pass

        if "|" in reconstructed:
            safe_text = reconstructed.split("|", 1)[0]
            parsed = _parse_smiles(safe_text)
            if parsed is not None:
                offsets = _scan_smiles_atom_offsets(safe_text)
                if len(offsets) == parsed.GetNumAtoms():
                    _, spans = _build_token_spans(token_list)
                    attempts.append(
                        (
                            "safe",
                            safe_text,
                            parsed,
                            _token_indices_from_char_offsets(offsets, spans),
                        )
                    )

    last_error: Exception | None = None
    for grammar, reconstructed, parsed, atom_token_indices in attempts:
        if len(atom_token_indices) != parsed.GetNumAtoms():
            continue
        try:
            mapping = _match_parsed_to_input(mol, parsed)
        except Exception as exc:  # noqa: BLE001 - try the next grammar
            last_error = exc
            continue

        num_input_atoms = mol.GetNumAtoms()
        token_index = [-1] * num_input_atoms
        for parsed_idx, input_idx in enumerate(mapping):
            token_index[input_idx] = int(atom_token_indices[parsed_idx])

        parsed_heavy = [
            idx
            for idx in range(parsed.GetNumAtoms())
            if parsed.GetAtomWithIdx(idx).GetAtomicNum() > 1
        ]
        parsed_rank = {idx: rank for rank, idx in enumerate(parsed_heavy)}
        input_to_parsed = {
            input_idx: parsed_idx for parsed_idx, input_idx in enumerate(mapping)
        }

        atom_index = [-1] * num_input_atoms
        for input_idx in range(num_input_atoms):
            if mol.GetAtomWithIdx(input_idx).GetAtomicNum() <= 1:
                continue
            atom_index[input_idx] = parsed_rank[input_to_parsed[input_idx]]

        heavy_atoms = [
            idx
            for idx in range(num_input_atoms)
            if mol.GetAtomWithIdx(idx).GetAtomicNum() > 1
        ]
        if any(token_index[idx] < 0 for idx in heavy_atoms):
            continue
        if any(atom_index[idx] < 0 for idx in heavy_atoms):
            continue

        return {
            "tokens": token_list,
            "smiles": reconstructed,
            "grammar": grammar,
            "parsed_mol": parsed,
            "match": mapping,
            "atom_to_token": {
                idx: token_index[idx] for idx in heavy_atoms
            },
            "atom_to_token_index": token_index,
            "token_index": token_index,
            "atom_to_rank": {idx: atom_index[idx] for idx in heavy_atoms},
            "atom_index": atom_index,
            "heavy_atom_indices": heavy_atoms,
            "num_tokens": num_tokens,
            "num_heavy_atoms": len(heavy_atoms),
            "num_atoms": num_input_atoms,
        }

    if last_error is not None:
        raise ValueError(
            "Deterministic atom-to-token alignment failed for all supported "
            "grammars."
        ) from last_error
    raise ValueError(
        "Could not reconstruct a parsable molecule from the token sequence."
    )


# ---------------------------------------------------------------------------
# Frontier / lifetime profile (Pillar A)
# ---------------------------------------------------------------------------


def _frontier_arrays(
    n: int, pi: Sequence[int], adjacency: Sequence[Sequence[int]]
) -> tuple[list[int], list[int], list[int], list[int]]:
    """Return ``(max_neighbour_rank, f_cov, tau_cov, rank_to_atom)``."""

    if n <= 0:
        return [], [], [], []

    max_rank = [int(pi[u]) for u in range(n)]
    for u in range(n):
        best = int(pi[u])
        for v in adjacency[u]:
            if int(pi[v]) > best:
                best = int(pi[v])
        max_rank[u] = best

    f_cov = [0] * max(n - 1, 0)
    for cut in range(n - 1):
        count = 0
        for u in range(n):
            if int(pi[u]) <= cut < max_rank[u]:
                count += 1
        f_cov[cut] = count

    tau = [0] * n
    for u in range(n):
        best = 0
        for v in adjacency[u]:
            lag = int(pi[v]) - int(pi[u])
            if lag > best:
                best = lag
        tau[u] = best

    rank_to_atom = [0] * n
    for u in range(n):
        rank_to_atom[int(pi[u])] = u

    return max_rank, f_cov, tau, rank_to_atom


def _build_adjacency(n: int, edges: np.ndarray) -> list[list[int]]:
    adjacency: list[list[int]] = [[] for _ in range(n)]
    if edges is not None and len(edges):
        for a, b in edges:
            a_i = int(a)
            b_i = int(b)
            adjacency[a_i].append(b_i)
            adjacency[b_i].append(a_i)
    return adjacency


def frontier_profile(
    mol: Chem.Mol | str,
    tokens: Sequence[str] | str,
    *,
    atom_order_pos: Sequence[float] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Expose the exact causal frontier profile and lifetime identity terms.

    ``sum(f_cov) == sum(tau)`` holds identically for every bijection ``pi``
    (Theorem A.1).  Both lists are indexed by local heavy-atom order / causal
    cut respectively.
    """

    mol = _as_mol(mol)
    token_list = _normalise(tokens)
    heavy, _local, edges, _ring, _bond_order, dist_2d = _heavy_local_graph(mol)
    n = len(heavy)

    if n == 0:
        return {
            "pi": [],
            "max_neighbour_rank": [],
            "f_cov": [],
            "tau": [],
            "peak_vs": 0,
            "rank_to_atom": [],
            "heavy_atom_indices": [],
            "dist_2d": dist_2d,
            "edges": edges,
        }

    if atom_order_pos is None:
        alignment = align_atoms_to_tokens_v2(mol, token_list)
        default_ranks = [alignment["atom_index"][atom] for atom in heavy]
    else:
        default_ranks = [float(index) for index in range(n)]
    pi = _resolve_emission_ranks(atom_order_pos, mol, heavy, default_ranks)
    adjacency = _build_adjacency(n, edges)
    max_rank, f_cov, tau, rank_to_atom = _frontier_arrays(n, pi, adjacency)

    return {
        "pi": pi,
        "max_neighbour_rank": max_rank,
        "f_cov": f_cov,
        "tau": tau,
        "peak_vs": max(f_cov) if f_cov else 0,
        "rank_to_atom": rank_to_atom,
        "heavy_atom_indices": heavy,
        "dist_2d": dist_2d,
        "edges": edges,
    }


# ---------------------------------------------------------------------------
# Ring-register aliasing cost (Pillar C)
# ---------------------------------------------------------------------------


def _smiles_ring_digit_cost(text: str) -> float:
    total = 0.0
    i = 0
    length = len(text)
    in_bracket = False
    while i < length:
        char = text[i]
        if char == "[":
            in_bracket = True
            i += 1
            continue
        if char == "]":
            in_bracket = False
            i += 1
            continue
        if in_bracket:
            i += 1
            continue
        if char == "%":
            label = None
            if i + 1 < length and text[i + 1] == "(":
                cursor = i + 2
                digits: list[str] = []
                while cursor < length and text[cursor].isdigit():
                    digits.append(text[cursor])
                    cursor += 1
                if cursor < length and text[cursor] == ")":
                    cursor += 1
                if digits:
                    label = int("".join(digits))
                i = cursor
            else:
                digits = text[i + 1 : i + 3]
                if len(digits) == 2 and digits.isdigit():
                    label = int(digits)
                i += 3
            if label is not None:
                total += 0.5 * math.log2(1.0 + label)
            continue
        if char.isdigit():
            total += 0.5 * math.log2(1.0 + int(char))
            i += 1
            continue
        i += 1
    return total


def _ring_cost(tokens: Sequence[str], n: int) -> float:
    if n <= 0:
        return 0.0

    if _has_lifo_glyphs(tokens):
        total = 0.0
        for token in tokens:
            for match in _RC_RE.finditer(token):
                total += math.log2(1.0 + int(match.group(1)))
        return total / n

    if any(_SELFIES_RING_RE.search(token) for token in tokens):
        total = 0.0
        for token in tokens:
            for _match in _SELFIES_RING_RE.finditer(token):
                total += 2.0
        return total / n

    text = "".join(
        token for token in tokens if token not in _SPECIAL_TOKENS and token != ""
    )
    return _smiles_ring_digit_cost(text) / n


# ---------------------------------------------------------------------------
# 3D steric active frontier (Pillar A, scale-free)
# ---------------------------------------------------------------------------


def _r_bar_from_source(
    mol: Chem.Mol,
    heavy: Sequence[int],
    r_bar_all: np.ndarray | None,
    conformer_cache: dict[Any, Any] | None,
    n_confs: int,
    seed: int,
) -> tuple[np.ndarray, bool]:
    n = len(heavy)
    if r_bar_all is not None:
        r_bar = np.asarray(r_bar_all, dtype=np.float64)
        if r_bar.shape != (n, n):
            raise ValueError(
                "r_bar_all must have shape (num_heavy_atoms, num_heavy_atoms)."
            )
        r_bar = np.nan_to_num(r_bar, nan=0.0, posinf=0.0, neginf=0.0)
        r_bar = np.maximum(r_bar, 0.0)
        return r_bar, True

    try:
        ensemble = compute_boltzmann_3d_distances(
            mol,
            n_confs=n_confs,
            seed=seed,
            conformer_cache=conformer_cache,
        )
    except Exception:  # noqa: BLE001 - degrade to the topological proxy
        ensemble = None

    if ensemble is None:
        return np.zeros((n, n), dtype=np.float64), False

    try:
        num_conformers = int(ensemble.get("num_conformers", 0) or 0)
    except (TypeError, ValueError):
        num_conformers = 0

    mean = np.asarray(ensemble.get("mean_distances", np.zeros((n, n))))
    valid = (
        num_conformers > 0
        and mean.size > 0
        and bool(np.isfinite(mean).all())
    )
    r_bar = _aligned_r_bar(ensemble, heavy)
    return r_bar, valid


def _mean_bond_length(edges: np.ndarray, r_bar: np.ndarray) -> float:
    if edges is None or not len(edges):
        return 0.0
    lengths = []
    for a, b in edges:
        value = float(r_bar[int(a), int(b)])
        if math.isfinite(value) and value > 0.0:
            lengths.append(value)
    if not lengths:
        return 0.0
    return float(np.mean(lengths))


def _f3d(
    n: int,
    pi: Sequence[int],
    edges: np.ndarray,
    dist_2d: np.ndarray,
    r_bar: np.ndarray,
    conformer_valid: bool,
    kappa_3d: float,
) -> float:
    if n < 2:
        return 0.0

    b_bar = _mean_bond_length(edges, r_bar) if conformer_valid else 0.0
    use_3d = bool(conformer_valid and b_bar > 0.0)

    total = 0.0
    for cut in range(n - 1):
        cut_sum = 0.0
        for u in range(n):
            if int(pi[u]) > cut:
                continue
            best = 0.0
            for v in range(n):
                if int(pi[v]) <= cut:
                    continue
                hop = int(dist_2d[u, v])
                if use_3d:
                    if hop < 3:
                        continue
                    radius = float(r_bar[u, v])
                    if not math.isfinite(radius) or radius <= 0.0:
                        continue
                    ratio = b_bar / radius
                    if ratio <= 0.0:
                        continue
                    if radius / b_bar > kappa_3d:
                        continue
                    value = ratio * ratio
                else:
                    if hop != 3:
                        continue
                    value = TORSION_FALLBACK_WEIGHT
                if value > best:
                    best = value
            cut_sum += best
        total += cut_sum
    return total / (n - 1)


# ---------------------------------------------------------------------------
# Unified W_v2
# ---------------------------------------------------------------------------


def _evaluate_v2(
    mol: Chem.Mol | str,
    tokens: Sequence[str] | str,
    *,
    atom_token_pos: Sequence[int] | None = None,
    atom_order_pos: Sequence[int] | None = None,
    conformer_cache: dict[Any, Any] | None = None,
    n_confs: int = 5,
    r_bar_all: np.ndarray | None = None,
    seed: int = 42,
    gamma_3d: float = GAMMA_3D,
    kappa_3d: float = KAPPA_3D,
) -> dict[str, Any]:
    mol = _as_mol(mol)
    token_list = _normalise(tokens)
    num_tokens = len(token_list)

    heavy, _local, edges, _ring, _bond_order, dist_2d = _heavy_local_graph(mol)
    n = len(heavy)
    adjacency = _build_adjacency(n, edges)

    public_zero = {
        "W_v2": 0.0,
        "molwarp_distortion_W_v2": 0.0,
        "F_2d": 0.0,
        "peak_vs": 0.0,
        "mean_frontier_lifetime": 0.0,
        "R_route": 0.0,
        "C_ring": float(_ring_cost(token_list, max(n, 1))),
        "F_3d": 0.0,
        "psi_collapse": 0.0,
        "conformer_3d_valid": 0.0,
        "m_max": 0.0,
        "fertility": float(num_tokens / max(n, 1)),
        "num_tokens": float(num_tokens),
        "num_heavy_atoms": float(n),
    }
    if n <= 1:
        return {
            **public_zero,
            "_p": [0.0] * n,
            "_pi": [0] * n,
            "_r_bar": np.zeros((n, n), dtype=np.float64),
            "_edges": edges,
            "_dist_2d": dist_2d,
            "_conformer_valid": False,
        }

    if atom_token_pos is None or atom_order_pos is None:
        try:
            alignment = align_atoms_to_tokens_v2(mol, token_list)
            default_token_pos = [
                alignment["token_index"][atom] for atom in heavy
            ]
            default_ranks = [alignment["atom_index"][atom] for atom in heavy]
        except Exception:
            if atom_token_pos is None and atom_order_pos is None:
                raise
            if atom_token_pos is not None:
                default_token_pos = _resolve_positions(
                    atom_token_pos, mol, heavy, [], "atom_token_pos"
                )
            else:
                default_token_pos = [float(index) for index in range(n)]
            order = sorted(
                range(n), key=lambda idx: (default_token_pos[idx], idx)
            )
            default_ranks = [0.0] * n
            for rank, idx in enumerate(order):
                default_ranks[idx] = float(rank)
    else:
        default_token_pos = [float(index) for index in range(n)]
        default_ranks = [float(index) for index in range(n)]

    p_local = _resolve_positions(
        atom_token_pos, mol, heavy, default_token_pos, "atom_token_pos"
    )
    if atom_order_pos is not None:
        pi = _resolve_emission_ranks(
            atom_order_pos, mol, heavy, default_ranks
        )
    elif atom_token_pos is not None:
        order = sorted(
            range(n), key=lambda idx: (p_local[idx], default_ranks[idx])
        )
        pi = [0] * n
        for rank, idx in enumerate(order):
            pi[idx] = rank
    else:
        pi = _resolve_emission_ranks(None, mol, heavy, default_ranks)

    max_rank, f_cov, tau, rank_to_atom = _frontier_arrays(n, pi, adjacency)

    f_2d = (
        sum(max(0, count - 1) for count in f_cov) / (n - 1)
        if f_cov
        else 0.0
    )
    peak_vs = float(max(f_cov)) if f_cov else 0.0
    mean_lifetime = float(sum(tau) / n) if n else 0.0

    route_total = 0.0
    for k in range(1, n):
        v_k = rank_to_atom[k]
        frontier = f_cov[k - 1] if k - 1 < len(f_cov) else 0
        base_term = math.log2(1.0 + frontier)
        for u in adjacency[v_k]:
            if int(pi[u]) < k:
                lag = k - int(pi[u]) - 1
                if lag > 0:
                    route_total += base_term + 0.5 * math.log2(1.0 + lag)
    r_route = route_total / n

    c_ring = _ring_cost(token_list, n)

    counts = Counter(round(float(value), 12) for value in p_local)
    m_max = max(counts.values()) if counts else 0
    psi_collapse = math.log2(1.0 + max(0, m_max - 2)) if m_max else 0.0

    r_bar, source_valid = _r_bar_from_source(
        mol, heavy, r_bar_all, conformer_cache, n_confs, seed
    )
    b_bar = _mean_bond_length(edges, r_bar)
    conformer_valid = bool(source_valid and b_bar > 0.0)
    f_3d = _f3d(n, pi, edges, dist_2d, r_bar, conformer_valid, kappa_3d)

    w_v2 = (
        f_2d
        + r_route
        + c_ring
        + float(gamma_3d) * f_3d
        + psi_collapse
    )

    return {
        "W_v2": float(w_v2),
        "molwarp_distortion_W_v2": float(w_v2),
        "F_2d": float(f_2d),
        "peak_vs": peak_vs,
        "mean_frontier_lifetime": mean_lifetime,
        "R_route": float(r_route),
        "C_ring": float(c_ring),
        "F_3d": float(f_3d),
        "psi_collapse": float(psi_collapse),
        "conformer_3d_valid": 1.0 if conformer_valid else 0.0,
        "m_max": float(m_max),
        "fertility": float(num_tokens / max(n, 1)),
        "num_tokens": float(num_tokens),
        "num_heavy_atoms": float(n),
        "_p": [float(value) for value in p_local],
        "_pi": [int(value) for value in pi],
        "_r_bar": np.asarray(r_bar, dtype=np.float64),
        "_edges": edges,
        "_dist_2d": dist_2d,
        "_conformer_valid": conformer_valid,
    }


_PUBLIC_KEYS = (
    "W_v2",
    "molwarp_distortion_W_v2",
    "F_2d",
    "peak_vs",
    "mean_frontier_lifetime",
    "R_route",
    "C_ring",
    "F_3d",
    "psi_collapse",
    "conformer_3d_valid",
    "m_max",
    "fertility",
    "num_tokens",
    "num_heavy_atoms",
)


def molwarp_distortion_W_v2(
    mol: Chem.Mol | str,
    tokens: Sequence[str] | str,
    *,
    atom_token_pos: Sequence[int] | None = None,
    atom_order_pos: Sequence[int] | None = None,
    conformer_cache: dict[Any, Any] | None = None,
    n_confs: int = 5,
    r_bar_all: np.ndarray | None = None,
    seed: int = 42,
    gamma_3d: float = GAMMA_3D,
    kappa_3d: float = KAPPA_3D,
) -> dict[str, float]:
    """Exact unified fertility-orthogonal, scale-invariant ``W_v2``.

    See the module docstring / ``docs/MATH_AUTOPSY_AND_REDESIGN.md`` §3.1 for
    the closed-form components.  ``atom_order_pos`` overrides the induced
    heavy-atom emission rank ``pi`` (the only order quantity ``W_v2`` uses);
    ``atom_token_pos`` overrides token positions for Pillar B
    (:func:`compute_three_pillars`).
    """

    evaluated = _evaluate_v2(
        mol,
        tokens,
        atom_token_pos=atom_token_pos,
        atom_order_pos=atom_order_pos,
        conformer_cache=conformer_cache,
        n_confs=n_confs,
        r_bar_all=r_bar_all,
        seed=seed,
        gamma_3d=gamma_3d,
        kappa_3d=kappa_3d,
    )
    return {key: float(evaluated[key]) for key in _PUBLIC_KEYS}


# ---------------------------------------------------------------------------
# Three pillars (Pillar B is retained only as an analytical baseline)
# ---------------------------------------------------------------------------


def _effective_resistance(n: int, edges: np.ndarray) -> np.ndarray:
    adjacency = np.zeros((n, n), dtype=np.float64)
    if edges is not None and len(edges):
        for a, b in edges:
            adjacency[int(a), int(b)] = 1.0
            adjacency[int(b), int(a)] = 1.0
    degree = np.diag(adjacency.sum(axis=1))
    laplacian = degree - adjacency
    try:
        pseudoinverse = np.linalg.pinv(laplacian)
    except np.linalg.LinAlgError:  # pragma: no cover - extremely defensive
        return np.ones((n, n), dtype=np.float64)
    diagonal = np.diag(pseudoinverse)
    resistance = (
        diagonal[:, None]
        + diagonal[None, :]
        - pseudoinverse
        - pseudoinverse.T
    )
    return np.maximum(np.nan_to_num(resistance, nan=0.0, posinf=0.0, neginf=0.0), 0.0)


def _pillar_b_spec(
    n: int,
    p_local: Sequence[float],
    edges: np.ndarray,
    r_bar: np.ndarray,
    conformer_valid: bool,
) -> float:
    if n < 2:
        return 0.0

    pairs = [(u, v) for u in range(n) for v in range(u + 1, n)]
    spans = np.asarray(
        [abs(float(p_local[u]) - float(p_local[v])) for u, v in pairs],
        dtype=np.float64,
    )
    mean_span = float(np.mean(spans)) if spans.size else 0.0
    if not math.isfinite(mean_span) or mean_span <= 0.0:
        return 0.0
    normalised = spans / mean_span

    resistance = _effective_resistance(n, edges)
    r_values = np.asarray(
        [float(resistance[u, v]) for u, v in pairs], dtype=np.float64
    )

    b_bar = _mean_bond_length(edges, r_bar) if conformer_valid else 0.0
    physics = 1.0 / np.maximum(r_values, 1e-9)
    if conformer_valid and b_bar > 0.0:
        radii = np.asarray(
            [float(r_bar[u, v]) for u, v in pairs], dtype=np.float64
        )
        physics = physics + 0.5 * (b_bar / np.maximum(radii, 1e-9)) ** 3

    physics = np.where(np.isfinite(physics) & (physics > 0.0), physics, 0.0)
    total = float(physics.sum())
    if total <= 0.0:
        return 0.0

    p_phys = physics / total
    kernel = np.exp(-2.0 * np.nan_to_num(normalised, nan=0.0, posinf=0.0))
    q_total = float(kernel.sum())
    if q_total <= 0.0:
        return 0.0
    q_t = kernel / q_total

    p_safe = np.maximum(p_phys, 1e-12)
    q_safe = np.maximum(q_t, 1e-12)
    kl = float(np.sum(p_safe * np.log(p_safe / q_safe)))
    if not math.isfinite(kl):
        return 0.0
    return max(0.0, kl)


def compute_three_pillars(
    mol: Chem.Mol | str,
    tokens: Sequence[str] | str,
    *,
    atom_token_pos: Sequence[int] | None = None,
    atom_order_pos: Sequence[int] | None = None,
    conformer_cache: dict[Any, Any] | None = None,
    n_confs: int = 5,
    r_bar_all: np.ndarray | None = None,
    seed: int = 42,
    gamma_3d: float = GAMMA_3D,
    kappa_3d: float = KAPPA_3D,
) -> dict[str, float]:
    """Return the three Act II pillars and the unified ``W_v2``.

    * ``M_mem``  = ``F_2d + gamma_3d * F_3d + psi_collapse`` (Pillar A)
    * ``M_spec`` = scale-free effective-resistance KL divergence (Pillar B)
    * ``M_info`` = ``R_route + C_ring + psi_collapse`` (Pillar C)

    The individual ``W_v2`` components are also included for auditability.
    """

    evaluated = _evaluate_v2(
        mol,
        tokens,
        atom_token_pos=atom_token_pos,
        atom_order_pos=atom_order_pos,
        conformer_cache=conformer_cache,
        n_confs=n_confs,
        r_bar_all=r_bar_all,
        seed=seed,
        gamma_3d=gamma_3d,
        kappa_3d=kappa_3d,
    )

    f_2d = float(evaluated["F_2d"])
    f_3d = float(evaluated["F_3d"])
    psi = float(evaluated["psi_collapse"])
    r_route = float(evaluated["R_route"])
    c_ring = float(evaluated["C_ring"])

    m_mem = f_2d + float(gamma_3d) * f_3d + psi
    m_info = r_route + c_ring + psi
    m_spec = _pillar_b_spec(
        int(evaluated["num_heavy_atoms"]),
        evaluated["_p"],
        evaluated["_edges"],
        evaluated["_r_bar"],
        bool(evaluated["_conformer_valid"]),
    )

    result = {
        "M_mem": float(m_mem),
        "M_spec": float(m_spec),
        "M_info": float(m_info),
        "W_v2": float(evaluated["W_v2"]),
        "molwarp_distortion_W_v2": float(evaluated["W_v2"]),
    }
    for key in _PUBLIC_KEYS:
        if key not in result:
            result[key] = float(evaluated[key])
    return result
