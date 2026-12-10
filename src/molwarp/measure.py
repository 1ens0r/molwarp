"""Deterministic spatial-distortion measurements for molecular linearizations.

The public functions in this module implement Sections 2--5 of
``docs/MATH_SPEC.md``:

* :func:`align_atoms_to_tokens` deterministically maps every heavy atom of an
  RDKit molecule to its emitting token position and to its atom-space emission
  rank.
* :func:`compute_boltzmann_3d_distances` produces a deterministic,
  Boltzmann-weighted conformer ensemble and the corresponding pair-distance
  moments.  Results are cached by canonical isomeric SMILES.
* :func:`compute_distortion` is the composite evaluator used by Track A.

All returned distortion values are finite and bounded (``[0, 1]``, with
``spearman_2d`` in ``[-1, 1]``).  Single-atom and disconnected molecules are
handled without special-casing by the caller.
"""

from __future__ import annotations

import math
import re
from bisect import bisect_right
from collections import deque
from typing import Any, Sequence

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

__all__ = [
    "align_atoms_to_tokens",
    "compute_boltzmann_3d_distances",
    "compute_distortion",
    "molwarp_distortion_W",
    "MOLWARP_W_BETA",
    "MOLWARP_W_RHO",
    "MOLWARP_W_LAM",
]

# R * T at 298.15 K in kcal/mol (R = 0.00198720425864083 kcal mol^-1 K^-1).
KB_T_KCAL = 0.00198720425864083 * 298.15

# ---------------------------------------------------------------------------
# Frozen Stage 3 MolWarp Spatial Distortion Functional W* (MATH_SPEC Sec. 5).
# These three constants are the only tunable numbers; the integer exponents
# (pair-weight power 4 and rational power 2) are structural choices.
# ---------------------------------------------------------------------------
MOLWARP_W_BETA = 4.0  # ring-bond topological criticality multiplier
MOLWARP_W_RHO = 1.1  # characteristic token horizon of the rational Pade stretch
MOLWARP_W_LAM = 5.0  # unified coupling scale (3D folding + linear 2D stretch)

# Tokens that carry grammar/control meaning but emit no atoms.  They still
# occupy token positions (and therefore inflate token-space distances), but are
# excluded when reconstructing a SMILES string.
_SPECIAL_TOKENS = {
    "[PAD]",
    "[UNK]",
    "[CLS]",
    "[SEP]",
    "[MASK]",
    "[BOS]",
    "[EOS]",
    "[pad]",
    "[unk]",
    "[cls]",
    "[sep]",
    "[mask]",
    "<pad>",
    "<unk>",
    "<s>",
    "</s>",
    "<bos>",
    "<eos>",
    "[start]",
    "[end]",
    "<mask>",
    "<smiles>",
}

# SELFIES control symbols (branches / rings / no-ops) emit no atom.
_SELFIES_CONTROL_RE = re.compile(
    r"^\[(?:[=#/\\-]{0,2}(?:Branch|Ring)\d+|Expl=Ring\d+|nop|epsilon)\]$"
)

# Module-level canonical-SMILES distance cache.  Values are stored in the
# heavy-atom order of a canonical reference molecule; :func:`_reorder_cached`
# remaps them onto the caller's atom ordering.
_CONFORMER_CACHE: dict[tuple[str, int, int], dict[str, Any]] = {}


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _as_mol(mol: Chem.Mol | str) -> Chem.Mol:
    """Coerce a SMILES string or RDKit molecule into a molecule."""
    if isinstance(mol, Chem.Mol):
        return mol
    if isinstance(mol, str):
        parsed = Chem.MolFromSmiles(mol)
        if parsed is None:
            raise ValueError(f"Could not parse SMILES: {mol!r}")
        return parsed
    raise TypeError(f"Expected rdkit.Chem.Mol or SMILES str, got {type(mol)!r}")


def _heavy_indices(mol: Chem.Mol) -> list[int]:
    """Return the indices of non-hydrogen atoms in RDKit atom order."""
    return [
        idx
        for idx in range(mol.GetNumAtoms())
        if mol.GetAtomWithIdx(idx).GetAtomicNum() > 1
    ]


def _clip01(value: float) -> float:
    """Clamp a finite float to ``[0, 1]``; map non-finite inputs to ``0.0``."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(value):
        return 0.0
    return float(min(1.0, max(0.0, value)))


def _clip_spearman(value: float) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(value):
        return 0.0
    return float(min(1.0, max(-1.0, value)))


def _normalise_tokens(tokens: Sequence[str] | str) -> list[str]:
    if isinstance(tokens, str):
        return list(tokens)
    return [str(token) for token in tokens]


def _is_selfies_control(token: str) -> bool:
    return bool(_SELFIES_CONTROL_RE.match(token))


# ---------------------------------------------------------------------------
# Section 2: atom <-> token alignment
# ---------------------------------------------------------------------------


def _scan_smiles_atom_offsets(smiles: str) -> list[int]:
    """Return character offsets of atoms in ``smiles`` in emission order.

    The scanner handles bracket atoms (``[nH]``, ``[C@@H]``, ``[2H]``),
    two-character organic-subset symbols (``Cl``, ``Br``), aromatic atoms,
    wildcard ``*`` and silently skips bonds, branches, ring closures and dots.
    """
    offsets: list[int] = []
    i = 0
    length = len(smiles)
    while i < length:
        char = smiles[i]
        if char == "[":
            offsets.append(i)
            close = smiles.find("]", i + 1)
            i = length if close == -1 else close + 1
        elif char == "*":
            offsets.append(i)
            i += 1
        elif char in "BCNOPSFI":
            offsets.append(i)
            if i + 1 < length and char in "BC" and smiles[i + 1] in "lr":
                i += 2
            else:
                i += 1
        elif char in "bcnops":
            offsets.append(i)
            i += 1
        else:
            i += 1
    return offsets


def _build_token_spans(tokens: list[str]) -> tuple[str, list[tuple[int, int, int]]]:
    """Reconstruct SMILES and record ``(char_start, char_end, token_index)``."""
    pieces: list[str] = []
    spans: list[tuple[int, int, int]] = []
    cursor = 0
    for token_index, token in enumerate(tokens):
        if token in _SPECIAL_TOKENS or token == "":
            continue
        pieces.append(token)
        spans.append((cursor, cursor + len(token), token_index))
        cursor += len(token)
    return "".join(pieces), spans


def _token_indices_from_char_offsets(
    offsets: Sequence[int], spans: Sequence[tuple[int, int, int]]
) -> list[int]:
    starts = [span[0] for span in spans]
    indices: list[int] = []
    for offset in offsets:
        pos = bisect_right(starts, offset) - 1
        if pos < 0 or not (spans[pos][0] <= offset < spans[pos][1]):
            raise ValueError("Could not map a SMILES atom offset onto a token span.")
        indices.append(spans[pos][2])
    return indices


def _selfies_token_indices(tokens: Sequence[str], num_atoms: int) -> list[int]:
    """Fallback alignment for SELFIES-style sequences.

    Each non-control SELFIES symbol emits exactly one atom, so the atom
    emission order is the order of atom-emitting tokens.  If the count does not
    match (e.g. a non-SELFIES codec) we distribute atoms uniformly; this keeps
    the metric bounded instead of failing the whole evaluation.
    """
    emitting = [
        idx
        for idx, token in enumerate(tokens)
        if token not in _SPECIAL_TOKENS and not _is_selfies_control(token)
    ]
    if len(emitting) == num_atoms:
        return emitting
    if num_atoms <= 0:
        return []
    last = max(len(tokens) - 1, 0)
    return [min(last, int(i * len(tokens) / max(num_atoms, 1))) for i in range(num_atoms)]


def _parse_reconstructed_smiles(
    reconstructed: str, tokens: Sequence[str]
) -> tuple[Chem.Mol, list[int]]:
    """Parse a reconstructed string and return ``(mol, atom_token_indices)``."""
    parsed = Chem.MolFromSmiles(reconstructed) if reconstructed else None
    if parsed is not None:
        offsets = _scan_smiles_atom_offsets(reconstructed)
        if len(offsets) == parsed.GetNumAtoms():
            _, spans = _build_token_spans(list(tokens))
            return parsed, _token_indices_from_char_offsets(offsets, spans)

    # Non-SMILES grammars (SELFIES): decode deterministically, then align atoms
    # to emitting tokens.
    try:
        import selfies  # imported lazily to keep direct-SMILES usage light

        decoded = selfies.decoder(reconstructed)
        parsed = Chem.MolFromSmiles(decoded)
        if parsed is not None:
            return parsed, _selfies_token_indices(tokens, parsed.GetNumAtoms())
    except Exception:  # noqa: BLE001 - fall through to a clear error
        pass

    raise ValueError(
        "Could not reconstruct a parsable molecule from the token sequence."
    )


def _verify_isomorphism(
    mol: Chem.Mol, parsed: Chem.Mol, mapping: Sequence[int]
) -> bool:
    if len(mapping) != parsed.GetNumAtoms():
        return False
    if len(set(mapping)) != parsed.GetNumAtoms():
        return False
    for idx in range(parsed.GetNumAtoms()):
        query = parsed.GetAtomWithIdx(idx)
        target = mol.GetAtomWithIdx(int(mapping[idx]))
        if query.GetAtomicNum() != target.GetAtomicNum():
            return False
        if query.GetFormalCharge() != target.GetFormalCharge():
            return False
        if query.GetIsAromatic() != target.GetIsAromatic():
            return False
        if query.GetNumRadicalElectrons() != target.GetNumRadicalElectrons():
            return False
    for bond in parsed.GetBonds():
        begin = int(mapping[bond.GetBeginAtomIdx()])
        end = int(mapping[bond.GetEndAtomIdx()])
        target_bond = mol.GetBondBetweenAtoms(begin, end)
        if target_bond is None:
            return False
        if target_bond.GetBondType() != bond.GetBondType():
            return False
    return True


def _match_parsed_to_input(mol: Chem.Mol, parsed: Chem.Mol) -> tuple[int, ...]:
    """Return a tuple mapping parsed atom index -> input molecule atom index."""
    if parsed.GetNumAtoms() == 0:
        return ()

    for use_chirality in (True, False):
        match = mol.GetSubstructMatch(parsed, useChirality=use_chirality)
        if len(match) == parsed.GetNumAtoms():
            return tuple(int(idx) for idx in match)

    # Some RDKit builds struggle with disconnected query graphs; try the
    # inverse match as well.
    for use_chirality in (True, False):
        inverse = parsed.GetSubstructMatch(mol, useChirality=use_chirality)
        if len(inverse) == mol.GetNumAtoms():
            mapping = [-1] * parsed.GetNumAtoms()
            for target_idx, query_idx in enumerate(inverse):
                mapping[int(query_idx)] = target_idx
            if all(idx >= 0 for idx in mapping):
                return tuple(mapping)

    # Canonical-rank fallback: breakTies makes ranks unique and invariant to
    # atom ordering, so equal ranks define an isomorphism.
    for use_chirality in (True, False):
        try:
            ranks_mol = list(
                Chem.CanonicalRankAtoms(
                    mol, breakTies=True, includeChirality=use_chirality
                )
            )
            ranks_parsed = list(
                Chem.CanonicalRankAtoms(
                    parsed, breakTies=True, includeChirality=use_chirality
                )
            )
        except Exception:  # noqa: BLE001 - try the next strategy
            continue
        if sorted(ranks_mol) != sorted(ranks_parsed):
            continue
        rank_to_mol = {rank: idx for idx, rank in enumerate(ranks_mol)}
        mapping = [rank_to_mol[rank] for rank in ranks_parsed]
        if _verify_isomorphism(mol, parsed, mapping):
            return tuple(mapping)

    raise ValueError(
        "Deterministic atom-to-token alignment failed: decoded molecule is not "
        "an isomorphism of the input molecule."
    )


def align_atoms_to_tokens(mol: Chem.Mol | str, tokens: Sequence[str] | str) -> dict[str, Any]:
    """Deterministically align heavy atoms to token positions.

    Parameters
    ----------
    mol:
        RDKit molecule (or SMILES string).
    tokens:
        Token sequence whose concatenation reconstructs a decodable molecular
        string.

    Returns
    -------
    dict
        Contains ``atom_to_token`` (input atom index -> token position),
        ``atom_index`` (input atom index -> heavy-atom emission rank),
        ``token_index`` / ``atom_to_token_index`` (list aliases), the
        reconstructed ``smiles``, the parsed ``mol``, the parsed->input
        ``match`` tuple, and the standard count fields.
    """
    mol = _as_mol(mol)
    token_list = _normalise_tokens(tokens)
    num_tokens = len(token_list)

    reconstructed, _ = _build_token_spans(token_list)
    parsed, atom_token_indices = _parse_reconstructed_smiles(reconstructed, token_list)
    mapping = _match_parsed_to_input(mol, parsed)

    num_input_atoms = mol.GetNumAtoms()
    token_index = [-1] * num_input_atoms
    for parsed_idx, input_idx in enumerate(mapping):
        token_index[input_idx] = int(atom_token_indices[parsed_idx])

    # Atom-space emission order: ranks of heavy atoms in decoded order.
    parsed_heavy = [
        idx
        for idx in range(parsed.GetNumAtoms())
        if parsed.GetAtomWithIdx(idx).GetAtomicNum() > 1
    ]
    parsed_rank = {idx: rank for rank, idx in enumerate(parsed_heavy)}
    input_to_parsed = {input_idx: parsed_idx for parsed_idx, input_idx in enumerate(mapping)}

    atom_index = [-1] * num_input_atoms
    for input_idx in range(num_input_atoms):
        if mol.GetAtomWithIdx(input_idx).GetAtomicNum() <= 1:
            continue
        parsed_idx = input_to_parsed[input_idx]
        atom_index[input_idx] = parsed_rank.get(parsed_idx, -1)

    heavy_atoms = _heavy_indices(mol)
    if any(token_index[idx] < 0 for idx in heavy_atoms):
        raise ValueError("Alignment left at least one heavy atom without a token position.")
    if any(atom_index[idx] < 0 for idx in heavy_atoms):
        raise ValueError("Alignment left at least one heavy atom without an atom rank.")

    atom_to_token = {idx: token_index[idx] for idx in heavy_atoms}
    atom_to_rank = {idx: atom_index[idx] for idx in heavy_atoms}

    return {
        "tokens": token_list,
        "smiles": reconstructed,
        "parsed_mol": parsed,
        "match": mapping,
        "atom_to_token": atom_to_token,
        "atom_to_token_index": token_index,
        "token_index": token_index,
        "atom_to_rank": atom_to_rank,
        "atom_index": atom_index,
        "heavy_atom_indices": heavy_atoms,
        "num_tokens": num_tokens,
        "num_heavy_atoms": len(heavy_atoms),
        "num_atoms": num_input_atoms,
    }


# ---------------------------------------------------------------------------
# Section 4: deterministic Boltzmann-weighted 3D conformer ensembles
# ---------------------------------------------------------------------------


def _has_3d_conformers(mol: Chem.Mol) -> bool:
    return any(conf.Is3D() for conf in mol.GetConformers())


def _canonical_smiles(mol: Chem.Mol) -> str:
    try:
        return Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
    except Exception:  # noqa: BLE001 - fall back to a non-isomeric form
        return Chem.MolToSmiles(mol, canonical=True)


def _canonical_ranks(mol: Chem.Mol) -> list[int]:
    for use_chirality in (True, False):
        try:
            return list(
                Chem.CanonicalRankAtoms(
                    mol, breakTies=True, includeChirality=use_chirality
                )
            )
        except Exception:  # noqa: BLE001 - retry without chirality
            continue
    return list(range(mol.GetNumAtoms()))


def _embed_multiple_conformers(
    mol_h: Chem.Mol, n_confs: int, seed: int
) -> list[int]:
    """Embed conformers deterministically, with a random-coordinate fallback."""
    params = AllChem.ETKDGv3()
    params.randomSeed = int(seed)
    params.useRandomCoords = False
    params.numThreads = 1
    cids = list(AllChem.EmbedMultipleConfs(mol_h, numConfs=int(n_confs), params=params))
    if not cids:
        params.useRandomCoords = True
        params.maxAttempts = max(200, 50 * int(n_confs))
        cids = list(
            AllChem.EmbedMultipleConfs(mol_h, numConfs=int(n_confs), params=params)
        )
    return cids


def _force_field_energy(
    mol_h: Chem.Mol, conf_id: int, minimize: bool = True
) -> float | None:
    """Return the force-field energy of ``conf_id``.

    When ``minimize`` is true the conformer is minimised in place first (used
    for freshly embedded ETKDGv3 conformers).  When false the single-point
    energy of the exact input coordinates is returned without mutating them,
    which is required when evaluating pre-existing conformers.
    """
    try:
        if AllChem.MMFFHasAllMoleculeParams(mol_h):
            props = AllChem.MMFFGetMoleculeProperties(mol_h, mmffVariant="MMFF94s")
            if props is not None:
                force_field = AllChem.MMFFGetMoleculeForceField(
                    mol_h, props, confId=conf_id
                )
                if force_field is not None:
                    if minimize:
                        force_field.Minimize(maxIts=200)
                    return float(force_field.CalcEnergy())
    except Exception:  # noqa: BLE001 - fall back to UFF
        pass

    try:
        if AllChem.UFFHasAllMoleculeParams(mol_h):
            force_field = AllChem.UFFGetMoleculeForceField(
                mol_h, confId=conf_id, ignoreInterfragInteractions=False
            )
            if force_field is not None:
                if minimize:
                    force_field.Minimize(maxIts=200)
                return float(force_field.CalcEnergy())
    except Exception:  # noqa: BLE001 - no force-field energy available
        pass
    return None


def _boltzmann_weights(energies: np.ndarray) -> np.ndarray:
    energies = np.asarray(energies, dtype=float)
    finite = np.isfinite(energies)
    if not finite.any():
        return np.full(len(energies), 1.0 / max(len(energies), 1))
    finite_energies = energies[finite]
    shifted = finite_energies - finite_energies.min()
    logits = -shifted / KB_T_KCAL
    logits -= logits.max()
    weights_finite = np.exp(logits)
    weights_finite /= weights_finite.sum()
    weights = np.zeros(len(energies), dtype=float)
    weights[finite] = weights_finite
    return weights


def _pair_distances(coords: np.ndarray, heavy_indices: Sequence[int]) -> np.ndarray:
    heavy_coords = np.asarray(coords, dtype=float)[list(heavy_indices)]
    diff = heavy_coords[:, None, :] - heavy_coords[None, :, :]
    return np.linalg.norm(diff, axis=-1)


def _ensemble_moments(
    distance_matrices: Sequence[np.ndarray], weights: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    stack = np.asarray(distance_matrices, dtype=float)
    weighted = weights[:, None, None] * stack
    mean = weighted.sum(axis=0)
    variance = (weights[:, None, None] * (stack - mean) ** 2).sum(axis=0)
    return mean, variance


def _zero_ensemble(heavy: Sequence[int], num_atoms: int) -> dict[str, Any]:
    zeros = np.zeros((len(heavy), len(heavy)), dtype=float)
    return {
        "heavy_indices": list(heavy),
        "mean_distances": zeros,
        "variances": zeros.copy(),
        "energies": np.zeros(1, dtype=float),
        "weights": np.ones(1, dtype=float),
        "num_conformers": 0,
    }


def _distances_from_existing(
    mol: Chem.Mol, n_confs: int
) -> dict[str, Any] | None:
    conformers = [conf for conf in mol.GetConformers() if conf.Is3D()]
    if not conformers:
        return None
    heavy = _heavy_indices(mol)
    if len(heavy) < 2:
        result = _zero_ensemble(heavy, mol.GetNumAtoms())
        result["num_conformers"] = len(conformers[:n_confs])
        return result

    distance_matrices: list[np.ndarray] = []
    energies: list[float] = []
    for conf in conformers[: max(int(n_confs), 1)]:
        positions = np.asarray(conf.GetPositions(), dtype=float)
        distance_matrices.append(_pair_distances(positions, heavy))
        energy = _energy_from_conformer(mol, conf.GetId())
        energies.append(energy)

    weights = _boltzmann_weights(np.asarray(energies, dtype=float))
    mean, variance = _ensemble_moments(distance_matrices, weights)
    return {
        "heavy_indices": heavy,
        "mean_distances": mean,
        "variances": variance,
        "energies": np.asarray(energies, dtype=float),
        "weights": weights,
        "num_conformers": len(distance_matrices),
    }


def _energy_from_conformer(mol: Chem.Mol, conf_id: int) -> float:
    conformer = mol.GetConformer(conf_id)
    try:
        props = conformer.GetPropsAsDict()
    except Exception:  # noqa: BLE001 - some RDKit builds lack conformer props
        props = {}
    for key in (
        "MMFF94s_Energy",
        "MMFF94_Energy",
        "UFF_Energy",
        "energy",
        "Energy",
        "E",
    ):
        if key in props:
            try:
                value = float(props[key])
            except (TypeError, ValueError):
                continue
            if math.isfinite(value):
                return value

    try:
        mol_h = Chem.AddHs(mol, addCoords=True)
        energy = _force_field_energy(mol_h, conf_id, minimize=False)
        if energy is not None and math.isfinite(energy):
            return float(energy)
    except Exception:  # noqa: BLE001 - uniform weights are an acceptable fallback
        pass
    return 0.0


def _generate_ensemble(
    mol: Chem.Mol, n_confs: int, seed: int
) -> dict[str, Any]:
    heavy = _heavy_indices(mol)
    if len(heavy) < 2:
        result = _zero_ensemble(heavy, mol.GetNumAtoms())
        all_ranks = _canonical_ranks(mol)
        result["ref_ranks"] = [all_ranks[idx] for idx in heavy]
        return result

    mol_h = Chem.AddHs(mol)
    cids = _embed_multiple_conformers(mol_h, n_confs, seed)
    if not cids:
        result = _zero_ensemble(heavy, mol.GetNumAtoms())
        all_ranks = _canonical_ranks(mol)
        result["ref_ranks"] = [all_ranks[idx] for idx in heavy]
        return result

    distance_matrices: list[np.ndarray] = []
    energies: list[float] = []
    for conf_id in cids[: max(int(n_confs), 1)]:
        energy = _force_field_energy(mol_h, conf_id)
        if energy is None or not math.isfinite(energy):
            energies.append(0.0)
        else:
            energies.append(float(energy))
        positions = np.asarray(mol_h.GetConformer(conf_id).GetPositions(), dtype=float)
        distance_matrices.append(_pair_distances(positions, heavy))

    weights = _boltzmann_weights(np.asarray(energies, dtype=float))
    mean, variance = _ensemble_moments(distance_matrices, weights)
    all_ranks = _canonical_ranks(mol)
    return {
        "heavy_indices": heavy,
        "mean_distances": mean,
        "variances": variance,
        "energies": np.asarray(energies, dtype=float),
        "weights": weights,
        "num_conformers": len(distance_matrices),
        # Ranks aligned with the heavy-atom distance-matrix ordering.
        "ref_ranks": [all_ranks[idx] for idx in heavy],
    }


def _reorder_cached(
    cached: dict[str, Any], mol: Chem.Mol, heavy: Sequence[int]
) -> dict[str, Any] | None:
    ref_ranks = cached.get("ref_ranks")
    if ref_ranks is None:
        return None
    rank_to_ref_position = {rank: pos for pos, rank in enumerate(ref_ranks)}
    mol_ranks = _canonical_ranks(mol)
    try:
        positions = [rank_to_ref_position[mol_ranks[idx]] for idx in heavy]
    except KeyError:
        return None
    if len(positions) != len(ref_ranks):
        return None
    order = np.asarray(positions, dtype=int)
    mean = np.asarray(cached["mean_distances"], dtype=float)[np.ix_(order, order)]
    variance = np.asarray(cached["variances"], dtype=float)[np.ix_(order, order)]
    return {
        "heavy_indices": list(heavy),
        "mean_distances": mean,
        "variances": variance,
        "energies": np.asarray(cached["energies"], dtype=float).copy(),
        "weights": np.asarray(cached["weights"], dtype=float).copy(),
        "num_conformers": int(cached["num_conformers"]),
    }


def compute_boltzmann_3d_distances(
    mol: Chem.Mol | str,
    n_confs: int = 5,
    seed: int = 42,
    *,
    conformer_cache: dict[Any, Any] | None = None,
) -> dict[str, Any]:
    """Compute Boltzmann-averaged heavy-atom distances at 298.15 K.

    Conformers already present on ``mol`` are used directly.  Otherwise up to
    ``n_confs`` conformers are generated deterministically with ETKDGv3
    (``randomSeed=seed``), minimised with MMFF94s (UFF fallback), and combined
    using numerically stable log-sum-exp Boltzmann weights.

    An optional ``conformer_cache`` mapping (any dict-like object keyed by
    ``(canonical_smiles, n_confs, seed)`` and holding the internal ensemble
    records with ``ref_ranks``) is consulted before the module-level cache; this
    lets Track A share a persisted deterministic cache across processes.

    Returns a dictionary with ``heavy_indices``, ``mean_distances``,
    ``variances``, ``energies``, ``weights`` and ``num_conformers``.  Arrays are
    ordered according to ``heavy_indices`` in the caller's atom order.
    """
    mol = _as_mol(mol)

    existing = _distances_from_existing(mol, n_confs)
    if existing is not None:
        return existing

    canonical = _canonical_smiles(mol)
    key = (canonical, int(n_confs), int(seed))

    stores: list[Any] = []
    if conformer_cache is not None:
        stores.append(conformer_cache)
    stores.append(_CONFORMER_CACHE)
    for store in stores:
        try:
            cached = store.get(key)
        except Exception:  # noqa: BLE001 - tolerate exotic mapping objects
            cached = None
        if cached is not None:
            reordered = _reorder_cached(cached, mol, _heavy_indices(mol))
            if reordered is not None:
                return reordered

    reference = Chem.MolFromSmiles(canonical) if canonical else Chem.Mol(mol)
    if reference is None:
        reference = Chem.Mol(mol)
    ensemble = _generate_ensemble(reference, n_confs, seed)
    _CONFORMER_CACHE[key] = ensemble
    if conformer_cache is not None and conformer_cache is not _CONFORMER_CACHE:
        try:
            conformer_cache[key] = ensemble
        except Exception:  # noqa: BLE001 - cache may be read-only
            pass

    reordered = _reorder_cached(ensemble, mol, _heavy_indices(mol))
    if reordered is not None:
        return reordered

    # Extremely defensive: canonical ranks did not map back onto the input, so
    # compute the ensemble on the input molecule directly.
    direct = _generate_ensemble(mol, n_confs, seed)
    direct.pop("ref_ranks", None)
    return direct


# ---------------------------------------------------------------------------
# Section 5: frozen MolWarp Spatial Distortion Functional W*
# ---------------------------------------------------------------------------


def _heavy_local_graph(
    mol: Chem.Mol,
) -> tuple[
    list[int],
    dict[int, int],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Return the heavy-atom graph relabelled contiguously ``0..n-1``.

    Matches the ``graph_data`` contract of ``autoresearch/eval_stage3_metric.py``:
    ``edges`` are local ``(a, b)`` index pairs, together with ring flags, bond
    orders, and the ``-1``-for-disconnected shortest-hop matrix ``dist_2d``.
    """
    heavy = _heavy_indices(mol)
    local = {atom: idx for idx, atom in enumerate(heavy)}
    n = len(heavy)
    edge_list: list[tuple[int, int]] = []
    ring_flags: list[bool] = []
    bond_orders: list[float] = []
    adjacency: list[list[int]] = [[] for _ in range(n)]
    for bond in mol.GetBonds():
        u = bond.GetBeginAtomIdx()
        v = bond.GetEndAtomIdx()
        if u not in local or v not in local:
            continue
        a, b = local[u], local[v]
        edge_list.append((a, b))
        adjacency[a].append(b)
        adjacency[b].append(a)
        ring_flags.append(bool(bond.IsInRing()))
        bond_orders.append(float(bond.GetBondTypeAsDouble()))

    dist = np.full((n, n), -1, dtype=np.int64)
    for source in range(n):
        dist[source] = np.asarray(_bfs_distances(adjacency, source), dtype=np.int64)

    edges = (
        np.asarray(edge_list, dtype=np.int64)
        if edge_list
        else np.zeros((0, 2), dtype=np.int64)
    )
    return (
        heavy,
        local,
        edges,
        np.asarray(ring_flags, dtype=bool),
        np.asarray(bond_orders, dtype=np.float64),
        dist,
    )


def _aligned_r_bar(
    ensemble: dict[str, Any], heavy: Sequence[int]
) -> np.ndarray:
    """Align an ensemble's mean-distance matrix to ``heavy`` (input order)."""
    n = len(heavy)
    if ensemble is None or n == 0:
        return np.zeros((n, n), dtype=np.float64)
    mean = np.asarray(ensemble["mean_distances"], dtype=np.float64)
    ensemble_heavy = list(ensemble["heavy_indices"])
    if ensemble_heavy == list(heavy):
        r_bar = mean
    else:
        position = {atom: idx for idx, atom in enumerate(ensemble_heavy)}
        try:
            order = [position[atom] for atom in heavy]
        except KeyError:
            return np.zeros((n, n), dtype=np.float64)
        r_bar = mean[np.ix_(order, order)]
    r_bar = np.nan_to_num(r_bar, nan=0.0, posinf=0.0, neginf=0.0)
    r_bar = np.maximum(r_bar, 0.0)
    # Match the float32 distance-matrix contract of eval_stage3_metric.
    return np.asarray(r_bar, dtype=np.float32).astype(np.float64)


def _molwarp_w_from_arrays(
    n_atoms: int,
    seq_len: int,
    token_pos: np.ndarray,
    edges: np.ndarray,
    edge_is_ring: np.ndarray,
    edge_bond_order: np.ndarray,
    dist_2d: np.ndarray,
    r_bar: np.ndarray,
    beta: float,
    rho: float,
    lam: float,
) -> dict[str, float]:
    """Exact finite-array kernel for :func:`molwarp_distortion_W`."""
    zero = {
        "molwarp_distortion_W": 0.0,
        "molwarp_w_2d": 0.0,
        "molwarp_w_3d": 0.0,
    }
    if n_atoms <= 1 or seq_len <= 1:
        return zero

    beta = float(beta)
    rho = float(rho)
    lam = float(lam)
    if not math.isfinite(rho) or rho <= 0.0:
        return zero

    token_pos = np.asarray(token_pos, dtype=np.float64)
    rho_sq = rho * rho

    numerator_2d = 0.0
    denominator_2d = 0.0
    edges = np.asarray(edges)
    if edges.ndim == 2 and edges.shape[0] > 0:
        u = edges[:, 0].astype(np.int64)
        v = edges[:, 1].astype(np.int64)
        ring = np.asarray(edge_is_ring, dtype=bool)
        order = np.asarray(edge_bond_order, dtype=np.float64)
        edge_weight = (1.0 + beta * ring.astype(np.float64)) * np.maximum(order, 1.0)
        delta = np.maximum(0.0, np.abs(token_pos[u] - token_pos[v]) - 1.0)
        delta_sq = delta * delta
        linear = delta / (delta + rho)
        quadratic = delta_sq / (delta_sq + rho_sq)
        phi = np.where(ring, linear, quadratic + lam * linear)
        numerator_2d = float(np.sum(edge_weight * phi))
        denominator_2d = float(np.sum(edge_weight))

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
    return {
        "molwarp_distortion_W": w,
        "molwarp_w_2d": float(w_2d),
        "molwarp_w_3d": float(w_3d),
    }


def molwarp_distortion_W(
    mol: Chem.Mol | str,
    tokens: Sequence[str] | str,
    *,
    atom_token_pos: Sequence[int] | None = None,
    conformer_cache: dict[Any, Any] | None = None,
    n_confs: int = 5,
    beta: float = MOLWARP_W_BETA,
    rho: float = MOLWARP_W_RHO,
    lam: float = MOLWARP_W_LAM,
    r_bar_all: np.ndarray | None = None,
    seed: int = 42,
) -> dict[str, float]:
    """Frozen MolWarp Spatial Distortion Functional ``W*`` (MATH_SPEC Sec. 5).

    Implements exactly the rational Spectral-Conformational Pade partition
    of ``autoresearch/candidate_metric.py`` (``a8a7d26``):

    ``W* = N / (N + D)`` with a 2D covalent channel and a 3D Boltzmann folding
    channel.  Returns ``{"molwarp_distortion_W", "molwarp_w_2d",
    "molwarp_w_3d"}``; single-atom and edgeless graphs return ``0.0``.

    ``atom_token_pos`` may be indexed either by heavy-atom local order
    (``0..n-1``) or by the input RDKit atom index (length ``mol.GetNumAtoms()``);
    when omitted it is computed via :func:`align_atoms_to_tokens`.
    ``r_bar_all`` (if supplied, in local heavy order) bypasses conformer
    generation and is used verbatim for exact candidate-metric parity.
    """
    mol = _as_mol(mol)
    token_list = _normalise_tokens(tokens)
    seq_len = len(token_list)

    heavy, _local, edges, edge_is_ring, edge_bond_order, dist_2d = (
        _heavy_local_graph(mol)
    )
    n_atoms = len(heavy)

    if n_atoms <= 1 or seq_len <= 1:
        return {
            "molwarp_distortion_W": 0.0,
            "molwarp_w_2d": 0.0,
            "molwarp_w_3d": 0.0,
        }

    if atom_token_pos is not None:
        positions = np.asarray(atom_token_pos)
        if positions.ndim != 1:
            raise ValueError("atom_token_pos must be a 1-D sequence.")
        if positions.shape[0] == mol.GetNumAtoms() and positions.shape[0] != n_atoms:
            token_pos = np.asarray(
                [positions[atom] for atom in heavy], dtype=np.float64
            )
        elif positions.shape[0] == n_atoms:
            token_pos = np.asarray(positions, dtype=np.float64)
        else:
            raise ValueError(
                "atom_token_pos length must equal the heavy-atom count or the "
                "total atom count."
            )
    else:
        alignment = align_atoms_to_tokens(mol, token_list)
        token_pos = np.asarray(
            [alignment["token_index"][atom] for atom in heavy], dtype=np.float64
        )

    if r_bar_all is not None:
        r_bar = np.asarray(r_bar_all, dtype=np.float64)
        if r_bar.shape != (n_atoms, n_atoms):
            raise ValueError("r_bar_all must have shape (num_heavy_atoms, num_heavy_atoms).")
        r_bar = np.nan_to_num(r_bar, nan=0.0, posinf=0.0, neginf=0.0)
        r_bar = np.maximum(r_bar, 0.0)
    else:
        try:
            ensemble = compute_boltzmann_3d_distances(
                mol,
                n_confs=n_confs,
                seed=seed,
                conformer_cache=conformer_cache,
            )
        except Exception:  # noqa: BLE001 - degrade cleanly to a 2D-only score
            ensemble = None
        if ensemble is None:
            r_bar = np.zeros((n_atoms, n_atoms), dtype=np.float64)
        else:
            r_bar = _aligned_r_bar(ensemble, heavy)

    return _molwarp_w_from_arrays(
        n_atoms,
        seq_len,
        token_pos,
        edges,
        edge_is_ring,
        edge_bond_order,
        dist_2d,
        r_bar,
        beta,
        rho,
        lam,
    )


# ---------------------------------------------------------------------------
# Section 3: 2D topological metrics
# ---------------------------------------------------------------------------


def _bfs_distances(adjacency: Sequence[Sequence[int]], start: int) -> list[int]:
    distances = [-1] * len(adjacency)
    distances[start] = 0
    queue: deque[int] = deque([start])
    while queue:
        node = queue.popleft()
        for neighbour in adjacency[node]:
            if distances[neighbour] == -1:
                distances[neighbour] = distances[node] + 1
                queue.append(neighbour)
    return distances


def _spearman_2d(
    heavy: Sequence[int],
    token_positions: Sequence[int],
    adjacency: Sequence[Sequence[int]],
) -> float:
    token_spans: list[float] = []
    hop_distances: list[float] = []
    for u in heavy:
        shortest = _bfs_distances(adjacency, u)
        for v in heavy:
            if v <= u:
                continue
            if shortest[v] < 0:
                continue
            token_spans.append(float(abs(token_positions[u] - token_positions[v])))
            hop_distances.append(float(shortest[v]))

    if len(token_spans) < 3:
        return 0.0
    if len(set(token_spans)) < 2 or len(set(hop_distances)) < 2:
        return 0.0

    try:
        from scipy.stats import spearmanr

        result = spearmanr(token_spans, hop_distances)
        value = getattr(result, "statistic", None)
        if value is None:
            value = getattr(result, "correlation", None)
        if value is None:
            value = result[0]
        return _clip_spearman(float(value))
    except Exception:  # noqa: BLE001 - fall back to 0 on degenerate inputs
        return 0.0


# ---------------------------------------------------------------------------
# Composite objective
# ---------------------------------------------------------------------------


def compute_distortion(
    mol: Chem.Mol | str,
    tokens: Sequence[str] | str,
    *,
    n_confs: int = 5,
    seed: int = 42,
    conformer_cache: dict[Any, Any] | None = None,
) -> dict[str, float]:
    """Compute all Track A spatial-distortion metrics plus frozen ``W*``.

    See ``docs/MATH_SPEC.md`` Sections 3--5.  The returned mapping always
    contains the required keys and finite, bounded values.  The frozen Stage 3
    MolWarp functional is reported as ``molwarp_distortion_W`` together with its
    ``molwarp_w_2d`` and ``molwarp_w_3d`` free-energy components; all legacy
    keys and values are preserved exactly.
    """
    mol = _as_mol(mol)
    token_list = _normalise_tokens(tokens)
    alignment = align_atoms_to_tokens(mol, token_list)

    heavy: list[int] = alignment["heavy_atom_indices"]
    n = len(heavy)
    L = len(token_list)
    token_index: list[int] = alignment["token_index"]
    atom_index: list[int] = alignment["atom_index"]

    heavy_set = set(heavy)
    edges: list[tuple[int, int]] = []
    ring_edges: list[tuple[int, int]] = []
    adjacency: list[list[int]] = [[] for _ in range(mol.GetNumAtoms())]
    for bond in mol.GetBonds():
        u = bond.GetBeginAtomIdx()
        v = bond.GetEndAtomIdx()
        if u not in heavy_set or v not in heavy_set:
            continue
        edges.append((u, v))
        adjacency[u].append(v)
        adjacency[v].append(u)
        if bond.IsInRing():
            ring_edges.append((u, v))

    # --- 2D token-space metrics -------------------------------------------
    if n < 2 or not edges or L <= 1:
        norm_edge_span = 0.0
        norm_bandwidth = 0.0
        norm_cutwidth = 0.0
    else:
        spans = [abs(token_index[u] - token_index[v]) for u, v in edges]
        norm_edge_span = _clip01(sum(spans) / (len(edges) * (L - 1)))
        norm_bandwidth = _clip01(max(spans) / (L - 1))

        cutwidth = 0
        for cut in range(L - 1):
            crossing = sum(
                1
                for u, v in edges
                if min(token_index[u], token_index[v])
                <= cut
                < max(token_index[u], token_index[v])
            )
            cutwidth = max(cutwidth, crossing)
        norm_cutwidth = _clip01(cutwidth / len(edges))

    # --- 2D atom-space metrics --------------------------------------------
    if n < 2 or not edges or n <= 1:
        atom_norm_edge_span = 0.0
        atom_norm_bandwidth = 0.0
    else:
        atom_spans = [abs(atom_index[u] - atom_index[v]) for u, v in edges]
        atom_norm_edge_span = _clip01(sum(atom_spans) / (len(edges) * (n - 1)))
        atom_norm_bandwidth = _clip01(max(atom_spans) / (n - 1))

    # --- Ring closure stretch ---------------------------------------------
    if not ring_edges or L <= 1 or n < 2:
        ring_closure_stretch = 0.0
    else:
        ring_spans = [abs(token_index[u] - token_index[v]) for u, v in ring_edges]
        ring_closure_stretch = _clip01(sum(ring_spans) / (len(ring_edges) * (L - 1)))

    # --- 2D rank correlation ----------------------------------------------
    spearman_2d = _spearman_2d(heavy, token_index, adjacency)

    # --- 3D Boltzmann distortion ------------------------------------------
    boltzmann_3d_distortion = 0.0
    num_3d_contacts = 0
    distance_matrix: np.ndarray | None = None
    heavy_position = {atom_idx: pos for pos, atom_idx in enumerate(heavy)}
    try:
        ensemble = compute_boltzmann_3d_distances(
            mol, n_confs=n_confs, seed=seed, conformer_cache=conformer_cache
        )
        mean_distances = np.asarray(ensemble["mean_distances"], dtype=float)
        ensemble_heavy = list(ensemble["heavy_indices"])
    except Exception:  # noqa: BLE001 - cleanly degrade to a 2D-only score
        ensemble = None
        mean_distances = None
        ensemble_heavy = []

    conformer_n_confs = 0
    conformer_3d_valid = 0.0
    if ensemble is not None:
        try:
            conformer_n_confs = int(ensemble.get("num_conformers", 0))
        except (TypeError, ValueError):
            conformer_n_confs = 0
        if (
            conformer_n_confs > 0
            and mean_distances is not None
            and mean_distances.size > 0
            and bool(np.isfinite(mean_distances).all())
        ):
            conformer_3d_valid = 1.0

    if mean_distances is not None and n >= 2 and L > 1:
        if ensemble_heavy == heavy:
            distance_matrix = mean_distances
        else:
            # Align the ensemble's heavy order to our heavy order if possible.
            pos = {atom_idx: i for i, atom_idx in enumerate(ensemble_heavy)}
            try:
                order = [pos[atom_idx] for atom_idx in heavy]
                distance_matrix = mean_distances[np.ix_(order, order)]
            except KeyError:
                distance_matrix = None

        if distance_matrix is not None:
            hops: dict[tuple[int, int], int] = {}
            for u in heavy:
                shortest = _bfs_distances(adjacency, u)
                for v in heavy:
                    if v > u and shortest[v] >= 0:
                        hops[(u, v)] = shortest[v]

            def _mean_distance(u: int, v: int) -> float:
                a = heavy_position[u]
                b = heavy_position[v]
                value = float(distance_matrix[a, b])
                if not math.isfinite(value):
                    return math.inf
                return value

            contacts: list[tuple[int, int]] = []
            for u in heavy:
                for v in heavy:
                    if v <= u:
                        continue
                    hop = hops.get((u, v))
                    if hop is None or hop < 4:
                        continue
                    if _mean_distance(u, v) < 4.5:
                        contacts.append((u, v))
            num_3d_contacts = len(contacts)

            if contacts:
                candidates = contacts
            elif n >= 3:
                candidates = [
                    (u, v)
                    for u in heavy
                    for v in heavy
                    if v > u
                    and hops.get((u, v), -1) >= 2
                ]
            else:
                candidates = []

            numerator = 0.0
            denominator = 0.0
            for u, v in candidates:
                distance = _mean_distance(u, v)
                if not math.isfinite(distance) or distance <= 0.0:
                    continue
                weight = 1.0 / max(distance, 1e-6)
                token_span = abs(token_index[u] - token_index[v]) / (L - 1)
                numerator += weight * token_span
                denominator += weight
            if denominator > 0.0:
                boltzmann_3d_distortion = _clip01(numerator / denominator)

    fertility = L / max(n, 1)

    # --- Frozen MolWarp Spatial Distortion Functional W* (MATH_SPEC 5) -----
    if n >= 2 and L > 1:
        (
            _w_heavy,
            _w_local,
            w_edges,
            w_ring,
            w_bond_order,
            w_dist_2d,
        ) = _heavy_local_graph(mol)
        w_token_pos = np.asarray(
            [token_index[atom] for atom in heavy], dtype=np.float64
        )
        if distance_matrix is not None:
            w_r_bar = np.nan_to_num(
                np.asarray(distance_matrix, dtype=np.float64),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
            w_r_bar = np.maximum(w_r_bar, 0.0)
            w_r_bar = np.asarray(w_r_bar, dtype=np.float32).astype(np.float64)
        else:
            w_r_bar = np.zeros((n, n), dtype=np.float64)
        w_metrics = _molwarp_w_from_arrays(
            n,
            L,
            w_token_pos,
            w_edges,
            w_ring,
            w_bond_order,
            w_dist_2d,
            w_r_bar,
            MOLWARP_W_BETA,
            MOLWARP_W_RHO,
            MOLWARP_W_LAM,
        )
    else:
        w_metrics = {
            "molwarp_distortion_W": 0.0,
            "molwarp_w_2d": 0.0,
            "molwarp_w_3d": 0.0,
        }

    return {
        "molwarp_distortion_W": w_metrics["molwarp_distortion_W"],
        "molwarp_w_2d": w_metrics["molwarp_w_2d"],
        "molwarp_w_3d": w_metrics["molwarp_w_3d"],
        "norm_edge_span": _clip01(norm_edge_span),
        "norm_bandwidth": _clip01(norm_bandwidth),
        "boltzmann_3d_distortion": _clip01(boltzmann_3d_distortion),
        "atom_norm_edge_span": _clip01(atom_norm_edge_span),
        "atom_norm_bandwidth": _clip01(atom_norm_bandwidth),
        "ring_closure_stretch": _clip01(ring_closure_stretch),
        "norm_cutwidth": _clip01(norm_cutwidth),
        "spearman_2d": _clip_spearman(spearman_2d),
        "num_tokens": float(L),
        "num_heavy_atoms": float(n),
        "fertility": float(fertility),
        "num_3d_contacts": float(num_3d_contacts),
        "conformer_3d_valid": float(conformer_3d_valid),
        "conformer_n_confs": float(conformer_n_confs),
    }
