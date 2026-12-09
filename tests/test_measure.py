"""Unit tests for :mod:`molwarp.measure` (MATH_SPEC Sections 2--5)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from rdkit import Chem

from molwarp import measure
from molwarp.measure import (
    align_atoms_to_tokens,
    compute_boltzmann_3d_distances,
    compute_distortion,
)

REQUIRED_KEYS = {
    "norm_edge_span",
    "norm_bandwidth",
    "boltzmann_3d_distortion",
    "atom_norm_edge_span",
    "atom_norm_bandwidth",
    "ring_closure_stretch",
    "norm_cutwidth",
    "spearman_2d",
    "num_tokens",
    "num_heavy_atoms",
    "fertility",
    "num_3d_contacts",
}


def _mol(smiles: str) -> Chem.Mol:
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None
    return mol


def _char_tokens(smiles: str) -> list[str]:
    return list(smiles)


COUNT_KEYS = {"num_tokens", "num_heavy_atoms", "fertility", "num_3d_contacts"}
BOUNDED_KEYS = REQUIRED_KEYS - COUNT_KEYS - {"spearman_2d"}


def _assert_bounds(metrics: dict[str, float]) -> None:
    assert REQUIRED_KEYS <= metrics.keys()
    for key in REQUIRED_KEYS:
        value = metrics[key]
        assert math.isfinite(value), key
        if key != "spearman_2d":
            assert value >= 0.0, (key, value)
    for key in BOUNDED_KEYS:
        assert 0.0 <= metrics[key] <= 1.0, (key, metrics[key])
    assert -1.0 <= metrics["spearman_2d"] <= 1.0


def test_required_keys_and_bounds_across_molecules():
    cases = [
        ("C", ["C"]),
        ("CC", _char_tokens("CC")),
        ("CCC", _char_tokens("CCC")),
        ("CCO", ["CC", "O"]),
        ("CC(=O)O", _char_tokens("CC(=O)O")),
        ("C1CCCCC1", _char_tokens("C1CCCCC1")),
        ("c1ccccc1", _char_tokens("c1ccccc1")),
        ("C.C", _char_tokens("C.C")),
    ]
    for smiles, tokens in cases:
        metrics = compute_distortion(_mol(smiles), tokens)
        _assert_bounds(metrics)
        assert metrics["num_tokens"] == float(len(tokens))
        assert metrics["num_heavy_atoms"] == float(_mol(smiles).GetNumAtoms())
        assert metrics["fertility"] == pytest.approx(
            len(tokens) / max(_mol(smiles).GetNumAtoms(), 1)
        )


def test_single_atom_metrics_are_zero():
    mol = _mol("C")
    metrics = compute_distortion(mol, ["C"])

    _assert_bounds(metrics)
    assert metrics["num_tokens"] == 1.0
    assert metrics["num_heavy_atoms"] == 1.0
    assert metrics["fertility"] == 1.0
    for key in (
        "norm_edge_span",
        "norm_bandwidth",
        "boltzmann_3d_distortion",
        "atom_norm_edge_span",
        "atom_norm_bandwidth",
        "ring_closure_stretch",
        "norm_cutwidth",
        "spearman_2d",
        "num_3d_contacts",
    ):
        assert metrics[key] == 0.0, key


def test_linear_chain_exact_minla_and_bandwidth():
    # Propane is a path graph; with one character per atom the normalized
    # MinLA edge span is (n - 1) / ((n - 1) * (L - 1)) = 1 / (n - 1).
    mol = _mol("CCC")
    metrics = compute_distortion(mol, _char_tokens("CCC"))

    assert metrics["norm_edge_span"] == pytest.approx(0.5)
    assert metrics["norm_bandwidth"] == pytest.approx(0.5)
    assert metrics["atom_norm_edge_span"] == pytest.approx(0.5)
    assert metrics["atom_norm_bandwidth"] == pytest.approx(0.5)
    assert metrics["norm_cutwidth"] == pytest.approx(0.5)
    assert metrics["ring_closure_stretch"] == 0.0
    assert metrics["spearman_2d"] == pytest.approx(1.0)
    assert metrics["num_tokens"] == 3.0
    assert metrics["num_heavy_atoms"] == 3.0
    assert metrics["fertility"] == 1.0


def test_ethane_linear_chain_edge_span_is_maximal():
    metrics = compute_distortion(_mol("CC"), ["C", "C"])
    assert metrics["norm_edge_span"] == pytest.approx(1.0)
    assert metrics["norm_bandwidth"] == pytest.approx(1.0)
    assert metrics["atom_norm_edge_span"] == pytest.approx(1.0)
    assert metrics["atom_norm_bandwidth"] == pytest.approx(1.0)
    assert metrics["spearman_2d"] == 0.0  # fewer than 3 pairs


def test_multi_atom_subwords_share_token_position():
    mol = _mol("CCO")
    tokens = ["CC", "O"]

    alignment = align_atoms_to_tokens(mol, tokens)
    assert alignment["token_index"] == [0, 0, 1]
    assert alignment["atom_index"] == [0, 1, 2]
    assert alignment["atom_to_token"] == {0: 0, 1: 0, 2: 1}

    metrics = compute_distortion(mol, tokens)
    # Edges: (0, 1) span 0 and (1, 2) span 1; L - 1 = 1, |E| = 2.
    assert metrics["norm_edge_span"] == pytest.approx(0.5)
    assert metrics["norm_bandwidth"] == pytest.approx(1.0)
    assert metrics["atom_norm_edge_span"] == pytest.approx(0.5)
    assert metrics["atom_norm_bandwidth"] == pytest.approx(0.5)
    assert metrics["num_tokens"] == 2.0
    assert metrics["num_heavy_atoms"] == 3.0
    assert metrics["fertility"] == pytest.approx(2.0 / 3.0)


def test_zero_atom_syntax_tokens_inflate_token_space_only():
    # Isobutane: branch delimiters occupy real token indices but emit no atom.
    mol = _mol("CC(C)C")
    tokens = _char_tokens("CC(C)C")
    alignment = align_atoms_to_tokens(mol, tokens)

    assert alignment["num_tokens"] == 6
    assert alignment["num_heavy_atoms"] == 4
    assert alignment["token_index"] == [0, 1, 3, 5]
    assert alignment["atom_index"] == [0, 1, 2, 3]

    metrics = compute_distortion(mol, tokens)
    assert metrics["num_tokens"] == 6.0
    assert metrics["num_heavy_atoms"] == 4.0
    assert metrics["fertility"] == pytest.approx(1.5)
    # Token-space bandwidth is inflated by the "(" and ")" tokens.
    assert metrics["norm_bandwidth"] == pytest.approx(4.0 / 5.0)
    assert metrics["atom_norm_bandwidth"] == pytest.approx(2.0 / 3.0)
    assert metrics["norm_bandwidth"] > metrics["atom_norm_bandwidth"]


def test_control_tokens_occupy_indices_but_are_not_reconstructed():
    mol = _mol("CCC")
    plain = compute_distortion(mol, ["C", "C", "C"])
    padded = compute_distortion(mol, ["C", "[PAD]", "C", "C"])

    assert padded["num_tokens"] == 4.0
    assert padded["num_heavy_atoms"] == 3.0
    assert padded["fertility"] == pytest.approx(4.0 / 3.0)
    # The zero-atom control token shifts the atoms after it, increasing the
    # worst-case token-space edge span while leaving atom space untouched.
    assert padded["norm_bandwidth"] == pytest.approx(2.0 / 3.0)
    assert padded["norm_bandwidth"] > plain["norm_bandwidth"]
    assert padded["atom_norm_bandwidth"] == pytest.approx(plain["atom_norm_bandwidth"])
    assert padded["atom_norm_edge_span"] == pytest.approx(plain["atom_norm_edge_span"])


def test_ring_closure_stretch_and_cutwidth_cyclohexane():
    smiles = "C1CCCCC1"
    mol = _mol(smiles)
    metrics = compute_distortion(mol, _char_tokens(smiles))

    # Ring-closing digit tokens sit after the six atoms; the closing bond
    # therefore stretches further than the sequential ring bonds.
    assert metrics["ring_closure_stretch"] == pytest.approx(12.0 / (6.0 * 7.0))
    assert metrics["ring_closure_stretch"] > 0.0
    assert metrics["norm_cutwidth"] == pytest.approx(1.0 / 3.0)
    assert metrics["spearman_2d"] > 0.0


def test_macrocycle_has_boltzmann_3d_contacts():
    smiles = "C1CCCCCCCCCCC1"  # 12-membered macrocycle
    mol = _mol(smiles)
    metrics = compute_distortion(mol, _char_tokens(smiles))

    _assert_bounds(metrics)
    assert metrics["num_heavy_atoms"] == 12.0
    assert metrics["num_3d_contacts"] > 0.0
    assert 0.0 < metrics["boltzmann_3d_distortion"] <= 1.0


def test_disconnected_molecule_is_handled_cleanly():
    smiles = "C.C"
    mol = _mol(smiles)
    metrics = compute_distortion(mol, _char_tokens(smiles))

    _assert_bounds(metrics)
    assert metrics["num_tokens"] == 3.0
    assert metrics["num_heavy_atoms"] == 2.0
    assert metrics["fertility"] == pytest.approx(1.5)
    assert metrics["norm_edge_span"] == 0.0
    assert metrics["norm_bandwidth"] == 0.0
    assert metrics["norm_cutwidth"] == 0.0
    assert metrics["boltzmann_3d_distortion"] == 0.0


def test_boltzmann_3d_deterministic_and_cached():
    mol = _mol("CCO")
    first = compute_boltzmann_3d_distances(mol, n_confs=5, seed=42)
    second = compute_boltzmann_3d_distances(mol, n_confs=5, seed=42)

    np.testing.assert_array_equal(first["mean_distances"], second["mean_distances"])
    np.testing.assert_array_equal(first["variances"], second["variances"])
    np.testing.assert_array_equal(first["weights"], second["weights"])
    assert first["num_conformers"] == second["num_conformers"]
    assert first["num_conformers"] >= 1

    canonical = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
    assert (canonical, 5, 42) in measure._CONFORMER_CACHE


def test_distance_cache_is_invariant_to_input_atom_order():
    mol = _mol("CCO")
    renumbered = Chem.RenumberAtoms(mol, [2, 1, 0])

    first = compute_boltzmann_3d_distances(mol)
    second = compute_boltzmann_3d_distances(renumbered)

    # Both are returned in their own heavy-atom order; reorder the second to
    # the first molecule's atom order and compare.
    reorder = [2, 1, 0]
    np.testing.assert_allclose(
        first["mean_distances"], second["mean_distances"][np.ix_(reorder, reorder)]
    )


def test_compute_distortion_deterministic():
    smiles = "CC(=O)Oc1ccccc1C(=O)O"
    mol = _mol(smiles)
    tokens = _char_tokens(Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True))

    first = compute_distortion(mol, tokens)
    second = compute_distortion(mol, tokens)
    assert first == second
    _assert_bounds(first)


def test_alignment_invariant_to_input_atom_renumbering():
    mol = _mol("CCO")
    tokens = _char_tokens(Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True))
    renumbered = Chem.RenumberAtoms(mol, [2, 1, 0])

    first = align_atoms_to_tokens(mol, tokens)
    second = align_atoms_to_tokens(renumbered, tokens)

    # Token positions keyed by atom map number (canonical atom identity) should
    # agree between equivalent atom orderings.
    assert sorted(first["token_index"]) == sorted(second["token_index"])
    assert sorted(first["atom_index"]) == sorted(second["atom_index"])
    assert first["num_tokens"] == second["num_tokens"]
    assert first["num_heavy_atoms"] == second["num_heavy_atoms"]
