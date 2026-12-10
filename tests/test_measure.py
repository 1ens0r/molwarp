"""Unit tests for :mod:`molwarp.measure` (MATH_SPEC Sections 2--5)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from molwarp import measure
from molwarp.measure import (
    MOLWARP_W_BETA,
    MOLWARP_W_LAM,
    MOLWARP_W_RHO,
    align_atoms_to_tokens,
    compute_boltzmann_3d_distances,
    compute_distortion,
    molwarp_distortion_W,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
AUTORESEARCH_DIR = REPO_ROOT / "autoresearch"
if str(AUTORESEARCH_DIR) not in sys.path:
    sys.path.insert(0, str(AUTORESEARCH_DIR))

import candidate_metric as _candidate_metric  # noqa: E402
import eval_stage3_metric as _stage3  # noqa: E402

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


def test_smiles_fallback_marker_is_a_special_token():
    mol = _mol("CC")
    tokens = ["<smiles>", "C", "C"]

    alignment = align_atoms_to_tokens(mol, tokens)
    assert alignment["token_index"] == [1, 2]
    assert alignment["num_tokens"] == 3
    metrics = compute_distortion(mol, tokens, n_confs=1)
    assert metrics["num_tokens"] == 3.0
    assert metrics["num_heavy_atoms"] == 2.0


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


# ---------------------------------------------------------------------------
# Section 5: frozen MolWarp Spatial Distortion Functional W*
# ---------------------------------------------------------------------------

W_KEYS = {"molwarp_distortion_W", "molwarp_w_2d", "molwarp_w_3d"}


def _w_local_positions(mol: Chem.Mol, smiles: str) -> np.ndarray:
    alignment = align_atoms_to_tokens(mol, _char_tokens(smiles))
    heavy = [i for i in range(mol.GetNumAtoms()) if mol.GetAtomWithIdx(i).GetAtomicNum() > 1]
    return np.asarray([alignment["token_index"][atom] for atom in heavy], dtype=float)


def test_w_frozen_constants():
    assert MOLWARP_W_BETA == 4.0
    assert MOLWARP_W_RHO == 1.1
    assert MOLWARP_W_LAM == 5.0
    assert measure.MOLWARP_W_BETA == MOLWARP_W_BETA
    assert measure.MOLWARP_W_RHO == MOLWARP_W_RHO
    assert measure.MOLWARP_W_LAM == MOLWARP_W_LAM


@pytest.mark.parametrize(
    "smiles,tokens",
    [
        ("C", ["C"]),
        ("CC", list("CC")),
        ("CCC", list("CCC")),
        ("CCO", ["CC", "O"]),
        ("CC(=O)O", list("CC(=O)O")),
        ("C1CCCCC1", list("C1CCCCC1")),
        ("c1ccccc1", list("c1ccccc1")),
        ("C.C", list("C.C")),
    ],
)
def test_w_non_negative_and_bounded(smiles, tokens):
    metrics = molwarp_distortion_W(_mol(smiles), tokens)
    assert set(metrics) == W_KEYS
    for key, value in metrics.items():
        assert math.isfinite(value), key
        assert 0.0 <= value < 1.0, (key, value)
    # Strict upper bound only holds when the denominator is non-zero.
    assert metrics["molwarp_distortion_W"] <= 1.0
    assert metrics["molwarp_w_2d"] <= 1.0
    assert metrics["molwarp_w_3d"] <= 1.0


def test_w_single_atom_is_exactly_zero():
    metrics = molwarp_distortion_W(_mol("C"), ["C"])
    assert metrics == {
        "molwarp_distortion_W": 0.0,
        "molwarp_w_2d": 0.0,
        "molwarp_w_3d": 0.0,
    }


def test_w_edgeless_disconnected_is_exactly_zero():
    metrics = molwarp_distortion_W(_mol("C.C"), list("C.C"))
    assert metrics == {
        "molwarp_distortion_W": 0.0,
        "molwarp_w_2d": 0.0,
        "molwarp_w_3d": 0.0,
    }


@pytest.mark.parametrize("smiles", ["CCC", "CCCCCC", "CCCCCCCCCC"])
def test_w_2d_component_is_zero_on_undistorted_linear_paths(smiles):
    # Eliminates the legacy 1/(L-1) size artifact: adjacent atoms are one token
    # apart, so the clamped excess stretch delta = max(0, 1 - 1) = 0 for every
    # bond regardless of chain length.
    metrics = molwarp_distortion_W(_mol(smiles), _char_tokens(smiles))
    assert metrics["molwarp_w_2d"] == 0.0
    # The 3D folding channel is still allowed to contribute for long chains.
    assert 0.0 <= metrics["molwarp_distortion_W"] < 1.0


def test_w_multi_atom_token_span_zero_is_well_defined():
    # "CC" merges atoms 0 and 1 into one token: span = 0 -> delta = 0.
    metrics = molwarp_distortion_W(_mol("CCO"), ["CC", "O"])
    assert set(metrics) == W_KEYS
    assert 0.0 <= metrics["molwarp_distortion_W"] < 1.0
    assert metrics["molwarp_w_2d"] == 0.0


@pytest.mark.parametrize("smiles", ["CCO", "CC(=O)O", "C1CCCCC1"])
def test_w_vertex_relabeling_invariance(smiles):
    mol = _mol(smiles)
    tokens = _char_tokens(smiles)
    order = list(range(mol.GetNumAtoms() - 1, -1, -1))
    relabeled = Chem.RenumberAtoms(mol, order)

    original = molwarp_distortion_W(mol, tokens)["molwarp_distortion_W"]
    permuted = molwarp_distortion_W(relabeled, tokens)["molwarp_distortion_W"]
    assert abs(original - permuted) < 1e-10


@pytest.mark.parametrize("smiles", ["CCC", "C1CCCCC1", "CC(C)CC(C)C"])
def test_w_strictly_increases_when_covalent_bonds_stretch(smiles):
    mol = _mol(smiles)
    tokens = _char_tokens(smiles)
    positions = _w_local_positions(mol, smiles)
    zero_r = np.zeros((positions.shape[0], positions.shape[0]), dtype=float)

    baseline = molwarp_distortion_W(
        mol, tokens, atom_token_pos=positions, r_bar_all=zero_r
    )["molwarp_distortion_W"]
    # Scale every token position by 2: every covalent edge span grows, so every
    # clamped excess stretch is non-decreasing and at least one strictly grows.
    stretched = molwarp_distortion_W(
        mol, tokens, atom_token_pos=positions * 2.0, r_bar_all=zero_r
    )["molwarp_distortion_W"]
    assert stretched > baseline


def test_w_missing_3d_coordinates_degrades_to_2d_only():
    mol = _mol("C1CCCCC1")
    tokens = _char_tokens("C1CCCCC1")
    zero_r = np.zeros((mol.GetNumAtoms(), mol.GetNumAtoms()), dtype=float)
    metrics = molwarp_distortion_W(mol, tokens, r_bar_all=zero_r)
    assert metrics["molwarp_w_3d"] == 0.0
    assert 0.0 <= metrics["molwarp_distortion_W"] < 1.0


@pytest.mark.parametrize(
    "smiles,tokens",
    [
        ("CCC", list("CCC")),
        ("C1CCCCC1", list("C1CCCCC1")),
        ("CC(=O)O", list("CC(=O)O")),
        ("CC(=O)Oc1ccccc1C(=O)O", list("CC(=O)Oc1ccccc1C(=O)O")),
    ],
)
def test_w_exact_parity_with_candidate_metric(smiles, tokens):
    mol = _mol(smiles)
    ensemble = compute_boltzmann_3d_distances(mol)
    graph = _stage3.build_graph_data(smiles, tokens, ensemble)

    reference = _candidate_metric.compute_w(graph)
    ours = molwarp_distortion_W(
        mol,
        tokens,
        atom_token_pos=graph["atom_token_pos"],
        r_bar_all=graph["r_bar_all"],
    )["molwarp_distortion_W"]
    assert abs(reference - ours) < 1e-10, (reference, ours)


def test_compute_distortion_embeds_matching_w_star():
    smiles = "C1CCCCC1"
    mol = _mol(smiles)
    tokens = _char_tokens(smiles)
    combined = compute_distortion(mol, tokens)
    standalone = molwarp_distortion_W(mol, tokens)
    for key in W_KEYS:
        assert combined[key] == pytest.approx(standalone[key], abs=1e-12)
    # Legacy keys are still present and bounded.
    assert REQUIRED_KEYS <= combined.keys()
    _assert_bounds(combined)


def test_force_field_energy_minimize_false_is_single_point_and_non_mutating():
    mol = Chem.AddHs(_mol("CCO"))
    AllChem.EmbedMolecule(mol, randomSeed=3)
    conf_id = mol.GetConformer().GetId()
    before = np.array(mol.GetConformer(conf_id).GetPositions(), dtype=float)

    energy = measure._force_field_energy(mol, conf_id, minimize=False)

    assert energy is not None and math.isfinite(energy)
    after = np.array(mol.GetConformer(conf_id).GetPositions(), dtype=float)
    np.testing.assert_array_equal(before, after)


def test_force_field_energy_default_still_minimizes():
    def _prepare() -> Chem.Mol:
        embedded = Chem.AddHs(_mol("CCO"))
        AllChem.EmbedMolecule(embedded, randomSeed=5)
        return embedded

    default_mol = _prepare()
    explicit_mol = _prepare()
    conf_id = default_mol.GetConformer().GetId()

    e_default = measure._force_field_energy(default_mol, conf_id)
    e_explicit = measure._force_field_energy(explicit_mol, conf_id, minimize=True)

    assert e_default == pytest.approx(e_explicit)
    np.testing.assert_array_equal(
        default_mol.GetConformer(conf_id).GetPositions(),
        explicit_mol.GetConformer(conf_id).GetPositions(),
    )


def test_energy_from_conformer_uses_single_point_energy():
    mol = Chem.AddHs(_mol("CCO"))
    AllChem.EmbedMolecule(mol, randomSeed=11)
    conf_id = mol.GetConformer().GetId()

    expected = measure._force_field_energy(mol, conf_id, minimize=False)
    assert expected is not None
    assert measure._energy_from_conformer(mol, conf_id) == pytest.approx(expected)


def test_compute_distortion_exposes_conformer_audit_keys():
    mol = _mol("CCO")
    metrics = compute_distortion(mol, _char_tokens("CCO"))
    ensemble = compute_boltzmann_3d_distances(mol)

    assert metrics["conformer_3d_valid"] == 1.0
    assert metrics["conformer_n_confs"] > 0.0
    assert metrics["conformer_n_confs"] == float(ensemble["num_conformers"])
    _assert_bounds(metrics)


def test_compute_distortion_single_atom_conformer_audit_keys_are_zero():
    metrics = compute_distortion(_mol("C"), ["C"])
    assert metrics["conformer_3d_valid"] == 0.0
    assert metrics["conformer_n_confs"] == 0.0
