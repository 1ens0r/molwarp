"""Tests for the Act II ``W_v2`` scalar functional (:mod:`molwarp.measure_v2`)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from rdkit import Chem

from molwarp import measure_v2
from molwarp.measure import compute_boltzmann_3d_distances
from molwarp.measure_v2 import (
    GAMMA_3D,
    align_atoms_to_tokens_v2,
    compute_three_pillars,
    frontier_profile,
    molwarp_distortion_W_v2,
)
from molwarp.tokenizer_v2 import (
    decode_lifo_ring_glyphs,
    encode_lifo_ring_glyphs,
)


def _mol(smiles: str) -> Chem.Mol:
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None, smiles
    return mol


def _canonical(mol: Chem.Mol) -> str:
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def _lifo_tokens(mol: Chem.Mol) -> list[str]:
    return encode_lifo_ring_glyphs(_canonical(mol))


def _w(mol: Chem.Mol, tokens, **kwargs) -> dict[str, float]:
    kwargs.setdefault("n_confs", 1)
    return molwarp_distortion_W_v2(mol, tokens, **kwargs)


# ---------------------------------------------------------------------------
# Frontier-lifetime identity
# ---------------------------------------------------------------------------

DIVERSE_MOLECULES = [
    "C",
    "CC",
    "CCC",
    "CCO",
    "CC(=O)O",
    "C1CCCCC1",
    "c1ccccc1",
    "C.C",
    "CC(C)C",
    "C1CC2CCC1CC2",
    "c1ccc2ccccc2c1",
    "c1ccc2c(c1)ccc1ccccc12",
    "C1CCCCCCCCCCC1",
    "[NH2+]CC(=O)[O-]",
    "[13CH3]C",
    "C/C=C/C",
    "C#N",
    "O=C1NC=CC(=O)N1",
    "CC(Cl)Br",
    "N[C@@H](C)C(=O)O",
]


def test_frontier_lifetime_identity_on_20_diverse_molecules():
    assert len(DIVERSE_MOLECULES) == 20
    for smiles in DIVERSE_MOLECULES:
        mol = _mol(smiles)
        tokens = _lifo_tokens(mol)
        profile = frontier_profile(mol, tokens)
        assert sum(profile["f_cov"]) == sum(profile["tau"]), smiles
        assert len(profile["f_cov"]) == max(len(profile["pi"]) - 1, 0)
        assert profile["peak_vs"] == (
            max(profile["f_cov"]) if profile["f_cov"] else 0
        )


def test_frontier_identity_holds_for_standard_smiles_tokens_too():
    for smiles in ["C1CCCCC1", "CC(C)C", "c1ccc2ccccc2c1"]:
        mol = _mol(smiles)
        profile = frontier_profile(mol, list(_canonical(mol)))
        assert sum(profile["f_cov"]) == sum(profile["tau"])


# ---------------------------------------------------------------------------
# Alignment grammar coverage
# ---------------------------------------------------------------------------


def test_alignment_tracks_lifo_merged_subword_emitting_tokens():
    mol = _mol("c1ccccc1")
    tokens = ["c<RO>", "cc", "cc", "c<RC:0>"]
    assert _canonical(_mol(decode_lifo_ring_glyphs(tokens))) == _canonical(mol)

    alignment = align_atoms_to_tokens_v2(mol, tokens)
    assert alignment["grammar"] == "lifo"
    assert alignment["token_index"] == [0, 1, 1, 2, 2, 3]
    assert alignment["atom_index"] == [0, 1, 2, 3, 4, 5]
    assert alignment["num_tokens"] == 4
    assert alignment["num_heavy_atoms"] == 6


def test_alignment_standard_merged_subword_and_selfies():
    merged = align_atoms_to_tokens_v2(_mol("CCO"), ["CC", "O"])
    assert merged["grammar"] == "smiles"
    assert merged["token_index"] == [0, 0, 1]
    assert merged["atom_index"] == [0, 1, 2]

    import selfies

    encoded = list(selfies.split_selfies(selfies.encoder("C1CCCCC1")))
    selfies_alignment = align_atoms_to_tokens_v2(_mol("C1CCCCC1"), encoded)
    assert selfies_alignment["grammar"] == "selfies"
    assert selfies_alignment["token_index"] == [0, 1, 2, 3, 4, 5]
    assert selfies_alignment["atom_index"] == [0, 1, 2, 3, 4, 5]


# ---------------------------------------------------------------------------
# v1 counterexample A(i): whole-molecule collapse
# ---------------------------------------------------------------------------


def test_counterexample_a_i_whole_molecule_collapse_increases_w_v2():
    mol = _mol("C1CCCCC1")
    canonical = _canonical(mol)
    clean_tokens = list(canonical)
    collapsed_tokens = [canonical]  # all six heavy atoms emit from token 0

    clean = _w(mol, clean_tokens)
    collapsed = _w(mol, collapsed_tokens)

    assert collapsed["m_max"] == 6.0
    assert collapsed["psi_collapse"] == pytest.approx(math.log2(5.0))
    assert collapsed["psi_collapse"] > 0.0
    assert collapsed["W_v2"] > clean["W_v2"]
    assert collapsed["W_v2"] - clean["W_v2"] == pytest.approx(
        collapsed["psi_collapse"], abs=1e-12
    )
    # The collapse is the *only* changed term.
    for key in ("F_2d", "R_route", "C_ring", "F_3d"):
        assert collapsed[key] == pytest.approx(clean[key], abs=1e-12)


# ---------------------------------------------------------------------------
# v1 counterexample A(ii): stretched ring
# ---------------------------------------------------------------------------


def test_counterexample_a_ii_stretched_ring_label_is_penalized():
    mol = _mol("C1CCCCC1")
    clean = _w(mol, list("C1CCCCC1"))
    stretched = _w(mol, list("C%99CCCCC%99"))

    assert stretched["C_ring"] > clean["C_ring"]
    assert stretched["W_v2"] > clean["W_v2"]
    assert stretched["F_2d"] == pytest.approx(clean["F_2d"], abs=1e-12)
    assert stretched["R_route"] == pytest.approx(clean["R_route"], abs=1e-12)


def test_counterexample_a_ii_interleaved_ring_order_is_penalized():
    mol = _mol("C1CCCCC1")
    clean = _w(mol, list("C1CCCCC1"))
    interleaved = _w(
        mol, list("C1CCCCC1"), atom_order_pos=[0, 2, 4, 1, 3, 5]
    )

    assert interleaved["F_2d"] > clean["F_2d"]
    assert interleaved["R_route"] > clean["R_route"]
    assert interleaved["W_v2"] > clean["W_v2"]
    assert interleaved["psi_collapse"] == 0.0


# ---------------------------------------------------------------------------
# v1 counterexample A(iii): unit rescaling & 3D failure
# ---------------------------------------------------------------------------


def test_counterexample_a_iii_angstrom_to_nm_is_exactly_invariant():
    mol = _mol("C1CCCCC1")
    tokens = _lifo_tokens(mol)
    ensemble = compute_boltzmann_3d_distances(mol, n_confs=1, seed=42)
    r_bar = np.asarray(ensemble["mean_distances"], dtype=float)

    angstrom = _w(mol, tokens, r_bar_all=r_bar)
    nanometre = _w(mol, tokens, r_bar_all=r_bar * 0.1)

    assert abs(angstrom["W_v2"] - nanometre["W_v2"]) < 1e-12
    assert abs(angstrom["F_3d"] - nanometre["F_3d"]) < 1e-12
    assert angstrom["conformer_3d_valid"] == 1.0
    assert nanometre["conformer_3d_valid"] == 1.0


def test_counterexample_a_iii_3d_failure_falls_back_to_topological_torsion():
    mol = _mol("CCCC")
    tokens = list("CCCC")
    zeros = np.zeros((4, 4), dtype=float)

    failed = _w(mol, tokens, r_bar_all=zeros)

    assert failed["conformer_3d_valid"] == 0.0
    assert failed["F_3d"] > 0.0
    assert failed["F_3d"] == pytest.approx(0.25, abs=1e-12)
    assert failed["W_v2"] > 0.0


def test_counterexample_a_iii_conformer_exception_uses_fallback(monkeypatch):
    mol = _mol("CCCC")
    tokens = list("CCCC")

    def _boom(*args, **kwargs):
        raise RuntimeError("ETKDG embedding failed")

    monkeypatch.setattr(measure_v2, "compute_boltzmann_3d_distances", _boom)
    failed = _w(mol, tokens)

    assert failed["conformer_3d_valid"] == 0.0
    assert failed["F_3d"] == pytest.approx(0.25, abs=1e-12)
    assert failed["W_v2"] > 0.0


# ---------------------------------------------------------------------------
# v1 counterexample B(i): zero-atom syntax inflation
# ---------------------------------------------------------------------------


def test_counterexample_b_i_syntax_inflation_is_exactly_invariant():
    mol = _mol("CCCC")
    clean = _w(mol, list("CCCC"))
    inflated = _w(
        mol, ["C", "-", "C", "-", "C", "-", "C"]
    )
    padded = _w(mol, ["[PAD]", "C", "C", "C", "C"])

    for other in (inflated, padded):
        assert abs(other["W_v2"] - clean["W_v2"]) < 1e-12
        for key in ("F_2d", "R_route", "C_ring", "F_3d", "psi_collapse"):
            assert other[key] == pytest.approx(clean[key], abs=1e-12)


# ---------------------------------------------------------------------------
# v1 counterexample B(ii): clean linear beats compressed non-local
# ---------------------------------------------------------------------------


def test_counterexample_b_ii_clean_linear_beats_compressed_non_local():
    mol = _mol("CCCCC")
    clean_tokens = list("CCCCC")
    compressed_tokens = ["CC", "CC", "C"]

    clean = _w(mol, clean_tokens)
    compressed_linear = _w(mol, compressed_tokens)
    compressed_nonlocal = _w(
        mol, compressed_tokens, atom_order_pos=[0, 2, 4, 1, 3]
    )

    # Pure compression (<= 2 atoms/token) preserves the local order and its W.
    assert compressed_linear["W_v2"] == pytest.approx(clean["W_v2"], abs=1e-12)
    # Compressing into a non-local emission order is strictly penalized.
    assert compressed_nonlocal["F_2d"] > clean["F_2d"]
    assert compressed_nonlocal["W_v2"] > clean["W_v2"]
    assert compressed_nonlocal["psi_collapse"] == 0.0


# ---------------------------------------------------------------------------
# LIFO Ring-Stack vs absolute SMILES on the same graph
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "smiles",
    [
        "C1CCCCC1",
        "c1ccc2ccccc2c1",
        "C1CC2CCC1CC2",
        "c1ccc2c(c1)ccc1ccccc12",
    ],
)
def test_lifo_lowers_ring_cost_and_w_without_changing_frontier_or_routing(smiles):
    mol = _mol(smiles)
    canonical = _canonical(mol)
    absolute_tokens = list(canonical)
    lifo_tokens = encode_lifo_ring_glyphs(canonical)

    assert _canonical(_mol(decode_lifo_ring_glyphs(lifo_tokens))) == canonical

    absolute = _w(mol, absolute_tokens)
    lifo = _w(mol, lifo_tokens)

    assert lifo["C_ring"] < absolute["C_ring"]
    assert lifo["W_v2"] < absolute["W_v2"]
    assert lifo["F_2d"] == pytest.approx(absolute["F_2d"], abs=1e-12)
    assert lifo["R_route"] == pytest.approx(absolute["R_route"], abs=1e-12)
    assert lifo["F_3d"] == pytest.approx(absolute["F_3d"], abs=1e-12)
    # The entire W_v2 gap is the ring-register de-aliasing saving.
    assert absolute["W_v2"] - lifo["W_v2"] == pytest.approx(
        absolute["C_ring"] - lifo["C_ring"], abs=1e-12
    )


def test_lifo_open_close_are_free_and_depth_costs_log2():
    mol = _mol("c1ccc2c(c1)ccc1ccccc12")
    lifo_tokens = _lifo_tokens(mol)
    result = _w(mol, lifo_tokens)
    n = mol.GetNumAtoms()

    expected = 0.0
    for token in lifo_tokens:
        for depth in map(int, measure_v2._RC_RE.findall(token)):
            expected += math.log2(1.0 + depth)
    assert result["C_ring"] == pytest.approx(expected / n)


# ---------------------------------------------------------------------------
# Schema, decomposition, three pillars
# ---------------------------------------------------------------------------


def test_w_v2_schema_and_decomposition():
    mol = _mol("C1CCCCC1")
    result = _w(mol, _lifo_tokens(mol), n_confs=1)

    required = {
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
    }
    assert required <= result.keys()
    for key in required:
        assert math.isfinite(result[key]), key
        assert result[key] >= 0.0, key

    expected = (
        result["F_2d"]
        + result["R_route"]
        + result["C_ring"]
        + GAMMA_3D * result["F_3d"]
        + result["psi_collapse"]
    )
    assert result["W_v2"] == pytest.approx(expected, abs=1e-12)
    assert result["molwarp_distortion_W_v2"] == result["W_v2"]
    assert result["num_heavy_atoms"] == float(mol.GetNumAtoms())
    assert result["fertility"] == pytest.approx(
        result["num_tokens"] / result["num_heavy_atoms"]
    )


def test_trivial_molecules_have_zero_w_v2():
    single = _w(_mol("C"), ["C"])
    assert single["W_v2"] == 0.0
    assert single["num_heavy_atoms"] == 1.0

    disconnected = _w(_mol("C.C"), list("C.C"))
    assert disconnected["W_v2"] == 0.0
    assert disconnected["F_2d"] == 0.0
    assert disconnected["F_3d"] == 0.0


def test_compute_three_pillars_consistency():
    mol = _mol("C1CCCCC1")
    tokens = _lifo_tokens(mol)
    result = compute_three_pillars(mol, tokens, n_confs=1)

    assert {"M_mem", "M_spec", "M_info", "W_v2"} <= result.keys()
    assert result["M_spec"] >= 0.0 and math.isfinite(result["M_spec"])

    m_mem = (
        result["F_2d"] + GAMMA_3D * result["F_3d"] + result["psi_collapse"]
    )
    m_info = result["R_route"] + result["C_ring"] + result["psi_collapse"]
    assert result["M_mem"] == pytest.approx(m_mem, abs=1e-12)
    assert result["M_info"] == pytest.approx(m_info, abs=1e-12)
    assert result["W_v2"] == pytest.approx(
        result["M_mem"] + result["R_route"] + result["C_ring"], abs=1e-12
    )
    assert result["W_v2"] == pytest.approx(
        result["M_info"] + result["F_2d"] + GAMMA_3D * result["F_3d"],
        abs=1e-12,
    )
