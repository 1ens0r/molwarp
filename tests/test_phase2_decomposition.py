"""Contract tests for ``experiments/phase2_decomposition_killtest.py``.

Covers the Act I Phase 2 scientific invariants:

* 100% InChIKey + canonical isomeric SMILES bijection for every decomposition
  control on stereo/ring/salt molecules (including macrocycles, cages and
  exocyclic ring-to-ring bonds);
* zero tune_train/tune_val leakage (canonical SMILES, InChIKey, scaffold and
  scaffold-group disjointness);
* the length-matched generic-BPE control matches MolWarp v1 fertility within
  +/-2% on a small synthetic corpus, with canonical (non-W* driven) ordering;
* an end-to-end smoke run on a tiny CPU model writes valid CSV/JSON/markdown
  artifacts with the full attribution block.

These tests never read ``data/processed/*/val.parquet`` or
``data/locked_test/`` and never touch ``tests/invariants/``.
"""

from __future__ import annotations

import json
import pathlib
import sys

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
EXPERIMENTS_DIR = REPO_ROOT / "experiments"
for path in (SRC_DIR, EXPERIMENTS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import phase2_decomposition_killtest as p2  # noqa: E402


def _chem():
    from rdkit import Chem
    from rdkit.Chem import inchi

    return Chem, inchi


def _canonical(smiles: str) -> str:
    Chem, _ = _chem()
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None, smiles
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def _inchikey(smiles: str) -> str:
    Chem, inchi = _chem()
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None, smiles
    return inchi.MolToInchiKey(mol)


# Diverse, valid corpus: several ring systems, acyclic molecules, stereo, salts.
BIOCORPUS = (
    "CCO",
    "CCN",
    "CC(=O)O",
    "CC(=O)N",
    "c1ccccc1",
    "Cc1ccccc1",
    "Oc1ccccc1",
    "Nc1ccccc1",
    "c1ccncc1",
    "c1cc[nH]c1",
    "Cc1ccncc1",
    "c1ccc2c(c1)ccc1ccccc12",
    "c1ccc2[nH]ccc2c1",
    "C1CC2CCC1C2",
    "C1CCC2(CC1)CCCC2",
    "C1CCCCCCCCCCCCCCCCC1",
    "C[C@H](N)C(=O)O",
    "C[C@@H](O)[C@H](N)C",
    "N[C@@H](Cc1ccccc1)C(=O)O",
    "C/C=C/C",
    "C/C=C\\C",
    "CC(C)Cc1ccc(cc1)[C@@H](C)C(=O)O",
    "O=C(O)c1ccccc1O",
    "Clc1ccccc1",
    "Brc1ccc(cc1)C(=O)O",
    "c1ccc(cc1)-c1ccccc1",
    "C1CC1",
    "C1CCC1",
    "CCCC",
    "CC(C)C",
    "CCN(CC)CC",
    "c1coccc1",
    "c1ccsc1",
    "c1cnc2[nH]ccc2c1",
)


@pytest.fixture(scope="module")
def split() -> dict:
    return p2.carve_tuning_split(BIOCORPUS, val_frac=0.2, seed=0)


@pytest.fixture(scope="module")
def variants(split: dict):
    return p2.build_variants(
        split["tune_train"],
        seed=0,
        mine_sizes=(256, 512, 1024),
        max_merges=1200,
        length_match_tol=0.02,
    )


def test_all_decomposition_variants_are_bijective(variants):
    assert set(p2.DEFAULT_VARIANT_NAMES) <= set(variants)
    for name, tokenizer in variants.items():
        for smiles in p2.TORTURE_MOLECULES:
            tokens = tokenizer.encode(smiles)
            assert tokens, (name, smiles)
            assert "[UNK]" not in tokens, (name, smiles, tokens)

            decoded = tokenizer.decode(tokens)
            assert _canonical(decoded) == _canonical(smiles), (name, smiles, decoded)
            assert _inchikey(decoded) == _inchikey(smiles), (name, smiles, decoded)


def test_tuning_split_has_zero_leakage(split):
    info = split["info"]
    assert info["num_train"] > 0
    assert info["num_val"] > 0
    assert info["group_overlap"] == 0
    assert info["scaffold_overlap"] == 0
    assert info["canonical_overlap"] == 0
    assert info["inchikey_overlap"] == 0

    train_groups = {p2._scaffold_group_key(s) for s in split["tune_train"]}
    val_groups = {p2._scaffold_group_key(s) for s in split["tune_val"]}
    assert train_groups.isdisjoint(val_groups)

    train_scaffolds = {p2._murcko_scaffold(s) for s in split["tune_train"]}
    val_scaffolds = {p2._murcko_scaffold(s) for s in split["tune_val"]}
    train_scaffolds.discard("")
    val_scaffolds.discard("")
    assert train_scaffolds.isdisjoint(val_scaffolds)


def test_length_matched_control_matches_fertility(split, variants):
    tokenizer = variants["length_matched_control"]
    assert isinstance(tokenizer, p2.LengthMatchedBpeTokenizer)
    info = tokenizer.length_match_info
    assert info["rel_diff"] <= 0.02, info

    # The control must use canonical (not W*-search) ordering: encoding a
    # canonical SMILES therefore follows the canonical glyph sequence.
    train = p2._dedup_canonical(split["tune_train"])
    heavy = [p2._heavy_atom_count(smi) for smi in train]
    v1 = variants["molwarp_v1"]
    fert_v1 = p2.mean_fertility(v1, train, heavy)
    fert_ctrl = p2.mean_fertility(tokenizer, train, heavy)
    rel_diff = abs(fert_ctrl - fert_v1) / max(fert_v1, 1e-12)
    assert rel_diff <= 0.02, (fert_v1, fert_ctrl, rel_diff)

    canonicalized = _canonical(train[0])
    assert tokenizer._ordered_smiles(canonicalized) == canonicalized


def test_end_to_end_smoke_run(tmp_path):
    result = p2.run_decomposition(
        BIOCORPUS,
        variant_names=[
            "molwarp_v1",
            "canonical",
            "canonical_plus_molwarp_vocab",
            "molwarp_order_plus_glyph_vocab",
        ],
        preset="tiny",
        device="cpu",
        batch_size=4,
        max_steps=1,
        max_train_mols=12,
        max_val_mols=4,
        max_seq_len=64,
        seed=0,
        n_confs=1,
        mine_sizes=(),
        val_frac=0.25,
        output_dir=tmp_path,
        dataset="synthetic-smoke",
        budget_sec=300.0,
    )

    csv_path = tmp_path / "phase2_decomposition.csv"
    json_path = tmp_path / "phase2_decomposition.json"
    md_path = tmp_path / "phase2_decomposition.md"
    assert csv_path.exists() and json_path.exists() and md_path.exists()

    import pandas as pd

    frame = pd.read_csv(csv_path)
    assert len(frame) == 4
    required = {
        "variant",
        "mean_fertility",
        "mean_seq_len",
        "mean_w",
        "mean_w_2d",
        "mean_w_3d",
        "mean_norm_cutwidth",
        "mean_norm_edge_span",
        "vocab_size",
        "val_bp_atom",
        "total_flops",
        "optimizer_steps",
        "mean_tokens_per_step",
    }
    assert required <= set(frame.columns)

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert set(payload) >= {"config", "split", "bijection", "attribution", "variants"}
    assert payload["split"]["num_train"] > 0
    assert payload["split"]["num_val"] > 0
    assert payload["split"]["group_overlap"] == 0
    assert payload["split"]["scaffold_overlap"] == 0
    attribution = payload["attribution"]
    for key in (
        "compression_gain",
        "ordering_gain",
        "v1_total_gain",
        "vs_length_matched",
        "compression_fraction_of_v1_gain",
        "ordering_fraction_of_v1_gain",
    ):
        assert key in attribution
    assert attribution["v1_total_gain"] is not None

    text = md_path.read_text(encoding="utf-8")
    assert "# Act I Phase 2 Decomposition Kill-Tests" in text
    assert "Validation bits-per-heavy-atom" in text
    assert result["paths"]["csv"] == str(csv_path)

    for row in result["results"].values():
        assert row["optimizer_steps"] >= 1
        assert row["total_flops"] > 0.0
        assert row["val_bp_atom"] >= 0.0
        assert row["mean_fertility"] > 0.0
