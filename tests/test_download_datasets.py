"""Tests for ``experiments/download_datasets.py``.

Covers the scientific invariants of the dataset builder:

* ``--offline``/``--smoke`` produce every standardized dataset on CPU with no
  network, including >=60 molecules, >=25 C7H10O2 constitutional isomers and
  >=12 macrocycle/bridged/spiro molecules;
* DFT 3D heavy-atom coordinates align 1-to-1 with the canonical atom order and
  atomic numbers;
* Hartree -> eV conversion is exact and raw Hartree columns are retained;
* the QM9 uncharacterized-molecule filter parses/logs correctly;
* C7H10O2 formula assertions reject any mismatch;
* no canonical-SMILES / InChIKey / Bemis-Murcko-scaffold leakage across
  train/val/test (including the macrocycle stress subset's parent splits);
* locked test splits live only under ``data/locked_test/`` and their SHA256
  digests are recorded and verifiable;
* ``--generate-conformers`` writes deterministic Boltzmann-weighted ensembles;
* ``autoresearch/splits/`` is never touched unless explicitly requested.
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolDescriptors

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS_DIR = REPO_ROOT / "experiments"
if str(EXPERIMENTS_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS_DIR))

import download_datasets as dd  # noqa: E402

SPLIT_NAMES = ("train", "val", "test")
LOCKED_SUFFIX = "_test_locked.parquet"


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def offline_build(tmp_path_factory) -> tuple[Path, dd.DatasetConfig, dict]:
    data_dir = tmp_path_factory.mktemp("dd_offline")
    config = dd.DatasetConfig(data_dir=data_dir, offline=True, seed=42)
    manifest = dd.run(config)
    return data_dir, config, manifest


def _split_frame(data_dir: Path, relative: str) -> pd.DataFrame:
    return pd.read_parquet(data_dir / relative)


# ---------------------------------------------------------------------------
# Offline build + schema
# ---------------------------------------------------------------------------


def test_offline_builds_all_datasets(offline_build) -> None:
    data_dir, _config, manifest = offline_build

    for relative in manifest["files"]:
        assert (data_dir / relative).exists(), f"missing {relative}"

    qm9 = manifest["datasets"]["qm9"]
    qm9_counts = qm9["splits"]["scaffold"]["counts"]
    assert sum(qm9_counts.values()) >= 60, "offline corpus must contain >=60 molecules"
    assert sum(qm9["splits"]["standard"]["counts"].values()) >= 60

    c7 = manifest["datasets"]["qm9_c7h10o2"]
    assert c7["counts"]["sanitized"] >= 25
    c7_counts = c7["splits"]["scaffold"]["counts"]
    assert sum(c7_counts.values()) >= 25
    assert sum(c7_counts.values()) <= c7["counts"]["used"]

    macro = manifest["datasets"]["macrocycles"]
    assert macro["counts"]["total"] >= 12

    # Targets, groups and units are explicit.
    assert manifest["constants"]["HARTREE_TO_EV"] == dd.HARTREE_TO_EV
    assert set(manifest["target_groups"]["intensive_3d_electronic"]) == set(
        dd.INTENSIVE_3D_ELECTRONIC
    )
    assert set(manifest["target_groups"]["extensive_local_additive"]) == set(
        dd.EXTENSIVE_LOCAL_ADDITIVE
    )
    assert set(dd.INTENSIVE_3D_ELECTRONIC + dd.EXTENSIVE_LOCAL_ADDITIVE) == set(
        dd.QM9_TARGET_COLUMNS
    )
    assert manifest["target_units"]["homo"] == "eV"
    assert manifest["target_units"]["homo_ha"] == "Hartree"
    assert qm9["hartree_to_ev"] == dd.HARTREE_TO_EV

    # Every locked test split is under data/locked_test and has a digest.
    for relative, digest in manifest["locked_test"].items():
        assert relative.startswith("locked_test/")
        assert relative.endswith(LOCKED_SUFFIX)
        assert dd.sha256_file(data_dir / relative) == digest
    assert not any(
        path.name.endswith(LOCKED_SUFFIX)
        for path in (data_dir / "processed").rglob("*")
    )


def test_cli_offline_smoke_and_verify_only(tmp_path: Path) -> None:
    data_dir = tmp_path / "cli_data"
    assert dd.main(["--offline", "--smoke", "--data-dir", str(data_dir)]) == 0
    assert (data_dir / "processed" / "manifest.json").exists()
    assert dd.main(["--offline", "--verify-only", "--data-dir", str(data_dir)]) == 0


def test_smoke_limit_caps_datasets(tmp_path: Path) -> None:
    config = dd.DatasetConfig(
        data_dir=tmp_path / "data", offline=True, smoke=True, smoke_limit=40
    )
    manifest = dd.run(config)
    assert sum(manifest["datasets"]["qm9"]["splits"]["scaffold"]["counts"].values()) <= 40
    assert sum(manifest["datasets"]["zinc250k"]["splits"]["scaffold"]["counts"].values()) <= 40
    assert manifest["datasets"]["qm9_c7h10o2"]["counts"]["sanitized"] >= 25


# ---------------------------------------------------------------------------
# Verification / tamper detection
# ---------------------------------------------------------------------------


def test_verify_only_reports_zero_leakage(offline_build) -> None:
    _data_dir, config, _manifest = offline_build
    report = dd.verify_only(config)
    assert report["verified_files"] >= 1
    assert report["locked_test_files"]
    assert all(value == 0 for split in report["leakage"].values() for value in split.values())
    # Identifiers that are missing (NaN/None) must never be counted as shared.
    assert dd.split_leakage(
        {
            "train": [{"scaffold": float("nan"), "canonical_smiles": "CCO"}],
            "val": [{"scaffold": float("nan"), "canonical_smiles": "CCC"}],
            "test": [{"scaffold": None, "canonical_smiles": "CCN"}],
        },
        ["scaffold"],
    ) == {"scaffold:train|val": 0, "scaffold:train|test": 0, "scaffold:val|test": 0}
    # Windows-style separators in a manifest must resolve on any platform.
    assert dd._resolve_relative(config.data_dir, "processed\\qm9\\val.parquet") == (
        config.data_dir / "processed" / "qm9" / "val.parquet"
    )


def test_verify_only_detects_tampering(tmp_path: Path) -> None:
    config = dd.DatasetConfig(data_dir=tmp_path / "data", offline=True)
    dd.run(config)
    target = config.processed_dir / "qm9" / "train.parquet"
    with target.open("ab") as handle:
        handle.write(b"tampered")
    with pytest.raises(RuntimeError, match="SHA256"):
        dd.verify_only(config)


# ---------------------------------------------------------------------------
# Uncharacterized filter
# ---------------------------------------------------------------------------


def test_uncharacterized_filter_parsing(tmp_path: Path) -> None:
    source = tmp_path / "uncharacterized.txt"
    source.write_text(
        "Index\n"
        "-----\n"
        "gdb 359\n"
        "gdb 4\n"
        "\n"
        "12345\n",
        encoding="utf-8",
    )
    ids = dd.parse_uncharacterized(source)
    assert {359, 4, 12345} <= ids
    kept, dropped = dd.filter_uncharacterized([1, 4, 359, 500, 12345], ids)
    assert dropped == [4, 359, 12345]
    assert kept == [1, 500]


# ---------------------------------------------------------------------------
# DFT 3D coordinate alignment
# ---------------------------------------------------------------------------


def test_dft_3d_coordinate_alignment(offline_build) -> None:
    data_dir, _config, _manifest = offline_build
    frame = _split_frame(data_dir, "processed/qm9/val.parquet")
    assert len(frame) > 0
    with np.load(data_dir / "processed/qm9/coords_3d.npz") as coords_file:
        keys = set(coords_file.files)
        for _, row in frame.iterrows():
            key = str(int(row["mol_id"]))
            assert key in keys
            coords = coords_file[key]
            numbers = [
                int(token)
                for token in str(row["atomic_numbers"]).split(",")
                if token
            ]
            assert coords.shape == (int(row["n_heavy_atoms"]), 3)
            assert len(numbers) == coords.shape[0]
            assert np.isfinite(coords).all()
            reference = Chem.MolFromSmiles(row["canonical_smiles"])
            assert reference is not None
            assert sorted(a.GetAtomicNum() for a in reference.GetAtoms()) == sorted(numbers)


def test_canonicalize_with_coords_reorders_atoms() -> None:
    mol = Chem.AddHs(Chem.MolFromSmiles("OCCO"))
    assert AllChem.EmbedMolecule(mol, randomSeed=42) == 0
    _canonical, coords, smiles, numbers = dd.canonicalize_mol_with_coords(mol)
    assert smiles == Chem.MolToSmiles(Chem.MolFromSmiles("OCCO"))
    assert coords is not None
    assert coords.shape == (len(numbers), 3)
    heavy_numbers = [atom.GetAtomicNum() for atom in mol.GetAtoms() if atom.GetAtomicNum() > 1]
    assert sorted(numbers) == sorted(heavy_numbers)


# ---------------------------------------------------------------------------
# Unit conversion
# ---------------------------------------------------------------------------


def test_hartree_to_ev_conversion(offline_build) -> None:
    data_dir, _config, _manifest = offline_build
    frame = _split_frame(data_dir, "processed/qm9/val.parquet")
    assert dd.HARTREE_TO_EV == pytest.approx(27.211386245988)
    for column in ("homo", "lumo", "gap"):
        expected = frame[f"{column}_ha"] * dd.HARTREE_TO_EV
        assert np.allclose(frame[column], expected, rtol=1e-12, atol=1e-12)
    assert np.allclose(
        frame["gap_ha"], frame["lumo_ha"] - frame["homo_ha"], atol=1e-6
    )
    for target in dd.QM9_TARGET_COLUMNS:
        assert (frame[target].abs() > 0).all(), f"{target} must be realistic/non-zero"


# ---------------------------------------------------------------------------
# C7H10O2 family
# ---------------------------------------------------------------------------


def test_c7h10o2_formula_and_isomers(offline_build) -> None:
    data_dir, _config, _manifest = offline_build
    frames = {
        "train": _split_frame(data_dir, "processed/qm9_c7h10o2/train.parquet"),
        "val": _split_frame(data_dir, "processed/qm9_c7h10o2/val.parquet"),
        "test": _split_frame(
            data_dir, "locked_test/qm9_c7h10o2_test_locked.parquet"
        ),
    }
    combined = pd.concat(frames.values(), ignore_index=True)
    assert len(combined) >= 25
    assert (combined["formula"] == "C7H10O2").all()
    for smiles in combined["canonical_smiles"]:
        mol = Chem.MolFromSmiles(smiles)
        assert rdMolDescriptors.CalcMolFormula(mol) == "C7H10O2"
    assert combined["canonical_smiles"].nunique() >= 25
    assert combined["inchikey"].nunique() == len(combined)

    with np.load(data_dir / "processed/qm9_c7h10o2/coords_3d.npz") as coords_file:
        assert all(str(int(mid)) in coords_file.files for mid in combined["mol_id"])

    with pytest.raises(RuntimeError, match="formula mismatch"):
        dd.assert_formula(
            [
                {"mol_id": 1, "formula": "C7H10O2"},
                {"mol_id": 2, "formula": "C6H6"},
            ],
            "C7H10O2",
        )


# ---------------------------------------------------------------------------
# Stereoisomer preservation / connectivity-block grouping
# ---------------------------------------------------------------------------


def _synthetic_qm9_record(mol_id: int, smiles: str, inchikey: str, connectivity: str) -> dict:
    return {
        "mol_id": mol_id,
        "canonical_smiles": smiles,
        "inchikey": inchikey,
        "inchikey_connectivity": connectivity,
    }


def test_deduplicate_qm9_preserves_stereoisomers() -> None:
    connectivity = "WHUUTDBJXJRKMK"
    records = [
        _synthetic_qm9_record(1, "C[C@H](N)C(=O)O", connectivity + "-AAAAAA-NA", connectivity),
        _synthetic_qm9_record(2, "C[C@@H](N)C(=O)O", connectivity + "-BBBBBB-NA", connectivity),
        # Exact duplicate of molecule 1 (same canonical SMILES AND full InChIKey).
        _synthetic_qm9_record(3, "C[C@H](N)C(=O)O", connectivity + "-AAAAAA-NA", connectivity),
    ]
    unique, duplicates = dd._deduplicate_qm9(records)
    assert duplicates == 1
    assert len(unique) == 2
    assert {record["canonical_smiles"] for record in unique} == {
        "C[C@H](N)C(=O)O",
        "C[C@@H](N)C(=O)O",
    }


def test_deduplicate_qm9_drops_tautomers_same_inchikey() -> None:
    connectivity = "WHUUTDBJXJRKMK"
    tautomer_key = connectivity + "-AAAAAA-NA"
    records = [
        _synthetic_qm9_record(1, "C[C@H](N)C(=O)O", tautomer_key, connectivity),
        # Different canonical SMILES but identical full InChIKey: a
        # tautomer/resonance duplicate that must be dropped.
        _synthetic_qm9_record(2, "C[C@H](N)C(O)=O", tautomer_key, connectivity),
        # Distinct stereoisomers: same 14-char connectivity block, different
        # second InChIKey block and different isomeric canonical SMILES.
        _synthetic_qm9_record(3, "C[C@@H](N)C(=O)O", connectivity + "-BBBBBB-NA", connectivity),
        _synthetic_qm9_record(4, "C[C@@H](O)C(=O)O", connectivity + "-CCCCCC-NA", connectivity),
    ]
    unique, duplicates = dd._deduplicate_qm9(records)
    assert duplicates == 1
    assert len(unique) == 3
    assert {record["mol_id"] for record in unique} == {1, 3, 4}


def test_load_qm9_csv_converts_hartree_to_ev(tmp_path: Path) -> None:
    csv_path = tmp_path / "gdb9.sdf.csv"
    csv_path.write_text(
        "index,smiles,mu,alpha,homo,lumo,gap,r2,u0,u,h,g,cv,zpve\n"
        "1,CCO,1.5,35.0,-0.25,-0.05,0.20,50.0,-400.0,-399.9,-399.8,-399.9,20.0,0.10\n",
        encoding="utf-8",
    )
    targets_by_id, smiles_by_id, _meta = dd.load_qm9_csv(csv_path)
    targets = targets_by_id[1]
    assert smiles_by_id[1] == "CCO"
    raw = {"homo": -0.25, "lumo": -0.05, "gap": 0.20}
    for orbital, hartree in raw.items():
        assert targets[f"{orbital}_ha"] == pytest.approx(hartree)
        assert targets[orbital] == pytest.approx(dd.ha_to_ev(hartree))
        assert not np.isnan(targets[orbital])
        assert not np.isnan(targets[f"{orbital}_ha"])


def test_offline_stereoisomers_preserved_and_connectivity_grouped(offline_build) -> None:
    data_dir, _config, manifest = offline_build
    files = manifest["datasets"]["qm9"]["splits"]["scaffold"]["files"]
    frames = {name: _split_frame(data_dir, relative) for name, relative in files.items()}
    combined = pd.concat(frames.values(), ignore_index=True)

    # Enantiomer pairs are genuinely preserved (same connectivity, distinct keys).
    by_connectivity = combined.groupby("inchikey_connectivity")["inchikey"].nunique()
    assert (by_connectivity > 1).sum() >= 1, "stereoisomers were silently dropped"

    # No 14-char connectivity block may straddle two different splits.
    split_by_connectivity: dict[str, set[str]] = {}
    for split_name, frame in frames.items():
        for connectivity in frame["inchikey_connectivity"].tolist():
            normalized = dd._normalize_leakage_value(connectivity)
            if normalized:
                split_by_connectivity.setdefault(normalized, set()).add(split_name)
    straddling = {
        connectivity: splits
        for connectivity, splits in split_by_connectivity.items()
        if len(splits) > 1
    }
    assert not straddling, f"connectivity blocks leaked across splits: {straddling}"

    assert "inchikey_connectivity" in manifest["datasets"]["qm9"]["splits"]["scaffold"][
        "leakage_fields"
    ]


def test_offline_records_marked_synthetic_targets(offline_build) -> None:
    data_dir, _config, manifest = offline_build
    assert manifest["is_synthetic_targets"] is True
    assert manifest["datasets"]["qm9"]["is_synthetic_targets"] is True
    assert manifest["datasets"]["qm9_c7h10o2"]["is_synthetic_targets"] is True

    frame = _split_frame(data_dir, "processed/qm9/train.parquet")
    assert "is_synthetic_targets" in frame.columns
    assert frame["is_synthetic_targets"].astype(bool).all()

    c7 = _split_frame(data_dir, "processed/qm9_c7h10o2/train.parquet")
    assert "is_synthetic_targets" in c7.columns
    assert c7["is_synthetic_targets"].astype(bool).all()


# ---------------------------------------------------------------------------
# Zero leakage
# ---------------------------------------------------------------------------


def test_zero_leakage_across_all_datasets(offline_build) -> None:
    data_dir, _config, manifest = offline_build
    for dataset_name, entry in manifest["datasets"].items():
        for split_name, split in entry["splits"].items():
            frames = {
                key: _split_frame(data_dir, relative)
                for key, relative in split["files"].items()
            }
            for field in split["leakage_fields"]:
                value_sets = {
                    key: {
                        dd._normalize_leakage_value(value)
                        for value in frames[key][field].tolist()
                    } - {""}
                    for key in SPLIT_NAMES
                }
                for left, right in itertools.combinations(SPLIT_NAMES, 2):
                    overlap = value_sets[left] & value_sets[right]
                    assert not overlap, (
                        f"{dataset_name}:{split_name} leaked {field} "
                        f"between {left}/{right}: {list(overlap)[:3]}"
                    )


# ---------------------------------------------------------------------------
# Macrocycle parent-split preservation
# ---------------------------------------------------------------------------


def test_macrocycle_parent_split_preservation(offline_build) -> None:
    data_dir, _config, _manifest = offline_build
    zinc_sets = {
        "train": _split_frame(data_dir, "processed/zinc250k/train.parquet"),
        "val": _split_frame(data_dir, "processed/zinc250k/val.parquet"),
        "test": _split_frame(data_dir, "locked_test/zinc250k_test_locked.parquet"),
    }
    zinc_by_split = {
        name: set(frame["canonical_smiles"].tolist()) for name, frame in zinc_sets.items()
    }
    everything = pd.read_parquet(data_dir / "processed/macrocycles/all.parquet")
    assert len(everything) >= 12
    assert (
        everything["is_macrocycle"] | everything["is_bridged_or_spiro"]
    ).sum() >= 12

    for _, row in everything.iterrows():
        smiles = row["canonical_smiles"]
        parent = row["parent_split"]
        assert parent in SPLIT_NAMES
        assert smiles in zinc_by_split[parent]
        for other in SPLIT_NAMES:
            if other != parent:
                assert smiles not in zinc_by_split[other]

    macro_files = {
        "train": "processed/macrocycles/train.parquet",
        "val": "processed/macrocycles/val.parquet",
        "test": "locked_test/macrocycles_test_locked.parquet",
    }
    for split_name, relative in macro_files.items():
        frame = _split_frame(data_dir, relative)
        assert (frame["parent_split"] == split_name).all()


# ---------------------------------------------------------------------------
# Conformers
# ---------------------------------------------------------------------------


def test_generate_conformers(tmp_path: Path) -> None:
    config = dd.DatasetConfig(
        data_dir=tmp_path / "data",
        offline=True,
        generate_conformers=True,
        conformers=3,
    )
    manifest = dd.run(config)
    for dataset_name in ("zinc250k", "macrocycles"):
        info = manifest["datasets"][dataset_name]["conformers"]
        assert info["conformers_per_molecule"] >= 1
        assert 0.0 <= info["failure_rate"] <= 1.0
        with np.load(config.data_dir / info["file"]) as archive:
            weight_keys = [key for key in archive.files if key.endswith("__weights")]
            assert weight_keys, f"no conformers written for {dataset_name}"
            for key in weight_keys:
                weights = archive[key]
                coords = archive[key.replace("__weights", "__coords")]
                assert np.isclose(float(weights.sum()), 1.0)
                assert coords.shape[0] == len(weights)
                assert np.isfinite(coords).all()

    # A second run must reuse the on-disk cache instead of regenerating.
    manifest_cached = dd.run(config)
    assert (
        manifest_cached["datasets"]["zinc250k"]["conformers"]["skipped_cached"] >= 1
    )


# ---------------------------------------------------------------------------
# Autoresearch split immutability
# ---------------------------------------------------------------------------


def test_autoresearch_splits_untouched_unless_requested(tmp_path: Path) -> None:
    autoresearch_dir = tmp_path / "autoresearch" / "splits"
    autoresearch_dir.mkdir(parents=True)
    sentinel = autoresearch_dir / "split_manifest.json"
    sentinel.write_text("FROZEN", encoding="utf-8")

    config = dd.DatasetConfig(
        data_dir=tmp_path / "data",
        offline=True,
        autoresearch_splits_dir=autoresearch_dir,
    )
    dd.run(config)
    assert sentinel.read_text(encoding="utf-8") == "FROZEN"
    assert not (autoresearch_dir / "qm9_scaffold_val.smi").exists()

    config_opt_in = dd.DatasetConfig(
        data_dir=tmp_path / "data_opt_in",
        offline=True,
        autoresearch_splits_dir=autoresearch_dir,
        overwrite_autoresearch_splits=True,
    )
    manifest = dd.run(config_opt_in)
    assert sentinel.read_text(encoding="utf-8") == "FROZEN"
    assert (autoresearch_dir / "qm9_scaffold_val.smi").exists()
    assert manifest["autoresearch_splits"]
