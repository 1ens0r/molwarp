"""Stage 2 unit tests: MolWarpV3Tokenizer, RDKit oscillation guard, MOSES metrics, MoleculeNet zero-leakage."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from rdkit import Chem
from rdkit.Chem import inchi

from molwarp.eval_generation import evaluate_generation_suite
from molwarp.tokenizer_v2 import count_heavy_atoms_in_token
from molwarp.tokenizer_v3 import MolWarpV3Tokenizer

TORTURE_SMILES = [
    "CCCCCC",
    "c1ccccc1",
    "C1CC2CCC1CC2",
    "C1CCCCCCCCCCCCCCCCC1",
    "C[C@H](N)C(=O)O",
    "C[C@@H](O)[C@H](N)C",
    "C/C=C/C",
    "C/C=C\\C",
    "CC(=O)[O-].[Na+]",
    "[13C@@H](N)(C)O",
    "COc1cc(C/N=C(\\C)C2C(=O)NC(=O)N(c3cc(Cl)ccc3Cl)C2=O)cc(OC)c1OC",
    "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
    "C12C3C4C1C5C2C3C45",
    "C1CCC2(CC1)CCCC2",
    "CC(C)Cc1ccc(cc1)[C@@H](C)C(=O)O",
    "O=C1CCCCCCCCCCC(O)CC1",
    "c1ccc2c(c1)ccc1ccccc12",
    "FC(F)(F)c1ccc(Br)cc1Cl",
    "[NH3+]CC(=O)[O-]",
    "C1=CC=C(C=C1)C(=O)N2CCN(CC2)c3ccc(Cl)cc3",
]

REPO_ROOT = Path(__file__).resolve().parents[1]

OSCILLATING_CAGE_SMILES = [
    "C[C@H]1[C@@H]2[C@@H]3[C@H]1[C@H]2[N@H+]3C",
    "C1[C@H]2O[C@@H]3C[C@H]4[C@@H]2[C@@H]1[C@@H]34",
    "O=C1[C@H]2C[N@H+](C2)[C@]12CC2",
]


@pytest.mark.parametrize("objective", ["mi", "freq", "none"])
def test_molwarp_v3_bijection_determinism_and_cage_guard(objective: str) -> None:
    corpus = (TORTURE_SMILES + OSCILLATING_CAGE_SMILES) * 6
    tok = MolWarpV3Tokenizer(
        corpus=corpus,
        vocab_limit=320,
        merge_objective=objective,
        max_heavy_atoms=2,
        atomic_brackets=True,
    )
    for token in tok._tokens:
        assert count_heavy_atoms_in_token(token) <= 2, f"Token exceeded max_heavy_atoms=2: {token}"

    for smi in TORTURE_SMILES + OSCILLATING_CAGE_SMILES:
        t1 = tok.encode(smi)
        t2 = tok.encode(smi)
        assert t1 == t2
        assert "[UNK]" not in t1 and "<unk>" not in t1
        dec = tok.decode(t1)
        m1 = Chem.MolFromSmiles(smi)
        m2 = Chem.MolFromSmiles(dec)
        assert m1 is not None and m2 is not None
        assert inchi.MolToInchiKey(m1) == inchi.MolToInchiKey(m2), f"InChIKey mismatch on {smi} -> {dec}"


def test_eval_generation_suite_metrics_sanity() -> None:
    train = TORTURE_SMILES[:10]
    ref = TORTURE_SMILES[10:]
    gen = TORTURE_SMILES[5:] + ["INVALID_SMILES_((("]
    res = evaluate_generation_suite(gen, train, ref, compute_strain=False, seed=42)
    assert res["n_generated"] == len(gen)
    assert abs(res["validity"] - (len(TORTURE_SMILES[5:]) / len(gen))) < 1e-9
    assert 0.0 < res["uniqueness"] <= 1.0
    assert 0.0 < res["novelty"] <= 1.0
    assert 0.0 <= res["intdiv1"] <= 1.0
    assert 0.0 <= res["intdiv2"] <= 1.0
    assert 0.0 <= res["snn"] <= 1.0
    assert 0.0 <= res["frag"] <= 1.0
    assert 0.0 <= res["scaf"] <= 1.0
    assert 0.0 <= res["kl_div_score"] <= 1.0


def test_moleculenet_tier1_scaffold_splits_zero_leakage() -> None:
    mn_root = REPO_ROOT / "data" / "processed" / "moleculenet"
    manifest_path = mn_root / "manifest.json"
    if not manifest_path.exists():
        pytest.skip("MoleculeNet splits not yet built.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for ds in ("bbbp", "bace", "clintox", "esol", "freesolv", "lipophilicity"):
        assert ds in manifest["datasets"]
        tr = pd.read_parquet(mn_root / ds / "train.parquet")
        va = pd.read_parquet(mn_root / ds / "val.parquet")
        assert len(tr) > 0 and len(va) > 0
        assert set(tr["canonical_smiles"]).isdisjoint(set(va["canonical_smiles"]))
        assert set(tr["inchikey"]).isdisjoint(set(va["inchikey"]))
        assert set(tr["scaffold"]).isdisjoint(set(va["scaffold"]))
