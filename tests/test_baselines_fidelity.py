"""Fidelity audit for the upgraded MolWarp baseline tokenizers.

Covers the four tokenizers whose encoders were rebuilt in ``baselines.py``:

* ``SafeTokenizer`` now emits genuine ``.``-delimited SAFE-style fragments
  (fresh ring-closure attachment indices) rather than byte-identical canonical
  SMILES, while remaining 100% bijective.
* ``SpeTokenizer`` / ``ApeTokenizer`` / ``SmirkGpeTokenizer`` train distinct,
  deterministic BPE merge tables on a zero-leakage corpus.

The tests prove 100% ``InChIKey`` + canonical isomeric SMILES bijection across
tetrahedral stereo, E/Z alkenes, formal charges, isotopes, macrocycles,
bridged/spiro polycycles and multi-component salts; that SAFE actually
fragments multi-fragment drug-like molecules; and that the three BPE baselines
produce distinct vocabularies and tokenizations.

Does NOT touch ``tests/invariants/``.
"""

from __future__ import annotations

import pathlib
import sys

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from molwarp.baselines import (  # noqa: E402
    ApeTokenizer,
    CanonicalSmilesTokenizer,
    SafeTokenizer,
    SmirkGpeTokenizer,
    SpeTokenizer,
)

ALL_UPGRADED = [SafeTokenizer, SpeTokenizer, ApeTokenizer, SmirkGpeTokenizer]

MOLECULES = [
    # tetrahedral stereo (@ / @@)
    "C[C@H](N)C(=O)O",
    "C[C@@H](O)[C@H](N)C",
    "N[C@@H](Cc1ccccc1)C(=O)O",
    # E/Z alkenes (/ and \)
    "C/C=C/C",
    "C/C=C\\C",
    # formal charges
    "[NH4+]",
    "CC(=O)[O-]",
    "C[N+](C)(C)C",
    # isotopes
    "[13CH4]",
    "[2H]O[2H]",
    "[13C@@H](N)O",
    # aromatic heterocycles / polycycles
    "c1ccc2c(c1)ccc1ccccc12",
    "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
    # macrocycles
    "C1CCCCCCCCCCCCCCCCC1",
    # bridged / spiro polycycles
    "C1CC2CCC1C2",
    "C12C3C4C1C5C2C3C45",
    "C1CCC2(CC1)CCCC2",
    # multi-component salts / coordination compounds
    "[Na+].[O-]C(=O)C",
    "Cl[Pt](Cl)(N)N",
    # exocyclic ring-to-ring single bond
    "c1ccc(cc1)-c1ccccc1",
    # multi-fragment drug-like molecules
    "CC(=O)Oc1ccccc1C(=O)O",
    "O=C(O)c1ccccc1C(=O)O",
]

# Drug-like molecules with cleavable acyclic single bonds: SAFE must fragment.
MULTI_FRAGMENT_MOLECULES = [
    "CC(=O)Oc1ccccc1C(=O)O",
    "O=C(O)c1ccccc1C(=O)O",
    "N[C@@H](Cc1ccccc1)C(=O)O",
    "CC(C)Cc1ccc(cc1)[C@@H](C)C(=O)O",
    "CC(=O)Nc1ccc(O)cc1",
]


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


@pytest.fixture(scope="module")
def tokenizers():
    return {cls.__name__: cls() for cls in ALL_UPGRADED}


@pytest.mark.parametrize("cls", ALL_UPGRADED, ids=lambda c: c.__name__)
@pytest.mark.parametrize("smiles", MOLECULES)
def test_bijection_all_upgraded(tokenizers, cls, smiles):
    tokenizer = tokenizers[cls.__name__]
    tokens = tokenizer.encode(smiles)
    assert isinstance(tokens, list) and tokens
    assert all(isinstance(token, str) and token for token in tokens)
    assert "[UNK]" not in tokens, (tokenizer.name, smiles, tokens)
    if hasattr(tokenizer, "last_unk_rate"):
        assert tokenizer.last_unk_rate == 0.0, (tokenizer.name, smiles)

    decoded = tokenizer.decode(tokens)
    assert isinstance(decoded, str) and decoded
    assert _canonical(decoded) == _canonical(smiles), (tokenizer.name, smiles, decoded)
    assert _inchikey(decoded) == _inchikey(smiles), (tokenizer.name, smiles, decoded)


def test_safe_differs_from_canonical_on_multi_fragment_molecules(tokenizers):
    safe = tokenizers["SafeTokenizer"]
    canonical = CanonicalSmilesTokenizer()

    for smiles in MULTI_FRAGMENT_MOLECULES:
        safe_tokens = safe.encode(smiles)
        canonical_tokens = canonical.encode(smiles)
        assert safe_tokens != canonical_tokens, smiles

        safe_decoded = safe.decode(safe_tokens)
        canonical_decoded = canonical.decode(canonical_tokens)
        # Genuine dot-delimited SAFE encoding, not a copy of canonical SMILES.
        assert "." in safe_decoded, (smiles, safe_decoded)
        assert safe_decoded != canonical_decoded, (smiles, safe_decoded)

        assert _canonical(safe_decoded) == _canonical(smiles), smiles
        assert _inchikey(safe_decoded) == _inchikey(smiles), smiles
        assert _canonical(safe_decoded) == _canonical(canonical_decoded), smiles


def test_safe_preserves_stereo_through_fragmentation(tokenizers):
    safe = tokenizers["SafeTokenizer"]
    for smiles in ["C[C@H](N)C(=O)O", "N[C@@H](Cc1ccccc1)C(=O)O", "C/C=C/C", "C/C=C\\C"]:
        decoded = safe.decode(safe.encode(smiles))
        canonical = _canonical(decoded)
        if "@" in smiles or "@@" in smiles:
            assert "@" in canonical, (smiles, canonical)
        else:
            assert "/" in canonical or "\\" in canonical, (smiles, canonical)


def test_spe_ape_smirk_train_distinct_vocabularies_and_tokenizations(tokenizers):
    spe = tokenizers["SpeTokenizer"]
    ape = tokenizers["ApeTokenizer"]
    smirk = tokenizers["SmirkGpeTokenizer"]

    for left, right in ((spe, ape), (spe, smirk), (ape, smirk)):
        assert set(left._tokens) != set(right._tokens), (left.name, right.name)
        assert left._merges != right._merges, (left.name, right.name)

    probes = [
        "N[C@@H](Cc1ccccc1)C(=O)O",
        "[NH4+]",
        "c1ccc2c(c1)ccc1ccccc12",
    ]
    assert any(tuple(spe.encode(s)) != tuple(ape.encode(s)) for s in probes)
    assert any(tuple(spe.encode(s)) != tuple(smirk.encode(s)) for s in probes)
    assert any(tuple(ape.encode(s)) != tuple(smirk.encode(s)) for s in probes)


def test_smirk_zero_unk_on_opensmiles_glyphs(tokenizers):
    smirk = tokenizers["SmirkGpeTokenizer"]
    assert smirk.vocab_size <= 2048
    for smiles in [
        "[Se]=[Se]",
        "[Fe+2].[Cl-].[Cl-]",
        "[13C@@H](N)O",
        "Cl[Pt](Cl)(N)N",
    ]:
        tokens = smirk.encode(smiles)
        assert "[UNK]" not in tokens, (smiles, tokens)
        assert smirk.last_unk_rate == 0.0, smiles
        assert _canonical(smirk.decode(tokens)) == _canonical(smiles), smiles

    # OpenSMILES glyphs (including high ring-closure indices) never yield [UNK].
    glyph_smiles = "C%10CC%11CC%12CC%13CC%14CC1"
    assert "".join(smirk._lex(glyph_smiles)) == glyph_smiles
    assert "[UNK]" not in smirk._lex(glyph_smiles)


def test_ape_refuses_pure_syntax_merges(tokenizers):
    ape = tokenizers["ApeTokenizer"]
    for left, right in ape._merges:
        assert any(ch.isalpha() for ch in left + right), (left, right)


def test_smirk_never_merges_delimiters(tokenizers):
    smirk = tokenizers["SmirkGpeTokenizer"]
    for left, right in smirk._merges:
        assert left not in {"(", ")", "."}, (left, right)
        assert right not in {"(", ")", "."}, (left, right)
