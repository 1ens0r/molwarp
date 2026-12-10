"""Contract tests for molwarp OpenSMILES glyph and baseline tokenizers.

Verifies 100% InChIKey + canonical isomeric SMILES bijection, stereochemistry
(``@``/``@@``, ``/``, ``\\``), charges, isotopes, bridged/spiro systems,
macrocycles, 0% ``[UNK]``, determinism, HuggingFace helpers and atom-order
invariance.  Does NOT touch ``tests/invariants/``.
"""

from __future__ import annotations

import pathlib
import random
import sys

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from molwarp.baselines import (  # noqa: E402
    EXTERNAL_BASELINES,
    FIXED_VOCAB_BASELINES,
    AdversarialSmilesTokenizer,
    ApeTokenizer,
    BfsSmilesTokenizer,
    CanonicalSmilesTokenizer,
    RandomizedSmilesTokenizer,
    RcmSmilesTokenizer,
    SafeTokenizer,
    SelfiesTokenizer,
    SmirkGpeTokenizer,
    SpeTokenizer,
    SpectralSmilesTokenizer,
    AtomInSmilesTokenizer,
    get_tokenizer,
)
from molwarp.candidate_tokenizer import CandidateTokenizer  # noqa: E402
from molwarp.opensmiles import OpenSMILESGlyphTokenizer  # noqa: E402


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


MOLECULES = [
    "CCO",
    "c1ccccc1",
    "CC(=O)O",
    "C[C@H](N)C(=O)O",
    "C[C@@H](O)[C@H](N)C",
    "C/C=C/C",
    "C/C=C\\C",
    "N[C@@H](Cc1ccccc1)C(=O)O",
    "[NH4+]",
    "CC(=O)[O-]",
    "[Na+].[O-]C(=O)C",
    "[13CH4]",
    "[2H]O[2H]",
    "C1CC2CCC1C2",
    "C1CCC2(CC1)CCCC2",
    "C1CCCCCCCCCCCCCCCCC1",
    "c1ccc2c(c1)ccc1ccccc12",
    "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
    "CC(C)Cc1ccc(cc1)[C@@H](C)C(=O)O",
    "O=C(O)c1ccccc1O",
]

DETERMINISTIC_NAMES = ["canonical", "rcm", "spectral", "bfs", "randomized", "adversarial"]
EXTERNAL_NAMES = ["smirk_gpe", "spe", "ape", "atom_in_smiles", "selfies", "safe"]
ALL_NAMES = DETERMINISTIC_NAMES + EXTERNAL_NAMES

FIXED_VOCAB_CLASSES = [
    CanonicalSmilesTokenizer,
    RcmSmilesTokenizer,
    SpectralSmilesTokenizer,
    BfsSmilesTokenizer,
    RandomizedSmilesTokenizer,
    AdversarialSmilesTokenizer,
]

EXTERNAL_CLASSES = [
    SmirkGpeTokenizer,
    SpeTokenizer,
    ApeTokenizer,
    AtomInSmilesTokenizer,
    SelfiesTokenizer,
    SafeTokenizer,
]


def _all_tokenizers():
    return [get_tokenizer(name) for name in ALL_NAMES] + [CandidateTokenizer(), OpenSMILESGlyphTokenizer()]


@pytest.mark.parametrize("name", ALL_NAMES)
def test_roundtrip_bijection_stereo_charges_isotopes(name):
    tokenizer = get_tokenizer(name)
    for smiles in MOLECULES:
        tokens = tokenizer.encode(smiles)
        assert isinstance(tokens, list) and all(isinstance(t, str) for t in tokens)
        assert "[UNK]" not in tokens, (name, smiles, tokens)
        if isinstance(tokenizer, (SpeTokenizer, ApeTokenizer)):
            assert tokenizer.last_unk_rate == 0.0, (name, smiles)
        decoded = tokenizer.decode(tokens)
        assert isinstance(decoded, str) and decoded
        assert _inchikey(decoded) == _inchikey(smiles), (name, smiles, decoded)
        assert _canonical(decoded) == _canonical(smiles), (name, smiles, decoded)


@pytest.mark.parametrize("name", ALL_NAMES)
def test_determinism(name):
    tokenizer = get_tokenizer(name)
    for smiles in MOLECULES:
        assert tokenizer.encode(smiles) == tokenizer.encode(smiles)


@pytest.mark.parametrize("name", DETERMINISTIC_NAMES)
def test_atom_order_invariance(name):
    Chem, _ = _chem()
    tokenizer = get_tokenizer(name)
    for smiles in ["CC(C)Cc1ccc(cc1)[C@@H](C)C(=O)O", "C1CC2CCC1C2", "C/C=C/C", "[13CH4]"]:
        mol = Chem.MolFromSmiles(smiles)
        n = mol.GetNumAtoms()
        reference = tokenizer.encode(mol)
        permutations = [list(reversed(range(n))), list(range(1, n)) + [0]]
        rng = random.Random(1234)
        permutations.append(rng.sample(range(n), n))
        for perm in permutations:
            renumbered = Chem.RenumberAtoms(mol, perm)
            assert tokenizer.encode(renumbered) == reference, (name, smiles, perm)


def test_candidate_matches_rcm_and_is_order_invariant():
    Chem, _ = _chem()
    candidate = CandidateTokenizer()
    for smiles in MOLECULES:
        mol = Chem.MolFromSmiles(smiles)
        tokens = candidate.encode(mol)
        assert isinstance(tokens, list) and all(isinstance(t, str) for t in tokens)
        assert "[UNK]" not in tokens, (smiles, tokens)
        assert candidate.last_unk_rate == 0.0, smiles
        decoded = candidate.decode(tokens)
        assert _inchikey(decoded) == _inchikey(smiles), (smiles, decoded)
        assert _canonical(decoded) == _canonical(smiles), (smiles, decoded)
        assert candidate.encode(mol) == tokens, smiles
        n = mol.GetNumAtoms()
        permutations = [list(reversed(range(n))), list(range(1, n)) + [0]]
        rng = random.Random(1234)
        permutations.append(rng.sample(range(n), n))
        for perm in permutations:
            renumbered = Chem.RenumberAtoms(mol, perm)
            assert candidate.encode(renumbered) == tokens, (smiles, perm)


def test_stereo_markers_survive_roundtrip():
    tokenizer = get_tokenizer("rcm")
    tetra = "C[C@H](N)C(=O)O"
    dec_tetra = tokenizer.decode(tokenizer.encode(tetra))
    assert "@" in _canonical(dec_tetra)

    for alkene in ["C/C=C/C", "C/C=C\\C"]:
        dec = tokenizer.decode(tokenizer.encode(alkene))
        canon = _canonical(dec)
        assert ("/" in canon) or ("\\" in canon), (alkene, canon)
        assert _canonical(dec) == _canonical(alkene)


def test_charges_and_isotopes_survive_roundtrip():
    tokenizer = get_tokenizer("spectral")
    for smiles in ["[NH4+]", "CC(=O)[O-]", "[Na+].[O-]C(=O)C", "[13CH4]", "[2H]O[2H]"]:
        decoded = tokenizer.decode(tokenizer.encode(smiles))
        assert _inchikey(decoded) == _inchikey(smiles)
        assert _canonical(decoded) == _canonical(smiles)


def test_bridged_spiro_macrocycle_roundtrip():
    tokenizer = get_tokenizer("bfs")
    for smiles in [
        "C1CC2CCC1C2",
        "C1CCC2(CC1)CCCC2",
        "C1CCCCCCCCCCCCCCCCC1",
        "c1ccc2c(c1)ccc1ccccc12",
    ]:
        decoded = tokenizer.decode(tokenizer.encode(smiles))
        assert _inchikey(decoded) == _inchikey(smiles)


def test_base_glyph_vocab_is_165_and_open_vocab():
    tokenizer = OpenSMILESGlyphTokenizer()
    assert tokenizer.base_vocab_size == 165
    assert tokenizer.vocab_size == 165
    assert len(tokenizer.base_vocab) == 165
    assert len(set(tokenizer.base_vocab)) == 165
    for smiles in ["[Se]=[Se]", "[Na+].[Cl-]", "[Fe+2]", "[Si](C)(C)(C)C", "[13C@@H](N)O"]:
        tokens = tokenizer.encode(smiles)
        assert "[UNK]" not in tokens
        assert tokenizer.vocab_size >= 165
        ids = tokenizer.convert_tokens_to_ids(tokens)
        assert tokenizer.convert_ids_to_tokens(ids) == tokens


def test_double_at_stereo_glyph_is_lexed_as_one_token():
    tokenizer = OpenSMILESGlyphTokenizer()
    smiles = "[C@@H](N)C(=O)O"
    tokens = tokenizer._glyph_lex(smiles)
    assert tokens == ["[", "C", "@@", "H", "]", "(", "N", ")", "C", "(", "=", "O", ")", "O"]
    assert "@@" in tokens
    assert "@" not in tokens
    assert "".join(tokens) == smiles

    single = "[C@H](N)C(=O)O"
    single_tokens = tokenizer._glyph_lex(single)
    assert "@" in single_tokens
    assert "@@" not in single_tokens
    assert "".join(single_tokens) == single

    # Bijection and 165-glyph base vocab are unaffected by the @@ split.
    assert tokenizer.base_vocab_size == 165
    assert tokenizer.vocab_size == 165
    for source in (smiles, single):
        encoded = tokenizer.encode(source)
        decoded = tokenizer.decode(encoded)
        assert _inchikey(decoded) == _inchikey(source), (source, decoded)
        assert _canonical(decoded) == _canonical(source), (source, decoded)


def test_high_ring_index_glyphs_lexed():
    tokenizer = OpenSMILESGlyphTokenizer()
    smiles = "C%10CC%11CC%12CC%13CC%14CC1"
    tokens = tokenizer._glyph_lex(smiles)
    assert "".join(tokens) == smiles
    assert "%" in tokens
    multi_digit_positions = [i for i, t in enumerate(tokens) if t == "%"]
    assert len(multi_digit_positions) == 5
    for pos in multi_digit_positions:
        assert tokens[pos + 1].isdigit()


@pytest.mark.parametrize("name", DETERMINISTIC_NAMES + ["atom_in_smiles", "selfies", "safe"])
def test_hf_interface(name):
    tokenizer = get_tokenizer(name)
    smiles = "C[C@H](N)C(=O)O"
    tokens = tokenizer.tokenize(smiles)
    assert isinstance(tokens, list) and tokens
    ids = tokenizer.convert_tokens_to_ids(tokens)
    assert all(isinstance(i, int) for i in ids)
    assert tokenizer.convert_ids_to_tokens(ids) == tokens
    assert isinstance(tokenizer.vocab_size, int)
    assert tokenizer.vocab_size == len(tokenizer.convert_ids_to_tokens(range(tokenizer.vocab_size)))


def test_spe_ape_track_unk_rate():
    for tokenizer in (SpeTokenizer(), ApeTokenizer()):
        tokenizer.reset_unk_stats()
        for smiles in MOLECULES:
            tokenizer.encode(smiles)
        assert tokenizer.unk_rate == 0.0
        assert tokenizer.total_unk == 0
        assert tokenizer.last_unk_rate == 0.0
        assert hasattr(tokenizer, "unk_rate")


def test_smirk_vocab_at_most_2048_and_zero_unk():
    tokenizer = SmirkGpeTokenizer()
    assert tokenizer.vocab_size <= 2048
    for smiles in MOLECULES:
        tokens = tokenizer.encode(smiles)
        assert "[UNK]" not in tokens
        assert tokenizer.decode(tokens)


def test_registries_and_get_tokenizer():
    assert {"canonical", "rcm", "spectral", "bfs", "randomized", "adversarial"} <= set(
        FIXED_VOCAB_BASELINES
    )
    assert {"smirk_gpe", "spe", "ape", "atom_in_smiles", "selfies", "safe"} <= set(EXTERNAL_BASELINES)

    for name in FIXED_VOCAB_BASELINES:
        tok = get_tokenizer(name)
        assert tok.base_vocab_size == 165
        assert tok.vocab_size >= 165

    for cls in FIXED_VOCAB_CLASSES:
        assert cls().base_vocab_size == 165

    assert isinstance(get_tokenizer("RCM"), RcmSmilesTokenizer)
    assert isinstance(get_tokenizer("CanonicalSmilesTokenizer"), CanonicalSmilesTokenizer)
    assert isinstance(get_tokenizer("SELFIES"), SelfiesTokenizer)
    assert isinstance(get_tokenizer("atom-in-smiles"), AtomInSmilesTokenizer)
    with pytest.raises(KeyError):
        get_tokenizer("not_a_real_tokenizer")


def test_all_tokenizers_satisfy_core_contract():
    for tokenizer in _all_tokenizers():
        for smiles in MOLECULES:
            tokens = tokenizer.encode(smiles)
            assert "[UNK]" not in tokens
            decoded = tokenizer.decode(tokens)
            assert _inchikey(decoded) == _inchikey(smiles)
            assert _canonical(decoded) == _canonical(smiles)
