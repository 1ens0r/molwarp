"""Act II contract tests for the unified MolWarpV2 tokenizers.

Verifies the LIFO Ring-Stack transform and both MolWarpV2 tokenizers:

* 100% InChIKey + canonical isomeric SMILES bijection on a torture suite
  covering tetrahedral ``@``/``@@`` stereo, E/Z ``/``/``\\`` alkenes, the
  chlorinated drug-like ``c2Cl`` molecules that broke v1, bridged/spiro cages,
  cubane, ``%10+`` macrocycles, charged salts, isotopes, explicit Hs and
  aromatic heterocycles.
* Strict input-atom-order invariance via ``Chem.RenumberAtoms``.
* Zero ``[UNK]`` on unseen rare elements/isotopes/salts.
* Zero-leakage train-only fitting (no dependence on ``_DEFAULT_BPE_CORPUS`` or
  ``track_b_train``).
* LIFO de-aliasing of ring-depth duplicates.

Does NOT touch ``tests/invariants/``, ``src/molwarp/tokenizer.py`` or
``src/molwarp/measure.py``.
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
    get_tokenizer,
)
from molwarp.opensmiles import BASE_GLYPHS, _lex_glyphs  # noqa: E402
from molwarp.tokenizer_v2 import (  # noqa: E402
    _BASE_BRACKET_TOKENS,
    MolWarpV2GlyphTokenizer,
    MolWarpV2Tokenizer,
    count_heavy_atoms_in_token,
    decode_lifo_ring_glyphs,
    encode_atomic_lifo_glyphs,
    encode_lifo_ring_glyphs,
)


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


TORTURE = [
    # tetrahedral @ / @@ stereo
    "C[C@H](N)C(=O)O",
    "C[C@@H](O)[C@H](N)C",
    "N[C@@H](Cc1ccccc1)C(=O)O",
    "[13C@@H](N)O",
    # E/Z alkenes (/ and \)
    "C/C=C/C",
    "C/C=C\\C",
    "C/C=C(/C)CC",
    # chlorinated drug-like c2Cl molecule that broke v1 (Cl -> C[UNK])
    "COc1cc(C/N=C(\\C)C2C(=O)NC(=O)N(c3cc(Cl)ccc3Cl)C2=O)cc(OC)c1OC",
    "Clc1ccccc1",
    "c1cc(Cl)c(Cl)cc1",
    # bridged / spiro / fused cages and cubane
    "C1CC2CCC1C2",
    "C1CCC2(CC1)CCCC2",
    "C1CC23CCC2C1C3",
    "C12C3C4C1C5C2C3C45",
    # macrocycles (incl. explicit %10 / %(100) labels)
    "C1CCCCCCCCCCCCCCCCC1",
    "C%10CCCCCCCCCC%10",
    "C%(100)CC%(100)",
    # charged salts / coordination compounds
    "[NH4+]",
    "CC(=O)[O-]",
    "[Na+].[O-]C(=O)C",
    "[Fe+2].[Cl-].[Cl-]",
    "Cl[Pt](Cl)N",
    # isotopes and explicit hydrogens
    "[13CH4]",
    "[2H]O[2H]",
    "[2H]C([2H])([2H])O",
    "c1cc[nH]c1",
    # exotic / unseen bracketed atoms (must fall back to split glyphs, 0 UNK)
    "[13C@H]",
    "[13C@H](N)O",
    "[Pt+2]",
    "[Pt+2].[Cl-].[Cl-]",
    # aromatic heterocycles / polycycles
    "c1ccncc1",
    "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
    "c1ccc2[nH]ccc2c1",
    "c1ccc2c(c1)ccc1ccccc12",
]

UNSEEN_RARE = [
    "[Se]=[Se]",
    "[Si](C)(C)(C)C",
    "[Te]",
    "[As]C",
    "[Fe+2].[Cl-].[Cl-]",
    "[13C@@H](N)O",
    "[Na+].[O-]C(=O)C",
    "[Pt+2].[Cl-].[Cl-]",
    "[2H]O[2H]",
]

TRAIN_CORPUS = [
    "CCO",
    "CC(=O)O",
    "c1ccccc1",
    "c1ccncc1",
    "C1CCCCC1",
    "C[C@H](N)C(=O)O",
    "C/C=C/C",
    "[NH4+]",
    "CC(=O)[O-]",
    "Clc1ccccc1",
]


def _tokenizers():
    return {
        "glyph": MolWarpV2GlyphTokenizer(),
        "bpe": MolWarpV2Tokenizer(corpus=TRAIN_CORPUS),
        "mdl": MolWarpV2Tokenizer(corpus=TRAIN_CORPUS, mode="mdl"),
    }


@pytest.fixture(scope="module")
def tokenizers():
    return _tokenizers()


@pytest.mark.parametrize("name", ["glyph", "bpe", "mdl"])
@pytest.mark.parametrize("smiles", TORTURE)
def test_bijection_torture_suite(tokenizers, name, smiles):
    tokenizer = tokenizers[name]
    tokens = tokenizer.encode(smiles)
    assert isinstance(tokens, list) and tokens
    assert all(isinstance(token, str) and token for token in tokens)
    assert "[UNK]" not in tokens, (name, smiles, tokens)
    assert tokenizer.last_unk_rate == 0.0, (name, smiles)

    decoded = tokenizer.decode(tokens)
    assert isinstance(decoded, str) and decoded
    assert _inchikey(decoded) == _inchikey(smiles), (name, smiles, decoded)
    assert _canonical(decoded) == _canonical(smiles), (name, smiles, decoded)


@pytest.mark.parametrize("name", ["glyph", "bpe", "mdl"])
def test_zero_unk_on_unseen_rare_elements_isotopes_salts(tokenizers, name):
    tokenizer = tokenizers[name]
    tokenizer.reset_unk_stats()
    for smiles in UNSEEN_RARE:
        tokens = tokenizer.encode(smiles)
        assert "[UNK]" not in tokens, (name, smiles, tokens)
        decoded = tokenizer.decode(tokens)
        assert _canonical(decoded) == _canonical(smiles), (name, smiles)
    assert tokenizer.total_unk == 0
    assert tokenizer.unk_rate == 0.0


@pytest.mark.parametrize("name", ["glyph", "bpe", "mdl"])
def test_input_atom_order_invariance(tokenizers, name):
    Chem, _ = _chem()
    tokenizer = tokenizers[name]
    probes = [
        "C[C@H](N)C(=O)O",
        "C1CC2CCC1C2",
        "C/C=C/C",
        "COc1cc(C/N=C(\\C)C2C(=O)NC(=O)N(c3cc(Cl)ccc3Cl)C2=O)cc(OC)c1OC",
        "[13CH4]",
    ]
    rng = random.Random(20240611)
    for smiles in probes:
        mol = Chem.MolFromSmiles(smiles)
        reference = tokenizer.encode(mol)
        n = mol.GetNumAtoms()
        permutations = [list(reversed(range(n))), list(range(1, n)) + [0]]
        permutations.append(rng.sample(range(n), n))
        for perm in permutations:
            renumbered = Chem.RenumberAtoms(mol, perm)
            assert tokenizer.encode(renumbered) == reference, (name, smiles, perm)


def test_multi_character_glyphs_never_split(tokenizers):
    # The v1 killer: COc...c3cc(Cl)ccc3Cl must never lose Cl to C[UNK].
    smiles = "COc1cc(C/N=C(\\C)C2C(=O)NC(=O)N(c3cc(Cl)ccc3Cl)C2=O)cc(OC)c1OC"
    for name, tokenizer in tokenizers.items():
        tokens = tokenizer.encode(smiles)
        glyphs = [g for token in tokens for g in _lex_glyphs(token)]
        assert "[UNK]" not in tokens, (name, tokens)
        assert "l" not in glyphs, (name, tokens)
        assert "Cl" in glyphs, (name, tokens)
        assert _canonical(tokenizer.decode(tokens)) == _canonical(smiles), name


def test_hf_interface(tokenizers):
    tokenizer = tokenizers["bpe"]
    smiles = "C[C@H](N)C(=O)O"
    tokens = tokenizer.tokenize(smiles)
    assert tokens == tokenizer.encode(smiles)
    ids = tokenizer.convert_tokens_to_ids(tokens)
    assert all(isinstance(i, int) for i in ids)
    assert tokenizer.convert_ids_to_tokens(ids) == tokens
    vocab = tokenizer.get_vocab()
    assert isinstance(vocab, dict)
    assert tokenizer.vocab_size == len(vocab)
    assert all(token in vocab for token in tokens)
    # Fixed universal glyph vocabulary size sanity (base glyphs + ring specials
    # + [UNK] + pre-registered atomic bracket glyphs).
    glyph_vocab = tokenizers["glyph"].get_vocab()
    assert (
        len(BASE_GLYPHS) + 34 + len(_BASE_BRACKET_TOKENS)
        == tokenizers["glyph"].vocab_size
    )
    assert "<RO>" in glyph_vocab
    assert "<RC:0>" in glyph_vocab and "<RC:31>" in glyph_vocab
    assert "[UNK]" in glyph_vocab
    assert "[C@H]" in glyph_vocab


def test_mdl_alternative_and_max_atoms_ablation():
    mdl = MolWarpV2Tokenizer(corpus=TRAIN_CORPUS, mode="mdl")
    capped = MolWarpV2Tokenizer(
        corpus=TRAIN_CORPUS, mode="bpe", max_atoms_per_token=2
    )
    from molwarp.tokenizer_v2 import _token_atom_count

    reserved = set(BASE_GLYPHS) | {"<RO>", "[UNK]"}
    for token in capped.get_vocab():
        if token in reserved or token.startswith("<RC:"):
            continue
        assert _token_atom_count(token) <= 2, token
    for tokenizer in (mdl, capped):
        for smiles in ["C[C@H](N)C(=O)O", "C1CC2CCC1C2", "[Na+].[O-]C(=O)C"]:
            tokens = tokenizer.encode(smiles)
            assert "[UNK]" not in tokens
            assert _canonical(tokenizer.decode(tokens)) == _canonical(smiles)


def test_atomic_bracket_glyphs_and_unseen_fallback():
    # A pre-registered bracket atom collapses to one atomic token.
    assert "[nH]" in encode_atomic_lifo_glyphs("c1cc[nH]c1")
    # The backwards-compatible default still decomposes brackets into glyphs.
    assert "[nH]" not in encode_lifo_ring_glyphs("c1cc[nH]c1")
    # Unseen/exotic bracket atoms fall back to individual char glyphs.
    exotic = encode_atomic_lifo_glyphs("[13C@H]")
    assert "[" in exotic and "]" in exotic
    assert not any(
        token.startswith("[") and token.endswith("]") for token in exotic
    )

    # Both atomic and split bracket tokens decode to the same molecule.
    for smiles in ["c1cc[nH]c1", "[13C@H]", "[Pt+2]", "[13C@H](N)O"]:
        atomic = decode_lifo_ring_glyphs(encode_atomic_lifo_glyphs(smiles))
        split = decode_lifo_ring_glyphs(encode_lifo_ring_glyphs(smiles))
        assert _canonical(atomic) == _canonical(smiles), smiles
        assert _canonical(split) == _canonical(smiles), smiles

    # Decoder handles atomic and split bracket tokens with an exact string
    # round-trip (including merged-subword forms).
    assert decode_lifo_ring_glyphs(["[C@H]", "(", "N", ")"]) == "[C@H](N)"
    assert decode_lifo_ring_glyphs(["[", "C", "@", "H", "]"]) == "[C@H]"
    assert decode_lifo_ring_glyphs(["[C@H]", "[C@@H]"]) == "[C@H][C@@H]"


def test_glyph_atomic_brackets_preserve_chemistry():
    glyph = MolWarpV2GlyphTokenizer()
    probes = [
        "C[C@@H](N)C(=O)O",
        "C/C=C/C",
        "[NH4+]",
        "CC(=O)[O-]",
        "[13CH4]",
        "[2H]O[2H]",
        "c1cc[nH]c1",
    ]
    for smiles in probes:
        tokens = glyph.encode(smiles)
        assert "[UNK]" not in tokens, (smiles, tokens)
        decoded = glyph.decode(tokens)
        assert _canonical(decoded) == _canonical(smiles), (smiles, decoded)
        assert _inchikey(decoded) == _inchikey(smiles), (smiles, decoded)


def test_theorem5_anti_collapse_invariant(tokenizers):
    import numpy as np
    from rdkit import Chem

    from molwarp.measure_v2 import molwarp_distortion_W_v2

    tokenizer = tokenizers["bpe"]
    assert tokenizer.max_heavy_atoms_per_token == 2
    for smiles in TORTURE:
        tokens = tokenizer.encode(smiles)
        assert "[UNK]" not in tokens, (smiles, tokens)
        for token in tokens:
            assert count_heavy_atoms_in_token(token) <= 2, (smiles, token, tokens)
        mol = Chem.MolFromSmiles(smiles)
        n = mol.GetNumHeavyAtoms()
        result = molwarp_distortion_W_v2(
            mol, tokens, r_bar_all=np.zeros((n, n)), n_confs=1
        )
        assert result["psi_collapse"] == 0.0, (smiles, tokens, result)
        assert result["m_max"] <= 2.0, (smiles, tokens, result["m_max"])


def test_glyph_tokenizer_zero_collapse_and_single_atom_tokens(tokenizers):
    import numpy as np
    from rdkit import Chem

    from molwarp.measure_v2 import molwarp_distortion_W_v2

    glyph = tokenizers["glyph"]
    for smiles in TORTURE:
        tokens = glyph.encode(smiles)
        for token in tokens:
            assert count_heavy_atoms_in_token(token) <= 1, (smiles, token, tokens)
        mol = Chem.MolFromSmiles(smiles)
        n = mol.GetNumHeavyAtoms()
        result = molwarp_distortion_W_v2(
            mol, tokens, r_bar_all=np.zeros((n, n)), n_confs=1
        )
        assert result["m_max"] <= 1.0, (smiles, tokens, result["m_max"])
        assert result["psi_collapse"] == 0.0, (smiles, tokens, result)


def test_corpus_frequent_brackets_are_promoted_train_only():
    frequent = MolWarpV2Tokenizer(corpus=["[NH4+]", "[NH4+]", "CCO"])
    assert "[NH4+]" in frequent._known_brackets
    assert encode_lifo_ring_glyphs(
        "[NH4+]",
        atomic_brackets=True,
        known_brackets=frequent._known_brackets,
    ) == ["[NH4+]"]

    rare = MolWarpV2Tokenizer(corpus=["[NH4+]", "CCO"])
    assert "[NH4+]" not in rare._known_brackets
    assert encode_lifo_ring_glyphs(
        "[NH4+]",
        atomic_brackets=True,
        known_brackets=rare._known_brackets,
    ) != ["[NH4+]"]
    assert "[UNK]" not in rare.encode("[NH4+]")


def test_zero_leakage_train_only_fitting(monkeypatch):
    import molwarp.baselines as baselines

    reference = MolWarpV2Tokenizer(corpus=TRAIN_CORPUS)
    reference_vocab = reference.get_vocab()
    reference_merges = dict(reference._merges)

    def _forbidden():
        raise AssertionError("_default_bpe_corpus / track_b_train must not be touched")

    monkeypatch.setattr(baselines, "_load_track_b_train_corpus", _forbidden)
    monkeypatch.setattr(baselines, "_DEFAULT_BPE_CORPUS", ("[Na+].[Cl-]",))

    isolated = MolWarpV2Tokenizer(corpus=TRAIN_CORPUS)
    assert isolated.get_vocab() == reference_vocab
    assert dict(isolated._merges) == reference_merges

    isolated_mdl = MolWarpV2Tokenizer(corpus=TRAIN_CORPUS, mode="mdl")
    assert isolated_mdl.get_vocab() == MolWarpV2Tokenizer(
        corpus=TRAIN_CORPUS, mode="mdl"
    ).get_vocab()


def test_lifo_ring_stack_transform_motifs():
    # Isolated benzene emits exactly one canonical open/close pair.
    benzene = encode_lifo_ring_glyphs("c1ccccc1")
    assert benzene == ["c", "<RO>", "c", "c", "c", "c", "c", "<RC:0>"]
    assert decode_lifo_ring_glyphs(benzene) == "c1ccccc1"

    # Inside a nested polycycle the benzo ring still closes with <RC:0>, while
    # the outer ring closes out-of-order with <RC:1> (depth de-aliasing).
    nested = encode_lifo_ring_glyphs("c1ccc2c(c1)ccc1ccccc12")
    assert "<RO>" in nested
    assert "<RC:1>" in nested
    assert "<RC:0>" in nested
    assert _canonical(decode_lifo_ring_glyphs(nested)) == _canonical(
        "c1ccc2c(c1)ccc1ccccc12"
    )
    # Both nested and isolated benzo rings collapse to the same <RC:0> close.
    assert nested.count("<RC:0>") >= benzene.count("<RC:0>")

    # Bracket-atom digits never become ring controls.
    bracket = encode_lifo_ring_glyphs("[NH2+]")
    assert "<RO>" not in bracket and "<RC:0>" not in bracket
    isotope = encode_lifo_ring_glyphs("[13C]")
    assert "<RO>" not in isotope and "<RC:0>" not in isotope

    # %10 / %(100) labels are normalised to <RO>/<RC:0> and reallocated.
    macro = encode_lifo_ring_glyphs("C%10CCCCCCCCCC%10")
    assert macro[0] == "C" and macro[1] == "<RO>" and macro[-1] == "<RC:0>"
    assert macro.count("<RO>") == 1
    assert _canonical(decode_lifo_ring_glyphs(macro)) == _canonical(
        "C%10CCCCCCCCCC%10"
    )
    assert decode_lifo_ring_glyphs(
        encode_lifo_ring_glyphs("C%(100)CC%(100)")
    ) == "C1CC1"

    # Decoder textual de-aliasing survives out-of-order and depth formats.
    assert decode_lifo_ring_glyphs(["<RO>"] * 10) == "123456789%10"


def test_registration_keeps_existing_baselines_intact():
    assert {"canonical", "rcm", "spectral", "bfs", "randomized", "adversarial"} <= set(
        FIXED_VOCAB_BASELINES
    )
    assert {"smirk_gpe", "spe", "ape", "atom_in_smiles", "selfies", "safe"} <= set(
        EXTERNAL_BASELINES
    )
    for name in ("molwarp_v2", "molwarpv2"):
        assert isinstance(get_tokenizer(name), MolWarpV2Tokenizer)
    for name in ("molwarp_v2_glyph", "molwarpv2glyph"):
        assert isinstance(get_tokenizer(name), MolWarpV2GlyphTokenizer)
    assert isinstance(get_tokenizer("molwarp_v2", mode="mdl"), MolWarpV2Tokenizer)
