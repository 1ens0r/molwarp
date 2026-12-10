"""Phase 0 / Phase 1(e) leakage-audit contract tests.

Covers the train-only, zero-leakage tokenizer plumbing added to
``src/molwarp/baselines.py`` plus a smoke test that the new dataset/leakage
audit script runs cleanly even when ``data/processed/`` is absent.

* ``SpeTokenizer`` / ``ApeTokenizer`` / ``SmirkGpeTokenizer`` / ``SafeTokenizer``
  must produce genuinely distinct tokenizations on representative drug, ring,
  stereo and macrocycle molecules.
* Passing ``corpus=train_only_smiles`` must train the BPE baselines *strictly*
  on that corpus — never touching ``_DEFAULT_BPE_CORPUS`` or
  ``track_b_train.jsonl``.
* ``TrainFittedMolWarpTokenizer`` (and ``build_train_fitted_tokenizer``) must be
  a closed ``<= 512`` vocabulary tokenizer, ``<= 2`` heavy atoms/token, 0%
  ``[UNK]`` and 100% bijective, with every mined fragment provably sourced from
  the supplied training SMILES only.

Does NOT touch ``tests/invariants/``.
"""

from __future__ import annotations

import importlib.util
import json
import pathlib
import re
import sys

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import molwarp.baselines as baselines  # noqa: E402
from molwarp.baselines import (  # noqa: E402
    ApeTokenizer,
    SafeTokenizer,
    SmirkGpeTokenizer,
    SpeTokenizer,
    TrainFittedMolWarpTokenizer,
    build_train_fitted_tokenizer,
    fit_zero_leakage_molwarp_fragments,
    get_tokenizer,
)
from molwarp.opensmiles import BASE_GLYPHS, canonical_smiles  # noqa: E402

_TRACK_B_TRAIN = REPO_ROOT / "autoresearch" / "splits" / "track_b_train.jsonl"
_ATOM_RE = re.compile(r"\[[^\]]*\]|Br|Cl|se|as|te|[BCNOPSFIbcnops]")

REPRESENTATIVE_MOLECULES = [
    # drugs
    "CC(=O)Oc1ccccc1C(=O)O",
    "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
    "N[C@@H](Cc1ccccc1)C(=O)O",
    # rings / fused / bridged
    "c1ccc2c(c1)ccc1ccccc12",
    "C1CC2CCC1C2",
    # stereo (tetrahedral + E/Z)
    "C[C@H](N)C(=O)O",
    "C/C=C\\C",
]

BPE_CLASSES = (SpeTokenizer, ApeTokenizer, SmirkGpeTokenizer)

FIT_CANDIDATES = [
    "CCO",
    "CCN(CC)CC",
    "c1ccccc1",
    "CC(=O)Oc1ccccc1C(=O)O",
    "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
    "c1ccc2c(c1)ccc1ccccc12",
    "C1CC2CCC1C2",
    "N[C@@H](Cc1ccccc1)C(=O)O",
    "C[C@H](N)C(=O)O",
    "C1CCCCCCCCCCCCCCCCC1",
]

BIJECTION_MOLECULES = [
    "C[C@H](N)C(=O)O",
    "C[C@@H](O)[C@H](N)C",
    "C/C=C/C",
    "C/C=C\\C",
    "[NH4+]",
    "CC(=O)[O-]",
    "[13CH4]",
    "[2H]O[2H]",
    "[Na+].[O-]C(=O)C",
    "C1CC2CCC1C2",
    "C12C3C4C1C5C2C3C45",
    "C1CCCCCCCCCCCCCCCCC1",
    "c1ccc2c(c1)ccc1ccccc12",
    "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
]


def _chem():
    from rdkit import Chem
    from rdkit.Chem import inchi

    return Chem, inchi


def _canonical(smiles: str) -> str:
    return canonical_smiles(smiles, canonical=True)


def _inchikey(smiles: str) -> str:
    Chem, inchi = _chem()
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None, smiles
    return inchi.MolToInchiKey(mol)


def _atom_count(token: str) -> int:
    return len(_ATOM_RE.findall(token))


def _track_b_canonical() -> set:
    if not _TRACK_B_TRAIN.exists():
        return set()
    canonical: set = set()
    for line in _TRACK_B_TRAIN.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text:
            continue
        record = json.loads(text)
        smiles = record.get("canonical_smiles") or record.get("smiles")
        if smiles:
            try:
                canonical.add(_canonical(smiles))
            except Exception:  # noqa: BLE001
                continue
    return canonical


def _train_only_corpus() -> list:
    """Pick fit molecules that are provably absent from ``track_b_train``."""

    track_b = _track_b_canonical()
    corpus = [
        smiles
        for smiles in FIT_CANDIDATES
        if _canonical(smiles) not in track_b
    ]
    assert len(corpus) >= 4, corpus
    return corpus


# ---------------------------------------------------------------------------
# Distinct tokenizations.
# ---------------------------------------------------------------------------
def test_spe_ape_smirk_safe_produce_distinct_tokenizations():
    tokenizers = {
        "spe": SpeTokenizer(),
        "ape": ApeTokenizer(),
        "smirk_gpe": SmirkGpeTokenizer(),
        "safe": SafeTokenizer(),
    }
    encodings = {
        name: [tuple(tokenizer.encode(smiles)) for smiles in REPRESENTATIVE_MOLECULES]
        for name, tokenizer in tokenizers.items()
    }
    names = list(tokenizers)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            left, right = names[i], names[j]
            assert any(
                a != b
                for a, b in zip(encodings[left], encodings[right])
            ), (left, right)

    # SAFE must genuinely fragment an ester-bearing drug rather than echo
    # canonical SMILES, and every arm must remain bijective on the probes.
    safe = tokenizers["safe"]
    aspirin = "CC(=O)Oc1ccccc1C(=O)O"
    assert "." in "".join(safe.encode(aspirin))
    for name, tokenizer in tokenizers.items():
        for smiles in REPRESENTATIVE_MOLECULES:
            decoded = tokenizer.decode(tokenizer.encode(smiles))
            assert _inchikey(decoded) == _inchikey(smiles), (name, smiles)


# ---------------------------------------------------------------------------
# Corpus-only BPE training (zero default/track-B dependence).
# ---------------------------------------------------------------------------
def test_bpe_tokenizers_train_only_on_supplied_corpus(monkeypatch):
    corpus = [
        "CCCCCCCC",
        "O=C(O)c1ccccc1-c1ccccc1C(=O)O",
        "C1CCCCCCCCCCCCCCCCC1",
        "c1ccc2[nH]ccc2c1",
    ]

    def _forbidden(*_args, **_kwargs):
        raise AssertionError(
            "BPE tokenizer with an explicit corpus must not consult the default "
            "corpus or track_b_train.jsonl"
        )

    monkeypatch.setattr(baselines, "_default_bpe_corpus", _forbidden)
    monkeypatch.setattr(baselines, "_load_track_b_train_corpus", _forbidden)

    for cls in BPE_CLASSES:
        tokenizer = cls(corpus=corpus)
        assert tokenizer._merges, cls.__name__

        extra_tokens = set(tokenizer._tokens) - set(BASE_GLYPHS) - {"[UNK]"}
        assert extra_tokens, cls.__name__
        # Every learned merge token is a contiguous substring of a *supplied*
        # corpus molecule, proving no default-corpus bytes leaked in.
        for token in extra_tokens:
            assert any(token in smiles for smiles in corpus), (cls.__name__, token)

        for smiles in ("CCCCCCCC", "c1ccc2[nH]ccc2c1"):
            tokens = tokenizer.encode(smiles)
            assert "[UNK]" not in tokens
            assert _inchikey(tokenizer.decode(tokens)) == _inchikey(smiles)


def test_get_tokenizer_forwards_supported_kwargs_and_ignores_others(monkeypatch):
    corpus = ["CCCC", "c1ccccc1", "C[C@H](N)C(=O)O"]
    default_spe = get_tokenizer("spe")
    corpus_spe = get_tokenizer("spe", corpus=corpus)
    assert isinstance(corpus_spe, SpeTokenizer)
    assert corpus_spe._merges != default_spe._merges

    randomized = get_tokenizer("randomized", seed=7, fold=2)
    assert randomized.seed == 7
    assert randomized.fold == 2

    # Unsupported kwargs are dropped gracefully rather than raising.
    frozen = get_tokenizer("molwarp", corpus=corpus, seed=1, fold=3)
    assert frozen.vocab_size <= 512
    safe = get_tokenizer("safe", corpus=corpus)
    assert isinstance(safe, SafeTokenizer)


# ---------------------------------------------------------------------------
# Train-fitted MolWarp tokenizer contracts.
# ---------------------------------------------------------------------------
def test_train_fitted_molwarp_contracts_and_zero_track_b(monkeypatch):
    train_only = _train_only_corpus()
    track_b = _track_b_canonical()
    assert set(map(_canonical, train_only)).isdisjoint(track_b)

    def _forbidden(*_args, **_kwargs):
        raise AssertionError(
            "TrainFittedMolWarpTokenizer must never load track_b_train.jsonl or "
            "the default BPE corpus"
        )

    monkeypatch.setattr(baselines, "_load_track_b_train_corpus", _forbidden)
    monkeypatch.setattr(baselines, "_default_bpe_corpus", _forbidden)

    tokenizer = TrainFittedMolWarpTokenizer(train_only)
    assert isinstance(tokenizer, TrainFittedMolWarpTokenizer)
    assert tokenizer.vocab_size <= 512
    assert tokenizer.vocab_size == len(set(tokenizer._tokens))
    assert set(tokenizer.train_smiles) == set(train_only)

    # Every token respects the <= 2 heavy-atom/token contract.
    for token in tokenizer._tokens:
        assert _atom_count(token) <= 2, token

    # Every mined fragment is a literal substring of the supplied training SMILES.
    bracket_tokens = set(baselines._MOLWARP_BRACKET_TOKENS)
    mined = (
        set(tokenizer._tokens)
        - set(BASE_GLYPHS)
        - bracket_tokens
        - {tokenizer.unk_token}
    )
    assert mined, "expected mined fragments on a non-trivial corpus"
    for token in mined:
        assert any(token in smiles for smiles in train_only), token

    # Explicit zero leakage: fragments returned by the standalone miner are
    # also train-only substrings.
    fragments = fit_zero_leakage_molwarp_fragments(train_only)
    assert fragments
    for token in fragments:
        assert _atom_count(token) <= 2
        assert any(token in smiles for smiles in train_only), token

    # 100% bijection + 0% UNK across stereo/charge/isotope/macrocycle probes.
    for smiles in BIJECTION_MOLECULES:
        tokens = tokenizer.encode(smiles)
        assert tokens
        assert "[UNK]" not in tokens, (smiles, tokens)
        assert tokenizer.last_unk_rate == 0.0, smiles
        decoded = tokenizer.decode(tokens)
        assert _canonical(decoded) == _canonical(smiles), (smiles, decoded)
        assert _inchikey(decoded) == _inchikey(smiles), (smiles, decoded)


def test_build_train_fitted_tokenizer_factory():
    corpus = ["CCO", "c1ccccc1", "CC(=O)O"]
    molwarp = build_train_fitted_tokenizer("molwarp", corpus)
    assert isinstance(molwarp, TrainFittedMolWarpTokenizer)

    limited = TrainFittedMolWarpTokenizer(corpus, max_vocab=256)
    assert limited.vocab_size <= 256

    spe = build_train_fitted_tokenizer("spe", corpus)
    assert isinstance(spe, SpeTokenizer)

    safe = build_train_fitted_tokenizer("safe", corpus)
    assert isinstance(safe, SafeTokenizer)

    with pytest.raises(TypeError):
        build_train_fitted_tokenizer(123, corpus)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# SafeTokenizer is strictly rule-based / stateless.
# ---------------------------------------------------------------------------
def test_safe_tokenizer_is_rule_based_and_stateless(monkeypatch):
    import inspect

    def _forbidden(*_args, **_kwargs):
        raise AssertionError("SafeTokenizer must not consume any corpus")

    monkeypatch.setattr(baselines, "_default_bpe_corpus", _forbidden)
    monkeypatch.setattr(baselines, "_load_track_b_train_corpus", _forbidden)

    tokenizer = SafeTokenizer()
    assert "corpus" not in inspect.signature(SafeTokenizer.__init__).parameters
    assert not hasattr(tokenizer, "corpus")
    for smiles in ("CC(=O)Oc1ccccc1C(=O)O", "C[C@H](N)C(=O)O", "C/C=C\\C"):
        decoded = tokenizer.decode(tokenizer.encode(smiles))
        assert _inchikey(decoded) == _inchikey(smiles)


# ---------------------------------------------------------------------------
# Audit script smoke test (no data directory required).
# ---------------------------------------------------------------------------
def test_audit_script_runs_without_data_dir(tmp_path):
    module_path = REPO_ROOT / "experiments" / "audit_dataset_and_leakage.py"
    spec = importlib.util.spec_from_file_location(
        "phase1_leakage_audit_module", module_path
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    out_json = tmp_path / "audit.json"
    out_md = tmp_path / "audit.md"
    return_code = module.main(
        [
            "--data-dir",
            str(tmp_path / "missing_data"),
            "--out-json",
            str(out_json),
            "--out-md",
            str(out_md),
            "--skip-wstar",
        ]
    )
    assert return_code == 0
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["overall_status"] == "NO_DATA"
    assert report["processed_dir_exists"] is False
    assert report["constants"]["locked_test_read_directly"] is False
    assert out_md.exists()
    assert "Phase 0/1(e)" in out_md.read_text(encoding="utf-8")
