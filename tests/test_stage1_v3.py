"""Stage 1 unit tests: v3 baselines bijection, heavy-atom alignment, and Axioms A1-A5."""

from __future__ import annotations

import math
import random

import pytest
from rdkit import Chem
from rdkit.Chem import inchi

from molwarp.baselines_v3 import (
    STAGE1_TOKENIZER_SPECS,
    decode_deepsmiles,
    encode_deepsmiles,
    get_v3_tokenizer,
)
from molwarp.measure_v3 import (
    AtomHorizonContextModel,
    _sequence_atom_counts,
    structural_causal_memory,
)

TORTURE_SMILES = [
    "CCCCCC",  # linear path P_6
    "c1ccccc1",  # benzene
    "C1CC2CCC1CC2",  # bridged bicyclo[2.2.2]octane
    "C1CCCCCCCCCCCCCCCCC1",  # 18-membered macrocycle
    "C[C@H](N)C(=O)O",  # L-alanine chiral
    "C[C@@H](O)[C@H](N)C",  # diastereomer
    "C/C=C/C",  # E-alkene
    "C/C=C\\C",  # Z-alkene
    "CC(=O)[O-].[Na+]",  # ionic salt + disconnected component
    "[13C@@H](N)(C)O",  # isotope + chirality
    "COc1cc(C/N=C(\\C)C2C(=O)NC(=O)N(c3cc(Cl)ccc3Cl)C2=O)cc(OC)c1OC",  # v1 Cl-bug molecule
    "Cn1cnc2c1c(=O)n(C)c(=O)n2C",  # caffeine (fused rings)
    "C12C3C4C1C5C2C3C45",  # cubane (polycyclic)
    "C1CCC2(CC1)CCCC2",  # spiro
    "CC(C)Cc1ccc(cc1)[C@@H](C)C(=O)O",  # ibuprofen
    "O=C1CCCCCCCCCCC(O)CC1",  # lactone macrocycle
    "c1ccc2c(c1)ccc1ccccc12",  # phenanthrene
    "FC(F)(F)c1ccc(Br)cc1Cl",  # halogens
    "[NH3+]CC(=O)[O-]",  # zwitterion
    "C1=CC=C(C=C1)C(=O)N2CCN(CC2)c3ccc(Cl)cc3",  # piperazine amide
]


def _exact_inchikey(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None, f"Invalid SMILES: {smiles}"
    return inchi.MolToInchiKey(mol)


@pytest.mark.parametrize("branches", [False, True])
def test_deepsmiles_exact_bijection_and_stereo(branches: bool) -> None:
    used_ds = 0
    for smi in TORTURE_SMILES:
        can = Chem.MolToSmiles(Chem.MolFromSmiles(smi), canonical=True, isomericSmiles=True)
        encoded, ok = encode_deepsmiles(can, rings=True, branches=branches)
        if ok:
            used_ds += 1
            decoded = decode_deepsmiles(encoded, rings=True, branches=branches)
            assert decoded is not None
            assert _exact_inchikey(decoded) == _exact_inchikey(can), f"Mismatch on {can}: {encoded} -> {decoded}"
    assert used_ds >= len(TORTURE_SMILES) - 2


@pytest.mark.parametrize(
    "name",
    [
        "deepsmiles_rings",
        "deepsmiles_full",
        "deepsmiles_bpe_256",
        "ais_ucak",
        "smiles_regex",
        "lifo_pure",
        "lifo_atomic",
        "bpe_canon_256",
        "unigram_canon_256",
    ],
)
def test_v3_tokenizers_bijection_determinism_zero_unk(name: str) -> None:
    tok = get_v3_tokenizer(name, train_smiles=TORTURE_SMILES * 3)
    for smi in TORTURE_SMILES:
        t1 = tok.encode(smi)
        t2 = tok.encode(smi)
        assert t1 == t2, f"Non-deterministic encoding for {name} on {smi}"
        assert "[UNK]" not in t1 and "<unk>" not in t1, f"UNK emitted by {name} on {smi}: {t1}"
        decoded = tok.decode(t1)
        assert _exact_inchikey(decoded) == _exact_inchikey(smi), (
            f"Bijection failed for {name} on {smi}: decoded={decoded}"
        )


def test_exact_heavy_atom_alignment_across_all_22_stage1_tokenizers() -> None:
    corpus = TORTURE_SMILES * 4
    for name in STAGE1_TOKENIZER_SPECS:
        tok = get_v3_tokenizer(name, train_smiles=corpus, seed=42)
        for smi in TORTURE_SMILES:
            mol = Chem.MolFromSmiles(smi)
            assert mol is not None
            expected_n = mol.GetNumHeavyAtoms()
            tokens = tok.encode(smi)
            counted_n = sum(_sequence_atom_counts(tokens))
            assert counted_n == expected_n, (
                f"Heavy-atom count mismatch for {name} on {smi}: "
                f"counted={counted_n} expected={expected_n} tokens={tokens}"
            )


def test_theorem1_structural_causal_memory_bounds_and_path_optimality() -> None:
    # Linear path P_6 must yield exact 0.0 for M_mem and M_cut.
    res_path = structural_causal_memory("CCCCCC", list("CCCCCC"))
    assert res_path["M_mem"] == 0.0
    assert res_path["M_cut"] == 0.0
    assert res_path["peak_vs"] == 1.0
    assert res_path["peak_cutwidth"] == 1.0
    assert res_path["linear_arrangement_avg"] == 1.0

    # Benzene exact analytic values: f_cov=[1,2,2,2,2] -> M_mem=0.8; cut=[2,2,2,2,2] -> M_cut=1.0.
    res_benz = structural_causal_memory("c1ccccc1", list("c1ccccc1"))
    assert abs(res_benz["M_mem"] - 0.8) < 1e-12
    assert abs(res_benz["M_cut"] - 1.0) < 1e-12

    # Theorem 1 sandwich inequalities on all torture molecules (skip disconnected salts).
    for smi in TORTURE_SMILES:
        if "." in smi:
            continue
        res = structural_causal_memory(smi, list(smi))
        assert 0.0 <= res["M_mem"] <= math.log2(max(1.0, res["mean_lifetime"])) + 1e-12
        assert res["M_mem"] <= res["M_mem_peak"] + 1e-12
        assert 0.0 <= res["M_cut"] <= math.log2(max(1.0, res["linear_arrangement_avg"])) + 1e-12
        assert res["M_cut"] <= res["M_cut_peak"] + 1e-12


def test_axioms_a2_relabeling_a4_syntax_inflation_a5_anti_trivial_compression() -> None:
    tok = get_v3_tokenizer("canonical")
    train_smi = TORTURE_SMILES * 40  # 800 sequences for tight finite-sample check
    eval_smi = TORTURE_SMILES
    train_seqs = [tok.encode(s) for s in train_smi]
    eval_seqs = [tok.encode(s) for s in eval_smi]
    eval_atoms = [Chem.MolFromSmiles(s).GetNumHeavyAtoms() for s in eval_smi]

    base_model = AtomHorizonContextModel(atom_horizon=2, vocab_size=tok.vocab_size)
    base_model.fit(train_seqs)
    base_res = base_model.score_corpus(eval_seqs, eval_atoms)
    base_s2 = base_res["S_2"]

    # Axiom A2: Exact vocabulary-relabeling invariance (0.00e+00 drift!).
    rng = random.Random(12345)
    all_toks = sorted({t for seq in train_seqs + eval_seqs for t in seq})
    shuffled_labels = [f"SYM_{i:04d}" for i in range(len(all_toks))]
    rng.shuffle(shuffled_labels)
    relabel = dict(zip(all_toks, shuffled_labels))
    train_rel = [[relabel[t] for t in seq] for seq in train_seqs]
    eval_rel = [[relabel[t] for t in seq] for seq in eval_seqs]
    train_ac = [_sequence_atom_counts(seq) for seq in train_seqs]
    eval_ac = [_sequence_atom_counts(seq) for seq in eval_seqs]

    rel_model = AtomHorizonContextModel(atom_horizon=2, vocab_size=tok.vocab_size)
    rel_model.fit(train_rel, atom_count_sequences=train_ac)
    rel_res = rel_model.score_corpus(eval_rel, eval_atoms, atom_count_sequences=eval_ac)
    assert abs(rel_res["S_2"] - base_s2) == 0.0, f"Relabeling drift: {rel_res['S_2'] - base_s2}"

    # Axiom A4: Deterministic syntax-token inflation (doubles fertility; drift < 0.01 bpa).
    pad_tok = "<PAD_SYN>"
    train_pad = [[x for t in seq for x in (t, pad_tok)] for seq in train_seqs]
    eval_pad = [[x for t in seq for x in (t, pad_tok)] for seq in eval_seqs]
    train_pad_ac = [[x for c in ac for x in (c, 0)] for ac in train_ac]
    eval_pad_ac = [[x for c in ac for x in (c, 0)] for ac in eval_ac]

    pad_model = AtomHorizonContextModel(atom_horizon=2, vocab_size=tok.vocab_size + 1)
    pad_model.fit(train_pad, atom_count_sequences=train_pad_ac)
    pad_res = pad_model.score_corpus(eval_pad, eval_atoms, atom_count_sequences=eval_pad_ac)
    assert abs(pad_res["fertility"] - 2.0 * base_res["fertility"]) < 1e-9
    assert abs(pad_res["S_2"] - base_s2) < 0.01, (
        f"Syntax inflation drift too large: base={base_s2:.6f} pad={pad_res['S_2']:.6f}"
    )

    # Axiom A5: Blind adjacent-pair compression halves fertility yet MUST NOT lower S_2
    # on held-out unseen molecules (here split disjoint train/eval to test finite-sample excess).
    disjoint_train = [tok.encode(s) for s in TORTURE_SMILES[:12]] * 5
    disjoint_eval = [tok.encode(s) for s in TORTURE_SMILES[12:]]
    disjoint_eval_atoms = [Chem.MolFromSmiles(s).GetNumHeavyAtoms() for s in TORTURE_SMILES[12:]]

    def _pair_compress(seqs):
        out = []
        for seq in seqs:
            merged = []
            i = 0
            while i < len(seq):
                if i + 1 < len(seq):
                    merged.append(seq[i] + seq[i + 1])
                    i += 2
                else:
                    merged.append(seq[i])
                    i += 1
            out.append(merged)
        return out

    m_orig = AtomHorizonContextModel(atom_horizon=2, vocab_size=tok.vocab_size).fit(disjoint_train)
    s_orig = m_orig.score_corpus(disjoint_eval, disjoint_eval_atoms)

    comp_train = _pair_compress(disjoint_train)
    comp_eval = _pair_compress(disjoint_eval)
    comp_vocab = len({t for seq in comp_train for t in seq}) + tok.vocab_size
    m_comp = AtomHorizonContextModel(atom_horizon=2, vocab_size=comp_vocab).fit(comp_train)
    s_comp = m_comp.score_corpus(comp_eval, disjoint_eval_atoms)
    assert s_comp["fertility"] < 0.6 * s_orig["fertility"]
    assert s_comp["S_2"] > s_orig["S_2"], (
        f"Trivial pair compression should NOT lower S_2: orig={s_orig['S_2']:.4f} comp={s_comp['S_2']:.4f}"
    )
