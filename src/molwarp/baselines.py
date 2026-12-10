"""Baseline molecular tokenizers for the molwarp spatial-distortion study.

All fixed-vocabulary causal-control baselines share the exact 165-glyph
OpenSMILES vocabulary and therefore guarantee 0% ``[UNK]`` on arbitrary
valid OpenSMILES.  Deterministic reordering tokenizers canonicalize the
input first, compute a heavy-atom permutation, apply it with
``Chem.RenumberAtoms`` and finally render with
``MolToSmiles(canonical=False, isomericSmiles=True)`` so stereochemistry
(``@``/``@@``, ``/``/``\\``), charges, isotopes and ring indices survive.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from .opensmiles import (
    BaseMolWarpTokenizer,
    MolLike,
    _adjacency,
    adversarial_order,
    bfs_order,
    canonical_mol,
    canonical_smiles,
    random_order,
    rcm_order,
    spectral_order,
)
from .tokenizer import MolWarpTokenizer

_DEFAULT_BPE_CORPUS: Tuple[str, ...] = (
    # alkanes / small building blocks
    "CCO",
    "CC(=O)O",
    "CC(C)C",
    "CCN(CC)CC",
    "CCOC(=O)C",
    "CC#N",
    "ClCCl",
    "CCCCO",
    "CC(C)(C)O",
    "CC(C)CO",
    "C1CCCCC1",
    "C1CC2CCC1CC2",
    "C1COCCO1",
    "C1CC1",
    "C1CCC1",
    "C1CCCC1",
    # aromatics / heteroaromatics
    "c1ccccc1",
    "c1ccncc1",
    "c1cc[nH]c1",
    "c1ccc2ccccc2c1",
    "c1ccc2[nH]ccc2c1",
    "c1ccc2ncccc2c1",
    "c1ccc(cc1)-c1ccccc1",
    "c1ccc2c(c1)ccc1ccccc12",
    "c1ccc2ccc3cccc4ccc(c1)c2c34",
    "Brc1ccccc1",
    "FC(F)(F)c1ccccc1",
    "O=C(N)c1ccccc1",
    "O=C(O)c1ccccc1O",
    "O=C(O)c1ccccc1C(=O)O",
    "O=C(O)c1ccc(N)cc1",
    "CC(=O)c1ccccc1O",
    "CC(=O)Nc1ccc(O)cc1",
    "CC(C)(C)c1ccc(O)cc1",
    "COc1cc(CC=C)ccc1O",
    "CCOC(=O)c1ccc(N)cc1",
    "N#Cc1ccc(Br)cc1",
    # carboxylic acids / amino acids / stereochemistry
    "C[C@H](N)C(=O)O",
    "C[C@@H](O)[C@H](N)C",
    "N[C@@H](Cc1ccccc1)C(=O)O",
    "CC(C)C[C@H](N)C(=O)O",
    "C[C@@H](O)[C@@H](N)c1ccccc1",
    "CC(=O)N[C@@H](C)c1ccccc1",
    "C[C@H](O)[C@@H](N)C",
    # E/Z alkenes
    "C/C=C/C",
    "C/C=C\\C",
    "C/C=C(/C)CC",
    # charge / isotope / salt forms
    "[NH4+]",
    "CC(=O)[O-]",
    "C[N+](C)(C)C",
    "C[N+](C)(C)CC(=O)[O-]",
    "[13CH4]",
    "[2H]O[2H]",
    "[13C@@H](N)O",
    "[Na+].[O-]C(=O)C",
    "Cl[Pt](Cl)(N)N",
    "[Fe+2].[Cl-].[Cl-]",
    # drug-like scaffolds / functional groups
    "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
    "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
    "CC(C)Cc1ccc(cc1)[C@@H](C)C(=O)O",
    "COc1ccc2[nH]cc(CCNC(C)=O)c2c1",
    "CC(=O)Oc1ccccc1C(=O)O",
    "O=C(O)c1ccccc1OC(C)=O",
    "CC(=O)N1CCN(CC1)c1ccccc1",
    "C1CN(CCN1)C(=O)c1ccccc1",
    "CN(C)CCCN1c2ccccc2Sc2ccccc21",
    "CN1CCC[C@H]1c1cccnc1",
    "CCn1cc(C(=O)O)c(=O)c2ccccc21",
    "CC1=C(C(=O)N(N1)c1ccccc1)C",
    "O=C(O)CCc1c[nH]c2ccccc12",
    "O=S(=O)(N)c1ccccc1",
    "CC1=CC=C(C=C1)S(=O)(=O)N",
    "FC(F)(F)C(=O)Nc1ccccc1",
    "CCOC(=O)C1=CC=CN=C1",
    "CC1=C(CCO)SC(=N1)N",
    "CN(C)C(=N)NC(=N)N",
    "OCC(O)C(O)C(O)C(O)C=O",
    "C1=CC=C(C=C1)C=O",
    # polycycles / macrocycle
    "C1CC2CCC1C2",
    "C12C3C4C1C5C2C3C45",
    "C1CCC2(CC1)CCCC2",
    "C1CCCCCCCCCCCCCCCCC1",
)


def _track_b_train_path() -> Path:
    """Locate the frozen Track B training split (never val/test)."""

    return Path(__file__).resolve().parents[2] / "autoresearch" / "splits" / "track_b_train.jsonl"


def _load_track_b_train_corpus() -> List[str]:
    """Load canonical SMILES from ``track_b_train.jsonl`` (train only).

    Missing or unreadable files are treated as empty so tokenizers always
    construct deterministically without touching validation/test data.
    """

    path = _track_b_train_path()
    if not path.exists():
        return []
    smiles: List[str] = []
    try:
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                text = line.strip()
                if not text:
                    continue
                record = json.loads(text)
                candidate = record.get("canonical_smiles") or record.get("smiles")
                if candidate:
                    smiles.append(candidate)
    except (OSError, ValueError):
        return []
    return smiles


def _default_bpe_corpus() -> List[str]:
    """Built-in diverse corpus merged with the zero-leakage Track B train split."""

    seen: set = set()
    corpus: List[str] = []
    for smiles in list(_DEFAULT_BPE_CORPUS) + _load_track_b_train_corpus():
        if smiles and smiles not in seen:
            seen.add(smiles)
            corpus.append(smiles)
    return corpus


class _OrderedSmilesTokenizer(BaseMolWarpTokenizer):
    """Canonicalize, compute a heavy-atom order, renumber and render SMILES."""

    def _atom_order(self, mol, adj: Sequence[set], canonical_smi: str) -> List[int]:
        return list(range(mol.GetNumAtoms()))

    def _ordered_smiles(self, mol_or_smiles: MolLike) -> str:
        from rdkit import Chem

        mol = canonical_mol(mol_or_smiles)
        smi = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        adj = _adjacency(mol)
        order = [int(i) for i in self._atom_order(mol, adj, smi)]
        if sorted(order) != list(range(mol.GetNumAtoms())):
            raise RuntimeError("atom ordering must be a permutation")
        renumbered = Chem.RenumberAtoms(mol, order)
        return Chem.MolToSmiles(renumbered, canonical=False, isomericSmiles=True)


class CanonicalSmilesTokenizer(_OrderedSmilesTokenizer):
    """RDKit canonical isomeric SMILES (canonical DFS traversal)."""

    def _ordered_smiles(self, mol_or_smiles: MolLike) -> str:
        return canonical_smiles(mol_or_smiles, canonical=True)


class RcmSmilesTokenizer(_OrderedSmilesTokenizer):
    """Reverse Cuthill-McKee low-bandwidth atom ordering."""

    def _atom_order(self, mol, adj, canonical_smi):
        return rcm_order(adj)


class SpectralSmilesTokenizer(_OrderedSmilesTokenizer):
    """Fiedler-vector (spectral) ordering with deterministic sign."""

    def _atom_order(self, mol, adj, canonical_smi):
        return spectral_order(adj)


class BfsSmilesTokenizer(_OrderedSmilesTokenizer):
    """Breadth-first traversal ordering from a deterministic peripheral root."""

    def _atom_order(self, mol, adj, canonical_smi):
        return bfs_order(adj)


class AdversarialSmilesTokenizer(_OrderedSmilesTokenizer):
    """High-span / max-bandwidth control arm (stretched BFS ordering)."""

    def _atom_order(self, mol, adj, canonical_smi):
        return adversarial_order(adj)


class RandomizedSmilesTokenizer(_OrderedSmilesTokenizer):
    """Seeded k-fold randomized SMILES ordering (deterministic per seed/fold)."""

    def __init__(self, seed: int = 0, k_folds: int = 5, fold: int = 0) -> None:
        super().__init__()
        self.seed = int(seed)
        self.k_folds = int(k_folds)
        self.fold = int(fold)

    def _atom_order(self, mol, adj, canonical_smi):
        return random_order(canonical_smi, mol.GetNumAtoms(), self.seed, self.fold)

    def encode(self, mol_or_smiles: MolLike, fold: Optional[int] = None) -> List[str]:
        from rdkit import Chem

        fold_idx = self.fold if fold is None else int(fold)
        mol = canonical_mol(mol_or_smiles)
        smi = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        order = random_order(smi, mol.GetNumAtoms(), self.seed, fold_idx)
        renumbered = Chem.RenumberAtoms(mol, [int(i) for i in order])
        out_smi = Chem.MolToSmiles(renumbered, canonical=False, isomericSmiles=True)
        return self._finalize_tokens(self._lex(out_smi))


_SMIRK_DELIMITERS = frozenset({"(", ")", "."})
_APE_SYNTAX_CHARS = frozenset("()[]=#$-+/\\@.%0123456789:")


def _has_atom_content(token: str) -> bool:
    """True when a token carries at least one element/aromatic glyph."""

    return any(ch.isalpha() for ch in token)


class _BPETokenizer(BaseMolWarpTokenizer):
    """Deterministic glyph-initialized BPE over SMILES.

    The base trainer implements standard frequency-ranked pair merges.  Where
    Spe/Ape/Smirk diverge is in the ``_merge_allowed``/``_merge_score`` hooks,
    which encode the chemically meaningful constraints of each baseline while
    keeping training fully deterministic.
    """

    def __init__(
        self,
        vocab_limit: int = 2048,
        corpus: Optional[Sequence[str]] = None,
        unk_tracking: bool = False,
        name: str = "bpe",
    ) -> None:
        super().__init__()
        self.name = name
        self.vocab_limit = int(vocab_limit)
        self._closed = bool(unk_tracking)
        if self._closed:
            self._add_token(self.unk_token)
        training = list(corpus) if corpus is not None else _default_bpe_corpus()
        self._merges = self._train_bpe(training)

    @staticmethod
    def _merge_pair(seq: Sequence[str], pair: Tuple[str, str], new_token: str) -> List[str]:
        out: List[str] = []
        i = 0
        while i < len(seq):
            if i < len(seq) - 1 and seq[i] == pair[0] and seq[i + 1] == pair[1]:
                out.append(new_token)
                i += 2
            else:
                out.append(seq[i])
                i += 1
        return out

    def _merge_allowed(self, pair: Tuple[str, str], new_token: str) -> bool:
        """Whether a candidate glyph pair may become a BPE merge."""

        return True

    def _merge_score(self, pair: Tuple[str, str], new_token: str, count: int) -> float:
        """Ranking score for an allowed merge; higher wins."""

        return float(count)

    def _train_bpe(self, corpus: Sequence[str]) -> Dict[Tuple[str, str], int]:
        limit = max(self.vocab_limit, len(self._tokens))
        sequences = [self._glyph_lex(smiles) for smiles in corpus if smiles]
        merges: Dict[Tuple[str, str], int] = {}
        for _ in range(max(limit * 4, 64)):
            if len(self._tokens) >= limit or not sequences:
                break
            counts: Dict[Tuple[str, str], int] = {}
            for seq in sequences:
                for a, b in zip(seq, seq[1:]):
                    counts[(a, b)] = counts.get((a, b), 0) + 1
            if not counts:
                break
            eligible: List[Tuple[Tuple[str, str], int]] = []
            for pair, count in counts.items():
                if count < 2:
                    continue
                if not self._merge_allowed(pair, pair[0] + pair[1]):
                    continue
                eligible.append((pair, count))
            if not eligible:
                break
            eligible.sort(
                key=lambda pc: (
                    -self._merge_score(pc[0], pc[0][0] + pc[0][1], pc[1]),
                    pc[0],
                )
            )
            pair = eligible[0][0]
            new_token = pair[0] + pair[1]
            merges[pair] = len(merges)
            self._add_token(new_token)
            sequences = [self._merge_pair(seq, pair, new_token) for seq in sequences]
        return merges

    def _apply_bpe(self, glyphs: Sequence[str]) -> List[str]:
        tokens = list(glyphs)
        while True:
            best_pos = -1
            best_rank: Optional[int] = None
            for i in range(len(tokens) - 1):
                rank = self._merges.get((tokens[i], tokens[i + 1]))
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_pos = i
            if best_pos < 0:
                break
            merged = tokens[best_pos] + tokens[best_pos + 1]
            tokens[best_pos:best_pos + 2] = [merged]
        return tokens

    def _lex(self, smiles: str) -> List[str]:
        return self._apply_bpe(self._glyph_lex(smiles))


class SmirkGpeTokenizer(_BPETokenizer):
    """OpenSMILES grammar-constrained GPE with a <=2048 token vocabulary.

    Never merges across branch/component delimiters ``(``, ``)`` or ``.`` and
    keeps the open vocabulary so arbitrary OpenSMILES glyphs never emit ``[UNK]``.
    """

    def __init__(self, vocab_limit: int = 2048) -> None:
        super().__init__(vocab_limit=vocab_limit, unk_tracking=False, name="smirk_gpe")

    def _merge_allowed(self, pair: Tuple[str, str], new_token: str) -> bool:
        return pair[0] not in _SMIRK_DELIMITERS and pair[1] not in _SMIRK_DELIMITERS


class SpeTokenizer(_BPETokenizer):
    """SMILES Pair Encoding: standard frequency merges across SMILES glyphs."""

    def __init__(self, vocab_limit: int = 2048) -> None:
        super().__init__(vocab_limit=vocab_limit, unk_tracking=True, name="spe")


class ApeTokenizer(_BPETokenizer):
    """Atom-Pair Encoding prioritizing chemically meaningful merges.

    Pure syntax-only pairs (``((``, ``))``, bare ring/charge digits, ...) are
    refused; atom, bracket-atom and functional-group merges are prioritized.
    """

    def __init__(self, vocab_limit: int = 2048) -> None:
        super().__init__(vocab_limit=vocab_limit, unk_tracking=True, name="ape")

    def _merge_allowed(self, pair: Tuple[str, str], new_token: str) -> bool:
        return _has_atom_content(new_token)

    def _merge_score(self, pair: Tuple[str, str], new_token: str, count: int) -> float:
        score = float(count)
        # Bracket atoms / multi-character elements are the most chemically
        # informative units, so let them outrank equally frequent syntax merges.
        if "[" in new_token:
            score *= 3.0
        atom_letters = sum(1 for ch in new_token if ch.isalpha())
        score *= 1.0 + 0.25 * atom_letters
        if pair[0] in ("Cl", "Br") or pair[1] in ("Cl", "Br"):
            score *= 1.5
        return score


class AtomInSmilesTokenizer(BaseMolWarpTokenizer):
    """Bijective 1-to-1 atom-in-SMILES tokenizer (bracket atoms kept whole)."""

    def _lex(self, smiles: str) -> List[str]:
        tokens: List[str] = []
        i = 0
        n = len(smiles)
        while i < n:
            ch = smiles[i]
            if ch == "[":
                close = smiles.find("]", i + 1)
                if close == -1:
                    tokens.append(ch)
                    i += 1
                    continue
                tokens.append(smiles[i:close + 1])
                i = close + 1
                continue
            two = smiles[i:i + 2]
            if two in ("Cl", "Br"):
                tokens.append(two)
                i += 2
                continue
            tokens.append(ch)
            i += 1
        return tokens


class SelfiesTokenizer(BaseMolWarpTokenizer):
    """SELFIES codec tokenizer with a lossless SMILES fallback for edge cases."""

    _SELFIES_TOKEN_RE = re.compile(r"\[[^\]]+\]|.", re.DOTALL)
    _FALLBACK_MARKER = "<smiles>"

    @staticmethod
    def _selfies_module():
        try:
            import selfies as selfies_module
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "SelfiesTokenizer requires the `selfies` package."
            ) from exc
        return selfies_module

    def _selfies_tokens(self, smiles: str) -> List[str]:
        selfies_module = self._selfies_module()
        encoded = selfies_module.encoder(smiles)
        return self._SELFIES_TOKEN_RE.findall(encoded)

    def _selfies_roundtrip_ok(self, smiles: str, tokens: Sequence[str]) -> bool:
        from rdkit import Chem

        try:
            decoded = self._selfies_module().decoder("".join(tokens))
        except Exception:
            return False
        src = Chem.MolFromSmiles(smiles)
        dst = Chem.MolFromSmiles(decoded)
        if src is None or dst is None:
            return False
        return Chem.MolToSmiles(src, canonical=True, isomericSmiles=True) == Chem.MolToSmiles(
            dst, canonical=True, isomericSmiles=True
        )

    def encode(self, mol_or_smiles: MolLike) -> List[str]:
        smiles = canonical_smiles(mol_or_smiles, canonical=True)
        try:
            tokens = self._selfies_tokens(smiles)
            if self._selfies_roundtrip_ok(smiles, tokens):
                return self._finalize_tokens(tokens)
        except Exception:
            pass
        fallback = [self._FALLBACK_MARKER] + self._glyph_lex(smiles)
        return self._finalize_tokens(fallback)

    def decode(self, tokens) -> str:
        token_list = list(tokens)
        if token_list and token_list[0] == self._FALLBACK_MARKER:
            return "".join(token_list[1:])
        selfies_module = self._selfies_module()
        return selfies_module.decoder("".join(token_list))


_RING_LABEL_RE = re.compile(r"\[[^\]]+\]|%\((\d+)\)|%(\d{2})|(\d)")
_DUMMY_ATTACH_RE = re.compile(r"\[(\d+)\*\]")
_DIGIT_BRANCH_RE = re.compile(r"(?<!%)\((%\(\d+\)|\d+)\)")


def _branch_numbers(smiles: str) -> List[int]:
    """Return every ring-closure label used inside a SMILES string."""

    labels: List[int] = []
    for match in _RING_LABEL_RE.finditer(smiles):
        extended, double, single = match.groups()
        if extended is not None:
            labels.append(int(extended))
        elif double is not None:
            labels.append(int(double))
        elif single is not None:
            labels.append(int(single))
    return labels


def _format_ring_closure(number: int) -> str:
    """Format a fresh ring-closure label (unused digit / ``%NN`` / ``%(NNN)``)."""

    if number < 10:
        return str(number)
    if number < 100:
        return f"%{number}"
    return f"%({number})"


class SafeTokenizer(BaseMolWarpTokenizer):
    """Fragment-aware SAFE-style tokenizer (dot-separated, fully bijective).

    Acyclic non-ring heavy-heavy single bonds are cleaved and the resulting
    fragments are re-joined with ``.``.  Fresh ring-closure indices (reusing
    unused single digits first, then ``%10``+) mark the attachment atoms so the
    emitted string still parses back to the original connected molecule.  The
    fragmented form is only accepted after an exact canonical isomeric SMILES
    *and* InChIKey round-trip; otherwise the canonical SMILES is used.
    """

    def _fragmented_smiles(self, mol, canonical_smi: str) -> Optional[str]:
        from rdkit import Chem
        from rdkit.Chem import inchi

        cut_bonds: List[int] = []
        for bond in mol.GetBonds():
            if bond.IsInRing():
                continue
            if bond.GetBondType() != Chem.BondType.SINGLE:
                continue
            begin = bond.GetBeginAtom()
            end = bond.GetEndAtom()
            if begin.GetAtomicNum() <= 1 or end.GetAtomicNum() <= 1:
                continue
            if begin.GetDegree() < 2 or end.GetDegree() < 2:
                continue
            cut_bonds.append(bond.GetIdx())
        if not cut_bonds:
            return None

        try:
            fragmented = Chem.FragmentOnBonds(
                mol,
                cut_bonds,
                dummyLabels=[(i + 1, i + 1) for i in range(len(cut_bonds))],
            )
            fragments = Chem.GetMolFrags(fragmented, asMols=True, sanitizeFrags=True)
        except Exception:
            return None
        if len(fragments) < 2:
            return None

        rendered: List[str] = []
        for fragment in fragments:
            non_dummy = [atom.GetIdx() for atom in fragment.GetAtoms() if atom.GetAtomicNum() != 0]
            root = non_dummy[0] if non_dummy else -1
            rendered.append(
                Chem.MolToSmiles(
                    fragment,
                    isomericSmiles=True,
                    canonical=True,
                    rootedAtAtom=root,
                )
            )

        used: set = set()
        for text in rendered:
            used.update(_branch_numbers(text))
        attachment_labels = sorted(
            {int(label) for text in rendered for label in _DUMMY_ATTACH_RE.findall(text)}
        )
        if not attachment_labels:
            return None

        assignment: Dict[int, str] = {}
        next_label = 1
        for label in attachment_labels:
            while next_label in used:
                next_label += 1
            assignment[label] = _format_ring_closure(next_label)
            used.add(next_label)
            next_label += 1

        parts: List[str] = []
        for text in rendered:
            for label, replacement in assignment.items():
                text = text.replace(f"[{label}*]", replacement)
            text = _DIGIT_BRANCH_RE.sub(r"\1", text)
            parts.append(text)
        candidate = ".".join(parts)
        if "." not in candidate or candidate == canonical_smi:
            return None

        from rdkit import rdBase

        try:
            with rdBase.BlockLogs():
                decoded = Chem.MolFromSmiles(candidate)
                if decoded is None:
                    return None
                original_canonical = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
                decoded_canonical = Chem.MolToSmiles(decoded, canonical=True, isomericSmiles=True)
                if decoded_canonical != original_canonical:
                    return None
                if inchi.MolToInchiKey(decoded) != inchi.MolToInchiKey(mol):
                    return None
        except Exception:
            return None
        return candidate

    def _ordered_smiles(self, mol_or_smiles: MolLike) -> str:
        from rdkit import Chem

        mol = canonical_mol(mol_or_smiles)
        canonical_smi = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        fragmented = self._fragmented_smiles(mol, canonical_smi)
        return fragmented if fragmented is not None else canonical_smi

    def _lex(self, smiles: str) -> List[str]:
        tokens: List[str] = []
        fragments = smiles.split(".")
        for idx, fragment in enumerate(fragments):
            if idx > 0:
                tokens.append(".")
            tokens.extend(self._glyph_lex(fragment))
        return tokens


FIXED_VOCAB_BASELINES: Dict[str, type] = {
    "canonical": CanonicalSmilesTokenizer,
    "canonical_smiles": CanonicalSmilesTokenizer,
    "rcm": RcmSmilesTokenizer,
    "spectral": SpectralSmilesTokenizer,
    "bfs": BfsSmilesTokenizer,
    "randomized": RandomizedSmilesTokenizer,
    "adversarial": AdversarialSmilesTokenizer,
}

EXTERNAL_BASELINES: Dict[str, type] = {
    "smirk_gpe": SmirkGpeTokenizer,
    "smirk-gpe": SmirkGpeTokenizer,
    "smirk": SmirkGpeTokenizer,
    "spe": SpeTokenizer,
    "ape": ApeTokenizer,
    "atom_in_smiles": AtomInSmilesTokenizer,
    "atom-in-smiles": AtomInSmilesTokenizer,
    "selfies": SelfiesTokenizer,
    "safe": SafeTokenizer,
}

_TOKENIZER_REGISTRY: Dict[str, type] = {**FIXED_VOCAB_BASELINES, **EXTERNAL_BASELINES}
_TOKENIZER_REGISTRY.update(
    {
        "canonicalsmiles": CanonicalSmilesTokenizer,
        "rcmsmiles": RcmSmilesTokenizer,
        "spectralsmiles": SpectralSmilesTokenizer,
        "bfssmiles": BfsSmilesTokenizer,
        "randomizedsmiles": RandomizedSmilesTokenizer,
        "adversarialsmiles": AdversarialSmilesTokenizer,
        "smirkgpe": SmirkGpeTokenizer,
        "spetokenizer": SpeTokenizer,
        "apetokenizer": ApeTokenizer,
        "atomin_smiles": AtomInSmilesTokenizer,
        "selfiestokenizer": SelfiesTokenizer,
        "safetokenizer": SafeTokenizer,
        # Promoted Stage 4 production tokenizer (kept out of the baseline
        # FIXED_VOCAB_BASELINES/EXTERNAL_BASELINES lists so those stay intact).
        "molwarp": MolWarpTokenizer,
        "molwarptokenizer": MolWarpTokenizer,
    }
)


def get_tokenizer(name: str) -> BaseMolWarpTokenizer:
    """Instantiate a baseline tokenizer by case-insensitive name or class name."""

    if not isinstance(name, str):
        raise TypeError("name must be a string")
    key = name.strip().lower()
    normalized = re.sub(r"[\s\-]+", "_", key)
    tokenizer_cls = (
        _TOKENIZER_REGISTRY.get(key)
        or _TOKENIZER_REGISTRY.get(normalized)
        or _TOKENIZER_REGISTRY.get(key.replace(" ", ""))
        or _TOKENIZER_REGISTRY.get(key.replace("_", "").replace("-", ""))
    )
    if tokenizer_cls is None:
        for cls in _TOKENIZER_REGISTRY.values():
            if cls.__name__.lower() == key.replace("_", "").replace("-", ""):
                tokenizer_cls = cls
                break
    if tokenizer_cls is None:
        available = ", ".join(
            sorted(set(FIXED_VOCAB_BASELINES) | set(EXTERNAL_BASELINES) | {"molwarp"})
        )
        raise KeyError(f"Unknown tokenizer {name!r}. Available: {available}")
    return tokenizer_cls()
