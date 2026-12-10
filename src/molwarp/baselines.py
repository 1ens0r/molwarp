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

import re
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
    "CCO",
    "CC(=O)O",
    "c1ccccc1",
    "CC(C)C",
    "CCN(CC)CC",
    "O=C(O)c1ccccc1O",
    "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
    "CC(C)Cc1ccc(cc1)[C@@H](C)C(=O)O",
    "COc1ccc2[nH]cc(CCNC(C)=O)c2c1",
    "C1CCCCC1",
    "C1CC2CCC1CC2",
    "C[C@H](N)C(=O)O",
    "C/C=C/C",
    "C/C=C\\C",
    "ClCCl",
    "Brc1ccccc1",
    "[NH4+]",
    "CC(=O)[O-]",
    "[13CH4]",
    "N[C@@H](Cc1ccccc1)C(=O)O",
    "O=C(N)c1ccccc1",
    "CCOC(=O)C",
    "c1ccncc1",
    "c1cc[nH]c1",
    "O=S(=O)(N)c1ccccc1",
    "CC#N",
    "C1=CC2=CC=CC=C2C=C1",
    "FC(F)(F)c1ccccc1",
    "C1COCCO1",
    "CC(=O)Nc1ccc(O)cc1",
    "C[N+](C)(C)C",
)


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


class _BPETokenizer(BaseMolWarpTokenizer):
    """Deterministic glyph-initialized BPE over SMILES."""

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
        training = list(corpus) if corpus is not None else list(_DEFAULT_BPE_CORPUS)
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

    def _train_bpe(self, corpus: Sequence[str]) -> Dict[Tuple[str, str], int]:
        limit = max(self.vocab_limit, len(self._tokens))
        sequences = [self._glyph_lex(smiles) for smiles in corpus]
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
            pair = min(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0]
            if counts[pair] < 2:
                break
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
    """Open-vocabulary Smirk-GPE style BPE with a <=2048 token vocabulary."""

    def __init__(self, vocab_limit: int = 2048) -> None:
        super().__init__(vocab_limit=vocab_limit, unk_tracking=False, name="smirk_gpe")


class SpeTokenizer(_BPETokenizer):
    """SMILES Pair Encoding baseline with explicit ``[UNK]`` rate reporting."""

    def __init__(self, vocab_limit: int = 2048) -> None:
        super().__init__(vocab_limit=vocab_limit, unk_tracking=True, name="spe")


class ApeTokenizer(_BPETokenizer):
    """Atom-Pair-Encoding baseline with explicit ``[UNK]`` rate reporting."""

    def __init__(self, vocab_limit: int = 2048) -> None:
        super().__init__(vocab_limit=vocab_limit, unk_tracking=True, name="ape")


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


class SafeTokenizer(BaseMolWarpTokenizer):
    """Fragment-aware SAFE-style tokenizer (dot-separated, fully bijective)."""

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
