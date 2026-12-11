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

import heapq
import inspect
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from .opensmiles import (
    BASE_GLYPH_SET,
    BASE_GLYPHS,
    BaseMolWarpTokenizer,
    MolLike,
    _adjacency,
    _lex_glyphs,
    adversarial_order,
    bfs_order,
    canonical_mol,
    canonical_smiles,
    random_order,
    rcm_order,
    spectral_order,
)
from .tokenizer import (
    _BRACKET_TOKENS as _MOLWARP_BRACKET_TOKENS,
    MolWarpTokenizer,
    _adjacency as _tokenizer_adjacency,
    _atom_positions as _tokenizer_atom_positions,
    _bond_arrays as _tokenizer_bond_arrays,
    _canonical_mol as _tokenizer_canonical_mol,
    _dfs as _tokenizer_dfs,
    _fps_roots as _tokenizer_fps_roots,
    _proxy_w as _tokenizer_proxy_w,
    _render as _tokenizer_render,
)
from .tokenizer_v2 import MolWarpV2GlyphTokenizer, MolWarpV2Tokenizer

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


# ---------------------------------------------------------------------------
# Train-only (zero-leakage) MolWarp fragment mining.
# ---------------------------------------------------------------------------
# Atom counter identical to ``molwarp.tokenizer._ATOM_RE`` so the
# ``<= 2 heavy atoms / token`` contract is measured the same way as the frozen
# production tokenizer.  Kept local so this module never mutates tokenizer.py.
_FRAGMENT_ATOM_RE = re.compile(r"\[[^\]]*\]|Br|Cl|se|as|te|[BCNOPSFIbcnops]")
_TRAIN_FITTED_VOCAB_LIMIT = 512


def _fragment_atom_count(token: str) -> int:
    """Heavy-atom count of a candidate fragment (matches tokenizer._atom_count)."""

    return len(_FRAGMENT_ATOM_RE.findall(token))


def fit_zero_leakage_molwarp_fragments(
    train_smiles: Sequence[str], max_vocab: int = 512
) -> Tuple[str, ...]:
    """Mine ``<= 2`` heavy-atom OpenSMILES fragments from ``train_smiles`` only.

    Every returned token is a contiguous glyph span taken from a *training*
    molecule string, constrained to at most two heavy atoms and two or more
    glyphs, so each fragment is a literal substring of at least one supplied
    training SMILES.  The function never reads
    ``autoresearch/splits/track_b_train.jsonl`` or interacts with
    ``_DEFAULT_BPE_CORPUS``; the caller's corpus is the sole source of truth.
    Contiguous glyph spans are always safe to use as closed-vocabulary tokens:
    the dynamic-programming lexer can still fall back to the universal base
    glyphs for every character, so no ``[UNK]`` can ever be emitted.

    Returns a deterministically ordered tuple of at most ``max_vocab``
    fragments (most frequent first, then longest, then lexicographic).
    """

    if max_vocab <= 0:
        return ()

    training = [str(smiles) for smiles in train_smiles if smiles]
    counts: Dict[str, int] = {}
    for smiles in training:
        glyphs = _lex_glyphs(smiles)
        n_glyphs = len(glyphs)
        for start in range(n_glyphs):
            for stop in range(start + 2, n_glyphs + 1):
                span = "".join(glyphs[start:stop])
                atoms = _fragment_atom_count(span)
                if atoms > 2:
                    break
                if atoms == 0 or span in BASE_GLYPH_SET:
                    continue
                if span in _MOLWARP_BRACKET_TOKENS:
                    continue
                counts[span] = counts.get(span, 0) + 1

    ranked = sorted(
        counts.items(),
        key=lambda item: (-item[1], -len(item[0]), item[0]),
    )
    return tuple(token for token, _count in ranked[: int(max_vocab)])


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


class _BpeNode:
    """Doubly linked-list node used by the fast incremental BPE trainer."""

    __slots__ = ("token", "prev", "next")

    def __init__(self, token: str, prev: Optional["_BpeNode"] = None) -> None:
        self.token = token
        self.prev = prev
        self.next: Optional["_BpeNode"] = None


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
        """Frequent-pair BPE with an inverted index and incremental pair counts.

        The merge *sequence* is bit-for-bit identical to a naive rescan-all
        implementation: pairs are ranked by ``(_merge_score, lexicographic
        pair)`` with the same ``count >= 2`` / ``_merge_allowed`` gates.  Instead
        of recomputing every adjacent pair on every iteration, this maintains

        * ``pair_counts``: exact global multiplicity (including overlapping
          adjacent pairs, matching ``zip(seq, seq[1:])``),
        * ``pair_to_seqs``: an inverted index (pair -> sequence ids), and
        * a lazy max-heap of ``(-score, pair, count)`` candidates.

        Each merge therefore only touches the sequences that actually contain
        the winning pair; local doubly-linked-list splicing yields the exact
        incremental count delta (including the overlap bookkeeping a naive full
        rescan would produce).
        """

        limit = max(self.vocab_limit, len(self._tokens))
        glyph_sequences = [self._glyph_lex(smiles) for smiles in corpus if smiles]
        n_sequences = len(glyph_sequences)
        merges: Dict[Tuple[str, str], int] = {}
        if not n_sequences:
            return merges

        heads: List[Optional[_BpeNode]] = [None] * n_sequences
        pair_counts: Dict[Tuple[str, str], int] = {}
        pair_to_seqs: Dict[Tuple[str, str], set] = {}

        for seq_idx, glyphs in enumerate(glyph_sequences):
            head: Optional[_BpeNode] = None
            prev: Optional[_BpeNode] = None
            for token in glyphs:
                node = _BpeNode(token, prev)
                if prev is not None:
                    prev.next = node
                else:
                    head = node
                prev = node
            heads[seq_idx] = head
            node = head
            while node is not None and node.next is not None:
                pair = (node.token, node.next.token)
                pair_counts[pair] = pair_counts.get(pair, 0) + 1
                bucket = pair_to_seqs.get(pair)
                if bucket is None:
                    pair_to_seqs[pair] = {seq_idx}
                else:
                    bucket.add(seq_idx)
                node = node.next

        def _score(pair: Tuple[str, str], count: int) -> float:
            return -self._merge_score(pair, pair[0] + pair[1], count)

        heap: List[Tuple[float, Tuple[str, str], int]] = []
        for pair, count in pair_counts.items():
            if count >= 2:
                heapq.heappush(heap, (_score(pair, count), pair, count))

        def _bump(delta: Dict[Tuple[str, str], int], key: Tuple[str, str], amount: int) -> None:
            delta[key] = delta.get(key, 0) + amount

        for _ in range(max(limit * 4, 64)):
            if len(self._tokens) >= limit:
                break

            chosen: Optional[Tuple[Tuple[str, str], int]] = None
            while heap:
                _neg_score, pair, count = heapq.heappop(heap)
                current = pair_counts.get(pair)
                if current is None or current != count or current < 2:
                    continue
                if not self._merge_allowed(pair, pair[0] + pair[1]):
                    continue
                chosen = (pair, current)
                break
            if chosen is None:
                break

            pair, _count = chosen
            left, right = pair
            new_token = pair[0] + pair[1]
            merges[pair] = len(merges)
            self._add_token(new_token)

            global_delta: Dict[Tuple[str, str], int] = {}
            for seq_idx in list(pair_to_seqs.get(pair, ())):
                head = heads[seq_idx]
                local_delta: Dict[Tuple[str, str], int] = {}
                found = False
                node = head
                while node is not None and node.next is not None:
                    if node.token == left and node.next.token == right:
                        found = True
                        nxt = node.next
                        before = node.prev
                        after = nxt.next
                        if before is not None:
                            _bump(local_delta, (before.token, node.token), -1)
                        _bump(local_delta, (node.token, nxt.token), -1)
                        if after is not None:
                            _bump(local_delta, (nxt.token, after.token), -1)
                        merged = _BpeNode(new_token, before)
                        merged.next = after
                        if before is not None:
                            before.next = merged
                        else:
                            heads[seq_idx] = merged
                            head = merged
                        if after is not None:
                            after.prev = merged
                        if before is not None:
                            _bump(local_delta, (before.token, new_token), 1)
                        if after is not None:
                            _bump(local_delta, (new_token, after.token), 1)
                        node = after
                    else:
                        node = node.next
                if not found:
                    bucket = pair_to_seqs.get(pair)
                    if bucket is not None:
                        bucket.discard(seq_idx)
                        if not bucket:
                            del pair_to_seqs[pair]
                for changed_pair, amount in local_delta.items():
                    if amount == 0:
                        continue
                    global_delta[changed_pair] = (
                        global_delta.get(changed_pair, 0) + amount
                    )
                    if amount > 0:
                        bucket = pair_to_seqs.get(changed_pair)
                        if bucket is None:
                            pair_to_seqs[changed_pair] = {seq_idx}
                        else:
                            bucket.add(seq_idx)

            for changed_pair, amount in global_delta.items():
                if amount == 0:
                    continue
                updated = pair_counts.get(changed_pair, 0) + amount
                if updated > 0:
                    pair_counts[changed_pair] = updated
                    if updated >= 2:
                        heapq.heappush(
                            heap, (_score(changed_pair, updated), changed_pair, updated)
                        )
                else:
                    pair_counts.pop(changed_pair, None)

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

    def __init__(
        self,
        vocab_limit: int = 2048,
        corpus: Optional[Sequence[str]] = None,
    ) -> None:
        super().__init__(
            vocab_limit=vocab_limit,
            corpus=corpus,
            unk_tracking=False,
            name="smirk_gpe",
        )

    def _merge_allowed(self, pair: Tuple[str, str], new_token: str) -> bool:
        return pair[0] not in _SMIRK_DELIMITERS and pair[1] not in _SMIRK_DELIMITERS


class SpeTokenizer(_BPETokenizer):
    """SMILES Pair Encoding: standard frequency merges across SMILES glyphs."""

    def __init__(
        self,
        vocab_limit: int = 2048,
        corpus: Optional[Sequence[str]] = None,
    ) -> None:
        super().__init__(
            vocab_limit=vocab_limit,
            corpus=corpus,
            unk_tracking=True,
            name="spe",
        )


class ApeTokenizer(_BPETokenizer):
    """Atom-Pair Encoding prioritizing chemically meaningful merges.

    Pure syntax-only pairs (``((``, ``))``, bare ring/charge digits, ...) are
    refused; atom, bracket-atom and functional-group merges are prioritized.
    """

    def __init__(
        self,
        vocab_limit: int = 2048,
        corpus: Optional[Sequence[str]] = None,
    ) -> None:
        super().__init__(
            vocab_limit=vocab_limit,
            corpus=corpus,
            unk_tracking=True,
            name="ape",
        )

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


class TrainFittedMolWarpTokenizer(BaseMolWarpTokenizer):
    """Closed ``<= 512`` MolWarp-style tokenizer fitted *only* on train SMILES.

    This is the zero-leakage counterfactual to the frozen production
    :class:`MolWarpTokenizer`: identical universal base glyphs, bracket atoms
    and W*-proxy multi-root ordering search, but the one/two-heavy-atom mixed
    fragment vocabulary is re-mined strictly from the caller's ``train_smiles``
    (:func:`fit_zero_leakage_molwarp_fragments`) instead of the frozen
    ``_MIXED_FRAGMENTS`` tuple.  It never reads
    ``autoresearch/splits/track_b_train.jsonl`` or ``_DEFAULT_BPE_CORPUS`` and
    does not mutate ``src/molwarp/tokenizer.py``.

    Guarantees: closed vocabulary ``<= 512`` tokens, every token spans at most
    two heavy atoms, 0% ``[UNK]`` on valid OpenSMILES and exact bijection
    (``"".join``) so canonical isomeric SMILES / InChIKey survive.
    """

    _FPS_ROOTS = 3

    def __init__(
        self,
        train_smiles: Sequence[str],
        vocab_limit: int = _TRAIN_FITTED_VOCAB_LIMIT,
        name: str = "molwarp_train_fitted",
        max_vocab: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.name = name
        if max_vocab is not None:
            vocab_limit = int(max_vocab)
        self.vocab_limit = max(
            len(BASE_GLYPHS) + 1,
            min(int(vocab_limit), _TRAIN_FITTED_VOCAB_LIMIT),
        )
        self.train_smiles = tuple(str(s) for s in train_smiles if s)
        fragments = fit_zero_leakage_molwarp_fragments(
            self.train_smiles, max_vocab=self.vocab_limit
        )

        seeded: List[str] = list(BASE_GLYPHS)
        seeded.append(self.unk_token)
        seeded.extend(_MOLWARP_BRACKET_TOKENS)
        seeded.extend(fragments)
        for token in seeded:
            if len(self._tokens) >= self.vocab_limit:
                break
            if token and _fragment_atom_count(token) <= 2:
                self._add_token(token)
        if self.unk_token not in self._token_to_id:
            self._add_token(self.unk_token)
        self._closed = True

        self._vocab_set = frozenset(self._tokens)
        self._lengths = tuple(sorted({len(t) for t in self._tokens}, reverse=True))
        self._base_lengths = tuple(
            sorted({len(t) for t in BASE_GLYPHS}, reverse=True)
        )

    def _lex(self, text: str) -> List[str]:
        """Minimum-token DP lexer over this instance's mined vocabulary."""

        n = len(text)
        inf = n + 1
        dp = [inf] * (n + 1)
        choice: List[str] = [""] * (n + 1)
        dp[n] = 0
        for i in range(n - 1, -1, -1):
            best = inf
            best_tok = ""
            for length in self._lengths:
                if i + length <= n and text[i:i + length] in self._vocab_set:
                    cost = 1 + dp[i + length]
                    if cost < best:
                        best = cost
                        best_tok = text[i:i + length]
            if best_tok == "":
                for length in self._base_lengths:
                    if i + length <= n and text[i:i + length] in BASE_GLYPH_SET:
                        best = 1 + dp[i + length]
                        best_tok = text[i:i + length]
                        break
            if best_tok == "":
                best = 1 + dp[i + 1]
                best_tok = text[i]
            dp[i] = best
            choice[i] = best_tok
        tokens: List[str] = []
        i = 0
        while i < n:
            token = choice[i]
            tokens.append(token)
            i += len(token)
        return tokens

    def _best_tokens(self, mol) -> List[str]:
        from rdkit import Chem

        adj = _tokenizer_adjacency(mol)
        orders: List[List[int]] = [
            [int(r) for r in Chem.CanonicalRankAtoms(mol, breakTies=True)]
        ]
        for root in _tokenizer_fps_roots(adj, self._FPS_ROOTS):
            orders.append(_tokenizer_dfs(adj, root))
        best_tokens: List[str] = []
        best_proxy: Optional[float] = None
        seen_orders: set = set()
        seen_smiles: set = set()
        for order in orders:
            order_key = tuple(order)
            if order_key in seen_orders:
                continue
            seen_orders.add(order_key)
            smiles = _tokenizer_render(mol, order)
            if smiles in seen_smiles:
                continue
            seen_smiles.add(smiles)
            arrays = _tokenizer_bond_arrays(Chem.MolFromSmiles(smiles))
            tokens = self._lex(smiles)
            score = _tokenizer_proxy_w(arrays, _tokenizer_atom_positions(smiles, tokens))
            if best_proxy is None or score < best_proxy:
                best_proxy = score
                best_tokens = tokens
        return best_tokens

    def encode(self, mol_or_smiles: MolLike) -> List[str]:
        mol = _tokenizer_canonical_mol(mol_or_smiles)
        return self._finalize_tokens(self._best_tokens(mol))


def build_train_fitted_tokenizer(
    name: str,
    train_smiles: Sequence[str],
    **kwargs,
) -> BaseMolWarpTokenizer:
    """Factory: fit a tokenizer on ``train_smiles`` only (zero leakage).

    ``molwarp``/``molwarp_tokenizer`` return
    :class:`TrainFittedMolWarpTokenizer`; the BPE baselines (``spe``/``ape``/
    ``smirk_gpe``) receive ``corpus=train_smiles``; rule-based tokenizers ignore
    the corpus cleanly.
    """

    if not isinstance(name, str):
        raise TypeError("name must be a string")
    key = re.sub(r"[\s\-]+", "_", name.strip().lower())
    if key in {
        "molwarp",
        "molwarp_tokenizer",
        "molwarptokenizer",
        "molwarp_train_fitted",
        "train_fitted_molwarp",
        "trainfittedmolwarptokenizer",
    }:
        return TrainFittedMolWarpTokenizer(train_smiles, **kwargs)
    return get_tokenizer(name, corpus=train_smiles, **kwargs)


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
        # Act II unified LIFO Ring-Stack + glyph-safe subword tokenizers.
        "molwarp_v2": MolWarpV2Tokenizer,
        "molwarpv2": MolWarpV2Tokenizer,
        "molwarp_v2_glyph": MolWarpV2GlyphTokenizer,
        "molwarpv2glyph": MolWarpV2GlyphTokenizer,
    }
)


def get_tokenizer(name: str, **kwargs) -> BaseMolWarpTokenizer:
    """Instantiate a baseline tokenizer by case-insensitive name or class name.

    Extra keyword arguments (e.g. ``corpus=train_smiles`` for the BPE baselines,
    or ``seed=``/``fold=`` for the randomized linearization) are forwarded only
    to constructors that accept them; parameters a tokenizer does not declare
    are ignored gracefully, so callers can pass a uniform kwargs bag.
    """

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

    if not kwargs:
        return tokenizer_cls()

    call_kwargs = _accepted_init_kwargs(tokenizer_cls, kwargs)
    return tokenizer_cls(**call_kwargs)


def _accepted_init_kwargs(tokenizer_cls: type, kwargs: Dict[str, object]) -> Dict[str, object]:
    """Filter ``kwargs`` to the keyword arguments ``tokenizer_cls.__init__`` takes."""

    try:
        signature = inspect.signature(tokenizer_cls.__init__)
    except (TypeError, ValueError):
        return {}
    parameters = signature.parameters
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values()):
        return dict(kwargs)
    accepted = {
        p.name
        for p in parameters.values()
        if p.name != "self"
        and p.kind
        in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    }
    return {name: value for name, value in kwargs.items() if name in accepted}
