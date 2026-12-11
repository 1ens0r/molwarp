"""Act II unified MolWarpV2 tokenizers: LIFO Ring-Stack + glyph-safe subwords.

This module implements the radical unified redesign promised in
``docs/PRE_RUN_AUDIT.md`` (Act II Phases 3-4).  It is strictly additive: the
frozen Stage 4 production tokenizer in :mod:`molwarp.tokenizer` is untouched.

Two tokenizers live here:

``MolWarpV2GlyphTokenizer``
    A zero-compression, pure causal-isolation **LIFO Ring-Stack glyph**
    tokenizer.  Every ring-closure digit (``0``-``9``, ``%NN``, ``%(NNN)``)
    outside bracket atoms is replaced by a canonical ``<RO>`` opening glyph or
    a depth-indexed ``<RC:k>`` closing glyph, where ``k`` is the 0-indexed
    distance of the matching opening from the top of the LIFO ring stack.  The
    vocabulary is fixed and universal.  Decoding reallocates the smallest
    unused ring label, which is a 100% bijective inverse (same molecule,
    same stereochemistry, charges, isotopes and aromaticity).

``MolWarpV2Tokenizer``
    The unified **LIFO Ring-Stack + Glyph-Safe Subword** tokenizer.  It first
    canonicalizes the input, applies the bijective LIFO transform over
    pre-tokenized OpenSMILES glyphs (so multi-character glyphs such as ``Cl``,
    ``Br``, ``Si``, ``Se``, ``@@`` and ``<RO>``/``<RC:k>`` are atomic units and
    can never be split -- permanently eliminating v1's ``Cl -> C[UNK]`` bug),
    and then learns either frequency BPE (default, fast deterministic) or a
    Unigram-MDL Viterbi vocabulary over *glyph* sequences.

Both tokenizers canonicalize before encoding (input-atom-order invariant and
deterministic), emit 0% ``[UNK]`` and verify an exact canonical-isomeric-SMILES
round-trip with an automatic canonical-LIFO fallback for exotic RDKit edges.
"""

from __future__ import annotations

import math
import re
from typing import Dict, List, Optional, Sequence, Tuple

from .opensmiles import (
    BASE_GLYPHS,
    BASE_GLYPH_SET,
    BaseMolWarpTokenizer,
    MolLike,
    _lex_glyphs,
    canonical_smiles,
)

__all__ = [
    "MolWarpV2GlyphTokenizer",
    "MolWarpV2Tokenizer",
    "decode_lifo_ring_glyphs",
    "encode_lifo_ring_glyphs",
]

# ---------------------------------------------------------------------------
# LIFO Ring-Stack vocabulary / glyphs.
# ---------------------------------------------------------------------------
_MAX_RC_DEPTH = 31
_SPECIAL_TOKENS: Tuple[str, ...] = ("<RO>",) + tuple(
    f"<RC:{k}>" for k in range(_MAX_RC_DEPTH + 1)
)
_SPECIAL_TOKEN_SET = frozenset(_SPECIAL_TOKENS)

# Tokens that are part of the "ring-bond prefix" preceding a ring digit.  The
# ``closed_on_this_atom`` guard survives these glyphs so a label closed on an
# atom is not immediately re-opened on that same atom (``C1CCCC11`` collision).
_RING_BOND_GLYPHS = frozenset({"-", "=", "#", "$", ":", "/", "\\"})

_RC_TOKEN_RE = re.compile(r"<RC:(\d+)>")
_RC_FULL_RE = re.compile(r"<RC:(\d+)>$")

# Subword expansion regex: special glyphs first (so a merged ``C<RC:0>`` never
# splits ``<RC:0>``), then every atomic OpenSMILES base glyph longest-first,
# then a single-character fallback.
_GLYPH_ALTERNATION = "|".join(
    re.escape(glyph) for glyph in sorted(BASE_GLYPHS, key=len, reverse=True)
)
_SUBWORD_SPLIT_RE = re.compile(
    r"<RO>|<RC:\d+>|" + _GLYPH_ALTERNATION + r"|.", re.DOTALL
)

# Atom counter used by the optional ``max_atoms_per_token`` ablation cap.
_ATOM_TOKEN_RE = re.compile(
    r"<RO>|<RC:\d+>|\[[^\]]*\]|Br|Cl|se|as|te|[BCNOPSFIbcnops]"
)


def _token_atom_count(token: str) -> int:
    """Heavy-atom count of a (possibly merged) glyph token.

    Ring-stack control glyphs ``<RO>``/``<RC:k>`` span zero atoms; everything
    else is counted with the same OpenSMILES atom regex used by the frozen
    production tokenizer.
    """

    count = 0
    for match in _ATOM_TOKEN_RE.finditer(token):
        if match.group().startswith("<R"):
            continue
        count += 1
    return count


def _format_ring_label(number: int) -> str:
    """Format a fresh ring-closure label (``1``-``9`` / ``%NN`` / ``%(NNN)``)."""

    if number < 10:
        return str(number)
    if number < 100:
        return f"%{number}"
    return f"%({number})"


def _parse_ring_label(glyphs: Sequence[str], index: int) -> Tuple[str, int]:
    """Parse a ring-closure label glyph starting at ``index``.

    Returns ``(label_digits, next_index)``.  Handles bare digits, ``%NN`` and
    the parenthesised ``%(NNN)`` form.  ``glyphs[index]`` is either a digit or
    ``"%"``.
    """

    n = len(glyphs)
    glyph = glyphs[index]
    if glyph != "%":
        return glyph, index + 1
    if index + 1 < n and glyphs[index + 1] == "(":
        cursor = index + 2
        digits: List[str] = []
        while cursor < n and glyphs[cursor].isdigit():
            digits.append(glyphs[cursor])
            cursor += 1
        if cursor < n and glyphs[cursor] == ")":
            cursor += 1
        return "".join(digits), cursor
    digits = list(glyphs[index + 1:index + 3])
    return "".join(digits), index + 3


def encode_lifo_ring_glyphs(smiles: str) -> List[str]:
    """Rewrite ring-closure digits as canonical LIFO ``<RO>``/``<RC:k>`` glyphs.

    The transform operates on the OpenSMILES glyph stream, so digits that are
    part of bracket atoms (``[NH2+]``, ``[13C]``, ``[CH2]``) are never mistaken
    for ring closures.  For each ring label the first occurrence becomes
    ``<RO>`` (pushed onto a LIFO stack); the second occurrence becomes
    ``<RC:k>`` where ``k`` is its exact 0-indexed depth from the top of the
    stack (then popped), so out-of-order closures such as
    ``C1CC2CCC1CC2`` are represented faithfully.

    The transform is fully bijective at the graph level: labels are discarded
    but the open/close pairing is preserved by the depth indices.  If an exotic
    molecule ever opened more than ``_MAX_RC_DEPTH + 1`` rings simultaneously,
    the untouched glyph stream is returned as a lossless fallback.
    """

    glyphs = _lex_glyphs(smiles)
    out: List[str] = []
    stack: List[str] = []
    open_labels: set = set()
    in_bracket = False
    max_depth = 0
    i = 0
    n = len(glyphs)
    while i < n:
        glyph = glyphs[i]
        if glyph == "[":
            in_bracket = True
            out.append(glyph)
            i += 1
            continue
        if glyph == "]":
            in_bracket = False
            out.append(glyph)
            i += 1
            continue
        if in_bracket:
            out.append(glyph)
            i += 1
            continue
        if glyph == "%" or glyph.isdigit():
            label, i = _parse_ring_label(glyphs, i)
            if label in open_labels:
                position = stack.index(label)
                depth = len(stack) - 1 - position
                out.append(f"<RC:{depth}>")
                stack.pop(position)
                open_labels.discard(label)
            else:
                out.append("<RO>")
                stack.append(label)
                open_labels.add(label)
                if len(stack) > max_depth:
                    max_depth = len(stack)
            continue
        out.append(glyph)
        i += 1

    if max_depth > _MAX_RC_DEPTH:
        # Lossless fallback: the raw glyph stream has no ring control glyphs and
        # decodes by simple concatenation.
        return glyphs
    return out


def _expand_subwords(tokens: Sequence[str]) -> List[str]:
    """Flatten possibly-merged subword tokens back into atomic glyphs."""

    glyphs: List[str] = []
    for token in tokens:
        if (
            token in _SPECIAL_TOKEN_SET
            or token in BASE_GLYPH_SET
            or _RC_FULL_RE.match(token)
        ):
            glyphs.append(token)
        else:
            glyphs.extend(_SUBWORD_SPLIT_RE.findall(token))
    return glyphs


def decode_lifo_ring_glyphs(tokens: Sequence[str]) -> str:
    """Expand merged subwords and rebuild a valid, molecule-equivalent SMILES.

    Ring labels are reallocated as the smallest unused label (``1``-``9``,
    ``%10``-``%99``, ``%(100)+``).  A label closed on the current atom is never
    immediately reused on that same atom (``closed_on_this_atom`` is cleared
    only by a non-bond glyph), preventing ``C1CCCC11``-style self-bond
    collisions.  ``<RC:k>`` reconstructs the exact open/close pairing recorded
    by :func:`encode_lifo_ring_glyphs`, including out-of-order closures.
    """

    glyphs = _expand_subwords(list(tokens))
    out: List[str] = []
    stack: List[int] = []
    closed_on_this_atom: set = set()
    for glyph in glyphs:
        if glyph == "<RO>":
            used = set(stack) | closed_on_this_atom
            label = 1
            while label in used:
                label += 1
            stack.append(label)
            out.append(_format_ring_label(label))
            continue
        match = _RC_FULL_RE.match(glyph)
        if match:
            depth = int(match.group(1))
            position = len(stack) - 1 - depth
            label = stack.pop(position)
            out.append(_format_ring_label(label))
            closed_on_this_atom.add(label)
            continue
        out.append(glyph)
        if glyph not in _RING_BOND_GLYPHS:
            closed_on_this_atom.clear()
    return "".join(out)


def _same_molecule(reference: str, candidate: str) -> bool:
    """Exact canonical isomeric SMILES equality (implies InChIKey equality)."""

    try:
        from rdkit import Chem

        ref_mol = Chem.MolFromSmiles(reference)
        cand_mol = Chem.MolFromSmiles(candidate)
        if ref_mol is None or cand_mol is None:
            return False
        return Chem.MolToSmiles(
            ref_mol, canonical=True, isomericSmiles=True
        ) == Chem.MolToSmiles(cand_mol, canonical=True, isomericSmiles=True)
    except Exception:
        return False


class _V2Mixin:
    """Shared HuggingFace-compatible helpers for the Act II tokenizers."""

    def get_vocab(self) -> Dict[str, int]:
        return dict(self._token_to_id)

    def decode(self, tokens) -> str:
        return decode_lifo_ring_glyphs(list(tokens))


class MolWarpV2GlyphTokenizer(_V2Mixin, BaseMolWarpTokenizer):
    """Zero-compression pure LIFO Ring-Stack glyph tokenizer.

    Fixed universal vocabulary: the 165 OpenSMILES base glyphs, ``<RO>``,
    ``<RC:0>``..``<RC:31>`` and ``[UNK]``.  Input is canonicalized first, then
    transformed with :func:`encode_lifo_ring_glyphs`, guaranteeing exact
    input-atom-order invariance, 0% ``[UNK]`` and 100% bijection.
    """

    name = "molwarp_v2_glyph"

    def __init__(self) -> None:
        super().__init__()
        for token in _SPECIAL_TOKENS:
            self._add_token(token)
        self._add_token(self.unk_token)
        self._closed = True

    def _lex(self, smiles: str) -> List[str]:
        return encode_lifo_ring_glyphs(smiles)

    def encode(self, mol_or_smiles: MolLike) -> List[str]:
        smiles = canonical_smiles(mol_or_smiles, canonical=True)
        tokens = encode_lifo_ring_glyphs(smiles)
        if not _same_molecule(smiles, decode_lifo_ring_glyphs(tokens)):
            tokens = _lex_glyphs(smiles)
        return self._finalize_tokens(tokens)


class MolWarpV2Tokenizer(_V2Mixin, BaseMolWarpTokenizer):
    """Unified LIFO Ring-Stack + glyph-safe subword tokenizer.

    ``mode="bpe"`` (default) learns frequency merges over LIFO-transformed glyph
    sequences with a fast inverted-index incremental BPE trainer; ``mode="mdl"``
    learns a Unigram-MDL vocabulary with Viterbi EM.  Both modes keep every
    atomic glyph (including multi-character elements and ring control glyphs) as
    indivisible units, so no ``Cl -> C`` splitting can occur.

    ``max_atoms_per_token`` optionally caps merged subword spans for ablations
    (``None`` is the unconstrained rate-distortion optimum).  ``corpus`` is the
    sole training source: when omitted the built-in default corpus is used (for
    zero-argument ``get_tokenizer("molwarp_v2")``); when supplied, fitting is
    strictly train-only (zero leakage).
    """

    _MAX_NGRAM = 6

    def __init__(
        self,
        vocab_limit: int = 512,
        corpus: Optional[Sequence[str]] = None,
        mode: str = "bpe",
        max_atoms_per_token: Optional[int] = None,
        name: str = "molwarp_v2",
    ) -> None:
        super().__init__()
        self.name = name
        self.mode = str(mode).strip().lower()
        if self.mode not in ("bpe", "mdl"):
            raise ValueError(f"mode must be 'bpe' or 'mdl', got {mode!r}")
        self.vocab_limit = max(int(vocab_limit), len(BASE_GLYPHS) + len(_SPECIAL_TOKENS) + 1)
        self.max_atoms_per_token = (
            None if max_atoms_per_token is None else int(max_atoms_per_token)
        )
        self._closed = True
        for token in _SPECIAL_TOKENS:
            self._add_token(token)
        self._add_token(self.unk_token)

        if corpus is None:
            from .baselines import _default_bpe_corpus

            training = [str(smiles) for smiles in _default_bpe_corpus() if smiles]
        else:
            training = [str(smiles) for smiles in corpus if smiles]

        self._merges: Dict[Tuple[str, str], int] = {}
        self._mdl_logprob: Dict[str, float] = {}
        self._mdl_max_len = 1
        if self.mode == "bpe":
            self._merges = self._train_bpe_v2(training)
        else:
            self._train_mdl(training)

    # -- shared bytes-to-glyphs ------------------------------------------------
    @staticmethod
    def _encode_glyphs(smiles: str) -> List[str]:
        return encode_lifo_ring_glyphs(smiles)

    def _glyph_lex(self, smiles: str) -> List[str]:
        """Canonicalize then LIFO-transform (used for train-only corpus fitting).

        Corpus entries that RDKit cannot parse are skipped rather than aborting
        fitting, mirroring the permissive behaviour of the baseline trainers.
        """

        try:
            canonical = canonical_smiles(smiles, canonical=True)
        except Exception:
            return []
        return self._encode_glyphs(canonical)

    # -- BPE ------------------------------------------------------------------
    def _merge_allowed(self, pair: Tuple[str, str], new_token: str) -> bool:
        if self.max_atoms_per_token is None:
            return True
        return _token_atom_count(new_token) <= self.max_atoms_per_token

    def _merge_score(
        self, pair: Tuple[str, str], new_token: str, count: int
    ) -> float:
        return float(count)

    def _train_bpe_v2(self, training: Sequence[str]) -> Dict[Tuple[str, str], int]:
        """Reuse the fast inverted-index incremental BPE trainer.

        The trainer is imported lazily to avoid a module-level import cycle with
        :mod:`molwarp.baselines` (which registers these tokenizers).  It is
        duck-typed against the small interface implemented here.
        """

        from .baselines import _BPETokenizer

        return _BPETokenizer._train_bpe(self, training)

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

    # -- Unigram-MDL ----------------------------------------------------------
    def _train_mdl(self, training: Sequence[str]) -> None:
        sequences = [self._glyph_lex(smiles) for smiles in training if smiles]
        sequences = [sequence for sequence in sequences if sequence]
        base_tokens: List[str] = list(BASE_GLYPHS) + list(_SPECIAL_TOKENS) + [self.unk_token]
        base_set = set(base_tokens)
        budget = max(self.vocab_limit, len(base_set))

        # Enumerate contiguous glyph n-grams (multi-character glyphs stay atomic).
        candidate_counts: Dict[str, List[int]] = {}
        for sequence in sequences:
            n = len(sequence)
            for start in range(n):
                span: List[str] = []
                for length in range(1, self._MAX_NGRAM + 1):
                    if start + length > n:
                        break
                    span.append(sequence[start + length - 1])
                    if length == 1:
                        continue
                    token = "".join(span)
                    if token in base_set:
                        continue
                    if (
                        self.max_atoms_per_token is not None
                        and _token_atom_count(token) > self.max_atoms_per_token
                    ):
                        break
                    record = candidate_counts.get(token)
                    if record is None:
                        candidate_counts[token] = [1, length]
                    else:
                        record[0] += 1

        ranked = sorted(
            candidate_counts.items(),
            key=lambda item: (
                -(item[1][0] * (item[1][1] - 1)),
                -item[1][0],
                item[0],
            ),
        )
        slots = max(budget - len(base_set), 0)
        kept = [
            token for token, record in ranked[:slots] if record[0] >= 2
        ][:slots]

        self._mdl_max_len = 1
        for token in kept:
            self._add_token(token)
            span_len = candidate_counts[token][1]
            if span_len > self._mdl_max_len:
                self._mdl_max_len = span_len

        vocab_tokens = list(dict.fromkeys(base_tokens + kept))
        count = 1.0 / len(vocab_tokens)
        self._mdl_logprob = {token: math.log(count) for token in vocab_tokens}

        for _iteration in range(4):
            expected = {token: 0.0 for token in vocab_tokens}
            for sequence in sequences:
                for token in self._mdl_segment_glyphs(sequence):
                    if token in expected:
                        expected[token] += 1.0
            total = sum(expected.values())
            alpha = 0.1
            denominator = total + alpha * len(vocab_tokens)
            self._mdl_logprob = {
                token: math.log((expected[token] + alpha) / denominator)
                for token in vocab_tokens
            }

    def _mdl_segment_glyphs(self, glyphs: Sequence[str]) -> List[str]:
        n = len(glyphs)
        if n == 0:
            return []
        neg_inf = float("-inf")
        best = [neg_inf] * (n + 1)
        back = [0] * (n + 1)
        best[0] = 0.0
        logprob = self._mdl_logprob
        max_len = self._mdl_max_len
        for i in range(n):
            base = best[i]
            if base == neg_inf:
                continue
            for length in range(1, max_len + 1):
                if i + length > n:
                    break
                token = "".join(glyphs[i:i + length])
                lp = logprob.get(token)
                if lp is None:
                    continue
                score = base + lp
                if score > best[i + length]:
                    best[i + length] = score
                    back[i + length] = length
        tokens: List[str] = []
        i = n
        while i > 0:
            length = back[i] or 1
            tokens.append("".join(glyphs[i - length:i]))
            i -= length
        tokens.reverse()
        return tokens

    # -- encoding / decoding --------------------------------------------------
    def _lex(self, smiles: str) -> List[str]:
        glyphs = self._encode_glyphs(smiles)
        if self.mode == "bpe":
            return self._apply_bpe(glyphs)
        return self._mdl_segment_glyphs(glyphs)

    def encode(self, mol_or_smiles: MolLike) -> List[str]:
        smiles = canonical_smiles(mol_or_smiles, canonical=True)
        tokens = self._lex(smiles)
        if not _same_molecule(smiles, decode_lifo_ring_glyphs(tokens)):
            tokens = encode_lifo_ring_glyphs(smiles)
            if not _same_molecule(smiles, decode_lifo_ring_glyphs(tokens)):
                tokens = _lex_glyphs(smiles)
        return self._finalize_tokens(tokens)
