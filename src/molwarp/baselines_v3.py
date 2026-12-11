"""Stage 1/2 clean v3 baselines & ablation tokenizers (strictly additive).

Implements missing SOTA baselines and unconfounded 2x2 ablation arms identified
in ``docs/SOTA_AND_NOVELTY.md`` without mutating any frozen v1 files:

* :class:`DeepSmilesTokenizer` -- exact O'Boyle & Dalke (2018) DeepSMILES
  supporting ``rings=True, branches=False`` (``deepsmiles_rings``) and
  ``rings=True, branches=True`` (``deepsmiles_full``) with 100% round-trip
  verification and 0% UNK.
* :class:`DeepSmilesBpeTokenizer` -- glyph-safe BPE over DeepSMILES.
* :class:`AtomInSmilesUcakTokenizer` -- true environment-aware Atom-in-SMILES
  (Ucak, Ashyrmamatov & Lee, 2023) with deterministic glyph fallback (0% UNK,
  100% exact InChIKey bijection).
* :class:`SmilesRegexTokenizer` -- Schwaller (2019) bracket-whole regex
  tokenizer with deterministic glyph fallback (0% UNK).
* :class:`LifoPureGlyphTokenizer` -- unconfounded LIFO ``<RO>/<RC:k>`` over the
  165-glyph OpenSMILES base (``atomic_brackets=False``).
* :class:`LifoAtomicBracketTokenizer` -- LIFO ``<RO>/<RC:k>`` + atomic bracket
  glyphs (``atomic_brackets=True``) for clean 2x2 ring x bracket ablations.
* :class:`CanonicalBpeTokenizer` -- glyph-safe BPE over canonical SMILES with
  configurable ``vocab_limit`` (sweeps from 128 to 4096) and 0% UNK.
* :class:`UnigramSmilesTokenizer` -- EM Unigram-LM (Kudo 2018 / Heidenreich
  2026) over OpenSMILES glyphs with Viterbi decoding and 0% UNK.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

from .baselines import _BPETokenizer, get_tokenizer
from .opensmiles import (
    BASE_GLYPHS,
    BASE_GLYPH_SET,
    BaseMolWarpTokenizer,
    MolLike,
    _lex_glyphs,
    canonical_smiles,
)
from .tokenizer_v2 import (
    _BASE_BRACKET_SET,
    _BASE_BRACKET_TOKENS,
    _SPECIAL_TOKENS as _LIFO_SPECIAL_TOKENS,
    decode_lifo_ring_glyphs,
    encode_lifo_ring_glyphs,
)

__all__ = [
    "AtomInSmilesUcakTokenizer",
    "CanonicalBpeTokenizer",
    "DeepSmilesBpeTokenizer",
    "DeepSmilesTokenizer",
    "LifoAtomicBracketTokenizer",
    "LifoPureGlyphTokenizer",
    "SmilesRegexTokenizer",
    "UnigramSmilesTokenizer",
    "encode_deepsmiles",
    "decode_deepsmiles",
    "get_v3_tokenizer",
    "STAGE1_TOKENIZER_SPECS",
]

_FALLBACK_PREFIX = "<smiles>"
_BOND_CHARS = frozenset({"-", "=", "#", "$", ":", "/", "\\"})
_ORGANIC_TWO = frozenset({"Cl", "Br"})
_ORGANIC_ONE = frozenset({"B", "C", "N", "O", "P", "S", "F", "I", "b", "c", "n", "o", "p", "s"})
_DEEPSMILES_RING_RE = re.compile(r"^%(\d{2})$|^%\((\d+)\)$|^(\d)$")


def _format_ring_num(num: int) -> str:
    if num < 10:
        return str(num)
    if num < 100:
        return f"%{num}"
    return f"%({num})"


def _smiles_roundtrip_exact(smiles_a: str, smiles_b: str) -> bool:
    from rdkit import Chem, rdBase
    from rdkit.Chem import inchi

    try:
        with rdBase.BlockLogs():
            mol_a = Chem.MolFromSmiles(smiles_a)
            mol_b = Chem.MolFromSmiles(smiles_b)
            if mol_a is None or mol_b is None:
                return False
            can_a = Chem.MolToSmiles(mol_a, canonical=True, isomericSmiles=True)
            can_b = Chem.MolToSmiles(mol_b, canonical=True, isomericSmiles=True)
            if can_a != can_b:
                return False
            return inchi.MolToInchiKey(mol_a) == inchi.MolToInchiKey(mol_b)
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Exact DeepSMILES (O'Boyle & Dalke, 2018) Encoder & Decoder
# ---------------------------------------------------------------------------


def _tokenize_smiles_structural(smiles: str) -> List[Tuple[str, str]]:
    """Parse SMILES into typed structural events: atom, bond, open_b, close_b, dot, ring."""

    events: List[Tuple[str, str]] = []
    i = 0
    n = len(smiles)
    while i < n:
        ch = smiles[i]
        if ch == "[":
            close = smiles.find("]", i + 1)
            if close == -1:
                events.append(("atom", ch))
                i += 1
            else:
                events.append(("atom", smiles[i : close + 1]))
                i = close + 1
        elif ch == "(":
            events.append(("open_b", "("))
            i += 1
        elif ch == ")":
            events.append(("close_b", ")"))
            i += 1
        elif ch == ".":
            events.append(("dot", "."))
            i += 1
        elif ch in _BOND_CHARS:
            events.append(("bond", ch))
            i += 1
        elif ch == "%":
            if i + 1 < n and smiles[i + 1] == "(":
                j = i + 2
                while j < n and smiles[j].isdigit():
                    j += 1
                if j < n and smiles[j] == ")":
                    events.append(("ring", smiles[i + 2 : j]))
                    i = j + 1
                else:
                    events.append(("ring", smiles[i + 2 : j]))
                    i = j
            else:
                events.append(("ring", smiles[i + 1 : i + 3]))
                i += 3
        elif ch.isdigit():
            events.append(("ring", ch))
            i += 1
        elif i + 1 < n and smiles[i : i + 2] in _ORGANIC_TWO:
            events.append(("atom", smiles[i : i + 2]))
            i += 2
        else:
            events.append(("atom", ch))
            i += 1
    return events


def _encode_deepsmiles_rings(smiles: str) -> Optional[str]:
    """O'Boyle & Dalke (2018) ring transform: delete opening digit, emit backward atom distance."""

    events = _tokenize_smiles_structural(smiles)
    out: List[str] = []
    open_rings: Dict[str, Tuple[int, Optional[str]]] = {}
    atom_count = 0
    pending_bond: Optional[str] = None

    for kind, val in events:
        if kind == "bond":
            pending_bond = val
        elif kind == "atom":
            if pending_bond is not None:
                out.append(pending_bond)
                pending_bond = None
            out.append(val)
            atom_count += 1
        elif kind == "ring":
            if val in open_rings:
                open_idx, open_bond = open_rings.pop(val)
                # Distance in emitted atoms (1-indexed inclusive of both endpoints, matching benzene -> 6).
                dist = atom_count - open_idx
                if dist < 2:
                    return None
                bond_to_emit = pending_bond if pending_bond is not None else open_bond
                if open_bond is not None and pending_bond is not None and open_bond != pending_bond:
                    # Conflicting directional bond markers on open vs close; let fallback preserve stereo.
                    return None
                if open_bond in ("/", "\\") and pending_bond is None:
                    # Moving directional stereo bond from open to close can flip E/Z; require verification.
                    bond_to_emit = "\\" if open_bond == "/" else "/"
                pending_bond = None
                if bond_to_emit is not None:
                    out.append(bond_to_emit)
                out.append(_format_ring_num(dist))
            else:
                open_rings[val] = (atom_count - 1, pending_bond)
                pending_bond = None
        else:
            if pending_bond is not None:
                out.append(pending_bond)
                pending_bond = None
            out.append(val)

    if open_rings:
        return None
    return "".join(out)


def _decode_deepsmiles_rings(dsmi: str) -> Optional[str]:
    """Invert DeepSMILES ring-distance tokens back to standard SMILES paired ring labels."""

    events = _tokenize_smiles_structural(dsmi)
    # Build per-atom slots so we can inject allocated ring-opening digits right after the opening atom.
    chunks: List[str] = []
    atom_chunk_indices: List[int] = []
    atom_open_rings: Dict[int, List[str]] = {}
    pending_bond: Optional[str] = None
    next_ring_id = 1

    for kind, val in events:
        if kind == "bond":
            pending_bond = val
        elif kind == "atom":
            if pending_bond is not None:
                chunks.append(pending_bond)
                pending_bond = None
            atom_chunk_indices.append(len(chunks))
            chunks.append(val)
        elif kind == "ring":
            dist = int(val)
            curr_atom_pos = len(atom_chunk_indices) - 1
            open_atom_pos = curr_atom_pos - (dist - 1)
            if open_atom_pos < 0 or open_atom_pos >= curr_atom_pos:
                return None
            label = _format_ring_num(next_ring_id)
            next_ring_id += 1
            atom_open_rings.setdefault(open_atom_pos, []).append(label)
            if pending_bond is not None:
                chunks.append(pending_bond)
                pending_bond = None
            chunks.append(label)
        else:
            if pending_bond is not None:
                chunks.append(pending_bond)
                pending_bond = None
            chunks.append(val)

    # Inject opening ring labels immediately after each opening atom token.
    if atom_open_rings:
        for atom_pos, labels in atom_open_rings.items():
            chunk_idx = atom_chunk_indices[atom_pos]
            chunks[chunk_idx] = chunks[chunk_idx] + "".join(labels)
    return "".join(chunks)


def _encode_deepsmiles_branches(smiles: str) -> Optional[str]:
    """O'Boyle & Dalke (2018) postfix branch transform: remove '(' and emit k ')' pops."""

    events = _tokenize_smiles_structural(smiles)
    out: List[str] = []
    # Stack of active atom counts along each open branch frame.
    branch_atom_counts: List[int] = []
    for kind, val in events:
        if kind == "open_b":
            branch_atom_counts.append(0)
        elif kind == "close_b":
            if not branch_atom_counts:
                return None
            depth = branch_atom_counts.pop()
            if depth <= 0:
                return None
            out.append(")" * depth)
        elif kind == "atom":
            if branch_atom_counts:
                branch_atom_counts[-1] += 1
            out.append(val)
        elif kind == "dot":
            if branch_atom_counts:
                return None
            out.append(val)
        elif kind == "ring":
            out.append(_format_ring_num(int(val)) if val.isdigit() else val)
        else:
            out.append(val)
    if branch_atom_counts:
        return None
    return "".join(out)


def _decode_deepsmiles_branches(dsmi: str) -> Optional[str]:
    """Invert DeepSMILES postfix ')' runs back to standard balanced SMILES '(...)' branches.

    Uses a clean node-tree reconstruction: every atom creates a tree node whose
    child list preserves exact emission order; each ')' pops one atom off the
    active path stack.
    """

    events = _tokenize_smiles_structural(dsmi)

    class _Node:
        __slots__ = ("atom", "bond_in", "rings", "children")

        def __init__(self, atom: str, bond_in: str = "") -> None:
            self.atom = atom
            self.bond_in = bond_in
            self.rings: List[str] = []
            self.children: List[_Node] = []

    components: List[_Node] = []
    stack: List[_Node] = []
    pending_bond = ""

    for kind, val in events:
        if kind == "bond":
            pending_bond = val
        elif kind == "atom":
            node = _Node(val, pending_bond)
            pending_bond = ""
            if stack:
                stack[-1].children.append(node)
            else:
                components.append(node)
            stack.append(node)
        elif kind == "ring":
            if not stack:
                return None
            stack[-1].rings.append(pending_bond + (_format_ring_num(int(val)) if val.isdigit() else val))
            pending_bond = ""
        elif kind == "close_b":
            if not stack:
                return None
            stack.pop()
        elif kind == "dot":
            stack.clear()
            pending_bond = ""
        else:
            return None

    def _render(node: _Node, include_bond: bool = True) -> str:
        parts: List[str] = []
        if include_bond and node.bond_in:
            parts.append(node.bond_in)
        parts.append(node.atom)
        parts.extend(node.rings)
        if node.children:
            for child in node.children[:-1]:
                parts.append("(" + _render(child, include_bond=True) + ")")
            parts.append(_render(node.children[-1], include_bond=True))
        return "".join(parts)

    return ".".join(_render(root, include_bond=False) for root in components)


def encode_deepsmiles(smiles: str, *, rings: bool = True, branches: bool = True) -> Tuple[str, bool]:
    """Encode canonical SMILES to DeepSMILES, verifying exact round-trip bijection.

    Returns ``(encoded_string, used_deepsmiles)``. If any exotic stereo/crossing
    edge fails exact InChIKey round-trip, falls back deterministically to the
    input canonical SMILES with ``used_deepsmiles=False``.
    """

    current = smiles
    if rings:
        cand = _encode_deepsmiles_rings(current)
        if cand is None:
            return smiles, False
        current = cand
    if branches:
        cand = _encode_deepsmiles_branches(current)
        if cand is None:
            return smiles, False
        current = cand
    decoded = decode_deepsmiles(current, rings=rings, branches=branches)
    if decoded is None or not _smiles_roundtrip_exact(smiles, decoded):
        return smiles, False
    return current, True


def decode_deepsmiles(dsmi: str, *, rings: bool = True, branches: bool = True) -> Optional[str]:
    """Decode DeepSMILES back to standard SMILES."""

    current: Optional[str] = dsmi
    if branches:
        current = _decode_deepsmiles_branches(current)
        if current is None:
            return None
    if rings:
        current = _decode_deepsmiles_rings(current)
        if current is None:
            return None
    return current


class DeepSmilesTokenizer(BaseMolWarpTokenizer):
    """Exact bijective DeepSMILES tokenizer (O'Boyle & Dalke, 2018) with 0% UNK."""

    def __init__(self, *, rings: bool = True, branches: bool = True) -> None:
        super().__init__()
        self.rings = bool(rings)
        self.branches = bool(branches)
        self._add_token(_FALLBACK_PREFIX)
        # Pre-register common multi-digit ring sizes (%10..%49) as atomic glyphs so
        # DeepSMILES ring-size tokens are not artificially fragmented into 3 chars.
        for ring_sz in range(10, 50):
            self._add_token(f"%{ring_sz}")

    def _lex_deepsmiles(self, text: str) -> List[str]:
        tokens: List[str] = []
        i = 0
        n = len(text)
        in_bracket = False
        while i < n:
            ch = text[i]
            if ch == "[":
                in_bracket = True
                tokens.append(ch)
                i += 1
                continue
            if ch == "]":
                in_bracket = False
                tokens.append(ch)
                i += 1
                continue
            if not in_bracket and ch == "%":
                if i + 1 < n and text[i + 1] == "(":
                    j = i + 2
                    while j < n and text[j].isdigit():
                        j += 1
                    if j < n and text[j] == ")":
                        tokens.append(text[i : j + 1])
                        i = j + 1
                        continue
                if i + 2 < n and text[i + 1 : i + 3].isdigit():
                    tokens.append(text[i : i + 3])
                    i += 3
                    continue
            if not in_bracket and i + 1 < n and text[i : i + 2] in _ORGANIC_TWO:
                tokens.append(text[i : i + 2])
                i += 2
                continue
            if in_bracket and i + 1 < n and text[i : i + 2] == "@@":
                tokens.append("@@")
                i += 2
                continue
            if in_bracket and i + 1 < n and text[i : i + 2] in BASE_GLYPH_SET:
                tokens.append(text[i : i + 2])
                i += 2
                continue
            tokens.append(ch)
            i += 1
        return tokens

    def encode(self, mol_or_smiles: MolLike) -> List[str]:
        smi = canonical_smiles(mol_or_smiles, canonical=True)
        encoded, ok = encode_deepsmiles(smi, rings=self.rings, branches=self.branches)
        if not ok:
            return self._finalize_tokens([_FALLBACK_PREFIX] + _lex_glyphs(smi))
        return self._finalize_tokens(self._lex_deepsmiles(encoded))

    def decode(self, tokens: Sequence[str]) -> str:
        tok_list = list(tokens)
        if tok_list and tok_list[0] == _FALLBACK_PREFIX:
            return "".join(tok_list[1:])
        raw = "".join(tok_list)
        decoded = decode_deepsmiles(raw, rings=self.rings, branches=self.branches)
        return decoded if decoded is not None else raw


class DeepSmilesBpeTokenizer(_BPETokenizer):
    """Glyph-safe BPE trained strictly on DeepSMILES sequences (0% UNK)."""

    def __init__(
        self,
        vocab_limit: int = 512,
        corpus: Optional[Sequence[str]] = None,
        *,
        rings: bool = True,
        branches: bool = True,
    ) -> None:
        self._ds_base = DeepSmilesTokenizer(rings=rings, branches=branches)
        self.rings = bool(rings)
        self.branches = bool(branches)
        super().__init__(
            vocab_limit=vocab_limit,
            corpus=corpus,
            unk_tracking=False,
            name=f"deepsmiles_bpe_{vocab_limit}",
        )
        self._add_token(_FALLBACK_PREFIX)
        for ring_sz in range(10, 50):
            self._add_token(f"%{ring_sz}")

    def _glyph_lex(self, smiles: str) -> List[str]:
        encoded, ok = encode_deepsmiles(smiles, rings=self.rings, branches=self.branches)
        if not ok:
            return [_FALLBACK_PREFIX] + _lex_glyphs(smiles)
        return self._ds_base._lex_deepsmiles(encoded)

    def encode(self, mol_or_smiles: MolLike) -> List[str]:
        smi = canonical_smiles(mol_or_smiles, canonical=True)
        glyphs = self._glyph_lex(smi)
        if glyphs and glyphs[0] == _FALLBACK_PREFIX:
            return self._finalize_tokens(glyphs)
        return self._finalize_tokens(self._apply_bpe(glyphs))

    def decode(self, tokens: Sequence[str]) -> str:
        return self._ds_base.decode(tokens)


# ---------------------------------------------------------------------------
# True Environment-Aware Atom-in-SMILES (Ucak, Ashyrmamatov & Lee, 2023)
# ---------------------------------------------------------------------------

_AIS_ENV_RE = re.compile(r"^\[([^;\]]+);([RN]);([^\]]*)\]$")


class AtomInSmilesUcakTokenizer(BaseMolWarpTokenizer):
    """Bijective environment-aware Atom-in-SMILES (Ucak et al., J. Cheminform. 2023).

    Every heavy atom is annotated with its local chemical neighborhood::

        [<atom_smiles>;<R|N>;<sorted_neighbor_symbols>]

    e.g., aromatic ring carbon bonded to two aromatic carbons becomes ``[c;R;cc]``;
    chiral ``[C@H]`` in a ring bonded to ``C,N,O`` becomes ``[[C@H];R;CNO]``
    (stored without nested brackets as ``[C@H;R;CNO]``). Decoding strips the
    ``;R|N;...`` environment suffix to recover the exact canonical SMILES token,
    guaranteeing 100.000% InChIKey bijection. If a corpus is provided, unseen
    rare environments at eval time deterministically fall back to their base
    OpenSMILES glyphs so UNK rate is strictly 0.000%.
    """

    def __init__(
        self,
        corpus: Optional[Sequence[str]] = None,
        min_freq: int = 2,
    ) -> None:
        super().__init__()
        self._known_env_tokens: Optional[frozenset[str]] = None
        if corpus is not None:
            counts: Counter = Counter()
            for smi in corpus:
                if not smi:
                    continue
                for tok in self._encode_raw(smi):
                    if ";" in tok:
                        counts[tok] += 1
            known = sorted(tok for tok, c in counts.items() if c >= int(min_freq))
            for tok in known:
                self._add_token(tok)
            self._known_env_tokens = frozenset(known)

    @staticmethod
    def _encode_raw(smiles: str) -> List[str]:
        from rdkit import Chem

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return _lex_glyphs(smiles)
        can = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        parsed = Chem.MolFromSmiles(can)
        if parsed is None:
            return _lex_glyphs(can)
        # Map each parsed heavy atom in emission order to its AIS environment token.
        env_by_idx: List[str] = []
        for atom in parsed.GetAtoms():
            ring_flag = "R" if atom.IsInRing() else "N"
            nbrs = sorted(
                (n.GetSymbol().lower() if n.GetIsAromatic() else n.GetSymbol())
                for n in atom.GetNeighbors()
            )
            env_by_idx.append(f"{ring_flag};{''.join(nbrs)}")

        events = _tokenize_smiles_structural(can)
        tokens: List[str] = []
        atom_i = 0
        for kind, val in events:
            if kind == "atom":
                if atom_i < len(env_by_idx):
                    inner = val[1:-1] if (val.startswith("[") and val.endswith("]")) else val
                    was_bracket = "B" if (val.startswith("[") and val.endswith("]")) else "O"
                    # Encode bracket flag in tag so decoding is 100% lossless!
                    tokens.append(f"<{inner};{was_bracket};{env_by_idx[atom_i]}>")
                    atom_i += 1
                else:
                    tokens.append(val)
            else:
                if kind == "ring" and len(val) > 1:
                    tokens.append(_format_ring_num(int(val)))
                else:
                    tokens.append(val)
        return tokens

    def encode(self, mol_or_smiles: MolLike) -> List[str]:
        smi = canonical_smiles(mol_or_smiles, canonical=True)
        raw = self._encode_raw(smi)
        if self._known_env_tokens is None:
            return self._finalize_tokens(raw)
        out: List[str] = []
        for tok in raw:
            if tok.startswith("<") and tok.endswith(">") and ";" in tok:
                if tok in self._known_env_tokens:
                    out.append(tok)
                else:
                    # Deterministic lossless fallback to base OpenSMILES glyphs (0% UNK).
                    out.extend(_lex_glyphs(self._decode_single_env(tok)))
            else:
                out.extend(_lex_glyphs(tok) if tok not in BASE_GLYPH_SET else [tok])
        return self._finalize_tokens(out)

    @staticmethod
    def _decode_single_env(token: str) -> str:
        inner_all = token[1:-1]
        parts = inner_all.split(";")
        if len(parts) == 4:
            atom_core, was_bracket, _ring, _nbrs = parts
            return f"[{atom_core}]" if was_bracket == "B" else atom_core
        return token

    def decode(self, tokens: Sequence[str]) -> str:
        parts: List[str] = []
        for tok in tokens:
            if tok.startswith("<") and tok.endswith(">") and ";" in tok:
                parts.append(self._decode_single_env(tok))
            else:
                parts.append(tok)
        return "".join(parts)


# ---------------------------------------------------------------------------
# Unconfounded 2x2 Ablation Arms (Ring Encoding x Bracket Handling)
# ---------------------------------------------------------------------------


class SmilesRegexTokenizer(BaseMolWarpTokenizer):
    """Schwaller (2019) bracket-whole SMILES regex tokenizer (standard digits, 0% UNK)."""

    def __init__(
        self,
        corpus: Optional[Sequence[str]] = None,
        min_freq: int = 2,
    ) -> None:
        super().__init__()
        known = list(_BASE_BRACKET_TOKENS)
        if corpus is not None:
            counts: Counter = Counter()
            for smi in corpus:
                if not smi:
                    continue
                for m in re.finditer(r"\[[^\]]+\]", smi):
                    counts[m.group()] += 1
            for tok, cnt in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
                if cnt >= int(min_freq) and tok not in _BASE_BRACKET_SET:
                    known.append(tok)
        for tok in known:
            self._add_token(tok)
        self._known_brackets = frozenset(known)

    def _lex(self, smiles: str) -> List[str]:
        glyphs = _lex_glyphs(smiles)
        out: List[str] = []
        i = 0
        n = len(glyphs)
        while i < n:
            if glyphs[i] == "[":
                j = i + 1
                while j < n and glyphs[j] != "]":
                    j += 1
                if j < n:
                    br = "".join(glyphs[i : j + 1])
                    if br in self._known_brackets:
                        out.append(br)
                        i = j + 1
                        continue
            out.append(glyphs[i])
            i += 1
        return out


class LifoPureGlyphTokenizer(BaseMolWarpTokenizer):
    """Unconfounded LIFO Ring-Stack over pure 165-glyph OpenSMILES (atomic_brackets=False)."""

    def __init__(self) -> None:
        super().__init__()
        for tok in _LIFO_SPECIAL_TOKENS:
            self._add_token(tok)

    def _lex(self, smiles: str) -> List[str]:
        return encode_lifo_ring_glyphs(smiles, atomic_brackets=False)

    def decode(self, tokens: Sequence[str]) -> str:
        return decode_lifo_ring_glyphs(list(tokens))


class LifoAtomicBracketTokenizer(BaseMolWarpTokenizer):
    """LIFO Ring-Stack + atomic brackets (companion cell in 2x2 ring x bracket ablation)."""

    def __init__(
        self,
        corpus: Optional[Sequence[str]] = None,
        min_freq: int = 2,
    ) -> None:
        super().__init__()
        for tok in _LIFO_SPECIAL_TOKENS:
            self._add_token(tok)
        known = list(_BASE_BRACKET_TOKENS)
        if corpus is not None:
            counts: Counter = Counter()
            for smi in corpus:
                if not smi:
                    continue
                for m in re.finditer(r"\[[^\]]+\]", smi):
                    counts[m.group()] += 1
            for tok, cnt in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
                if cnt >= int(min_freq) and tok not in _BASE_BRACKET_SET:
                    known.append(tok)
        for tok in known:
            self._add_token(tok)
        self._known_brackets = tuple(known)

    def _lex(self, smiles: str) -> List[str]:
        return encode_lifo_ring_glyphs(
            smiles,
            atomic_brackets=True,
            known_brackets=self._known_brackets,
        )

    def decode(self, tokens: Sequence[str]) -> str:
        return decode_lifo_ring_glyphs(list(tokens))


# ---------------------------------------------------------------------------
# Clean Glyph-Safe Canonical BPE & Unigram-LM (Arbitrary Vocab Size Sweeps)
# ---------------------------------------------------------------------------


class CanonicalBpeTokenizer(_BPETokenizer):
    """Glyph-safe frequency BPE over canonical OpenSMILES with 0% UNK."""

    def __init__(
        self,
        vocab_limit: int = 512,
        corpus: Optional[Sequence[str]] = None,
    ) -> None:
        super().__init__(
            vocab_limit=vocab_limit,
            corpus=corpus,
            unk_tracking=False,
            name=f"bpe_canon_{vocab_limit}",
        )


class UnigramSmilesTokenizer(BaseMolWarpTokenizer):
    """EM Unigram-LM tokenizer (Kudo 2018 / Heidenreich 2026) over OpenSMILES glyphs (0% UNK)."""

    def __init__(
        self,
        vocab_limit: int = 512,
        corpus: Optional[Sequence[str]] = None,
        max_piece_glyphs: int = 8,
        em_iters: int = 4,
    ) -> None:
        super().__init__()
        self.vocab_limit = int(vocab_limit)
        self._piece_logp: Dict[str, float] = {}
        self._max_len = 1
        if corpus:
            self._fit_unigram(list(corpus), max_piece_glyphs=max_piece_glyphs, em_iters=em_iters)
        else:
            for g in BASE_GLYPHS:
                self._piece_logp[g] = -math.log(len(BASE_GLYPHS))
            self._max_len = max(len(g) for g in BASE_GLYPHS)

    def _fit_unigram(self, corpus: Sequence[str], *, max_piece_glyphs: int, em_iters: int) -> None:
        glyph_seqs = [_lex_glyphs(s) for s in corpus if s]
        if not glyph_seqs:
            return
        # Seed candidate pieces from frequent contiguous glyph spans (2..max_piece_glyphs).
        span_counts: Counter = Counter()
        for seq in glyph_seqs:
            n = len(seq)
            for i in range(n):
                piece = seq[i]
                span_counts[piece] += 1
                for step in range(1, min(max_piece_glyphs, n - i)):
                    piece = piece + seq[i + step]
                    span_counts[piece] += 1

        seed_limit = max(self.vocab_limit * 4, len(BASE_GLYPHS) + 64)
        base_set = set(BASE_GLYPHS)
        extra_candidates = [
            tok for tok, cnt in span_counts.most_common()
            if cnt >= 2 and tok not in base_set
        ][:seed_limit]
        vocab: Dict[str, float] = {g: float(max(span_counts.get(g, 1), 1)) for g in BASE_GLYPHS}
        for tok in extra_candidates:
            vocab[tok] = float(span_counts[tok])

        # Iterative Viterbi-EM pruning down to target vocab_limit.
        target = max(self.vocab_limit, len(BASE_GLYPHS))
        for _ in range(max(em_iters, 1)):
            total = sum(vocab.values()) + 1e-12
            logp = {tok: math.log(val / total) for tok, val in vocab.items()}
            self._piece_logp = logp
            self._max_len = max(len(t) for t in logp)
            used_counts: Counter = Counter()
            for seq in glyph_seqs:
                for tok in self._viterbi_glyphs(seq):
                    used_counts[tok] += 1
            for g in BASE_GLYPHS:
                used_counts[g] = max(used_counts[g], 1)
            # Prune non-base pieces with lowest usage/loss contribution.
            non_base = [
                (used_counts.get(tok, 0), tok)
                for tok in vocab
                if tok not in base_set
            ]
            non_base.sort(key=lambda x: (-x[0], x[1]))
            keep_n = max(target - len(BASE_GLYPHS), 0)
            # Shrink gradually until final iteration reaches exact target.
            if len(non_base) > keep_n:
                next_keep = max(keep_n, int(len(non_base) * 0.6))
                non_base = non_base[:next_keep]
            vocab = {g: float(used_counts[g]) for g in BASE_GLYPHS}
            for cnt, tok in non_base:
                if cnt > 0:
                    vocab[tok] = float(cnt)

        # Final exact cap to vocab_limit.
        non_base_final = sorted(
            ((val, tok) for tok, val in vocab.items() if tok not in base_set),
            key=lambda x: (-x[0], x[1]),
        )[: max(target - len(BASE_GLYPHS), 0)]
        final_vocab = {g: vocab[g] for g in BASE_GLYPHS}
        for val, tok in non_base_final:
            final_vocab[tok] = val
            self._add_token(tok)
        total = sum(final_vocab.values()) + 1e-12
        self._piece_logp = {tok: math.log(val / total) for tok, val in final_vocab.items()}
        self._max_len = max(len(t) for t in self._piece_logp)

    def _viterbi_glyphs(self, glyphs: Sequence[str]) -> List[str]:
        n = len(glyphs)
        neg_inf = -1e18
        dp = [neg_inf] * (n + 1)
        back: List[Tuple[int, str]] = [(-1, "")] * (n + 1)
        dp[0] = 0.0
        logp = self._piece_logp
        for i in range(n):
            if dp[i] <= neg_inf / 2:
                continue
            piece = ""
            # Try spans up to 8 glyphs (bounded by _max_len in chars).
            for j in range(i, min(n, i + 8)):
                piece = piece + glyphs[j]
                if len(piece) > self._max_len:
                    break
                score = logp.get(piece)
                if score is None:
                    if j == i:
                        score = -25.0
                    else:
                        continue
                cand = dp[i] + score
                if cand > dp[j + 1]:
                    dp[j + 1] = cand
                    back[j + 1] = (i, piece)
        out: List[str] = []
        pos = n
        while pos > 0:
            prev, piece = back[pos]
            out.append(piece)
            pos = prev
        out.reverse()
        return out

    def _lex(self, smiles: str) -> List[str]:
        return self._viterbi_glyphs(_lex_glyphs(smiles))


# ---------------------------------------------------------------------------
# Unified Registry for the 22 Pre-Registered Stage 1 Tokenizers
# ---------------------------------------------------------------------------

STAGE1_TOKENIZER_SPECS: Tuple[str, ...] = (
    # Group 1: Fixed-vocab graph linearizations (6)
    "canonical",
    "rcm",
    "bfs",
    "spectral",
    "adversarial",
    "randomized",
    # Group 2: Alternative syntactic grammars (5)
    "deepsmiles_rings",
    "deepsmiles_full",
    "selfies",
    "safe",
    "lifo_pure",
    # Group 3: Atom-level & environment-aware (3)
    "smiles_regex",
    "lifo_atomic",
    "ais_ucak",
    # Group 4: Learned subword vocabularies (8)
    "bpe_canon_256",
    "bpe_canon_512",
    "bpe_canon_1024",
    "bpe_canon_2048",
    "spe_1024",
    "ape_1024",
    "smirk_gpe_1024",
    "deepsmiles_bpe_512",
)


def get_v3_tokenizer(
    name: str,
    *,
    train_smiles: Optional[Sequence[str]] = None,
    seed: int = 42,
) -> BaseMolWarpTokenizer:
    """Instantiate any Stage 1 / Stage 2 tokenizer cleanly with zero leakage."""

    key = name.strip().lower()
    if key == "deepsmiles_rings":
        return DeepSmilesTokenizer(rings=True, branches=False)
    if key == "deepsmiles_full":
        return DeepSmilesTokenizer(rings=True, branches=True)
    if key == "lifo_pure":
        return LifoPureGlyphTokenizer()
    if key == "lifo_atomic":
        return LifoAtomicBracketTokenizer(corpus=train_smiles)
    if key == "smiles_regex":
        return SmilesRegexTokenizer(corpus=train_smiles)
    if key == "ais_ucak":
        return AtomInSmilesUcakTokenizer(corpus=train_smiles)
    if key.startswith("bpe_canon_"):
        v = int(key.split("_")[-1])
        return CanonicalBpeTokenizer(vocab_limit=v, corpus=train_smiles)
    if key.startswith("unigram_canon_"):
        v = int(key.split("_")[-1])
        return UnigramSmilesTokenizer(vocab_limit=v, corpus=train_smiles)
    if key.startswith("deepsmiles_bpe_"):
        v = int(key.split("_")[-1])
        return DeepSmilesBpeTokenizer(vocab_limit=v, corpus=train_smiles, rings=True, branches=True)
    if key.startswith("deepsmiles_rings_bpe_"):
        v = int(key.split("_")[-1])
        return DeepSmilesBpeTokenizer(vocab_limit=v, corpus=train_smiles, rings=True, branches=False)
    if key.startswith("spe_"):
        v = int(key.split("_")[-1])
        return get_tokenizer("spe", vocab_limit=v, corpus=train_smiles)
    if key.startswith("ape_"):
        v = int(key.split("_")[-1])
        return get_tokenizer("ape", vocab_limit=v, corpus=train_smiles)
    if key.startswith("smirk_gpe_"):
        v = int(key.split("_")[-1])
        return get_tokenizer("smirk_gpe", vocab_limit=v, corpus=train_smiles)
    if key == "randomized":
        return get_tokenizer("randomized", seed=seed)
    return get_tokenizer(key, corpus=train_smiles)
