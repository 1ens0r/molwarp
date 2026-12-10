"""Track A candidate tokenizer (fixed static vocabulary, <= 512 tokens).

``CandidateTokenizer`` is a lossless, fixed-vocabulary structural OpenSMILES
tokenizer combined with a direct W*-proxy multi-root atom-ordering search.

Design constraints (Track A Stage 4 anti-reward-hacking contract):

* The vocabulary is *static and finite* (defined below, ``<= 512`` tokens) and
  is built from chemically universal OpenSMILES atoms/syntax *before* seeing
  any molecule.  Every multi-character token spans at most ``two`` heavy atoms
  (atom + attached syntax, a bond-led atom, or a common two-atom pair).
* Any input fragment not covered by a static token falls back to the 165
  OpenSMILES base glyphs, so the tokenizer emits no ``[UNK]`` on any valid
  OpenSMILES and never mints arbitrary chain/ring tokens.  Typical fertility
  is ~1.1 tokens / heavy atom (comparable to Atom-in-SMILES / Smirk-GPE).
* ``decode`` is the exact inverse (``"".join``), keeping the mapping 100%
  bijective (stereochemistry, charges, isotopes, aromaticity preserved).
* The input is canonicalized first, then a few farthest-point-sampling root
  orderings are rendered with ``Chem.RenumberAtoms`` and scored by a cheap
  topological W* proxy (exact 2D covalent channel + uniform 3D folding);
  the lowest-proxy tokenization wins.  Encoding is therefore invariant to
  input atom order.
"""

from __future__ import annotations

import bisect
import re
from collections import deque
from typing import Dict, List, Sequence, Tuple

import numpy as np
from rdkit import Chem

from .opensmiles import BASE_GLYPHS, BaseMolWarpTokenizer, MolLike, canonical_smiles

_ATOM_RE = re.compile(r"\[[^\]]*\]|Br|Cl|se|as|te|[BCNOPSFIbcnops]")

_RHO = 1.1
_LAM = 5.0
_BETA = 4.0

# ---------------------------------------------------------------------------
# Static universal vocabulary construction (<= 512 tokens).
# ---------------------------------------------------------------------------
_COMMON_ATOMS: Tuple[str, ...] = (
    "C", "N", "O", "S", "c", "n", "o", "s",
)
_SUFFIX_GLYPHS: Tuple[str, ...] = (
    "(", ")", "=", "-", "#", ":", "/", "\\", "1", "2", "3", "4", "5", "6",
)
_MULTI_SUFFIX_GLYPHS: Tuple[str, ...] = ("(=", "1)", ")/", ")(")
_MULTI_SUFFIX_ATOMS: Tuple[str, ...] = ("C", "N", "O", "S", "c", "n", "o", "s")
_RING_PAIR_ATOMS: Tuple[str, ...] = ("C", "N", "O", "c", "n", "o")
_RING_PAIR_DIGITS: Tuple[str, ...] = ("1", "2")
# Higher ring-closure digits (a few common cases) -> two-atom tokens.
_EXTRA_RING_PAIRS: Tuple[str, ...] = ("C3C", "C3c", "c3C", "c3c")
# Branch-close + following-atom two-atom tokens (a)b) collapse the closing
# parenthesis gap in the SMILES linearization.
_CLOSE_PAIR_LEFT: Tuple[str, ...] = ("C", "c", "O", "o", "N", "n")
_CLOSE_PAIR_RIGHT: Tuple[str, ...] = ("C", "c")
# Atom+ring-digit+branch-paren tokens (1 atom + syntax) collapse ring/branch
# gaps around substituted ring atoms.
_RING_PAREN_SUFFIXES: Tuple[str, ...] = ("(", ")")
# Stereo bracket atoms glued to their trailing ring/branch syntax (1 atom).
_BRACKET_SUFFIX_ATOMS: Tuple[str, ...] = ("[C@H]", "[C@@H]", "[C@]", "[C@@]")
_BRACKET_SUFFIXES: Tuple[str, ...] = ("(", "1", "2", ")")
_PAIR_TOKENS: Tuple[str, ...] = (
    "CC", "CN", "CO", "NC", "OC", "CS", "SC",
    "cc", "cn", "co", "cs", "nc", "oc",
    "C=C", "C=O", "C#N", "CCl", "CBr",
)
# Universal whole-bracket-atom tokens (stereo, aromatic nitrogen, charges,
# isotopes).  Each spans exactly one heavy atom and collapses the otherwise
# multi-glyph bracket spelling into a single token.
_BRACKET_TOKENS: Tuple[str, ...] = (
    "[C@H]", "[C@@H]", "[C@]", "[C@@]", "[N@]", "[N@@]", "[S@]", "[S@@]",
    "[P@]", "[P@@]", "[nH]", "[nH+]", "[n+]", "[n-]", "[o+]", "[s+]",
    "[NH]", "[NH2]", "[NH3]", "[N+]", "[NH+]", "[NH2+]", "[NH3+]", "[N-]",
    "[O-]", "[O+]", "[S+]", "[S-]", "[P+]", "[B-]", "[Cl-]", "[F-]", "[Br-]",
    "[I-]", "[Na+]", "[K+]", "[Li+]", "[Mg+2]", "[Ca+2]", "[Zn+2]", "[NH4+]",
    "[OH-]", "[SH-]", "[CH3]", "[CH2]", "[CH]", "[C]", "[Si]", "[Se]", "[se]",
    "[as]", "[te]", "[2H]", "[3H]", "[13C]",
)


def _atom_count(token: str) -> int:
    return len(_ATOM_RE.findall(token))


def _build_static_vocab() -> Tuple[str, ...]:
    # Base glyphs (atoms + zero-atom syntax) are always kept; every *extra*
    # multi-character token is constrained to at most two heavy atoms.  The
    # control token ``[UNK]`` is reserved so the closed vocabulary never grows
    # when ``_finalize_tokens`` ensures an UNK id exists.
    tokens = set(BASE_GLYPHS)
    tokens.add("[UNK]")
    extras = set()
    for atom in _COMMON_ATOMS:
        for suffix in _SUFFIX_GLYPHS:
            extras.add(atom + suffix)
    for atom in _MULTI_SUFFIX_ATOMS:
        for suffix in _MULTI_SUFFIX_GLYPHS:
            extras.add(atom + suffix)
    for atom in _COMMON_ATOMS:
        for digit in _RING_PAIR_DIGITS:
            for suffix in _RING_PAREN_SUFFIXES:
                extras.add(atom + digit + suffix)
    for bracket in _BRACKET_SUFFIX_ATOMS:
        for suffix in _BRACKET_SUFFIXES:
            extras.add(bracket + suffix)
    extras.update(_EXTRA_RING_PAIRS)
    for left in _CLOSE_PAIR_LEFT:
        for right in _CLOSE_PAIR_RIGHT:
            extras.add(left + ")" + right)
    for left in _RING_PAIR_ATOMS:
        for digit in _RING_PAIR_DIGITS:
            for right in _RING_PAIR_ATOMS:
                extras.add(left + digit + right)
    extras.update(_PAIR_TOKENS)
    extras.update(_BRACKET_TOKENS)
    tokens.update(t for t in extras if _atom_count(t) <= 2)
    return tuple(sorted(tokens))


STATIC_VOCAB: Tuple[str, ...] = _build_static_vocab()
_STATIC_VOCAB_SET = frozenset(STATIC_VOCAB)
_LENGTHS = tuple(sorted({len(t) for t in STATIC_VOCAB}, reverse=True))
assert len(STATIC_VOCAB) <= 512, len(STATIC_VOCAB)
assert max(_atom_count(t) for t in STATIC_VOCAB) <= 2


def _greedy_lex(text: str) -> List[str]:
    """Greedy longest-match over the fixed static vocabulary (base-glyph fallback)."""
    tokens: List[str] = []
    i = 0
    n = len(text)
    while i < n:
        for length in _LENGTHS:
            candidate = text[i:i + length]
            if candidate in _STATIC_VOCAB_SET:
                tokens.append(candidate)
                i += length
                break
        else:
            # Base-glyph fallback guarantees 0% [UNK] on arbitrary input.
            tokens.append(text[i])
            i += 1
    return tokens


def _structural_lex(smiles: str) -> List[str]:
    """Atom-anchored chunk lexer with safe adjacent <=2-atom pair merges."""
    spans = [(m.start(), m.end()) for m in _ATOM_RE.finditer(smiles)]
    base: List[str] = []
    for i, (start, end) in enumerate(spans):
        stop = spans[i + 1][0] if i + 1 < len(spans) else len(smiles)
        chunk = smiles[start:stop]
        if chunk in _STATIC_VOCAB_SET:
            base.append(chunk)
            continue
        atom_part = smiles[start:end]
        base.extend([atom_part] if atom_part in _STATIC_VOCAB_SET else _greedy_lex(atom_part))
        base.extend(_greedy_lex(chunk[len(atom_part):]))
    if not base:
        return base
    merged: List[str] = [base[0]]
    for token in base[1:]:
        combined = merged[-1] + token
        if combined in _STATIC_VOCAB_SET and _atom_count(combined) <= 2:
            merged[-1] = combined
        else:
            merged.append(token)
    return merged


def _canonical_mol(mol_or_smiles: MolLike):
    return Chem.MolFromSmiles(canonical_smiles(mol_or_smiles, canonical=True))


def _adjacency(mol) -> List[set]:
    adj: List[set] = [set() for _ in range(mol.GetNumAtoms())]
    for bond in mol.GetBonds():
        u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        adj[u].add(v)
        adj[v].add(u)
    return adj


def _dfs(adj: Sequence[set], root: int) -> List[int]:
    seen = {root}
    stack = [root]
    order: List[int] = []
    while stack:
        node = stack.pop()
        order.append(node)
        for nxt in reversed(sorted(adj[node])):
            if nxt not in seen:
                seen.add(nxt)
                stack.append(nxt)
    order.extend(node for node in range(len(adj)) if node not in seen)
    return order


def _distances(adj: Sequence[set], root: int) -> Dict[int, int]:
    dist = {root: 0}
    queue = deque([root])
    while queue:
        node = queue.popleft()
        for nxt in adj[node]:
            if nxt not in dist:
                dist[nxt] = dist[node] + 1
                queue.append(nxt)
    return dist


def _fps_roots(adj: Sequence[set], k: int) -> List[int]:
    """Deterministic farthest-point-sampling roots (diverse traversal seeds)."""
    n = len(adj)
    if n == 0:
        return []
    roots = [0]
    nearest = _distances(adj, 0)
    for _ in range(min(k, n) - 1):
        candidate = max(range(n), key=lambda i: (nearest.get(i, 1 << 30), -i))
        if candidate in roots:
            break
        roots.append(candidate)
        dist = _distances(adj, candidate)
        nearest = {i: min(nearest.get(i, 1 << 30), dist.get(i, 1 << 30)) for i in range(n)}
    return roots


def _render(mol, order: Sequence[int]) -> str:
    renumbered = Chem.RenumberAtoms(mol, [int(i) for i in order])
    return Chem.MolToSmiles(renumbered, canonical=False, isomericSmiles=True)


def _atom_positions(smiles: str, tokens: Sequence[str]) -> np.ndarray:
    starts: List[int] = []
    cursor = 0
    for token in tokens:
        starts.append(cursor)
        cursor += len(token)
    positions = [
        bisect.bisect_right(starts, m.start()) - 1 for m in _ATOM_RE.finditer(smiles)
    ]
    return np.asarray(positions, dtype=np.float64)


def _bond_arrays(parsed):
    """Precompute per-bond arrays once per candidate (shared across tokenizers)."""
    if parsed is None:
        return None
    ring_atoms: set = set()
    for ring in parsed.GetRingInfo().AtomRings():
        ring_atoms.update(ring)
    us: List[int] = []
    vs: List[int] = []
    cs: List[float] = []
    in_ring: List[bool] = []
    for bond in parsed.GetBonds():
        u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        bo = max(bond.GetBondTypeAsDouble(), 1.0)
        is_ring = u in ring_atoms and v in ring_atoms
        us.append(u)
        vs.append(v)
        cs.append((1.0 + _BETA) * bo if is_ring else bo)
        in_ring.append(is_ring)
    return (
        np.asarray(us, dtype=np.int64),
        np.asarray(vs, dtype=np.int64),
        np.asarray(cs, dtype=np.float64),
        np.asarray(in_ring, dtype=bool),
        float(sum(cs)),
    )


def _proxy_w(arrays, pos: np.ndarray) -> float:
    """Cheap topological W* proxy: exact 2D covalent channel + uniform 3D folding."""
    if arrays is None or len(pos) < 2:
        return 0.0
    us, vs, cs, in_ring, d2d = arrays
    n = len(pos)
    iu = np.triu_indices(n, 1)
    delta = np.maximum(np.abs(pos[:, None] - pos[None, :])[iu] - 1.0, 0.0)
    psi2 = delta * delta / (delta * delta + _RHO * _RHO)
    all_n = _LAM * float(psi2.sum())
    all_d = _LAM * float(len(delta))
    if len(us):
        d = np.maximum(np.abs(pos[us] - pos[vs]) - 1.0, 0.0)
        p1 = d / (d + _RHO)
        p2 = d * d / (d * d + _RHO * _RHO)
        phi = np.where(in_ring, p1, p2 + _LAM * p1)
        n2d = float((cs * phi).sum())
        bond_n = _LAM * float(p2.sum())
    else:
        n2d = bond_n = 0.0
    num = n2d + all_n - bond_n
    den = d2d + all_d - _LAM * float(len(us))
    return num / (num + den) if num + den > 0.0 else 0.0


class CandidateTokenizer(BaseMolWarpTokenizer):
    """Static-vocab structural OpenSMILES tokenizer + FPS W*-proxy ordering."""

    _FPS_ROOTS = 3

    def __init__(self) -> None:
        super().__init__()
        for token in STATIC_VOCAB:
            self._add_token(token)
        self._closed = True

    def _best_tokens(self, mol) -> List[str]:
        adj = _adjacency(mol)
        orders: List[List[int]] = [
            [int(r) for r in Chem.CanonicalRankAtoms(mol, breakTies=True)]
        ]
        for root in _fps_roots(adj, self._FPS_ROOTS):
            orders.append(_dfs(adj, root))
        best_tokens: List[str] = []
        best_proxy = None
        for order in orders:
            smiles = _render(mol, order)
            arrays = _bond_arrays(Chem.MolFromSmiles(smiles))
            for tokens in (_greedy_lex(smiles), _structural_lex(smiles)):
                score = _proxy_w(arrays, _atom_positions(smiles, tokens))
                if best_proxy is None or score < best_proxy:
                    best_proxy = score
                    best_tokens = tokens
        return best_tokens

    def encode(self, mol_or_smiles: MolLike) -> List[str]:
        mol = _canonical_mol(mol_or_smiles)
        return self._finalize_tokens(self._best_tokens(mol))
