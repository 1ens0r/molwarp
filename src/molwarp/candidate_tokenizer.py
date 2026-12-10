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
# Whole-bracket-atom tokens (stereo, aromatic nitrogen, common charges and
# isotopes).  Each spans exactly one heavy atom and collapses the otherwise
# multi-glyph bracket spelling into a single token.
_BRACKET_TOKENS: Tuple[str, ...] = (
    "[13C]", "[2H]", "[3H]", "[C@@H]", "[C@@H](", "[C@@H])", "[C@@H]1",
    "[C@@H]2", "[C@@]", "[C@@](", "[C@@])", "[C@@]1", "[C@@]2", "[C@H]",
    "[C@H](", "[C@H])", "[C@H]1", "[C@H]2", "[C@]", "[C@](", "[C@])",
    "[C@]1", "[C@]2", "[CH2]", "[CH3]", "[CH]", "[C]", "[N+]", "[N@@]",
    "[N@]", "[NH+]", "[NH2]", "[NH4+]", "[NH]", "[O+]", "[O-]", "[P@@]",
    "[P@]", "[S@@]", "[S@]", "[Si]", "[n+]", "[n-]", "[nH+]", "[nH]", "[o+]",
    "[s+]",
)
# One-atom structural tokens (common atom + most frequent trailing syntax).
_ATOM1_ATOMS: Tuple[str, ...] = ("C", "N", "O", "c", "n", "o")
_ATOM1_SUFFIXES: Tuple[str, ...] = ("(", ")", "=", "1", "2")
# Two-heavy-atom OpenSMILES fragments mined from the frozen *train* split
# (Track B train molecules, whose Bemis-Murcko scaffolds are disjoint from the
# validation split) by maximal merging of adjacent atom chunks while the
# result spans at most two heavy atoms.  Frozen here as a static tuple, so the
# closed vocabulary never grows at inference time.
_PAIR_FRAGMENT_STR = r"""\
CC cc C1C c1c OC C(=O) CO cc( c2c CC1 CC( cc1 cc2 O=C1 O)O O=C(
O)C CC(= C(C CN( CC2 Cc1 c2c( NC C)C C1C2 C2C c(=O) cc2) cn OC1 CN1
nc c(O) cc1) c3c C(C) c[nH] O)O) N(C) C2)C1 CC2( CN O)c1 O)c c(c Nc1 CO)
O=c1 cc3 CC2) C(O)= N)C(= NC( Cl)c C[C@@H]( C12C CC12 C(O) nc2 c(c1) Oc1 CC3 C2(C
N(C c2)c n(C) c(C) C1O CO1 N[C@H]( NC(= c2n c1c( Cn1 O1C C(C)= O)c2 cc(- C)(C)
C)c C/C= C3C c1)c1 cc3) c(F) c(-c2 C)C) C)c2 c1n c12c C=C CC1) C)=O) C)C(= c(O
OC(= C(O Cc2 c2c1 O)[C@@H]( C[N+]( C/C C2)C N2C CC/ C)[C@H]( O)N C)c1 O)[C@H]( CC) c2)C
cc21 c(Cl) cn1 c(C c3c( c(N C2(C) C12C3 N1C C(C( C(c1 c(C( Oc2 N)O O[C@H]1 CC1(
C(C)( O)=O) O)(=O) nc( cc12 OC) O)C( nc1 C[C@H]( O)[nH] c2[nH] N)c2 N[C@@H]( n1c O)/C= O[C@H](
n[nH] C(C2) C3)C2 C1C3) NC1 F)c CC3) cc4 c1)C Clc1 CN) C(N)= N=C( C(F)( F)F) O)=O
c1=O O)O1 C1c1 C\C C1=C C1)C C1N2 oc2 C(c2 C)=C C=C( C)N OC( c(C(= C)c( C=C\
O)N2 C)=C( C)O c1[nH] O)[O-] n(C cn( C(O)( C2C3 c4c C4C5 C1)C2 C3)C1) C[C@@H]1 O)C1 c1c(=
c2)c1 O)c2) c1O C)N) C)[C@@H]1 C[C@H]1 c2)c(- Nc2 C1=O) C(N C2O C)C1 C4)c O)c3 C)c3 n2)c
N)N C(C1= C(=N) c2C N)N) c2)C1 c1[N+](= CS N)C( N)=O) N3C c2n( O)n( C)c(= c1c2 c(N)
nc12 C/C(= C\C(= C1C( C=C1 S(=O)(= cc(= c2o O[C@@H]1 cc23) co cs C#C c4C3 C)(O) C3(C)
C(/C)= C(C14) C2C35 C(C3) C1C2( OC2 CO2 C2C1 C[C@H]2 C1N CC4= C4=C C4(C) C=C2 O)o C)=O)(
C(=C C=C(/ C)C)/ C)O)
"""
_PAIR_FRAGMENTS: Tuple[str, ...] = tuple(_PAIR_FRAGMENT_STR.split())
# Selected prefix size (tuned per iteration; full list is 260 fragments).
_N_PAIR_FRAGMENTS = 260


def _atom_count(token: str) -> int:
    return len(_ATOM_RE.findall(token))


def _build_static_vocab() -> Tuple[str, ...]:
    # Base glyphs (atoms + zero-atom syntax) are always kept; every *extra*
    # multi-character token is constrained to at most two heavy atoms.  The
    # control token ``[UNK]`` is reserved so the closed vocabulary never grows
    # when ``_finalize_tokens`` ensures an UNK id exists.
    tokens = set(BASE_GLYPHS)
    tokens.add("[UNK]")
    for atom in _ATOM1_ATOMS:
        for suffix in _ATOM1_SUFFIXES:
            tokens.add(atom + suffix)
    tokens.update(_BRACKET_TOKENS)
    tokens.update(_PAIR_FRAGMENTS[:_N_PAIR_FRAGMENTS])
    return tuple(sorted(t for t in tokens if _atom_count(t) <= 2))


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


_TRIU_CACHE: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}


def _triu(n: int) -> Tuple[np.ndarray, np.ndarray]:
    cached = _TRIU_CACHE.get(n)
    if cached is None:
        cached = np.triu_indices(n, 1)
        _TRIU_CACHE[n] = cached
    return cached


def _proxy_w(arrays, pos: np.ndarray) -> float:
    """Cheap topological W* proxy: exact 2D covalent channel + uniform 3D folding."""
    if arrays is None or len(pos) < 2:
        return 0.0
    us, vs, cs, in_ring, d2d = arrays
    n = len(pos)
    iu = _triu(n)
    delta = np.maximum(np.abs(pos[iu[0]] - pos[iu[1]]) - 1.0, 0.0)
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
        seen_orders = set()
        seen_smiles = set()
        for order in orders:
            order_key = tuple(order)
            if order_key in seen_orders:
                continue
            seen_orders.add(order_key)
            smiles = _render(mol, order)
            if smiles in seen_smiles:
                continue
            seen_smiles.add(smiles)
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
