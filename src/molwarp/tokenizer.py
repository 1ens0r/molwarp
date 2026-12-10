"""Promoted MolWarp tokenizer (closed static vocabulary, exactly <= 512 tokens).

``MolWarpTokenizer`` is the Stage 4 Wave 2 winner promoted to a public
production tokenizer: a lossless, closed-vocabulary structural OpenSMILES
tokenizer combined with a direct W*-proxy multi-root atom-ordering search.
It carries two PI-audit hardening fixes over the raw search winner:

1. ``_bond_arrays`` uses exact RDKit ``bond.IsInRing()`` so exocyclic
   single bonds that join two ring systems (e.g. the biphenyl inter-ring
   bond) are not misclassified as ring bonds.
2. ``_optimal_lex`` anchors every fallback step to an OpenSMILES base glyph
   (checking two-/three-character glyphs such as ``"Ag"``, ``"Pt"``,
   ``"Fe"``, ``"@@"`` first) so rare transition-metal salts, isotopes and
   ``%10+`` macrocycles emit only tokens in ``MOLWARP_STATIC_VOCAB``.

Design constraints (Track A Stage 4 anti-reward-hacking contract):

* The vocabulary is *static, closed and finite* (``<= 512`` tokens).  It is
  seeded once from the 165 universal OpenSMILES base glyphs, a small set of
  whole-bracket atoms, and a frozen list of one/two-heavy-atom fragments mined
  offline from the *training* split (scaffold-disjoint from validation).  Every
  multi-character token spans at most ``two`` heavy atoms; ``_closed = True`` is
  set right after seeding, so ``vocab_size`` never grows on new molecules.
* Any coverage gap falls back to single base glyphs, so the tokenizer emits no
  ``[UNK]`` on any valid OpenSMILES (stereo, E/Z, charges, isotopes, salts,
  ``%10+`` rings).  Typical fertility is ~0.57 tokens / heavy atom.
* ``decode`` is the exact inverse (``"".join``), keeping the mapping 100%
  bijective (stereochemistry, charges, isotopes, aromaticity preserved).
* Tokenisation uses an optimal minimum-token dynamic-programming lexer over the
  closed vocabulary, which is deterministic and strictly lossless.
* The input is canonicalized first, then a few farthest-point-sampling root
  orderings are rendered with ``Chem.RenumberAtoms`` and scored by a cheap
  topological W* proxy (exact 2D covalent channel + uniform 3D folding);
  duplicate orders/SMILES are skipped and the lowest-proxy tokenization wins.
  Encoding is therefore invariant to input atom order.
"""

from __future__ import annotations

import bisect
import re
from collections import deque
from typing import Dict, List, Sequence, Tuple

import numpy as np
from rdkit import Chem

from .opensmiles import (
    BASE_GLYPH_SET,
    BASE_GLYPHS,
    BaseMolWarpTokenizer,
    MolLike,
    canonical_smiles,
)

_ATOM_RE = re.compile(r"\[[^\]]*\]|Br|Cl|se|as|te|[BCNOPSFIbcnops]")

_RHO = 1.1
_LAM = 5.0
_BETA = 4.0

# ---------------------------------------------------------------------------
# Static universal vocabulary construction (<= 512 tokens).
# ---------------------------------------------------------------------------
# Whole-bracket-atom tokens (stereo, aromatic nitrogen, common charges and# isotopes).  Each spans exactly one heavy atom and collapses the otherwise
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
# Mixed one- and two-heavy-atom OpenSMILES fragments mined from the frozen
# *train* split (Track B train molecules, whose Bemis-Murcko scaffolds are
# disjoint from the validation split) by maximal merging of adjacent atom
# chunks while the result spans at most two heavy atoms.  Frozen here as a
# static tuple, so the closed vocabulary never grows at inference time.
_MIXED_FRAGMENT_STR = r"""\
CC cc C1C c1c OC C(=O) C1 CO c1 cc( c2c CC1 CC( cc1 cc2 O=C1 O)O O=C(
O)C CC(= C(C C2 CN( CC2 Cc1 c2c( NC C)C C1C2 C2C c(=O) cc2) cn OC1 CN1 nc
c(O) cc1) c3c C(C) c[nH] O)O) n1 N(C) C2)C1 CC2( CN O)c1 O)c c(c Nc1 CO) O=c1 cc3
[nH]c CC2) C(O)= N)C(= NC( Cl)c C[C@@H]( C12C CC12 C(O) nc2 c(c1) [nH]1 Oc1 CC3 C2(C N(C c2)c
[C@@H](N) n(C) c21 c(C) C1O CO1 N[C@H]( c12 NC(= c2n c1c( Cn1 O1C C(C)= O)c2 cc(- C)(C) C)c
[C@H]1O C/C= C3C O1 c1)c1 cc3) c(F) c(-c2 C)C) [C@@H](C [C@H](O) C)c2 c1n [nH]c(= c12c C=C CC1) C)=O)
C)C(= c(O OC(= C(O Cc2 c2c1 O)[C@@H]( C[N+]( [C@@H](O) C/C C2)C N2C CC/ C)[C@H]( O)N C)c1 O)[C@H]( CC)
c2)C cc21 c(Cl) cn1 c(C c3c( c(N [C@@H]1O C2(C) C12C3 N1C C(C( C(c1 c(C( Oc2 N)O O[C@H]1 CC1(
C(C)( O)=O) [C@H](N) O)(=O) nc( cc12 OC) O)C( nc1 C[C@H]( O)[nH] c2[nH] N)c2 N[C@@H]( n1c O)/C= O[C@H]( n[nH]
C(C2) C3)C2 C1C3) NC1 F)c [C@@H](C) CC3) cc4 c1)C Clc1 CN) C(N)= N=C( C(F)( F)F) O)=O c1=O [nH]1c
O)O1 o1 C1c1 C\C C1=C C1)C C1N2 oc2 C(c2 C)=C C=C( C)N OC( c(C(= C)c( C=C\ O)N2 C)=C(
C)O c1[nH] O)[O-] n(C cn( C(O)( [C@@H]1[C@@H]( [C@@]1(O) C2C3 c4c C4C5 C1)C2 C3 C3)C1) C[C@@H]1 O)C1 c1c(= [C@]1(C)
c2)c1 O)c2) c1O C)N) C)[C@@H]1 C[C@H]1 [C@H](C( c2)c(- Nc2 C1=O) C(N C2O C)C1 [C@@H]2O C4)c O)c3 C)c3 n2)c
N)N C(C1= [C@H](C) C(=N) c2C N)N) c2)C1 c1[N+](= [nH]1c2 c2 CS N)C( N)=O) N3C c2n( O)n( C)c(= c1c2
[nH]c1 c(N) nc12 C/C(= C\C(= C1C( C=C1 S(=O)(= cc(= c2o O[C@@H]1 cc23) co cs C#C c4C3 [C@@](C# C)(O)
C3(C) C(/C)= C(C14) C2C35 C(C3) C1C2( OC2 CO2 C2C1 C[C@H]2 [C@H]2C C1N CC4= C4=C C4(C) C=C2 O)o [C@@](C(
C)=O)( [C@@]2(C) C(=C C=C(/ C)C)/ C)O) C)[C@@H]( [C@@H](C( O)c(- C)n( cc2)=
"""
_MIXED_FRAGMENTS: Tuple[str, ...] = tuple(_MIXED_FRAGMENT_STR.split())


def _atom_count(token: str) -> int:
    return len(_ATOM_RE.findall(token))


def _build_static_vocab() -> Tuple[str, ...]:
    # Base glyphs (atoms + zero-atom syntax) are always kept; every *extra*
    # multi-character token is constrained to at most two heavy atoms.  The
    # control token ``[UNK]`` is reserved so the closed vocabulary never grows
    # when ``_finalize_tokens`` ensures an UNK id exists.
    tokens = set(BASE_GLYPHS)
    tokens.add("[UNK]")
    tokens.update(_BRACKET_TOKENS)
    tokens.update(_MIXED_FRAGMENTS)
    return tuple(sorted(t for t in tokens if _atom_count(t) <= 2))


STATIC_VOCAB: Tuple[str, ...] = _build_static_vocab()
MOLWARP_STATIC_VOCAB: Tuple[str, ...] = STATIC_VOCAB
_STATIC_VOCAB_SET = frozenset(STATIC_VOCAB)
_LENGTHS = tuple(sorted({len(t) for t in STATIC_VOCAB}, reverse=True))
# Anchored base-glyph fallback: every lexical step must land on a genuine
# OpenSMILES base glyph so the closed vocabulary can never emit a raw
# character that is missing from ``STATIC_VOCAB`` (=> no ``[UNK]``).
_BASE_LENGTHS = tuple(sorted({len(t) for t in BASE_GLYPHS}, reverse=True))
assert len(STATIC_VOCAB) <= 512, len(STATIC_VOCAB)
assert max(_atom_count(t) for t in STATIC_VOCAB) <= 2
assert BASE_GLYPH_SET <= _STATIC_VOCAB_SET


def _optimal_lex(text: str) -> List[str]:
    """Minimum-token dynamic-programming lexer over the fixed static vocab.

    Partitions ``text`` into the fewest static tokens, preferring longer tokens
    on ties.  Every fallback step is *anchored* to the longest genuine
    OpenSMILES base glyph at the current position (so ``"Ag"``/``"Pt"``/``"Fe"``,
    ``"@@"`` and ``%10+`` ring-closure digits never leave a dangling raw
    character).  Deterministic and lossless: ``"".join(_optimal_lex(text)) ==
    text`` for every input, and every emitted token is in the closed
    vocabulary, so no ``[UNK]`` is ever produced.
    """
    n = len(text)
    inf = n + 1
    dp = [inf] * (n + 1)
    choice: List[str] = [""] * (n + 1)
    dp[n] = 0
    for i in range(n - 1, -1, -1):
        best = inf
        best_tok = ""
        for length in _LENGTHS:
            if i + length <= n and text[i:i + length] in _STATIC_VOCAB_SET:
                cost = 1 + dp[i + length]
                if cost < best:
                    best = cost
                    best_tok = text[i:i + length]
        if best_tok == "":
            # No vocabulary token starts here: anchor to the longest matching
            # base glyph (e.g. ``Ag``/``Pt``/``Fe``/``se``/``@@``) rather than
            # emitting a raw character that may be absent from the vocabulary.
            for length in _BASE_LENGTHS:
                if i + length <= n and text[i:i + length] in BASE_GLYPH_SET:
                    best = 1 + dp[i + length]
                    best_tok = text[i:i + length]
                    break
        if best_tok == "":
            # Last-resort raw character: only reachable for malformed text.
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
    us: List[int] = []
    vs: List[int] = []
    cs: List[float] = []
    in_ring: List[bool] = []
    for bond in parsed.GetBonds():
        u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        bo = max(bond.GetBondTypeAsDouble(), 1.0)
        # Exact RDKit ring-bond test: an exocyclic single bond joining two
        # ring atoms (e.g. the biphenyl inter-ring bond) is *not* a ring bond.
        is_ring = bool(bond.IsInRing())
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


class MolWarpTokenizer(BaseMolWarpTokenizer):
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
            tokens = _optimal_lex(smiles)
            score = _proxy_w(arrays, _atom_positions(smiles, tokens))
            if best_proxy is None or score < best_proxy:
                best_proxy = score
                best_tokens = tokens
        return best_tokens

    def encode(self, mol_or_smiles: MolLike) -> List[str]:
        mol = _canonical_mol(mol_or_smiles)
        return self._finalize_tokens(self._best_tokens(mol))
