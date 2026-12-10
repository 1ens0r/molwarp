"""OpenSMILES glyph tokenizer and HuggingFace-compatible base tokenizer.

The base vocabulary contains exactly 165 hand-curated OpenSMILES glyphs
(element symbols, aromatic atoms, bonds, branches, ring digits, stereo
markers, charge markers and bracket punctuation).  Any additional glyph
observed in a valid OpenSMILES string is added lazily to the open
vocabulary, so encoding never emits an ``[UNK]`` token.

``decode`` is the exact inverse of the lexical tokenizer (``"".join``),
which makes the tokenizer trivially lossless whenever the decoded SMILES
was produced by RDKit.
"""

from __future__ import annotations

import hashlib
import random
from typing import Iterable, List, Optional, Sequence, Union

MolLike = Union["object", str]

ELEMENTS: tuple[str, ...] = (
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
    "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca",
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr",
    "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn",
    "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
    "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
    "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th",
    "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm",
    "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds",
    "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
)

AROMATIC_LOWER: tuple[str, ...] = ("b", "c", "n", "o", "p", "s")
AROMATIC_TWO: tuple[str, ...] = ("se", "as", "te")

SYNTAX_GLYPHS: tuple[str, ...] = (
    "*", "[", "]", "-", "=", "#", "$", ":", "/", "\\",
    "(", ")", ".", "%", "@", "@@", "+",
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
)

STEREO_GLYPHS: tuple[str, ...] = (
    "@TH1", "@TH2", "@AL1", "@AL2", "@SP1", "@SP2", "@SP3",
    "@TB1", "@TB2", "@TB3", "@TB4",
)

BASE_GLYPHS: tuple[str, ...] = (
    ELEMENTS + AROMATIC_LOWER + SYNTAX_GLYPHS + AROMATIC_TWO + STEREO_GLYPHS
)
BASE_GLYPH_SET: frozenset[str] = frozenset(BASE_GLYPHS)
BASE_VOCAB_SIZE: int = 165

assert len(BASE_GLYPHS) == BASE_VOCAB_SIZE, len(BASE_GLYPHS)
assert len(BASE_GLYPH_SET) == BASE_VOCAB_SIZE

_ELEMENT_SET = frozenset(ELEMENTS)
_AROMATIC_TWO_SET = frozenset(AROMATIC_TWO)
_STEREO_BY_LENGTH = tuple(sorted(STEREO_GLYPHS, key=len, reverse=True))
_TWO_CHAR_ATOMS = ("Cl", "Br")

DEFAULT_UNK_TOKEN = "[UNK]"


def _require_rdkit():
    try:
        from rdkit import Chem
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "RDKit is required for molwarp tokenizers; install it with `uv pip install rdkit`."
        ) from exc
    return Chem


def to_mol(mol_or_smiles: MolLike):
    Chem = _require_rdkit()
    if isinstance(mol_or_smiles, Chem.Mol):
        return Chem.Mol(mol_or_smiles)
    if not isinstance(mol_or_smiles, str):
        raise TypeError(f"Expected rdkit.Chem.Mol or SMILES str, got {type(mol_or_smiles)!r}")
    mol = Chem.MolFromSmiles(mol_or_smiles)
    if mol is None:
        raise ValueError(f"RDKit could not parse SMILES: {mol_or_smiles!r}")
    return mol


def canonical_smiles(mol_or_smiles: MolLike, canonical: bool = True) -> str:
    Chem = _require_rdkit()
    mol = to_mol(mol_or_smiles)
    return Chem.MolToSmiles(mol, canonical=canonical, isomericSmiles=True)


def canonical_mol(mol_or_smiles: MolLike):
    Chem = _require_rdkit()
    return Chem.MolFromSmiles(canonical_smiles(mol_or_smiles, canonical=True))


def _lex_glyphs(smiles: str) -> List[str]:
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
            inner = smiles[i + 1:close]
            tokens.append("[")
            k = 0
            m = len(inner)
            while k < m:
                two = inner[k:k + 2]
                if two in _ELEMENT_SET:
                    tokens.append(two)
                    k += 2
                    continue
                if two in _AROMATIC_TWO_SET:
                    tokens.append(two)
                    k += 2
                    continue
                if inner[k] == "@":
                    if inner.startswith("@@", k):
                        tokens.append("@@")
                        k += 2
                        continue
                    for stereo in _STEREO_BY_LENGTH:
                        if inner.startswith(stereo, k):
                            tokens.append(stereo)
                            k += len(stereo)
                            break
                    else:
                        tokens.append(inner[k])
                        k += 1
                    continue
                tokens.append(inner[k])
                k += 1
            tokens.append("]")
            i = close + 1
            continue
        two = smiles[i:i + 2]
        if two in _TWO_CHAR_ATOMS:
            tokens.append(two)
            i += 2
            continue
        tokens.append(ch)
        i += 1
    return tokens


def _adjacency(mol) -> List[set]:
    n = mol.GetNumAtoms()
    adj: List[set] = [set() for _ in range(n)]
    for bond in mol.GetBonds():
        a = bond.GetBeginAtomIdx()
        b = bond.GetEndAtomIdx()
        adj[a].add(b)
        adj[b].add(a)
    return adj


def _connected_components(adj: Sequence[set]) -> List[List[int]]:
    n = len(adj)
    seen = [False] * n
    comps: List[List[int]] = []
    for start in range(n):
        if seen[start]:
            continue
        stack = [start]
        seen[start] = True
        comp: List[int] = []
        while stack:
            node = stack.pop()
            comp.append(node)
            for nxt in sorted(adj[node], reverse=True):
                if not seen[nxt]:
                    seen[nxt] = True
                    stack.append(nxt)
        comps.append(sorted(comp))
    comps.sort(key=lambda c: (min(c), len(c)))
    return comps


def _bfs_component(adj: Sequence[set], component: Sequence[int], root: int) -> List[int]:
    local = set(component)
    order: List[int] = []
    seen = {root}
    queue = [root]
    while queue:
        node = queue.pop(0)
        order.append(node)
        for nxt in sorted(adj[node]):
            if nxt in local and nxt not in seen:
                seen.add(nxt)
                queue.append(nxt)
    for node in sorted(component):
        if node not in seen:
            seen.add(node)
            order.append(node)
    return order


def bfs_order(adj: Sequence[set]) -> List[int]:
    order: List[int] = []
    for comp in _connected_components(adj):
        root = min(comp, key=lambda node: (-len(adj[node]), node))
        order.extend(_bfs_component(adj, comp, root))
    return order


def rcm_order(adj: Sequence[set]) -> List[int]:
    n = len(adj)
    if n == 0:
        return []
    import numpy as np
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import reverse_cuthill_mckee

    rows: List[int] = []
    cols: List[int] = []
    for u in range(n):
        for v in adj[u]:
            rows.append(u)
            cols.append(v)
    data = np.ones(len(rows), dtype=np.int8)
    matrix = csr_matrix((data, (rows, cols)), shape=(n, n))
    return [int(x) for x in reverse_cuthill_mckee(matrix, symmetric_mode=True)]


def spectral_order(adj: Sequence[set]) -> List[int]:
    n = len(adj)
    if n == 0:
        return []
    import numpy as np

    order: List[int] = []
    for comp in _connected_components(adj):
        if len(comp) == 1:
            order.append(comp[0])
            continue
        local_index = {node: k for k, node in enumerate(comp)}
        size = len(comp)
        lap = np.zeros((size, size), dtype=float)
        for node in comp:
            u = local_index[node]
            lap[u, u] = len([x for x in adj[node] if x in local_index])
            for nxt in adj[node]:
                if nxt in local_index and nxt != node:
                    lap[u, local_index[nxt]] -= 1.0
        _, vectors = np.linalg.eigh(lap)
        fiedler = np.array(vectors[:, 1], dtype=float)
        total = float(fiedler.sum())
        if abs(total) < 1e-12:
            nonzero = fiedler[np.abs(fiedler) > 1e-12]
            total = float(nonzero[0]) if nonzero.size else 1.0
        if total < 0:
            fiedler = -fiedler
        ranked = sorted(range(size), key=lambda k: (float(fiedler[k]), comp[k]))
        order.extend(comp[k] for k in ranked)
    return order


def interleave_extremes(sequence: Sequence[int]) -> List[int]:
    out: List[int] = []
    lo, hi = 0, len(sequence) - 1
    while lo <= hi:
        out.append(sequence[lo])
        if lo != hi:
            out.append(sequence[hi])
        lo += 1
        hi -= 1
    return out


def adversarial_order(adj: Sequence[set]) -> List[int]:
    order: List[int] = []
    for comp in _connected_components(adj):
        root = min(comp, key=lambda node: (len(adj[node]), node))
        local = _bfs_component(adj, comp, root)
        order.extend(interleave_extremes(local))
    return order


def random_order(canonical_smi: str, n: int, seed: int = 0, fold: int = 0) -> List[int]:
    digest = hashlib.sha256(canonical_smi.encode("utf-8")).hexdigest()
    rng = random.Random((int(digest, 16) ^ (seed << 16) ^ (fold * 0x9E3779B1)) & 0xFFFFFFFF)
    order = list(range(n))
    rng.shuffle(order)
    return order


class BaseMolWarpTokenizer:
    """HF-compatible base tokenizer over OpenSMILES glyphs."""

    base_vocab: tuple[str, ...] = BASE_GLYPHS
    unk_token: str = DEFAULT_UNK_TOKEN

    def __init__(self) -> None:
        self._tokens: List[str] = list(BASE_GLYPHS)
        self._token_to_id = {tok: idx for idx, tok in enumerate(self._tokens)}
        self._id_to_token = {idx: tok for idx, tok in enumerate(self._tokens)}
        self._closed = False
        self.total_tokens_seen = 0
        self.total_unk = 0
        self.last_tokens_seen = 0
        self.last_unk = 0

    @property
    def base_vocab_size(self) -> int:
        return BASE_VOCAB_SIZE

    @property
    def vocab_size(self) -> int:
        return len(self._tokens)

    @property
    def unk_rate(self) -> float:
        return self.total_unk / self.total_tokens_seen if self.total_tokens_seen else 0.0

    @property
    def last_unk_rate(self) -> float:
        return self.last_unk / self.last_tokens_seen if self.last_tokens_seen else 0.0

    def reset_unk_stats(self) -> None:
        self.total_tokens_seen = 0
        self.total_unk = 0
        self.last_tokens_seen = 0
        self.last_unk = 0

    def _add_token(self, token: str) -> int:
        existing = self._token_to_id.get(token)
        if existing is not None:
            return existing
        idx = len(self._tokens)
        self._tokens.append(token)
        self._token_to_id[token] = idx
        self._id_to_token[idx] = token
        return idx

    def _glyph_lex(self, smiles: str) -> List[str]:
        return _lex_glyphs(smiles)

    def _lex(self, smiles: str) -> List[str]:
        return self._glyph_lex(smiles)

    def _ordered_smiles(self, mol_or_smiles: MolLike) -> str:
        return canonical_smiles(mol_or_smiles, canonical=True)

    def _finalize_tokens(self, tokens: List[str]) -> List[str]:
        self.last_tokens_seen = len(tokens)
        self.last_unk = 0
        self.total_tokens_seen += len(tokens)
        if self._closed:
            unk_id = self._token_to_id.get(self.unk_token)
            if unk_id is None:
                self._add_token(self.unk_token)
            out: List[str] = []
            for token in tokens:
                if token in self._token_to_id:
                    out.append(token)
                else:
                    out.append(self.unk_token)
                    self.last_unk += 1
            self.total_unk += self.last_unk
            return out
        for token in tokens:
            self._add_token(token)
        return tokens

    def encode(self, mol_or_smiles: MolLike) -> List[str]:
        smiles = self._ordered_smiles(mol_or_smiles)
        return self._finalize_tokens(self._lex(smiles))

    def tokenize(self, smiles: str) -> List[str]:
        return self.encode(smiles)

    def decode(self, tokens: Iterable[str]) -> str:
        return "".join(tokens)

    def convert_tokens_to_ids(self, tokens: Iterable[str]) -> List[int]:
        ids: List[int] = []
        for token in tokens:
            token_id = self._token_to_id.get(token)
            if token_id is None:
                if self._closed:
                    token_id = self._token_to_id.get(self.unk_token)
                    if token_id is None:
                        token_id = self._add_token(self.unk_token)
                else:
                    token_id = self._add_token(token)
            ids.append(token_id)
        return ids

    def convert_ids_to_tokens(self, ids: Iterable[int]) -> List[str]:
        return [self._id_to_token.get(int(i), self.unk_token) for i in ids]

    def __call__(self, mol_or_smiles: MolLike) -> List[str]:
        return self.encode(mol_or_smiles)


class OpenSMILESGlyphTokenizer(BaseMolWarpTokenizer):
    """0% ``[UNK]`` OpenSMILES glyph tokenizer with open-vocabulary fallback."""

    pass


OpenSmilesTokenizer = OpenSMILESGlyphTokenizer
SmilesGlyphTokenizer = OpenSMILESGlyphTokenizer
