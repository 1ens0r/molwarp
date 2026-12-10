"""Act I Phase 2 decomposition kill-tests for MolWarp.

This self-contained runner carves a deterministic, Bemis--Murcko
scaffold-disjoint tuning split **strictly** from
``data/processed/<dataset>/train.parquet`` (never ``val.parquet`` and never
``data/locked_test/``), then compares the frozen ``MolWarpTokenizer`` against a
family of decomposition controls that isolate *compression* from *ordering*:

* ``molwarp_v1``                            frozen promoted tokenizer
* ``canonical``                             RDKit canonical isomeric SMILES
* ``canonical_plus_molwarp_vocab``          canonical ordering + MolWarp DP lex
* ``molwarp_order_plus_glyph_vocab``        MolWarp FPS ordering + base glyphs
* ``molwarp_vocab_plus_randomized_order``   randomized ordering + MolWarp DP lex
* ``molwarp_max1_atom``                     <=1-heavy-atom static vocab + FPS
* ``molwarp_vocab_{256,512,1024}``          train-only mined <=2-atom vocab + FPS
* ``length_matched_control``                canonical ordering + generic BPE,
                                            merges tuned to match v1 fertility

Every tokenizer is checked for 100% InChIKey + canonical isomeric SMILES
round-trip bijection on a sample before any training happens.  All variants are
then trained with a matched causal-LM recipe (``MolWarpTransformer``), exact
non-embedding FLOPs accounting, and exact validation bits-per-heavy-atom.

The script writes ``phase2_decomposition.csv``, ``phase2_decomposition.json``
and ``phase2_decomposition.md`` under ``--output-dir``.

Usage::

    uv run python experiments/phase2_decomposition_killtest.py \
        --dataset qm9 --preset tiny --device cpu --max-train-mols 2000 \
        --max-val-mols 256 --max-steps 50

Nothing here modifies ``src/molwarp/tokenizer.py``, ``src/molwarp/measure.py``
or ``tests/invariants/``.
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import os
import random
import sys
import time
from collections import Counter, OrderedDict
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:  # pragma: no cover - pytest already adds it
    sys.path.insert(0, str(SRC_DIR))

from molwarp.baselines import CanonicalSmilesTokenizer  # noqa: E402
from molwarp.flops import FLOPsAccountant  # noqa: E402
from molwarp.measure import compute_distortion  # noqa: E402
from molwarp.models.transformer import MolWarpTransformer  # noqa: E402
from molwarp.opensmiles import (  # noqa: E402
    BASE_GLYPHS,
    BASE_GLYPH_SET,
    BaseMolWarpTokenizer,
    _lex_glyphs,
    canonical_smiles,
    random_order,
)
from molwarp.tokenizer import (  # noqa: E402
    MolWarpTokenizer,
    STATIC_VOCAB,
    _ATOM_RE,
    _BRACKET_TOKENS,
    _adjacency,
    _atom_count,
    _bond_arrays,
    _canonical_mol,
    _dfs,
    _fps_roots,
    _proxy_w,
    _render,
)

__all__ = [
    "DEFAULT_MINE_SIZES",
    "DEFAULT_VARIANT_NAMES",
    "TORTURE_MOLECULES",
    "CanonicalPlusMolwarpVocabTokenizer",
    "LengthMatchedBpeTokenizer",
    "MolwarpMax1AtomTokenizer",
    "MolwarpMinedVocabTokenizer",
    "MolwarpOrderPlusGlyphVocabTokenizer",
    "MolwarpVocabPlusRandomizedOrderTokenizer",
    "TrainingConfig",
    "build_parser",
    "build_variants",
    "carve_tuning_split",
    "main",
    "mean_fertility",
    "mine_fragment_counts",
    "run_decomposition",
    "train_bpe_curve",
    "tune_length_matched",
    "verify_bijection",
]


DEFAULT_MINE_SIZES: tuple[int, ...] = (256, 512, 1024)

DEFAULT_VARIANT_NAMES: tuple[str, ...] = (
    "molwarp_v1",
    "canonical",
    "canonical_plus_molwarp_vocab",
    "molwarp_order_plus_glyph_vocab",
    "molwarp_vocab_plus_randomized_order",
    "molwarp_max1_atom",
    "molwarp_vocab_256",
    "molwarp_vocab_512",
    "molwarp_vocab_1024",
    "length_matched_control",
)

# Molecules covering stereo, E/Z, charges, isotopes, aromatic heterocycles,
# macrocycles, bridged/spiro cages, exocyclic ring-to-ring bonds and salts.
TORTURE_MOLECULES: tuple[str, ...] = (
    "CCO",
    "c1ccccc1",
    "CC(=O)O",
    "C[C@H](N)C(=O)O",
    "C[C@@H](O)[C@H](N)C",
    "C/C=C/C",
    "C/C=C\\C",
    "N[C@@H](Cc1ccccc1)C(=O)O",
    "[NH4+]",
    "CC(=O)[O-]",
    "[Na+].[O-]C(=O)C",
    "[13CH4]",
    "[2H]O[2H]",
    "C1CC2CCC1C2",
    "C1CCC2(CC1)CCCC2",
    "C1CCCCCCCCCCCCCCCCC1",
    "C1CCCCCCCCCCCCCCCCCCCCC1",
    "c1ccc2c(c1)ccc1ccccc12",
    "Cn1cnc2c1c(=O)n(C)c(=O)n2c1ccccc1",
    "C12C3C4C1C5C2C3C45",
    "c1ccc(cc1)-c1ccccc1",
)


# ---------------------------------------------------------------------------
# Canonicalisation / scaffold helpers
# ---------------------------------------------------------------------------
def _canonical_or_none(smiles: Any) -> str | None:
    if smiles is None:
        return None
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def _heavy_atom_count(smiles: str) -> int:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return 1
    return max(int(mol.GetNumHeavyAtoms()), 1)


def _inchikey(smiles: str) -> str:
    from rdkit.Chem import inchi

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""
    return inchi.MolToInchiKey(mol)


def _murcko_scaffold(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    except Exception:  # noqa: BLE001 - odd molecules have no ring scaffold
        return ""


def _scaffold_group_key(smiles: str) -> str:
    """Scaffold group key with acyclic molecules kept as singletons.

    Acyclic molecules share the empty Murcko scaffold, so grouping them by the
    raw scaffold string would collapse the whole acyclic population into one
    giant group.  Following ``experiments/download_datasets.py`` we key each
    acyclic molecule by its canonical SMILES instead; ring-system scaffolds are
    still grouped whole, which is what makes the split scaffold-disjoint.
    """

    scaffold = _murcko_scaffold(smiles)
    if scaffold:
        return "scaffold:" + scaffold
    return "acyclic:" + smiles


def _dedup_canonical(smiles: Iterable[Any]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for raw in smiles:
        canonical = _canonical_or_none(raw)
        if not canonical or canonical in seen:
            continue
        seen.add(canonical)
        out.append(canonical)
    return out


def carve_tuning_split(
    smiles: Iterable[Any],
    *,
    val_frac: float = 0.1,
    seed: int = 0,
) -> dict[str, Any]:
    """Deterministically carve a scaffold-disjoint ``tune_train``/``tune_val``.

    The split is built only from the supplied training molecules.  Whole
    scaffold groups (acyclic molecules are singleton groups) are assigned to
    ``tune_val`` until the requested fraction is reached, so no scaffold can
    appear in both splits.
    """

    unique = _dedup_canonical(smiles)
    if len(unique) < 2:
        raise ValueError("Need at least two unique molecules to carve a split.")

    groups: dict[str, list[int]] = {}
    for idx, smi in enumerate(unique):
        groups.setdefault(_scaffold_group_key(smi), []).append(idx)

    group_keys = sorted(groups)
    random.Random(int(seed)).shuffle(group_keys)

    target_val = max(1, int(round(len(unique) * float(val_frac))))
    val_idx: set[int] = set()
    for key in group_keys:
        if len(val_idx) >= target_val:
            break
        val_idx.update(groups[key])

    if not val_idx or len(val_idx) >= len(unique):
        # ``val_frac`` must leave both sides populated.  Rebuild greedily using
        # the smallest whole groups so a single dominant scaffold cannot swallow
        # the entire split.
        ordered = sorted(groups.items(), key=lambda kv: (len(kv[1]), kv[0]))
        val_idx = set()
        for _, members in ordered:
            if len(val_idx) + len(members) >= len(unique):
                continue
            val_idx.update(members)
            if len(val_idx) >= target_val:
                break
        if not val_idx:
            raise ValueError("Unable to carve a non-empty scaffold-disjoint split.")

    tune_train = [smi for i, smi in enumerate(unique) if i not in val_idx]
    tune_val = [smi for i, smi in enumerate(unique) if i in val_idx]
    if not tune_train or not tune_val:
        raise ValueError("Scaffold split produced an empty side.")

    train_keys = {_scaffold_group_key(smi) for smi in tune_train}
    val_keys = {_scaffold_group_key(smi) for smi in tune_val}
    train_scaffolds = {s for s in (_murcko_scaffold(x) for x in tune_train) if s}
    val_scaffolds = {s for s in (_murcko_scaffold(x) for x in tune_val) if s}
    train_keys_canonical = set(tune_train)
    val_keys_canonical = set(tune_val)
    train_inchikeys = {_inchikey(smi) for smi in tune_train}
    val_inchikeys = {_inchikey(smi) for smi in tune_val}

    info = {
        "num_unique": len(unique),
        "num_train": len(tune_train),
        "num_val": len(tune_val),
        "num_groups": len(groups),
        "val_frac_requested": float(val_frac),
        "val_frac_actual": len(tune_val) / len(unique),
        "group_overlap": len(train_keys & val_keys),
        "scaffold_overlap": len(train_scaffolds & val_scaffolds),
        "canonical_overlap": len(train_keys_canonical & val_keys_canonical),
        "inchikey_overlap": len(train_inchikeys & val_inchikeys),
    }
    if (
        info["group_overlap"]
        or info["scaffold_overlap"]
        or info["canonical_overlap"]
        or info["inchikey_overlap"]
    ):
        raise RuntimeError(f"LEAKAGE DETECTED during tuning-split carve: {info}")

    return {"tune_train": tune_train, "tune_val": tune_val, "info": info}


# ---------------------------------------------------------------------------
# Custom DP lexing / FPS ordering
# ---------------------------------------------------------------------------
def _optimal_lex_custom(
    text: str,
    vocab: frozenset[str],
    lengths: Sequence[int],
    base_vocab: frozenset[str] = BASE_GLYPH_SET,
) -> list[str]:
    """Minimum-token DP lexer over an arbitrary closed vocabulary."""

    n = len(text)
    if n == 0:
        return []
    base_lengths = tuple(sorted({len(t) for t in BASE_GLYPHS}, reverse=True))
    inf = n + 1
    dp = [inf] * (n + 1)
    choice: list[str] = [""] * (n + 1)
    dp[n] = 0
    for i in range(n - 1, -1, -1):
        best = inf
        best_tok = ""
        for length in lengths:
            if i + length <= n and text[i : i + length] in vocab:
                cost = 1 + dp[i + length]
                if cost < best:
                    best = cost
                    best_tok = text[i : i + length]
        if best_tok == "":
            for length in base_lengths:
                if i + length <= n and text[i : i + length] in base_vocab:
                    best = 1 + dp[i + length]
                    best_tok = text[i : i + length]
                    break
        if best_tok == "":
            best = 1 + dp[i + 1]
            best_tok = text[i]
        dp[i] = best
        choice[i] = best_tok
    tokens: list[str] = []
    i = 0
    while i < n:
        token = choice[i]
        tokens.append(token)
        i += len(token)
    return tokens


def _atom_positions(smiles: str, tokens: Sequence[str]) -> np.ndarray:
    starts: list[int] = []
    cursor = 0
    for token in tokens:
        starts.append(cursor)
        cursor += len(token)
    positions = [
        bisect.bisect_right(starts, m.start()) - 1 for m in _ATOM_RE.finditer(smiles)
    ]
    return np.asarray(positions, dtype=np.float64)


def _fps_best_tokens(mol, lex: Callable[[str], list[str]]) -> list[str]:
    """MolWarpTokenizer's FPS W*-proxy order search with a pluggable lexer."""

    adj = _adjacency(mol)
    orders: list[list[int]] = [
        [int(r) for r in Chem.CanonicalRankAtoms(mol, breakTies=True)]
    ]
    for root in _fps_roots(adj, MolWarpTokenizer._FPS_ROOTS):
        orders.append(_dfs(adj, root))
    best_tokens: list[str] = []
    best_proxy: float | None = None
    seen_orders: set[tuple[int, ...]] = set()
    seen_smiles: set[str] = set()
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
        tokens = lex(smiles)
        score = _proxy_w(arrays, _atom_positions(smiles, tokens))
        if best_proxy is None or score < best_proxy:
            best_proxy = score
            best_tokens = tokens
    return best_tokens


class _StaticVocabTokenizer(BaseMolWarpTokenizer):
    """Closed custom-vocabulary tokenizer with deterministic DP lexing."""

    variant_name = "static"

    def __init__(self, vocab: Iterable[str]) -> None:
        super().__init__()
        self.vocab_tokens = tuple(sorted(set(vocab)))
        for token in self.vocab_tokens:
            self._add_token(token)
        self._closed = True
        self._vocab_set = frozenset(self.vocab_tokens)
        self._lengths = tuple(sorted({len(t) for t in self.vocab_tokens}, reverse=True))

    def lex(self, smiles: str) -> list[str]:
        return _optimal_lex_custom(smiles, self._vocab_set, self._lengths)

    def _best_tokens(self, mol) -> list[str]:
        return _fps_best_tokens(mol, self.lex)

    def encode(self, mol_or_smiles) -> list[str]:
        mol = _canonical_mol(mol_or_smiles)
        return self._finalize_tokens(self._best_tokens(mol))


class CanonicalPlusMolwarpVocabTokenizer(_StaticVocabTokenizer):
    """Canonical ordering + the frozen MolWarp static vocabulary/DP lexer."""

    variant_name = "canonical_plus_molwarp_vocab"

    def __init__(self) -> None:
        super().__init__(STATIC_VOCAB)

    def _best_tokens(self, mol) -> list[str]:
        return self.lex(canonical_smiles(mol, canonical=True))


class MolwarpOrderPlusGlyphVocabTokenizer(_StaticVocabTokenizer):
    """MolWarp FPS ordering + plain OpenSMILES glyph vocabulary (no merges)."""

    variant_name = "molwarp_order_plus_glyph_vocab"

    def __init__(self) -> None:
        super().__init__(tuple(BASE_GLYPHS) + ("[UNK]",))

    def _best_tokens(self, mol) -> list[str]:
        return _fps_best_tokens(mol, self._glyph_lex)


class MolwarpVocabPlusRandomizedOrderTokenizer(_StaticVocabTokenizer):
    """Seeded randomized SMILES ordering + MolWarp static vocabulary/DP lexer."""

    variant_name = "molwarp_vocab_plus_randomized_order"

    def __init__(self, seed: int = 0) -> None:
        super().__init__(STATIC_VOCAB)
        self.seed = int(seed)

    def _best_tokens(self, mol) -> list[str]:
        smi = canonical_smiles(mol, canonical=True)
        order = random_order(smi, mol.GetNumAtoms(), self.seed, 0)
        rendered = _render(mol, order)
        return self.lex(rendered)


def _max1_vocab() -> tuple[str, ...]:
    extra = {t for t in STATIC_VOCAB if _atom_count(t) <= 1}
    return tuple(sorted(set(BASE_GLYPHS) | set(_BRACKET_TOKENS) | extra | {"[UNK]"}))


class MolwarpMax1AtomTokenizer(_StaticVocabTokenizer):
    """Static vocabulary restricted to at most one heavy atom per token + FPS."""

    variant_name = "molwarp_max1_atom"

    def __init__(self) -> None:
        super().__init__(_max1_vocab())


class MolwarpMinedVocabTokenizer(_StaticVocabTokenizer):
    """Train-only mined <=2-heavy-atom fragment vocabulary + FPS ordering."""

    def __init__(self, vocab: Iterable[str], *, size: int | None = None) -> None:
        super().__init__(vocab)
        self.target_size = int(size) if size is not None else len(self.vocab_tokens)
        self.variant_name = f"molwarp_vocab_{self.target_size}"


# ---------------------------------------------------------------------------
# Train-only <=2-heavy-atom fragment mining
# ---------------------------------------------------------------------------
def _split_units(smiles: str) -> list[str]:
    units: list[str] = []
    i = 0
    n = len(smiles)
    while i < n:
        match = _ATOM_RE.match(smiles, i)
        if match is not None and match.end() > i:
            units.append(match.group(0))
            i = match.end()
        else:
            units.append(smiles[i])
            i += 1
    return units


def mine_fragment_counts(smiles: Iterable[str], *, max_chars: int = 16) -> Counter[str]:
    """Count contiguous <=2-heavy-atom fragments from a training corpus."""

    counts: Counter[str] = Counter()
    for raw in smiles:
        smiles_str = str(raw)
        units = _split_units(smiles_str)
        n = len(units)
        for start in range(n):
            atoms = 0
            fragment = ""
            for j in range(start, n):
                unit = units[j]
                fragment += unit
                atoms += _atom_count(unit)
                if atoms > 2 or len(fragment) > max_chars:
                    break
                if atoms >= 1 and len(fragment) >= 2:
                    counts[fragment] += 1
    return counts


def mined_vocab_from_counts(
    counts: Mapping[str, int], target_size: int
) -> tuple[str, ...]:
    vocab: set[str] = set(BASE_GLYPHS)
    vocab.add("[UNK]")
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], -len(kv[0]), kv[0]))
    for token, _ in ranked:
        if len(vocab) >= int(target_size):
            break
        if token in vocab:
            continue
        if _atom_count(token) <= 2:
            vocab.add(token)
    return tuple(sorted(vocab))


# ---------------------------------------------------------------------------
# Length-matched generic BPE control
# ---------------------------------------------------------------------------
def _merge_pair_seq(
    sequence: Sequence[str], pair: tuple[str, str], new_token: str
) -> list[str]:
    out: list[str] = []
    i = 0
    while i < len(sequence):
        if (
            i < len(sequence) - 1
            and sequence[i] == pair[0]
            and sequence[i + 1] == pair[1]
        ):
            out.append(new_token)
            i += 2
        else:
            out.append(sequence[i])
            i += 1
    return out


def train_bpe_curve(
    corpus: Sequence[str],
    heavy: Sequence[int],
    *,
    max_merges: int = 2048,
    min_pair_count: int = 2,
) -> tuple[list[tuple[tuple[str, str], str]], list[float], list[int]]:
    """One generic-BPE training pass recording fertility after every merge.

    Returns ``(merge_list, mean_fertility_curve, token_count_curve)``.  This is
    the standard frequency-ranked generic BPE merge rule used by
    ``molwarp.baselines._BPETokenizer`` (highest count, lexicographic tie-break),
    with an optional ``min_pair_count`` floor.
    """

    sequences = [_lex_glyphs(smi) for smi in corpus]
    if not sequences:
        return [], [0.0], [0]
    heavy_list = [max(int(h), 1) for h in heavy]
    merge_list: list[tuple[tuple[str, str], str]] = []
    token_curve = [sum(len(seq) for seq in sequences)]

    def _mean_fertility() -> float:
        total = 0.0
        for seq, atoms in zip(sequences, heavy_list):
            total += len(seq) / atoms
        return total / len(sequences)

    mean_curve = [_mean_fertility()]
    for _ in range(max(0, int(max_merges))):
        counts: Counter[tuple[str, str]] = Counter()
        for seq in sequences:
            for a, b in zip(seq, seq[1:]):
                counts[(a, b)] += 1
        eligible = [
            pair for pair, count in counts.items() if count >= int(min_pair_count)
        ]
        if not eligible:
            break
        pair = min(eligible, key=lambda p: (-counts[p], p))
        new_token = pair[0] + pair[1]
        merge_list.append((pair, new_token))
        sequences = [_merge_pair_seq(seq, pair, new_token) for seq in sequences]
        token_curve.append(sum(len(seq) for seq in sequences))
        mean_curve.append(_mean_fertility())
    return merge_list, mean_curve, token_curve


class LengthMatchedBpeTokenizer(BaseMolWarpTokenizer):
    """Canonical-ordering generic BPE with a fixed, pre-trained merge list."""

    variant_name = "length_matched_control"

    def __init__(self, merge_list: Sequence[tuple[tuple[str, str], str]]) -> None:
        super().__init__()
        self._merge_list = list(merge_list)
        self._merges: dict[tuple[str, str], int] = {}
        for rank, (pair, new_token) in enumerate(self._merge_list):
            self._merges[pair] = rank
            self._add_token(new_token)
        self._closed = False
        self.name = self.variant_name

    def _apply_bpe(self, glyphs: Sequence[str]) -> list[str]:
        tokens = list(glyphs)
        while True:
            best_pos = -1
            best_rank: int | None = None
            for i in range(len(tokens) - 1):
                rank = self._merges.get((tokens[i], tokens[i + 1]))
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_pos = i
            if best_pos < 0:
                break
            tokens[best_pos : best_pos + 2] = [tokens[best_pos] + tokens[best_pos + 1]]
        return tokens

    def _lex(self, smiles: str) -> list[str]:
        return self._apply_bpe(self._glyph_lex(smiles))


def mean_fertility(
    tokenizer: BaseMolWarpTokenizer,
    smiles: Sequence[str],
    heavy: Sequence[int] | None = None,
) -> float:
    if not smiles:
        return 0.0
    if heavy is None:
        heavy = [_heavy_atom_count(smi) for smi in smiles]
    total = 0.0
    for smi, atoms in zip(smiles, heavy):
        total += len(tokenizer.encode(smi)) / max(int(atoms), 1)
    return total / len(smiles)


def tune_length_matched(
    train_smiles: Sequence[Any],
    molwarp_v1: BaseMolWarpTokenizer,
    *,
    max_merges: int = 2048,
    tol: float = 0.02,
) -> tuple[LengthMatchedBpeTokenizer, dict[str, Any]]:
    """Tune a canonical-ordering generic BPE to match MolWarp fertility.

    A single BPE training pass records mean fertility after every merge; a
    binary search over that tune-train fertility curve picks the merge count,
    which is then verified with the actual tokenizer (with a tiny local sweep to
    absorb discrete-merge rounding).
    """

    corpus = _dedup_canonical(train_smiles)
    if not corpus:
        raise ValueError("Cannot length-match on an empty corpus.")
    heavy = [_heavy_atom_count(smi) for smi in corpus]
    target = mean_fertility(molwarp_v1, corpus, heavy)

    def _attempt(min_pair_count: int):
        merge_list, mean_curve, token_curve = train_bpe_curve(
            corpus,
            heavy,
            max_merges=max_merges,
            min_pair_count=min_pair_count,
        )
        if not merge_list:
            return None

        lo, hi = 0, len(mean_curve) - 1
        best_idx = 0
        best_diff = math.inf
        while lo <= hi:
            mid = (lo + hi) // 2
            diff = abs(mean_curve[mid] - target) / max(target, 1e-12)
            if diff < best_diff:
                best_diff = diff
                best_idx = mid
            if mean_curve[mid] > target:
                lo = mid + 1
            elif mean_curve[mid] < target:
                hi = mid - 1
            else:
                break

        # Verify with the realised tokenizer and sweep nearby merge counts
        # because the greedy training curve can differ marginally from
        # ``_apply_bpe``.
        best_tok: LengthMatchedBpeTokenizer | None = None
        best_m = best_idx
        lo_m = max(0, best_idx - 32)
        hi_m = min(len(merge_list), best_idx + 32)
        for m in range(lo_m, hi_m + 1):
            candidate = LengthMatchedBpeTokenizer(merge_list[:m])
            fert = mean_fertility(candidate, corpus, heavy)
            diff = abs(fert - target) / max(target, 1e-12)
            if diff < best_diff:
                best_diff = diff
                best_m = m
                best_tok = candidate
        if best_tok is None:
            best_tok = LengthMatchedBpeTokenizer(merge_list[:best_m])
        control_fertility = mean_fertility(best_tok, corpus, heavy)
        rel_diff = abs(control_fertility - target) / max(target, 1e-12)
        info = {
            "target_fertility": float(target),
            "control_fertility": float(control_fertility),
            "rel_diff": float(rel_diff),
            "tolerance": float(tol),
            "merges": int(best_m),
            "max_merges": int(max_merges),
            "min_pair_count": int(min_pair_count),
            "curve_len": int(len(mean_curve)),
            "final_vocab_size": int(best_tok.vocab_size),
            "token_curve_at_best": int(token_curve[best_m])
            if best_m < len(token_curve)
            else 0,
        }
        return best_tok, info

    # Standard generic BPE skips singleton pairs; if that cannot span the
    # requested fertility on a tiny corpus, fall back to count>=1 merges (a
    # valid generic BPE convention) rather than fail the length-control.
    best_result = None
    for min_pair_count in (2, 1):
        attempt = _attempt(min_pair_count)
        if attempt is None:
            continue
        if best_result is None or attempt[1]["rel_diff"] < best_result[1]["rel_diff"]:
            best_result = attempt
        if attempt[1]["rel_diff"] <= float(tol):
            break

    if best_result is None:
        raise AssertionError("Generic BPE produced no merges; cannot length-match.")
    best_tok, info = best_result
    if info["rel_diff"] > float(tol):
        raise AssertionError(
            "Length-matched control failed the +/-2% fertility contract: "
            f"target={info['target_fertility']:.6f} "
            f"control={info['control_fertility']:.6f} "
            f"rel_diff={info['rel_diff']:.4f} tol={tol}"
        )
    best_tok.length_match_info = info
    return best_tok, info


# ---------------------------------------------------------------------------
# Variant assembly
# ---------------------------------------------------------------------------
def _parse_variant_names(names: Sequence[str] | None) -> list[str]:
    if not names:
        return list(DEFAULT_VARIANT_NAMES)
    parsed: list[str] = []
    for name in names:
        for part in str(name).split(","):
            part = part.strip()
            if part and part.lower() not in ("all", "*"):
                parsed.append(part)
    return parsed or list(DEFAULT_VARIANT_NAMES)


def build_variants(
    train_smiles: Sequence[Any],
    *,
    names: Sequence[str] | None = None,
    seed: int = 0,
    mine_sizes: Sequence[int] = DEFAULT_MINE_SIZES,
    max_merges: int = 2048,
    length_match_tol: float = 0.02,
) -> OrderedDict[str, BaseMolWarpTokenizer]:
    """Instantiate the requested decomposition controls (all fit on train only)."""

    requested = _parse_variant_names(names)
    valid = set(DEFAULT_VARIANT_NAMES)
    unknown = [name for name in requested if name not in valid]
    if unknown:
        raise ValueError(f"Unknown variant name(s): {unknown}; valid={sorted(valid)}")

    corpus = _dedup_canonical(train_smiles)
    variants: OrderedDict[str, BaseMolWarpTokenizer] = OrderedDict()

    if "molwarp_v1" in requested:
        variants["molwarp_v1"] = MolWarpTokenizer()
    if "canonical" in requested:
        variants["canonical"] = CanonicalSmilesTokenizer()
    if "canonical_plus_molwarp_vocab" in requested:
        variants["canonical_plus_molwarp_vocab"] = CanonicalPlusMolwarpVocabTokenizer()
    if "molwarp_order_plus_glyph_vocab" in requested:
        variants["molwarp_order_plus_glyph_vocab"] = (
            MolwarpOrderPlusGlyphVocabTokenizer()
        )
    if "molwarp_vocab_plus_randomized_order" in requested:
        variants["molwarp_vocab_plus_randomized_order"] = (
            MolwarpVocabPlusRandomizedOrderTokenizer(seed=seed)
        )
    if "molwarp_max1_atom" in requested:
        variants["molwarp_max1_atom"] = MolwarpMax1AtomTokenizer()

    requested_mined = [
        int(size)
        for size in mine_sizes
        if f"molwarp_vocab_{int(size)}" in requested
    ]
    missing_mined = [
        name
        for name in requested
        if name.startswith("molwarp_vocab_")
        and name
        not in {
            "molwarp_vocab_plus_randomized_order",
            *(f"molwarp_vocab_{int(size)}" for size in requested_mined),
        }
    ]
    if missing_mined:
        raise ValueError(
            f"Mined-vocab variant(s) {missing_mined} require matching --mine-sizes."
        )
    if requested_mined:
        counts = mine_fragment_counts(corpus)
        for size in sorted(set(requested_mined)):
            vocab = mined_vocab_from_counts(counts, size)
            variants[f"molwarp_vocab_{size}"] = MolwarpMinedVocabTokenizer(
                vocab, size=size
            )

    if "length_matched_control" in requested:
        v1 = variants.get("molwarp_v1")
        if v1 is None:
            v1 = MolWarpTokenizer()
        tokenizer, _info = tune_length_matched(
            corpus,
            v1,
            max_merges=max_merges,
            tol=length_match_tol,
        )
        variants["length_matched_control"] = tokenizer

    ordered: OrderedDict[str, BaseMolWarpTokenizer] = OrderedDict()
    for name in DEFAULT_VARIANT_NAMES:
        if name in variants:
            tokenizer = variants[name]
            tokenizer.variant_name = name
            ordered[name] = tokenizer
    return ordered


# ---------------------------------------------------------------------------
# Bijection verification
# ---------------------------------------------------------------------------
def verify_bijection(
    tokenizer: BaseMolWarpTokenizer,
    smiles: Sequence[str],
    *,
    variant_name: str | None = None,
) -> dict[str, Any]:
    """Check InChIKey + canonical isomeric SMILES round-trip on ``smiles``."""

    name = variant_name or getattr(tokenizer, "variant_name", type(tokenizer).__name__)
    checked = 0
    failures: list[dict[str, Any]] = []
    for smi in smiles:
        original = _canonical_or_none(smi)
        if original is None:
            continue
        tokens = tokenizer.encode(original)
        if not tokens:
            failures.append({"smiles": original, "reason": "empty tokens"})
            continue
        decoded = tokenizer.decode(tokens)
        decoded_canonical = _canonical_or_none(decoded)
        checked += 1
        if decoded_canonical != original:
            failures.append(
                {
                    "smiles": original,
                    "decoded": decoded,
                    "decoded_canonical": decoded_canonical,
                    "reason": "canonical smiles mismatch",
                }
            )
            continue
        if _inchikey(original) != _inchikey(decoded_canonical):
            failures.append(
                {"smiles": original, "decoded": decoded, "reason": "inchikey mismatch"}
            )
            continue
        if "[UNK]" in tokens:
            failures.append({"smiles": original, "reason": "[UNK] emitted"})
    if failures:
        raise AssertionError(
            f"Bijection failure for {name}: {len(failures)}/{checked} molecules; "
            f"first={failures[0]}"
        )
    return {"variant": name, "num_checked": checked, "failures": 0}


# ---------------------------------------------------------------------------
# Metrics and training
# ---------------------------------------------------------------------------
def tokenizer_metrics(
    tokenizer: BaseMolWarpTokenizer,
    smiles: Sequence[str],
    heavy: Sequence[int],
    *,
    n_confs: int = 1,
    seed: int = 42,
    conformer_cache: dict[Any, Any] | None = None,
) -> dict[str, float]:
    fertilities: list[float] = []
    seq_lens: list[float] = []
    w_values: list[float] = []
    w2d_values: list[float] = []
    w3d_values: list[float] = []
    cutwidths: list[float] = []
    edge_spans: list[float] = []

    for smi in smiles:
        tokens = tokenizer.encode(smi)
        atoms = _heavy_atom_count(smi)
        seq_lens.append(float(len(tokens)))
        fertilities.append(float(len(tokens)) / max(atoms, 1))
        distortion = compute_distortion(
            smi,
            tokens,
            n_confs=max(int(n_confs), 1),
            seed=int(seed),
            conformer_cache=conformer_cache,
        )
        w_values.append(float(distortion["molwarp_distortion_W"]))
        w2d_values.append(float(distortion["molwarp_w_2d"]))
        w3d_values.append(float(distortion["molwarp_w_3d"]))
        cutwidths.append(float(distortion["norm_cutwidth"]))
        edge_spans.append(float(distortion["norm_edge_span"]))

    def _mean(values: Sequence[float]) -> float:
        return float(np.mean(values)) if values else 0.0

    return {
        "mean_fertility": _mean(fertilities),
        "mean_seq_len": _mean(seq_lens),
        "mean_w": _mean(w_values),
        "mean_w_2d": _mean(w2d_values),
        "mean_w_3d": _mean(w3d_values),
        "mean_norm_cutwidth": _mean(cutwidths),
        "mean_norm_edge_span": _mean(edge_spans),
        "num_eval_molecules": float(len(smiles)),
    }


class TokenCodec:
    """Uniform token-string <-> id interface over a molwarp tokenizer."""

    SPECIALS: tuple[str, ...] = ("<pad>", "<bos>", "<eos>", "<unk>")

    def __init__(self, tokenizer: BaseMolWarpTokenizer) -> None:
        self.tokenizer = tokenizer
        self.token_to_id: dict[str, int] = {}
        self.id_to_token: dict[int, str] = {}
        for token in self.SPECIALS:
            self._add(token)
        for token in getattr(tokenizer, "_tokens", []):
            self._add(str(token))

    def _add(self, token: str) -> int:
        existing = self.token_to_id.get(token)
        if existing is not None:
            return existing
        idx = len(self.token_to_id)
        self.token_to_id[token] = idx
        self.id_to_token[idx] = token
        return idx

    @property
    def pad_id(self) -> int:
        return self.token_to_id["<pad>"]

    @property
    def bos_id(self) -> int:
        return self.token_to_id["<bos>"]

    @property
    def eos_id(self) -> int:
        return self.token_to_id["<eos>"]

    @property
    def unk_id(self) -> int:
        return self.token_to_id["<unk>"]

    @property
    def vocab_size(self) -> int:
        return len(self.token_to_id)

    def encode_ids(self, smiles: str) -> list[int]:
        tokens = self.tokenizer.encode(smiles)
        ids = [self.token_to_id.get(tok, self.unk_id) for tok in tokens]
        return [self.bos_id] + ids + [self.eos_id]

    def decode_ids(self, ids: Sequence[int]) -> str:
        tokens = [
            self.id_to_token.get(int(i), "<unk>")
            for i in ids
            if self.id_to_token.get(int(i)) not in self.SPECIALS
        ]
        return self.tokenizer.decode(tokens)


def _pad_batch(ids_list: Sequence[Sequence[int]], pad_id: int):
    import torch

    max_len = max(len(x) for x in ids_list)
    input_ids = torch.full((len(ids_list), max_len), pad_id, dtype=torch.long)
    attention = torch.zeros((len(ids_list), max_len), dtype=torch.long)
    for i, seq in enumerate(ids_list):
        input_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
        attention[i, : len(seq)] = 1
    return input_ids, attention


def _iter_batches(
    examples: Sequence[tuple[list[int], int]],
    *,
    batch_size: int,
    batch_tokens: int | None,
    seed: int,
    shuffle: bool,
):
    idx = list(range(len(examples)))
    if shuffle:
        random.Random(int(seed)).shuffle(idx)
    if batch_tokens and batch_tokens > 0:
        current: list[int] = []
        budget = 0
        for i in idx:
            length = len(examples[i][0])
            if current and budget + length > int(batch_tokens):
                yield [examples[j] for j in current]
                current = []
                budget = 0
            current.append(i)
            budget += length
        if current:
            yield [examples[j] for j in current]
        return
    size = max(int(batch_size), 1)
    for start in range(0, len(idx), size):
        yield [examples[j] for j in idx[start : start + size]]


def _build_examples(
    smiles: Sequence[str],
    tokenizer: BaseMolWarpTokenizer,
    codec: TokenCodec,
    max_seq_len: int,
) -> list[tuple[list[int], int]]:
    examples: list[tuple[list[int], int]] = []
    for smi in smiles:
        ids = codec.encode_ids(smi)
        if len(ids) > max_seq_len:
            ids = ids[:max_seq_len]
            ids[-1] = codec.eos_id
        examples.append((ids, _heavy_atom_count(smi)))
    return examples


def _non_embedding_parameters(model: Any) -> int:
    total = 0
    for name, param in model.named_parameters():
        if name.startswith("embedding."):
            continue
        total += int(param.numel())
    return total


def _batch_flops(
    param_count: int, n_layers: int, d_model: int, lengths: Sequence[int]
) -> float:
    n_tokens = int(sum(lengths))
    attention_seq_sq = float(sum(int(L) * int(L) for L in lengths))
    return (
        6.0 * float(param_count) * float(n_tokens)
        + 12.0 * float(n_layers) * float(d_model) * attention_seq_sq
    )


def _evaluate_val_bp_atom(
    model: MolWarpTransformer,
    examples: Sequence[tuple[list[int], int]],
    codec: TokenCodec,
    *,
    batch_size: int,
    batch_tokens: int | None,
    device: Any,
) -> float:
    import torch
    import torch.nn.functional as F

    model.eval()
    total_bits = 0.0
    total_atoms = 0
    with torch.no_grad():
        for batch in _iter_batches(
            examples,
            batch_size=batch_size,
            batch_tokens=batch_tokens,
            seed=0,
            shuffle=False,
        ):
            ids_list = [item[0] for item in batch]
            atoms = [item[1] for item in batch]
            input_ids, attention = _pad_batch(ids_list, codec.pad_id)
            input_ids = input_ids.to(device)
            attention = attention.to(device)
            inp = input_ids[:, :-1]
            labels = input_ids[:, 1:].clone()
            labels[attention[:, 1:] == 0] = -100
            logits = model(inp, attention_mask=attention[:, :-1])
            bits = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                labels.reshape(-1),
                ignore_index=-100,
                reduction="sum",
            ) / math.log(2.0)
            total_bits += float(bits.item())
            total_atoms += int(sum(atoms))
    return total_bits / max(total_atoms, 1)


def train_variant(
    tokenizer: BaseMolWarpTokenizer,
    train_smiles: Sequence[str],
    val_smiles: Sequence[str],
    config: "TrainingConfig",
) -> dict[str, float]:
    import torch

    device = torch.device(config.device)
    torch.manual_seed(int(config.seed))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(config.seed))
        torch.backends.cudnn.deterministic = True

    codec = TokenCodec(tokenizer)
    train_examples = _build_examples(
        train_smiles, tokenizer, codec, config.max_seq_len
    )
    val_examples = _build_examples(val_smiles, tokenizer, codec, config.max_seq_len)
    if not train_examples or not val_examples:
        raise RuntimeError("Empty train or validation examples after tokenization.")

    model = MolWarpTransformer.from_preset(
        config.preset,
        vocab_size=codec.vocab_size,
        max_seq_len=config.max_seq_len,
    ).to(device)
    total_params = int(model.param_count)
    non_emb_params = _non_embedding_parameters(model)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(config.lr), weight_decay=0.01
    )
    accountant = FLOPsAccountant(
        param_count=non_emb_params,
        n_layers=model.n_layers,
        d_model=model.d_model,
    )

    deadline = time.time() + max(float(config.budget_sec), 1.0)
    step = 0
    epoch = 0
    stop_reason = "max_steps"
    model.train()
    while step < int(config.max_steps) and time.time() < deadline:
        epoch += 1
        for batch in _iter_batches(
            train_examples,
            batch_size=config.batch_size,
            batch_tokens=config.batch_tokens,
            seed=int(config.seed) + epoch,
            shuffle=True,
        ):
            ids_list = [item[0] for item in batch]
            input_ids, attention = _pad_batch(ids_list, codec.pad_id)
            input_ids = input_ids.to(device)
            attention = attention.to(device)
            inp = input_ids[:, :-1]
            labels = input_ids[:, 1:].clone()
            step_attention = attention[:, :-1]
            labels[step_attention == 0] = -100

            lengths = [int(v) for v in step_attention.sum(dim=-1).tolist()]
            projected = _batch_flops(
                non_emb_params, model.n_layers, model.d_model, lengths
            )
            if (
                config.iso_flops is not None
                and config.iso_flops > 0
                and accountant.num_steps > 0
                and accountant.total_flops + projected > float(config.iso_flops)
            ):
                stop_reason = "iso_flops"
                break

            optimizer.zero_grad(set_to_none=True)
            logits = model(inp, attention_mask=step_attention)
            loss = model.lm_loss(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            accountant.record_step(inp.shape[0], inp.shape[1], step_attention)
            step += 1
            if step >= int(config.max_steps):
                stop_reason = "max_steps"
                break
        else:
            continue
        break

    val_bp_atom = _evaluate_val_bp_atom(
        model,
        val_examples,
        codec,
        batch_size=config.batch_size,
        batch_tokens=config.batch_tokens,
        device=device,
    )
    summary = accountant.summary()
    tokens_processed = float(accountant.tokens_processed)
    steps = int(accountant.num_steps)
    return {
        "val_bp_atom": float(val_bp_atom),
        "total_flops": float(accountant.total_flops),
        "linear_flops": float(accountant.linear_flops),
        "attention_flops": float(accountant.attention_flops),
        "optimizer_steps": float(steps),
        "tokens_processed": tokens_processed,
        "mean_tokens_per_step": tokens_processed / steps if steps else 0.0,
        "param_count_total": float(total_params),
        "param_count_non_embedding": float(non_emb_params),
        "model_vocab_size": float(codec.vocab_size),
        "train_examples": float(len(train_examples)),
        "val_examples": float(len(val_examples)),
        "stop_reason_code": 0.0,
        "_stop_reason": stop_reason,
    }


class TrainingConfig:
    """Lightweight training configuration shared by CLI and tests."""

    def __init__(
        self,
        *,
        preset: str = "tiny",
        device: str = "cpu",
        batch_size: int = 32,
        batch_tokens: int | None = None,
        lr: float = 3e-4,
        seed: int = 0,
        max_seq_len: int = 256,
        max_steps: int = 100,
        iso_flops: float | None = None,
        budget_sec: float = 3600.0,
    ) -> None:
        if preset not in MolWarpTransformer.PRESETS:
            raise ValueError(f"Unknown preset={preset!r}")
        self.preset = preset
        self.device = device
        self.batch_size = int(batch_size)
        self.batch_tokens = int(batch_tokens) if batch_tokens else None
        self.lr = float(lr)
        self.seed = int(seed)
        self.max_seq_len = int(max_seq_len)
        self.max_steps = int(max_steps)
        self.iso_flops = None if iso_flops is None else float(iso_flops)
        self.budget_sec = float(budget_sec)


# ---------------------------------------------------------------------------
# Orchestration / artifact writing
# ---------------------------------------------------------------------------
def _safe_gain(a: float | None, b: float | None) -> float | None:
    if a is None or b is None:
        return None
    return float(a) - float(b)


def _safe_share(num: float | None, den: float | None) -> float | None:
    if num is None or den is None or abs(float(den)) < 1e-12:
        return None
    return float(num) / float(den)


def _attribution(results: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    def bp(name: str) -> float | None:
        row = results.get(name)
        return None if row is None else float(row["val_bp_atom"])

    canonical = bp("canonical")
    v1 = bp("molwarp_v1")
    compression_gain = _safe_gain(canonical, bp("canonical_plus_molwarp_vocab"))
    ordering_gain = _safe_gain(canonical, bp("molwarp_order_plus_glyph_vocab"))
    v1_total_gain = _safe_gain(canonical, v1)
    vs_length_matched = _safe_gain(bp("length_matched_control"), v1)

    interaction_gain = None
    if (
        v1_total_gain is not None
        and compression_gain is not None
        and ordering_gain is not None
    ):
        interaction_gain = v1_total_gain - compression_gain - ordering_gain

    explained = None
    if compression_gain is not None and ordering_gain is not None:
        explained = compression_gain + ordering_gain

    compression_fraction = _safe_share(compression_gain, v1_total_gain)
    ordering_fraction = _safe_share(ordering_gain, v1_total_gain)
    return {
        "compression_gain": compression_gain,
        "ordering_gain": ordering_gain,
        "v1_total_gain": v1_total_gain,
        "vs_length_matched": vs_length_matched,
        "interaction_gain": interaction_gain,
        "compression_fraction_of_v1_gain": compression_fraction,
        "ordering_fraction_of_v1_gain": ordering_fraction,
        "compression_fraction": compression_fraction,
        "ordering_fraction": ordering_fraction,
        "interaction_fraction_of_v1_gain": _safe_share(
            interaction_gain, v1_total_gain
        ),
        "compression_fraction_of_explained": _safe_share(
            compression_gain, explained
        ),
        "ordering_fraction_of_explained": _safe_share(ordering_gain, explained),
    }


def _write_artifacts(
    output_dir: Path,
    results: OrderedDict[str, dict[str, Any]],
    attribution: dict[str, Any],
    split_info: dict[str, Any],
    bijection: dict[str, Any],
    config: dict[str, Any],
) -> dict[str, Path]:
    import pandas as pd

    output_dir.mkdir(parents=True, exist_ok=True)
    columns = [
        "variant",
        "mean_fertility",
        "mean_seq_len",
        "mean_w",
        "mean_w_2d",
        "mean_w_3d",
        "mean_norm_cutwidth",
        "mean_norm_edge_span",
        "vocab_size",
        "val_bp_atom",
        "total_flops",
        "optimizer_steps",
        "mean_tokens_per_step",
        "tokens_processed",
        "param_count_total",
        "param_count_non_embedding",
        "model_vocab_size",
        "num_eval_molecules",
        "train_examples",
        "val_examples",
        "stop_reason",
    ]
    rows: list[dict[str, Any]] = []
    for name, row in results.items():
        record = {"variant": name}
        for key in columns[1:]:
            record[key] = row.get(key)
        rows.append(record)
    frame = pd.DataFrame(rows, columns=columns)
    csv_path = output_dir / "phase2_decomposition.csv"
    frame.to_csv(csv_path, index=False)

    payload = {
        "config": config,
        "split": split_info,
        "bijection": bijection,
        "attribution": attribution,
        "variants": results,
    }
    json_path = output_dir / "phase2_decomposition.json"
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, default=str)

    md_lines = [
        "# Act I Phase 2 Decomposition Kill-Tests",
        "",
        f"- dataset: `{config.get('dataset')}`",
        f"- preset: `{config.get('preset')}` | device: `{config.get('device')}`",
        f"- tune_train: {split_info.get('num_train')} mols | "
        f"tune_val: {split_info.get('num_val')} mols | "
        f"group overlap: {split_info.get('group_overlap')}",
        f"- bijection: {bijection.get('num_checked')} molecules per variant, "
        f"{bijection.get('failures')} failures",
        "",
        "## Validation bits-per-heavy-atom",
        "",
        "| variant | fertility | seq_len | W* | W*_2D | W*_3D | vocab | val_bp_atom | FLOPs | steps |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, row in results.items():
        md_lines.append(
            "| {variant} | {fert:.4f} | {seq:.2f} | {w:.4f} | {w2:.4f} | "
            "{w3:.4f} | {vocab} | {bp:.4f} | {flops:.3e} | {steps} |".format(
                variant=name,
                fert=float(row.get("mean_fertility") or 0.0),
                seq=float(row.get("mean_seq_len") or 0.0),
                w=float(row.get("mean_w") or 0.0),
                w2=float(row.get("mean_w_2d") or 0.0),
                w3=float(row.get("mean_w_3d") or 0.0),
                vocab=int(row.get("vocab_size") or 0),
                bp=float(row.get("val_bp_atom") or 0.0),
                flops=float(row.get("total_flops") or 0.0),
                steps=int(float(row.get("optimizer_steps") or 0.0)),
            )
        )
    md_lines += [
        "",
        "## Exact attribution (bits / heavy atom)",
        "",
        "| quantity | value |",
        "|---|---:|",
    ]
    for key, value in attribution.items():
        rendered = "n/a" if value is None else "{:.6f}".format(float(value))
        md_lines.append(f"| {key} | {rendered} |")
    md_path = output_dir / "phase2_decomposition.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    return {"csv": csv_path, "json": json_path, "markdown": md_path}


def run_decomposition(
    train_smiles: Sequence[Any],
    *,
    variant_names: Sequence[str] | None = None,
    preset: str = "tiny",
    device: str = "cpu",
    batch_size: int = 32,
    batch_tokens: int | None = None,
    lr: float = 3e-4,
    seed: int = 0,
    max_seq_len: int = 256,
    max_steps: int = 100,
    iso_flops: float | None = None,
    budget_sec: float = 3600.0,
    max_train_mols: int | None = None,
    max_val_mols: int | None = None,
    tokenizer_fit_mols: int | None = 2000,
    val_frac: float = 0.1,
    mine_sizes: Sequence[int] = DEFAULT_MINE_SIZES,
    max_bpe_merges: int = 2048,
    length_match_tol: float = 0.02,
    n_confs: int = 1,
    output_dir: str | Path = REPO_ROOT / "experiments" / "results" / "phase2" / "decomposition",
    dataset: str = "synthetic",
) -> dict[str, Any]:
    """Carve a split, build/verify variants, train them and write artifacts."""

    split = carve_tuning_split(train_smiles, val_frac=val_frac, seed=seed)
    tune_train = list(split["tune_train"])
    tune_val = list(split["tune_val"])
    if max_train_mols is not None and max_train_mols > 0:
        tune_train = tune_train[: int(max_train_mols)]
    if max_val_mols is not None and max_val_mols > 0:
        tune_val = tune_val[: int(max_val_mols)]
    if not tune_train or not tune_val:
        raise RuntimeError("Empty tune_train/tune_val after capping.")

    fit_smiles = tune_train
    if tokenizer_fit_mols is not None and tokenizer_fit_mols > 0:
        fit_smiles = fit_smiles[: int(tokenizer_fit_mols)]

    selected = _parse_variant_names(variant_names)
    variants = build_variants(
        fit_smiles,
        names=selected,
        seed=seed,
        mine_sizes=mine_sizes,
        max_merges=max_bpe_merges,
        length_match_tol=length_match_tol,
    )
    if not variants:
        raise RuntimeError("No variants selected.")

    vocab_sizes = {name: int(tok.vocab_size) for name, tok in variants.items()}

    bijection_samples: list[str] = []
    seen: set[str] = set()
    for smi in list(tune_val) + list(tune_train):
        if smi not in seen:
            seen.add(smi)
            bijection_samples.append(smi)
        if len(bijection_samples) >= 16:
            break
    per_variant_bijection = {
        name: verify_bijection(tok, bijection_samples, variant_name=name)
        for name, tok in variants.items()
    }
    bijection = {
        "num_samples": len(bijection_samples),
        "num_checked": per_variant_bijection[next(iter(variants))]
        ["num_checked"],
        "failures": 0,
        "variants": per_variant_bijection,
    }

    heavy_val = [_heavy_atom_count(smi) for smi in tune_val]
    conformer_cache: dict[Any, Any] = {}
    results: OrderedDict[str, dict[str, Any]] = OrderedDict()
    training_config = TrainingConfig(
        preset=preset,
        device=device,
        batch_size=batch_size,
        batch_tokens=batch_tokens,
        lr=lr,
        seed=seed,
        max_seq_len=max_seq_len,
        max_steps=max_steps,
        iso_flops=iso_flops,
        budget_sec=budget_sec,
    )
    for name, tokenizer in variants.items():
        metrics = tokenizer_metrics(
            tokenizer,
            tune_val,
            heavy_val,
            n_confs=n_confs,
            seed=seed,
            conformer_cache=conformer_cache,
        )
        trained = train_variant(tokenizer, tune_train, tune_val, training_config)
        stop_reason = trained.pop("_stop_reason", "max_steps")
        row: dict[str, Any] = {"variant": name}
        row.update(metrics)
        row.update(trained)
        row["stop_reason"] = stop_reason
        row["vocab_size"] = vocab_sizes[name]
        if hasattr(tokenizer, "length_match_info"):
            row["length_match_target_fertility"] = tokenizer.length_match_info[
                "target_fertility"
            ]
            row["length_match_rel_diff"] = tokenizer.length_match_info["rel_diff"]
            row["length_match_merges"] = tokenizer.length_match_info["merges"]
        results[name] = row

    attribution = _attribution(results)
    split_info = dict(split["info"])
    split_info.update(
        {
            "dataset": dataset,
            "num_train_used": len(tune_train),
            "num_val_used": len(tune_val),
            "num_tokenizer_fit": len(fit_smiles),
            "val_frac_config": float(val_frac),
        }
    )
    config = {
        "dataset": dataset,
        "preset": preset,
        "device": device,
        "batch_size": int(batch_size),
        "batch_tokens": batch_tokens,
        "lr": float(lr),
        "seed": int(seed),
        "max_seq_len": int(max_seq_len),
        "max_steps": int(max_steps),
        "iso_flops": iso_flops,
        "max_train_mols": max_train_mols,
        "max_val_mols": max_val_mols,
        "tokenizer_fit_mols": tokenizer_fit_mols,
        "mine_sizes": list(mine_sizes),
        "max_bpe_merges": int(max_bpe_merges),
        "length_match_tol": float(length_match_tol),
        "n_confs": int(n_confs),
        "variants": list(results),
    }
    paths = _write_artifacts(
        Path(output_dir), results, attribution, split_info, bijection, config
    )
    return {
        "results": results,
        "attribution": attribution,
        "split": split_info,
        "bijection": bijection,
        "config": config,
        "paths": {key: str(value) for key, value in paths.items()},
    }


# ---------------------------------------------------------------------------
# Data loading (train split only!)
# ---------------------------------------------------------------------------
def _split_layout(data_root: Path, dataset: str) -> Path:
    if dataset in ("qm9", "qm9_scaffold"):
        return data_root / "processed" / "qm9" / "train.parquet"
    if dataset == "qm9_standard":
        return data_root / "processed" / "qm9" / "train_standard.parquet"
    if dataset == "zinc250k":
        return data_root / "processed" / "zinc250k" / "train.parquet"
    return data_root / "processed" / dataset / "train.parquet"


def _read_train_smiles(path: Path) -> list[str]:
    import pandas as pd

    lower = str(path).lower()
    if "locked_test" in lower or Path(path).name.lower().startswith("val"):
        raise RuntimeError(f"Refusing to read non-training split: {path}")
    frame = pd.read_parquet(path)
    smiles: list[str] = []
    for record in frame.to_dict(orient="records"):
        for key in ("canonical_smiles", "smiles", "SMILES", "smi"):
            value = record.get(key)
            if value:
                smiles.append(str(value))
                break
    return smiles


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Act I Phase 2 decomposition kill-tests for MolWarp."
    )
    parser.add_argument("--dataset", default="zinc250k", help="Dataset name under data/processed/.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Data root (default: $MOLWARP_DATA_DIR or <repo>/data).",
    )
    parser.add_argument("--preset", choices=sorted(MolWarpTransformer.PRESETS), default="tiny")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--batch-tokens", type=int, default=None)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-seq-len", type=int, default=256)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument(
        "--iso-flops",
        type=float,
        nargs="?",
        const=1.0e11,
        default=None,
        help="Hard FLOPs budget; bare flag uses 1e11.",
    )
    parser.add_argument("--budget-sec", type=float, default=3600.0)
    parser.add_argument("--max-train-mols", type=int, default=None)
    parser.add_argument("--max-val-mols", type=int, default=None)
    parser.add_argument("--tokenizer-fit-mols", type=int, default=2000)
    parser.add_argument("--val-frac", type=float, default=0.1)
    parser.add_argument(
        "--mine-sizes",
        default=",".join(str(s) for s in DEFAULT_MINE_SIZES),
        help="Comma-separated mined vocabulary sizes (default: 256,512,1024).",
    )
    parser.add_argument("--max-bpe-merges", type=int, default=2048)
    parser.add_argument("--length-match-tol", type=float, default=0.02)
    parser.add_argument("--n-confs", type=int, default=1)
    parser.add_argument(
        "--variants",
        default="all",
        help="Comma-separated variant subset or 'all' (default).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "experiments" / "results" / "phase2" / "decomposition",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    data_root = args.data_dir
    if data_root is None:
        data_root = Path(
            os.environ.get("MOLWARP_DATA_DIR")
            or os.environ.get("DATA_DIR")
            or (REPO_ROOT / "data")
        )
    train_path = _split_layout(Path(data_root), args.dataset)
    if not train_path.exists():
        raise FileNotFoundError(
            f"Missing training split {train_path}. Expected "
            f"data/processed/{args.dataset}/train.parquet (or the qm9 mapping)."
        )
    smiles = _read_train_smiles(train_path)
    if not smiles:
        raise RuntimeError(f"No SMILES found in {train_path}")

    mine_sizes: tuple[int, ...] = tuple(
        int(x) for x in str(args.mine_sizes).split(",") if str(x).strip()
    )
    variant_names = _parse_variant_names([args.variants])
    result = run_decomposition(
        smiles,
        variant_names=variant_names,
        preset=args.preset,
        device=args.device,
        batch_size=args.batch_size,
        batch_tokens=args.batch_tokens,
        lr=args.lr,
        seed=args.seed,
        max_seq_len=args.max_seq_len,
        max_steps=args.max_steps,
        iso_flops=args.iso_flops,
        budget_sec=args.budget_sec,
        max_train_mols=args.max_train_mols,
        max_val_mols=args.max_val_mols,
        tokenizer_fit_mols=args.tokenizer_fit_mols,
        val_frac=args.val_frac,
        mine_sizes=mine_sizes,
        max_bpe_merges=args.max_bpe_merges,
        length_match_tol=args.length_match_tol,
        n_confs=args.n_confs,
        output_dir=args.output_dir,
        dataset=args.dataset,
    )
    print(json.dumps(result["attribution"], indent=2, sort_keys=True, default=str))
    print(f"Wrote artifacts to {args.output_dir}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
