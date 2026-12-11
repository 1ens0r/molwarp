"""Stage 1 first-principles serialization distortion metrics (``docs/THEORY.md``).

Strictly additive module (frozen v1 ``measure.py`` and v2 ``measure_v2.py`` are
untouched). Implements the two parameter-free, dimensionless functionals derived
in ``docs/THEORY.md``:

1. **Level 1 — Structural Causal Working Memory** (:func:`structural_causal_memory`):
   * ``M_mem``: mean ``log2(max(1, f_G(c; pi)))`` across heavy-atom cuts (bits/cut),
   * ``M_cut``: mean ``log2(max(1, cut_G(c; pi)))`` across heavy-atom cuts (bits/cut),
   * ``M_mem_peak = log2(max(1, VS(G, pi))) >= log2(pw(G))``,
   * ``M_cut_peak = log2(max(1, cw(G, pi)))``,
   * exact lifetime and linear-arrangement averages, and long-range frontier ``f_G^(w)``.

2. **Level 2 — Atom-Horizon Causal Serialization Complexity**
   (:class:`AtomHorizonContextModel`, :func:`evaluate_serialization_complexity`):
   * Parameter-free Witten-Bell context-tree estimator backing off strictly
     across **heavy-atom horizons** ``r = w, w-1, ..., 0 -> Unigram -> Uniform(|V|)``.
   * Output ``S_w`` is in exact **bits per heavy atom** (including EOS).
   * Provably satisfies Axioms A1-A5: exact vocabulary-relabeling invariance,
     exact unit-scale invariance, exact asymptotic deterministic syntax-inflation
     invariance, and anti-trivial-compression behavior.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from rdkit import Chem

from .baselines_v3 import decode_deepsmiles
from .measure import _SPECIAL_TOKENS, _as_mol, _heavy_local_graph, _normalise_tokens
from .measure_v2 import _build_adjacency, _frontier_arrays, align_atoms_to_tokens_v2
from .tokenizer_v2 import _PURE_H_BRACKET_RE, _RING_TAG_RE

__all__ = [
    "AtomHorizonContextModel",
    "evaluate_serialization_complexity",
    "structural_causal_memory",
    "token_heavy_atom_count",
]

_EOS_TOKEN = "<EOS>"
_BOS_TOKEN = "<BOS>"
_FALLBACK_TOKEN = "<smiles>"
_AIS_TOKEN_RE = re.compile(r"^<([^;<>]+);([BO]);([RN]);([^<>]*)>$")
_SELFIES_CONTROL_RE = re.compile(
    r"^\[(?:[=#/\\-]{0,2}(?:Branch\d+|Ring\d+)|Expl=Ring\d+|nop|epsilon|\.)\]$"
)
_SELFIES_OVERLOAD_RE = re.compile(r"^\[[=#/\\-]{0,2}(?:Branch|Ring)(\d+)\]$")
_SELFIES_H_RE = re.compile(r"^\[[=#/\\-]{0,2}(?:\d*)H[+-]?\d*\]$")
_SMILES_HEAVY_RE = re.compile(r"\[[^\]]+\]|Cl|Br|se|as|te|[BCNOPSFIbcnops]")


def _is_selfies_stream(tokens: Sequence[str]) -> bool:
    if not tokens:
        return False
    if tokens[0] == _FALLBACK_TOKEN:
        return False
    bracketed = sum(1 for t in tokens if len(t) >= 3 and t.startswith("[") and t.endswith("]"))
    if bracketed == 0:
        return False
    # SELFIES streams consist almost exclusively of [...] tokens (including [C], [=C], [Ring1]).
    return bracketed >= max(1, int(0.8 * len(tokens))) and any(
        t in ("[C]", "[=C]", "[N]", "[O]", "[Ring1]", "[Branch1]")
        or _SELFIES_CONTROL_RE.match(t) is not None
        for t in tokens
    )


def token_heavy_atom_count(token: str, *, is_selfies: bool = False) -> int:
    """Return the exact number of heavy atoms emitted by ``token``.

    Handles OpenSMILES, DeepSMILES, LIFO ``<RO>/<RC:k>``, true Ucak AIS
    ``<atom;B|O;R|N;nbrs>``, SELFIES, SAFE, and arbitrary BPE/SPE/APE/Unigram
    multi-atom subwords.
    """

    if not token or token in _SPECIAL_TOKENS or token == _FALLBACK_TOKEN or token == _EOS_TOKEN:
        return 0

    # True Ucak AIS token: <atom;B|O;R|N;nbrs>
    ais_m = _AIS_TOKEN_RE.match(token)
    if ais_m is not None:
        core = ais_m.group(1)
        if _PURE_H_BRACKET_RE.match(f"[{core}]"):
            return 0
        return 1

    # SELFIES atomic/control symbol
    if is_selfies:
        if _SELFIES_CONTROL_RE.match(token) or _SELFIES_H_RE.match(token):
            return 0
        if token.startswith("[") and token.endswith("]"):
            return 1
        return 0

    # Standard SMILES / DeepSMILES / LIFO / BPE / SPE / APE / Smirk-GPE / Unigram.
    stripped = _RING_TAG_RE.sub("", token)
    if not stripped:
        return 0
    total = 0
    for match in _SMILES_HEAVY_RE.finditer(stripped):
        atom = match.group()
        if atom.startswith("[") and _PURE_H_BRACKET_RE.match(atom):
            continue
        total += 1
    return total


def _sequence_atom_counts(tokens: Sequence[str]) -> List[int]:
    """Return per-token heavy-atom counts for ``tokens``.

    For SELFIES streams, respects the SELFIES overload grammar where
    ``[Branchk]`` and ``[Ringk]`` consume the next ``k`` symbols as base-16
    length/index tokens (0 heavy atoms) rather than atomic symbols.
    """

    is_sf = _is_selfies_stream(tokens)
    if not is_sf:
        return [token_heavy_atom_count(tok, is_selfies=False) for tok in tokens]
    counts: List[int] = []
    skip_overload = 0
    for tok in tokens:
        if skip_overload > 0:
            counts.append(0)
            skip_overload -= 1
            continue
        m = _SELFIES_OVERLOAD_RE.match(tok)
        if m is not None:
            counts.append(0)
            skip_overload = int(m.group(1))
            continue
        counts.append(token_heavy_atom_count(tok, is_selfies=True))
    return counts


# ---------------------------------------------------------------------------
# Level 1: Structural Causal Working Memory (M_mem, M_cut)
# ---------------------------------------------------------------------------


def _align_emission_ranks_v3(mol: Chem.Mol, tokens: Sequence[str]) -> List[int]:
    """Extract heavy-atom emission ranks ``pi`` supporting DeepSMILES and AIS too."""

    heavy, _local, _edges, _ring, _bo, _dist = _heavy_local_graph(mol)
    n = len(heavy)
    if n == 0:
        return []

    # Try v2 aligner first (handles SMILES, LIFO, SELFIES, SAFE).
    try:
        aln = align_atoms_to_tokens_v2(mol, tokens)
        return [int(aln["atom_index"][idx]) for idx in heavy]
    except Exception:
        pass

    # Handle true Ucak AIS tokens by stripping environment annotations.
    if any(_AIS_TOKEN_RE.match(t) for t in tokens):
        rebuilt: List[str] = []
        for t in tokens:
            m = _AIS_TOKEN_RE.match(t)
            if m is not None:
                core, was_b = m.group(1), m.group(2)
                rebuilt.append(f"[{core}]" if was_b == "B" else core)
            else:
                rebuilt.append(t)
        aln = align_atoms_to_tokens_v2(mol, rebuilt)
        return [int(aln["atom_index"][idx]) for idx in heavy]

    # Handle DeepSMILES (rings+branches or rings-only) by decoding to SMILES.
    raw = "".join(t for t in tokens if t not in _SPECIAL_TOKENS and t != _FALLBACK_TOKEN)
    for branches in (True, False):
        decoded = decode_deepsmiles(raw, rings=True, branches=branches)
        if decoded:
            try:
                aln = align_atoms_to_tokens_v2(mol, [decoded])
                return [int(aln["atom_index"][idx]) for idx in heavy]
            except Exception:
                continue

    # Last fallback: canonical order.
    return list(range(n))


def structural_causal_memory(
    mol: Chem.Mol | str,
    tokens: Sequence[str] | str,
    *,
    atom_order_pos: Optional[Sequence[int]] = None,
    horizon_w: int = 2,
) -> Dict[str, float]:
    """Compute zero-parameter Level 1 Structural Causal Working Memory.

    Returns dimensionless bits-per-cut metrics ``M_mem``, ``M_cut``, peak bounds
    ``M_mem_peak``, ``M_cut_peak``, exact lifetime average ``mean_lifetime``,
    ``linear_arrangement_avg``, and long-range active frontier ``long_range_frontier_w``.
    """

    mol_obj = _as_mol(mol)
    token_list = _normalise_tokens(tokens)
    heavy, _local, edges, _ring, _bo, _dist = _heavy_local_graph(mol_obj)
    n = len(heavy)
    if n <= 1:
        return {
            "M_mem": 0.0,
            "M_cut": 0.0,
            "M_mem_peak": 0.0,
            "M_cut_peak": 0.0,
            "peak_vs": 0.0,
            "peak_cutwidth": 0.0,
            "mean_lifetime": 0.0,
            "linear_arrangement_avg": 0.0,
            "long_range_frontier_w": 0.0,
            "num_heavy_atoms": float(n),
            "num_tokens": float(len(token_list)),
            "fertility": float(len(token_list) / max(n, 1)),
        }

    if atom_order_pos is not None:
        pi = [int(v) for v in atom_order_pos]
        if sorted(pi) != list(range(n)):
            raise ValueError("atom_order_pos must be a permutation of 0..n-1")
    else:
        pi = _align_emission_ranks_v3(mol_obj, token_list)

    adj = _build_adjacency(n, edges)
    max_rank, f_cov, tau, _rank_to_atom = _frontier_arrays(n, pi, adj)

    # Exact edge cutwidth profile across cuts 0..n-2.
    cut_profile = [0] * (n - 1)
    edge_span_sum = 0
    if edges is not None and len(edges):
        for a, b in edges:
            ra = pi[int(a)]
            rb = pi[int(b)]
            lo = ra if ra < rb else rb
            hi = rb if ra < rb else ra
            edge_span_sum += hi - lo
            for c in range(lo, hi):
                cut_profile[c] += 1

    # Long-range active frontier: atoms emitted at rank <= c - w with neighbor > c.
    w = int(max(horizon_w, 0))
    lr_sum = 0
    for c in range(n - 1):
        cutoff = c - w
        if cutoff < 0:
            continue
        cnt = 0
        for u in range(n):
            if pi[u] <= cutoff and max_rank[u] > c:
                cnt += 1
        lr_sum += cnt

    m_mem = sum(math.log2(max(1, f)) for f in f_cov) / (n - 1)
    m_cut = sum(math.log2(max(1, c_val)) for c_val in cut_profile) / (n - 1)
    peak_vs = max(f_cov) if f_cov else 0
    peak_cw = max(cut_profile) if cut_profile else 0

    return {
        "M_mem": float(m_mem),
        "M_cut": float(m_cut),
        "M_mem_peak": float(math.log2(max(1, peak_vs))),
        "M_cut_peak": float(math.log2(max(1, peak_cw))),
        "peak_vs": float(peak_vs),
        "peak_cutwidth": float(peak_cw),
        "mean_lifetime": float(sum(tau) / (n - 1)),
        "linear_arrangement_avg": float(edge_span_sum / (n - 1)),
        "long_range_frontier_w": float(lr_sum / (n - 1)),
        "num_heavy_atoms": float(n),
        "num_tokens": float(len(token_list)),
        "fertility": float(len(token_list) / n),
    }


# ---------------------------------------------------------------------------
# Level 2: Atom-Horizon Causal Serialization Complexity (S_w, Zero Fitted Params)
# ---------------------------------------------------------------------------


def _build_atom_aligned_contexts(
    tokens: Sequence[str],
    atom_counts: Sequence[int],
    max_horizon: int,
) -> List[Tuple[Tuple[str, ...], ...]]:
    """For each position ``j`` (including EOS at ``j = len(tokens)``), return
    the nested atom-horizon context tuple ``(C_0, C_1, ..., C_w)``.

    Prepends an explicit zero-atom ``<BOS>`` sentinel so start-of-sequence
    contexts never collide with post-atom empty ``C_0`` slices (preserving exact
    1-to-1 bijection under Axiom A4 syntax-token inflation).
    """

    seq_len = len(tokens)
    padded_toks = (_BOS_TOKEN,) + tuple(tokens)
    # Prefix sums over padded_toks: cum[k] = heavy atoms in padded_toks[:k].
    cum = [0] * (seq_len + 2)
    for idx, c in enumerate(atom_counts):
        cum[idx + 2] = cum[idx + 1] + int(c)

    all_contexts: List[Tuple[Tuple[str, ...], ...]] = []
    starts = [0] * (max_horizon + 1)
    for j in range(seq_len + 1):
        p = j + 1  # position of target token in padded_toks (after <BOS>)
        atoms_before = cum[p]
        ctx_levels: List[Tuple[str, ...]] = []
        for r in range(max_horizon + 1):
            s = starts[r]
            while s < p and (atoms_before - cum[s]) > r:
                s += 1
            starts[r] = s
            ctx_levels.append(padded_toks[s:p])
        all_contexts.append(tuple(ctx_levels))
    return all_contexts


class AtomHorizonContextModel:
    """Zero-parameter Witten-Bell atom-step backoff causal predictor (``S_w``).

    Every backoff level ``r in {w, w-1, ..., 0}`` conditions on the exact token
    slice covering the preceding ``r`` heavy-atom steps (plus current intra-atom
    prefix). Backing off by *atom horizon* rather than raw token count preserves
    exact asymptotic invariance to deterministic syntax-token inflation and exact
    finite-sample invariance to arbitrary vocabulary relabeling.
    """

    def __init__(
        self,
        atom_horizon: int = 2,
        vocab_size: Optional[int] = None,
    ) -> None:
        if atom_horizon < 0:
            raise ValueError("atom_horizon must be >= 0")
        self.atom_horizon = int(atom_horizon)
        self.declared_vocab_size = int(vocab_size) if vocab_size is not None else None
        # For each level r in 0..w: counts[r][ctx_tuple] -> dict[tok, int]
        self._counts: List[Dict[Tuple[str, ...], Dict[str, int]]] = [
            defaultdict(lambda: defaultdict(int)) for _ in range(self.atom_horizon + 1)
        ]
        self._totals: List[Dict[Tuple[str, ...], int]] = [
            defaultdict(int) for _ in range(self.atom_horizon + 1)
        ]
        self._unigram: Dict[str, int] = defaultdict(int)
        self._total_events: int = 0
        self._seen_vocab: set[str] = set()
        self._fitted: bool = False

    @property
    def effective_vocab_size(self) -> int:
        seen = max(len(self._seen_vocab), 1)
        if self.declared_vocab_size is not None:
            return max(self.declared_vocab_size + 1, seen)  # +1 for <EOS>
        return seen

    def fit(
        self,
        token_sequences: Sequence[Sequence[str]],
        atom_count_sequences: Optional[Sequence[Sequence[int]]] = None,
    ) -> "AtomHorizonContextModel":
        """Fit exact atom-horizon context counts strictly on a training split."""

        w = self.atom_horizon
        for idx, seq in enumerate(token_sequences):
            toks = list(seq)
            acounts = (
                list(atom_count_sequences[idx])
                if atom_count_sequences is not None
                else _sequence_atom_counts(toks)
            )
            contexts = _build_atom_aligned_contexts(toks, acounts, w)
            targets = toks + [_EOS_TOKEN]
            for j, target in enumerate(targets):
                self._unigram[target] += 1
                self._total_events += 1
                self._seen_vocab.add(target)
                ctx_tuple = contexts[j]
                for r in range(w + 1):
                    c = ctx_tuple[r]
                    self._counts[r][c][target] += 1
                    self._totals[r][c] += 1
        self._fitted = True
        return self

    def prob(self, target: str, ctx_levels: Tuple[Tuple[str, ...], ...], max_level: Optional[int] = None) -> float:
        """Exact recursive Witten-Bell interpolated probability at atom horizon ``max_level``."""

        if not self._fitted:
            raise RuntimeError("AtomHorizonContextModel must be fitted before scoring.")
        V = float(self.effective_vocab_size)
        # Base order (-1): unigram smoothed strictly by 1/|V| uniform prior (0 magic constants).
        p = (self._unigram.get(target, 0) + (1.0 / V)) / (self._total_events + 1.0)
        top = self.atom_horizon if max_level is None else min(int(max_level), self.atom_horizon)
        for r in range(top + 1):
            c = ctx_levels[r]
            total = self._totals[r].get(c, 0)
            if total <= 0:
                continue
            bucket = self._counts[r][c]
            unique = len(bucket)
            cnt = bucket.get(target, 0)
            denom = float(total + unique)
            p = (float(cnt) / denom) + (float(unique) / denom) * p
        return max(p, 1e-300)

    def score_corpus(
        self,
        token_sequences: Sequence[Sequence[str]],
        heavy_atom_totals: Sequence[int],
        atom_count_sequences: Optional[Sequence[Sequence[int]]] = None,
    ) -> Dict[str, float]:
        """Evaluate exact bits-per-heavy-atom across horizons ``0..w`` on held-out molecules."""

        if not self._fitted:
            raise RuntimeError("AtomHorizonContextModel must be fitted before scoring.")
        if len(token_sequences) != len(heavy_atom_totals):
            raise ValueError("token_sequences and heavy_atom_totals must have identical length.")

        w = self.atom_horizon
        bits_by_level = [0.0] * (w + 1)
        bits_unigram = 0.0
        total_atoms = 0
        total_tokens = 0
        oov_tokens = 0
        n_mols = 0
        per_mol_sw: List[float] = []

        for idx, seq in enumerate(token_sequences):
            n_heavy = int(heavy_atom_totals[idx])
            if n_heavy <= 0:
                continue
            toks = list(seq)
            acounts = (
                list(atom_count_sequences[idx])
                if atom_count_sequences is not None
                else _sequence_atom_counts(toks)
            )
            contexts = _build_atom_aligned_contexts(toks, acounts, w)
            targets = toks + [_EOS_TOKEN]
            mol_bits_top = 0.0
            for j, target in enumerate(targets):
                if target not in self._seen_vocab:
                    oov_tokens += 1
                ctx_tuple = contexts[j]
                p_uni = self.prob(target, ctx_tuple, max_level=-1)
                bits_unigram += -math.log2(p_uni)
                for r in range(w + 1):
                    p_r = self.prob(target, ctx_tuple, max_level=r)
                    b = -math.log2(p_r)
                    bits_by_level[r] += b
                    if r == w:
                        mol_bits_top += b
            total_atoms += n_heavy
            total_tokens += len(toks)
            n_mols += 1
            per_mol_sw.append(mol_bits_top / n_heavy)

        denom_atoms = max(total_atoms, 1)
        out: Dict[str, float] = {
            f"S_{w}": float(bits_by_level[w] / denom_atoms),
            "S_unigram": float(bits_unigram / denom_atoms),
            "S_w_mol_mean": float(np.mean(per_mol_sw)) if per_mol_sw else 0.0,
            "S_w_mol_std": float(np.std(per_mol_sw)) if per_mol_sw else 0.0,
            "excess_local_drop": float((bits_unigram - bits_by_level[w]) / denom_atoms),
            "fertility": float(total_tokens / denom_atoms),
            "mean_seq_len": float(total_tokens / max(n_mols, 1)),
            "oov_rate": float(oov_tokens / max(total_tokens + n_mols, 1)),
            "effective_vocab_size": float(self.effective_vocab_size),
            "seen_vocab_size": float(len(self._seen_vocab)),
            "num_mols": float(n_mols),
            "total_heavy_atoms": float(total_atoms),
        }
        for r in range(w + 1):
            out[f"S_h{r}"] = float(bits_by_level[r] / denom_atoms)
        return out


def evaluate_serialization_complexity(
    tokenizer: Any,
    train_smiles: Sequence[str],
    eval_smiles: Sequence[str],
    *,
    atom_horizon: int = 2,
    vocab_size: Optional[int] = None,
) -> Dict[str, float]:
    """End-to-end helper: encode ``train_smiles`` & ``eval_smiles``, fit ``S_w``, and score."""

    train_seqs = [list(tokenizer.encode(s)) for s in train_smiles]
    eval_seqs = [list(tokenizer.encode(s)) for s in eval_smiles]
    eval_atoms: List[int] = []
    for s in eval_smiles:
        mol = Chem.MolFromSmiles(s)
        eval_atoms.append(mol.GetNumHeavyAtoms() if mol is not None else 0)

    if vocab_size is None:
        if hasattr(tokenizer, "vocab_size"):
            vocab_size = int(tokenizer.vocab_size)
        elif hasattr(tokenizer, "vocab"):
            vocab_size = len(tokenizer.vocab)

    model = AtomHorizonContextModel(atom_horizon=atom_horizon, vocab_size=vocab_size)
    model.fit(train_seqs)
    return model.score_corpus(eval_seqs, eval_atoms)
