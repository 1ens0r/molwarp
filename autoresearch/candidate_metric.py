"""Stage 3 mutable candidate metric — Synthesis 2 (spectral-conformational Padé).

Single unified rational free-energy partition that superposes

* **E_2D** — a Family-C spectral 2D covalent channel over *every* covalent bond
  (strictly positive weight ``c_e = (1 + beta*ring_e) * max(order_e, 1)``) using
  the clamped excess token stretch ``delta_e = max(0, |p(u) - p(v)| - 1)``.  Ring
  closures (the low effective-resistance / bridge-critical bonds) use the linear
  saturating stretch ``delta/(delta+rho)``; the remaining scaffold bonds use the
  dual-scale stretch ``delta^2/(delta^2+rho^2) + eta*delta/(delta+rho)`` that
  carries the fine-grained within-molecule signal.
* **E_3D** — a Family-D topological-geometric conformational folding channel over
  *all* non-bonded pairs ``d_G >= 2``, weighted by the dimensionless ratio
  ``(d_G / r_bar)^q`` (integer power ``q = 4``) and scored with the quadratic
  rational stretch of the same clamped excess.

The two channels are fused into one Padé partition

    W = N / (N + D),
    N = sum_e c_e phi_e + lam * sum_p (d_G/r_bar)^q phi_p,
    D = sum_e c_e       + lam * sum_p (d_G/r_bar)^q,

which is purely rational (integer powers only, no exp/log/roots), provably in
``[0, 1)`` because ``N, D >= 0``, exactly zero on edgeless graphs, permutation
invariant, and strictly increasing in every covalent-bond stretch and
non-decreasing in every 3D-pair stretch.  The single coupling scale ``lam``
weights both the 3D folding channel and the linear within-molecule stretch term
(``eta = lam``), so all tunable numbers live in ``PARAMS`` (exactly three
entries); the exponents ``q = 4`` and the quadratic power ``2`` are structural
integer choices, not tunable magnitudes.
"""

from __future__ import annotations

import numpy as np

METRIC_NAME: str = "synthesis2_pade_spectral_conformational"
FAMILY: str = "C+D"
PARAMS: dict[str, float] = {"beta": 4.0, "rho": 1.1, "lam": 5.0}


def compute_w(graph_data: dict) -> float:
    """Unified 2D+3D rational distortion partition in [0, 1)."""
    n_atoms = int(graph_data["n_atoms"])
    seq_len = int(graph_data["seq_len"])
    if n_atoms <= 1 or seq_len <= 1:
        return 0.0

    beta = float(PARAMS["beta"])
    rho = float(PARAMS["rho"])
    lam = float(PARAMS["lam"])
    eta = lam  # one coupling scale governs 3D folding and linear 2D stretch
    if rho <= 0.0:
        return 0.0

    token_pos = np.asarray(graph_data["atom_token_pos"], dtype=np.float64)
    rho_sq = rho * rho

    numerator = 0.0
    denominator = 0.0

    edges = np.asarray(graph_data["edges"])
    if edges.ndim == 2 and edges.shape[0] > 0:
        u = edges[:, 0].astype(np.int64)
        v = edges[:, 1].astype(np.int64)
        ring = np.asarray(graph_data["edge_is_ring"], dtype=bool)
        order = np.asarray(graph_data["edge_bond_order"], dtype=np.float64)
        edge_weight = (1.0 + beta * ring.astype(np.float64)) * np.maximum(order, 1.0)
        delta = np.maximum(0.0, np.abs(token_pos[u] - token_pos[v]) - 1.0)
        delta_sq = delta * delta
        linear = delta / (delta + rho)
        quadratic = delta_sq / (delta_sq + rho_sq)
        phi = np.where(ring, linear, quadratic + eta * linear)
        numerator += float(np.sum(edge_weight * phi))
        denominator += float(np.sum(edge_weight))

    dist_2d = np.asarray(graph_data["dist_2d"])
    r_bar = np.asarray(graph_data["r_bar_all"], dtype=np.float64)
    upper = np.triu_indices(n_atoms, 1)
    hop = dist_2d[upper].astype(np.float64)
    radius = r_bar[upper]
    mask = (hop >= 2.0) & (radius > 1e-6) & np.isfinite(radius)
    if np.any(mask):
        a = upper[0][mask]
        b = upper[1][mask]
        hop_f = hop[mask]
        radius_f = np.maximum(radius[mask], 1e-6)
        pair_weight = lam * (hop_f / radius_f) ** 4
        pair_delta = np.maximum(0.0, np.abs(token_pos[a] - token_pos[b]) - 1.0)
        pair_sq = pair_delta * pair_delta
        pair_phi = pair_sq / (pair_sq + rho_sq)
        numerator += float(np.sum(pair_weight * pair_phi))
        denominator += float(np.sum(pair_weight))

    if denominator <= 0.0 or not np.isfinite(numerator) or numerator < 0.0:
        return 0.0

    value = numerator / (numerator + denominator)
    if not np.isfinite(value):
        return 0.0
    return float(min(1.0, max(0.0, value)))
