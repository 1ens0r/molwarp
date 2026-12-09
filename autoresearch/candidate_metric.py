"""Stage 3 mutable candidate metric (Family D rational token-stretch).

This is the SINGLE mutable file in the Stage 3 metric autoresearch loop.  It
must export ``METRIC_NAME``, ``FAMILY``, ``PARAMS`` and ``compute_w(graph_data)``
and remain a pure numpy/python function of the precomputed ``graph_data`` dict.
"""

from __future__ import annotations

import numpy as np

METRIC_NAME: str = "family_d_rational_stretch"
FAMILY: str = "D"
PARAMS: dict[str, float] = {"rho": 4.0, "beta": 0.5, "lam": 2.0}


def compute_w(graph_data: dict) -> float:
    """Rail: bond + 3D-contact rational token-stretch distortion in [0, 1]."""
    n_atoms = int(graph_data["n_atoms"])
    seq_len = int(graph_data["seq_len"])
    edges = np.asarray(graph_data["edges"])
    contacts = np.asarray(graph_data["contacts_3d"])
    m = int(edges.shape[0]) if edges.ndim == 2 else 0
    k = int(contacts.shape[0]) if contacts.ndim == 2 else 0

    if n_atoms <= 1 or seq_len <= 1 or (m == 0 and k == 0):
        return 0.0

    rho = float(PARAMS["rho"])
    beta = float(PARAMS["beta"])
    lam = float(PARAMS["lam"])

    token_pos = np.asarray(graph_data["atom_token_pos"], dtype=np.float64)

    numerator = 0.0
    denominator = 0.0

    if m > 0:
        ring = np.asarray(graph_data["edge_is_ring"], dtype=np.float64)
        edge_weight = 1.0 + beta * ring
        edge_delta = np.abs(
            token_pos[edges[:, 0].astype(np.int64)]
            - token_pos[edges[:, 1].astype(np.int64)]
        )
        edge_delta = np.maximum(0.0, edge_delta - 1.0)
        numerator += float(np.sum(edge_weight * edge_delta / (edge_delta + rho)))
        denominator += float(np.sum(edge_weight))

    if k > 0:
        distances = np.asarray(graph_data["contacts_3d_dist"], dtype=np.float64)
        inv_r = 1.0 / np.maximum(distances, 1e-6)
        contact_delta = np.abs(
            token_pos[contacts[:, 0].astype(np.int64)]
            - token_pos[contacts[:, 1].astype(np.int64)]
        )
        contact_delta = np.maximum(0.0, contact_delta - 1.0)
        numerator += lam * float(
            np.sum(inv_r * contact_delta / (contact_delta + rho))
        )
        denominator += lam * float(np.sum(inv_r))

    if denominator <= 0.0:
        return 0.0

    value = numerator / denominator
    if not np.isfinite(value):
        return 0.0
    return float(min(1.0, max(0.0, value)))
