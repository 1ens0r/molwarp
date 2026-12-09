"""Model zoo for molwarp baselines (self-contained PyTorch + XGBoost)."""

from __future__ import annotations

from .transformer import (
    QM9_TARGET_INDEX,
    QM9_TARGETS,
    MolWarpTransformer,
    attention_distance_correlation,
    bits_per_heavy_atom,
    build_model,
    cross_entropy_bits,
)

__all__ = [
    "MolWarpTransformer",
    "build_model",
    "QM9_TARGETS",
    "QM9_TARGET_INDEX",
    "bits_per_heavy_atom",
    "cross_entropy_bits",
    "attention_distance_correlation",
]

try:  # RDKit / NumPy are optional for pure Transformer-only usage.
    from .classical import (
        ClassicalBaseline,
        XGBoostBaseline,
        featurize_smiles,
        morgan_fingerprint,
        rdkit_descriptors,
    )

    __all__ += [
        "ClassicalBaseline",
        "XGBoostBaseline",
        "featurize_smiles",
        "morgan_fingerprint",
        "rdkit_descriptors",
    ]
except Exception:  # pragma: no cover - only hit on hosts without RDKit
    ClassicalBaseline = None  # type: ignore[assignment]
    XGBoostBaseline = None  # type: ignore[assignment]
