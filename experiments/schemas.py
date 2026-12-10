#!/usr/bin/env python3
"""Canonical schemas for Stage 1-2 per-molecule prediction artifacts.

Stage 1 training/evaluation scripts emit one row per
``(molecule, model, seed, target)`` prediction.  Stage 2 diagnostics
(:mod:`experiments.diagnose_failures`) and the handoff to Stage 3
autoresearch consume those rows through the exact 20-column contract defined
here.

The schema is intentionally *strict* about the two enumerated model fields:

* ``arch_pos_enc`` -- ``rope`` | ``alibi`` | ``nope`` | ``none``
* ``arch_mode``    -- ``causal`` | ``mlm`` | ``xgb`` | ``none``

Rows may carry additional diagnostic columns (the Stage 2 tools do), but
:func:`write_predictions_parquet` always writes exactly
:data:`PER_MOLECULE_PRED_COLUMNS` so the on-disk handoff stays canonical.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd

__all__ = [
    "PER_MOLECULE_PRED_COLUMNS",
    "PerMoleculePrediction",
    "ARCH_POS_ENCODINGS",
    "ARCH_MODES",
    "validate_predictions_df",
    "write_predictions_parquet",
    "read_predictions_parquet",
]

# Exactly 20 columns, in canonical order.
PER_MOLECULE_PRED_COLUMNS: tuple[str, ...] = (
    "mol_id",
    "canonical_smiles",
    "dataset",
    "split",
    "seed",
    "tokenizer",
    "traversal",
    "arch_pos_enc",
    "arch_mode",
    "target_name",
    "y_true",
    "y_pred",
    "abs_error",
    "sq_error",
    "nll_total",
    "bits_per_heavy_atom",
    "seq_len",
    "n_heavy_atoms",
    "fertility",
    "total_train_flops",
)

ARCH_POS_ENCODINGS: frozenset[str] = frozenset({"rope", "alibi", "nope", "none"})
ARCH_MODES: frozenset[str] = frozenset({"causal", "mlm", "xgb", "none"})

# Numeric columns that must be representable as numbers (NaN is allowed where a
# given target/model does not define a value, e.g. NLL for an XGBoost baseline).
_NUMERIC_COLUMNS: tuple[str, ...] = (
    "seed",
    "y_true",
    "y_pred",
    "abs_error",
    "sq_error",
    "nll_total",
    "bits_per_heavy_atom",
    "seq_len",
    "n_heavy_atoms",
    "fertility",
    "total_train_flops",
)

# Columns whose values are non-null free-form identifiers.
_REQUIRED_TEXT_COLUMNS: tuple[str, ...] = (
    "mol_id",
    "canonical_smiles",
    "dataset",
    "split",
    "tokenizer",
    "traversal",
    "arch_pos_enc",
    "arch_mode",
    "target_name",
)


@dataclass(slots=True)
class PerMoleculePrediction:
    """Typed record mirroring :data:`PER_MOLECULE_PRED_COLUMNS`."""

    mol_id: str
    canonical_smiles: str
    dataset: str
    split: str
    seed: int
    tokenizer: str
    traversal: str
    arch_pos_enc: str
    arch_mode: str
    target_name: str
    y_true: float
    y_pred: float
    abs_error: float
    sq_error: float
    nll_total: float
    bits_per_heavy_atom: float
    seq_len: int
    n_heavy_atoms: int
    fertility: float
    total_train_flops: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_row(cls, row: dict[str, Any]) -> "PerMoleculePrediction":
        return cls(**{column: row[column] for column in PER_MOLECULE_PRED_COLUMNS})


def _unique(values: Iterable[Any]) -> list[str]:
    seen: list[str] = []
    for value in values:
        text = str(value)
        if text not in seen:
            seen.append(text)
    return seen


def validate_predictions_df(
    df: pd.DataFrame, *, allow_extra: bool = True
) -> pd.DataFrame:
    """Validate ``df`` against the :data:`PER_MOLECULE_PRED_COLUMNS` contract.

    Parameters
    ----------
    df:
        Candidate prediction frame.
    allow_extra:
        When ``False`` any column outside the canonical 20 is rejected.  Stage 2
        feature-enriched frames keep extras, so this defaults to ``True``.

    Returns
    -------
    pandas.DataFrame
        The same object, for convenient chaining.

    Raises
    ------
    TypeError
        If ``df`` is not a :class:`pandas.DataFrame`.
    ValueError
        If required columns are missing, enumerated model fields are invalid,
        or required identifiers are null.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            f"Expected a pandas.DataFrame, got {type(df)!r}."
        )

    columns = list(df.columns)
    missing = [c for c in PER_MOLECULE_PRED_COLUMNS if c not in columns]
    if missing:
        raise ValueError(
            "Prediction frame is missing required columns: " + ", ".join(missing)
        )

    if not allow_extra:
        extra = [c for c in columns if c not in PER_MOLECULE_PRED_COLUMNS]
        if extra:
            raise ValueError(
                "Prediction frame has non-canonical columns: " + ", ".join(extra)
            )

    for column in _REQUIRED_TEXT_COLUMNS:
        if df[column].isna().any():
            raise ValueError(f"Column {column!r} contains null values.")

    pos_values = _unique(df["arch_pos_enc"].astype(str))
    invalid_pos = [v for v in pos_values if v not in ARCH_POS_ENCODINGS]
    if invalid_pos:
        raise ValueError(
            "arch_pos_enc must be one of "
            f"{sorted(ARCH_POS_ENCODINGS)}; found {invalid_pos}."
        )

    mode_values = _unique(df["arch_mode"].astype(str))
    invalid_mode = [v for v in mode_values if v not in ARCH_MODES]
    if invalid_mode:
        raise ValueError(
            "arch_mode must be one of "
            f"{sorted(ARCH_MODES)}; found {invalid_mode}."
        )

    for column in _NUMERIC_COLUMNS:
        numeric = pd.to_numeric(df[column], errors="coerce")
        # Only object columns can hide non-numeric junk; numeric dtypes are fine
        # (including NaN, which is a valid sentinel for undefined quantities).
        if df[column].dtype == object:
            bad = df[column].notna() & numeric.isna()
            if bad.any():
                raise ValueError(
                    f"Column {column!r} contains non-numeric values."
                )

    # For finite regression rows the derived error columns must be exact
    # functions of y_true/y_pred; catches stale or hand-edited artifacts.
    y_true = pd.to_numeric(df["y_true"], errors="coerce").to_numpy(dtype=float)
    y_pred = pd.to_numeric(df["y_pred"], errors="coerce").to_numpy(dtype=float)
    finite = np.isfinite(y_true) & np.isfinite(y_pred)
    if finite.any():
        residual = y_true[finite] - y_pred[finite]
        abs_error = pd.to_numeric(df["abs_error"], errors="coerce").to_numpy(dtype=float)[finite]
        sq_error = pd.to_numeric(df["sq_error"], errors="coerce").to_numpy(dtype=float)[finite]
        if not np.allclose(
            abs_error, np.abs(residual), rtol=1e-4, atol=1e-5, equal_nan=False
        ):
            raise ValueError(
                "Column 'abs_error' must equal |y_true - y_pred| "
                "(atol=1e-5, rtol=1e-4) for finite regression rows."
            )
        if not np.allclose(
            sq_error, residual**2, rtol=1e-3, atol=1e-4, equal_nan=False
        ):
            raise ValueError(
                "Column 'sq_error' must equal (y_true - y_pred)**2 "
                "(atol=1e-4, rtol=1e-3) for finite regression rows."
            )

    return df


def write_predictions_parquet(
    df: pd.DataFrame, path: str | Path
) -> Path:
    """Validate and write the canonical 20 columns to ``path`` as parquet."""

    validate_predictions_df(df, allow_extra=True)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    canonical = df.loc[:, list(PER_MOLECULE_PRED_COLUMNS)].copy()
    canonical.to_parquet(path, index=False)
    return path


def read_predictions_parquet(path: str | Path) -> pd.DataFrame:
    """Read a parquet prediction file, validate it, and return canonical order."""

    path = Path(path)
    df = pd.read_parquet(path)
    validate_predictions_df(df, allow_extra=True)
    ordered: Sequence[str] = [c for c in PER_MOLECULE_PRED_COLUMNS if c in df.columns]
    extras = [c for c in df.columns if c not in PER_MOLECULE_PRED_COLUMNS]
    return df.loc[:, list(ordered) + extras].copy()
