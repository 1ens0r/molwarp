#!/usr/bin/env python3
"""Stage 2 failure diagnosis for the ``molwarp`` linearization study.

This module ingests the per-molecule prediction artifacts emitted by Stage 1
(``preds_*.parquet``) together with run metrics (``*.json``), joins exact
spatial-distortion features computed by :mod:`molwarp.measure`, and produces
confound-controlled statistics plus the audit artifacts consumed by Stage 3
autoresearch and the publication figures 5--8.

Scientific contract
-------------------
* Distortion features are computed per ``(molecule, tokenizer, traversal)`` and
  always from the exact token sequence via
  :func:`molwarp.measure.compute_distortion`; the deterministic 3D conformer
  ensemble is shared across tokenizers and keyed by canonical isomeric SMILES.
* Every correlation is reported both raw and *partial*: residualized OLS after
  controlling for ``seq_len``, ``fertility`` and ``n_heavy_atoms``.  Constant /
  all-NaN controls are dropped cleanly before the regression.
* ``excess_transformer_error = abs_error - xgboost_abs_error`` is defined only
  where a matched XGBoost baseline exists; it is ``NaN`` otherwise.  The
  XGBoost baseline rows are detected from the ``source_file`` name (e.g.
  ``preds_..._classical_xgb__s*.parquet``) as well as from ``tokenizer`` /
  ``arch_mode`` because the classical baseline carries the canonical tokenizer
  and causal/rope metadata of the Transformer run it is compared against.
* Within each ``(dataset, target_name)`` group the errors are additionally
  z-standardized (``abs_error_z``, ``excess_transformer_error_z``) so that
  magnitudes across very different target units never drown each other out.

Run ``python experiments/diagnose_failures.py --results-dir experiments/results``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import deque
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(REPO_ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "experiments"))

DEFAULT_RESULTS_DIR = REPO_ROOT / "experiments" / "results"
DEFAULT_OUT_DIR = Path("results/stage2")
DEFAULT_N_CONFS = 5
DEFAULT_N_BOOTSTRAP = 1000
DEFAULT_MAX_MOLS_DISTORTION = 5000
DEFAULT_TOP_K_WORST = 25

MACROCYCLE_RING_SIZE = 12

METRICS_PREFIX = "metrics_"
DONE_SUFFIX = ".DONE.json"

# Aggregate / artifact files that are not training runs and must never be
# ingested as metrics rows (they lack task/tokenizer metadata).
NON_RUN_STEMS: frozenset[str] = frozenset(
    {
        "cpu_distortion_baselines",
        "mechanistic_pe_mask",
        "causal_isolation",
        "causal_isolation_report",
        "pe_mask_ablation",
        "suite_summary",
    }
)

TARGET_COLUMNS: tuple[str, ...] = (
    "abs_error",
    "excess_transformer_error",
    "bits_per_heavy_atom",
)

CONTROL_COLUMNS: tuple[str, ...] = (
    "seq_len",
    "fertility",
    "n_heavy_atoms",
)

# Within-target z-standardized error targets.  Standardizing across non-XGBoost
# rows *within* each (dataset, target_name) group keeps the very different unit
# scales (Bohr^2 for r2, Ha for gap, Debye for mu, Ha for u0) from dominating
# pooled analyses.
Z_TARGET_COLUMNS: tuple[str, ...] = (
    "abs_error_z",
    "excess_transformer_error_z",
)

POOLED_TARGET_COLUMNS: tuple[str, ...] = (
    "abs_error",
    "excess_transformer_error",
    "bits_per_heavy_atom",
    *Z_TARGET_COLUMNS,
)

PER_TARGET_NAMES: tuple[str, ...] = ("gap", "mu", "r2", "u0")

PER_DATASET_NAMES: tuple[str, ...] = ("qm9_c7h10o2", "qm9_scaffold")

PER_ARCH_NAMES: tuple[tuple[str, str], ...] = (
    ("rope", "causal"),
    ("rope", "mlm"),
    ("nope", "causal"),
    ("nope", "mlm"),
)

# Cap on the bootstrap resample size.  Point estimates always use every
# matched row; when a scope is much larger than this we bootstrap a resample of
# this size so the audit stays fast without changing the estimand.
DEFAULT_BOOTSTRAP_MAX_N = 20000

# Numeric distortion features used in the correlation sweep.
DISTORTION_METRICS: tuple[str, ...] = (
    "norm_edge_span",
    "norm_bandwidth",
    "ring_closure_stretch",
    "ring_closure_jump_mean",
    "ring_closure_jump_max",
    "ring_closure_jump_p95",
    "spearman_2d",
    "boltzmann_3d_distortion",
    "max_ring_size",
    "molwarp_distortion_W",
    "molwarp_w_2d",
    "molwarp_w_3d",
)

RING_SPAN_METRIC = "ring_closure_jump_max"

INTENSIVE_TARGETS: frozenset[str] = frozenset(
    {"gap", "mu", "homo", "lumo", "alpha", "r2"}
)
EXTENSIVE_TARGETS: frozenset[str] = frozenset(
    {"u0", "u298", "h298", "g298", "cv", "zpve"}
)

FIXED_VOCAB_TOKENIZERS: frozenset[str] = frozenset(
    {
        "canonical",
        "canonical_smiles",
        "rcm",
        "bfs",
        "spectral",
        "randomized",
        "adversarial",
    }
)

XGB_TOKENIZER_NAMES: frozenset[str] = frozenset(
    {"xgb", "xgboost", "classical_xgb", "classical"}
)

NUMERIC_SUMMARY_COLUMNS: tuple[str, ...] = (
    "abs_error",
    "sq_error",
    "excess_transformer_error",
    "bits_per_heavy_atom",
    "seq_len",
    "fertility",
    "n_heavy_atoms",
    "ring_closure_jump_max",
    "ring_closure_stretch",
)

FEATURE_COLUMNS: tuple[str, ...] = (
    "norm_edge_span",
    "norm_bandwidth",
    "ring_closure_stretch",
    "ring_closure_jump_mean",
    "ring_closure_jump_max",
    "ring_closure_jump_p95",
    "spearman_2d",
    "boltzmann_3d_distortion",
    "max_ring_size",
    "molwarp_distortion_W",
    "molwarp_w_2d",
    "molwarp_w_3d",
    "is_macrocycle",
    "is_bridged_or_spiro",
    "topology_regime",
    "ring_span_bin",
)

# ---------------------------------------------------------------------------
# Optional scientific dependencies (imported lazily so importing this module
# never hard-fails on a stripped-down environment).
# ---------------------------------------------------------------------------


def _import_rdkit() -> Any:
    from rdkit import Chem

    return Chem


def _import_measure() -> Any:
    from molwarp import measure

    return measure


def _import_get_tokenizer() -> Any:
    from molwarp.baselines import get_tokenizer

    return get_tokenizer


def _import_scipy_stats() -> Any:
    try:
        from scipy import stats as scipy_stats

        return scipy_stats
    except Exception:  # noqa: BLE001 - numpy fallbacks below
        return None


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _is_xgb_row(df: pd.DataFrame) -> pd.Series:
    tokenizer = df.get("tokenizer", pd.Series([""] * len(df), index=df.index))
    mode = df.get("arch_mode", pd.Series([""] * len(df), index=df.index))
    token_lower = tokenizer.astype(str).str.lower()
    mode_lower = mode.astype(str).str.lower()
    flags = mode_lower.eq("xgb") | token_lower.isin(XGB_TOKENIZER_NAMES)

    # The classical XGBoost baseline is written with Transformer metadata
    # (tokenizer="canonical_smiles", arch_pos_enc="rope", arch_mode="causal"),
    # so tokenizer/mode alone cannot identify it.  The artifact filename is the
    # reliable signal: preds_<dataset>__classical_xgb__s<seed>.parquet.
    if "source_file" in df.columns:
        source = df["source_file"].astype(str).str.lower()
        flags = flags | source.str.contains("classical_xgb", regex=False)
        flags = flags | source.str.contains("__xgb__", regex=False)
    if "task" in df.columns:
        task = df["task"].astype(str).str.lower()
        flags = flags | task.eq("classical_xgb")
    return flags.fillna(False).astype(bool)


def _add_within_target_z_columns(preds: pd.DataFrame) -> pd.DataFrame:
    """Add within-(dataset, target_name) z-scores for the error magnitudes.

    Standardization uses only non-XGBoost rows and is safe against zero or
    non-finite standard deviations (those rows get ``NaN``).
    """

    if preds.empty:
        return preds.copy()

    df = preds.copy()
    is_xgb = _is_xgb_row(df)
    group_columns = [c for c in ("dataset", "target_name") if c in df.columns]

    for source, out_column in (
        ("abs_error", "abs_error_z"),
        ("excess_transformer_error", "excess_transformer_error_z"),
    ):
        if source not in df.columns:
            df[out_column] = np.nan
            continue
        values = pd.to_numeric(df[source], errors="coerce")
        z = pd.Series(np.nan, index=df.index, dtype=float)
        transformer = ~is_xgb
        if group_columns and transformer.any():
            work = pd.DataFrame(
                {
                    **{column: df[column] for column in group_columns},
                    "_value": values,
                }
            ).loc[transformer]
            grouped = work.groupby(group_columns, dropna=False)["_value"]
            mean = grouped.transform("mean")
            std = grouped.transform("std")
            standardized = (work["_value"] - mean) / std.to_numpy()
            standardized = standardized.where(std.to_numpy() > 0)
            z.loc[work.index] = standardized.to_numpy()
        df[out_column] = z
    return df


def _span_bin(span: float | None) -> str:
    if span is None or not math.isfinite(float(span)):
        return "unknown"
    value = float(span)
    if value <= 4.0:
        return "[1..4]"
    if value <= 10.0:
        return "[5..10]"
    if value <= 20.0:
        return "[11..20]"
    return "[21+]"


def _safe_float(value: Any) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return out if math.isfinite(out) else float("nan")


def _json_safe(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    return value


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    x_arr = np.asarray(x, dtype=float).ravel()
    y_arr = np.asarray(y, dtype=float).ravel()
    # Constant (or effectively constant / non-finite) inputs make scipy emit
    # ``ConstantInputWarning`` and return NaN; guard before calling it.
    if x_arr.size < 3 or y_arr.size < 3:
        return float("nan")
    if np.ptp(x_arr) == 0 or np.ptp(y_arr) == 0:
        return float("nan")
    if not (np.isfinite(x_arr).all() and np.isfinite(y_arr).all()):
        return float("nan")
    stats = _import_scipy_stats()
    try:
        if stats is not None:
            value = stats.spearmanr(x_arr, y_arr).statistic
        else:  # pragma: no cover - scipy is a project dependency
            rx = pd.Series(x_arr).rank().to_numpy()
            ry = pd.Series(y_arr).rank().to_numpy()
            value = np.corrcoef(rx, ry)[0, 1]
        return _safe_float(value)
    except Exception:  # noqa: BLE001
        return float("nan")


def _safe_pearson(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 3 or np.unique(x).size < 2 or np.unique(y).size < 2:
        return float("nan")
    try:
        return _safe_float(np.corrcoef(x, y)[0, 1])
    except Exception:  # noqa: BLE001
        return float("nan")


# ---------------------------------------------------------------------------
# Ingestion
# ---------------------------------------------------------------------------


def _canonicalize_predictions(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize dtypes and add a few harmless derived columns."""

    df = df.copy()
    for column in ("seed", "seq_len", "n_heavy_atoms"):
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")
            if df[column].notna().all():
                df[column] = df[column].astype("int64")
    for column in (
        "abs_error",
        "sq_error",
        "nll_total",
        "bits_per_heavy_atom",
        "fertility",
        "total_train_flops",
        "y_true",
        "y_pred",
    ):
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")
    for column in (
        "mol_id",
        "canonical_smiles",
        "dataset",
        "split",
        "tokenizer",
        "traversal",
        "arch_pos_enc",
        "arch_mode",
        "target_name",
    ):
        if column in df.columns:
            df[column] = df[column].astype(str)
    return df


def load_predictions(results_dir: str | Path) -> pd.DataFrame:
    """Load and concatenate every ``preds_*.parquet`` in ``results_dir``."""

    results_dir = Path(results_dir)
    paths = sorted(results_dir.glob("preds_*.parquet"))
    frames: list[pd.DataFrame] = []
    for path in paths:
        frame = pd.read_parquet(path)
        if "source_file" not in frame.columns:
            frame = frame.copy()
            frame["source_file"] = path.name
        frames.append(frame)
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df = _canonicalize_predictions(df)
    try:
        from schemas import validate_predictions_df

        validate_predictions_df(df, allow_extra=True)
    except ImportError:  # pragma: no cover - executed as a script without path
        pass
    return df


def load_metrics(results_dir: str | Path) -> pd.DataFrame:
    """Load one row per run from ``*.json`` (``metrics_*.json`` included).

    Completion markers (``<run>.DONE.json``), aggregate artifacts (e.g.
    ``cpu_distortion_baselines`` / ``mechanistic_pe_mask``) and payloads without
    task/tokenizer metadata are skipped.  When a run is written twice
    (``<run>.json`` plus ``metrics_<run>.json``) it is de-duplicated on the
    canonical ``run_id``, deterministically preferring the legacy
    ``<run>.json`` so the same run is never double-counted.
    """

    results_dir = Path(results_dir)
    best: dict[str, tuple[int, dict[str, Any]]] = {}
    for path in sorted(results_dir.glob("*.json")):
        if path.name.endswith(DONE_SUFFIX):
            continue
        stem = path.stem
        is_metrics = stem.startswith(METRICS_PREFIX)
        run_id = stem[len(METRICS_PREFIX):] if is_metrics else stem
        if run_id in NON_RUN_STEMS or stem in NON_RUN_STEMS:
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(payload, dict):
            continue
        config = payload.get("config") if isinstance(payload.get("config"), dict) else {}
        task = payload.get("task") or config.get("task")
        tokenizer = config.get("tokenizer") or payload.get("tokenizer_name")
        if task is None and tokenizer is None:
            continue
        dataset = (
            payload.get("dataset_name")
            or config.get("dataset_name")
            or config.get("dataset")
            or payload.get("dataset")
        )
        row = {
            "metrics_file": path.name,
            "task": task,
            "dataset": dataset,
            "tokenizer": tokenizer,
            "arch_pos_enc": config.get("pos_encoding") or payload.get("pos_encoding"),
            "arch_mode": config.get("arch") or payload.get("arch"),
            "seq_len": payload.get("mean_seq_len"),
            "total_train_flops": payload.get("total_flops"),
            "val_metric": payload.get("val_metric"),
        }
        priority = 1 if is_metrics else 0
        previous = best.get(run_id)
        if previous is None or priority < previous[0]:
            best[run_id] = (priority, row)
    ordered = sorted(best.items(), key=lambda item: item[0])
    return pd.DataFrame([row for _, (_, row) in ordered])


def _fill_flops_from_metrics(
    preds: pd.DataFrame, metrics: pd.DataFrame
) -> pd.DataFrame:
    """Best-effort fill of missing iso-FLOPs bookkeeping from run metrics."""

    if metrics.empty or "total_train_flops" not in preds.columns:
        return preds
    needed = preds["total_train_flops"].isna()
    if not needed.any():
        return preds
    key = ["tokenizer", "arch_pos_enc", "arch_mode"]
    if any(column not in metrics.columns for column in key):
        return preds
    subset = metrics.dropna(subset=key + ["total_train_flops"])
    if subset.empty:
        return preds
    lookup = (
        subset.groupby(key, dropna=True)["total_train_flops"].mean().rename("_flops_fill")
    )
    out = preds.merge(lookup, on=key, how="left")
    out["total_train_flops"] = out["total_train_flops"].fillna(out["_flops_fill"])
    return out.drop(columns=["_flops_fill"])


# ---------------------------------------------------------------------------
# Tokenization, topology and exact distortion features
# ---------------------------------------------------------------------------


def _encode_tokens(
    canonical_smiles: str, tokenizer_name: str, traversal: str
) -> list[str]:
    get_tokenizer = _import_get_tokenizer()
    candidates = [tokenizer_name, traversal]
    for name in candidates:
        if not name:
            continue
        lowered = str(name).strip().lower()
        if lowered in {"", "none", "nan", "xgb", "xgboost"}:
            continue
        try:
            tokenizer = get_tokenizer(str(name))
            tokens = tokenizer.encode(canonical_smiles)
            if tokens:
                return [str(token) for token in tokens]
        except Exception:  # noqa: BLE001 - try the next candidate
            continue
    # Fine-grained glyph fallback: character tokens reconstruct canonical SMILES
    # losslessly and are always alignable.
    return list(canonical_smiles)


def _is_bridged_or_spiro(mol: Any, rings: Sequence[set[int]]) -> bool:
    for a in range(len(rings)):
        for b in range(a + 1, len(rings)):
            shared = rings[a] & rings[b]
            if len(shared) == 1:
                return True
            if len(shared) == 2:
                i, j = tuple(shared)
                if mol.GetBondBetweenAtoms(i, j) is None:
                    return True
            elif len(shared) >= 3:
                return True
    return False


def graph_topology(mol: Any) -> dict[str, Any]:
    """Return graph-topology descriptors and the discrete topology regime."""

    ring_info = mol.GetRingInfo()
    rings = [set(ring) for ring in ring_info.AtomRings()]
    num_rings = len(rings)
    max_ring_size = max((len(ring) for ring in rings), default=0)
    is_macrocycle = bool(max_ring_size >= MACROCYCLE_RING_SIZE)
    is_bridged_spiro = bool(_is_bridged_or_spiro(mol, rings))

    if num_rings == 0:
        regime = "acyclic"
    elif is_macrocycle:
        regime = "macrocycle"
    elif is_bridged_spiro:
        regime = "bridged_or_spiro"
    elif num_rings >= 2:
        regime = "fused"
    else:
        regime = "monocyclic"

    return {
        "num_rings": int(num_rings),
        "max_ring_size": int(max_ring_size),
        "is_macrocycle": is_macrocycle,
        "is_bridged_or_spiro": is_bridged_spiro,
        "topology_regime": regime,
    }


def _ring_closure_jump_stats(mol: Any, tokens: Sequence[str]) -> dict[str, float]:
    measure = _import_measure()
    try:
        alignment = measure.align_atoms_to_tokens(mol, tokens)
    except Exception:  # noqa: BLE001
        return {
            "ring_closure_jump_mean": float("nan"),
            "ring_closure_jump_max": float("nan"),
            "ring_closure_jump_p95": float("nan"),
        }
    token_index = alignment["token_index"]
    spans: list[float] = []
    for bond in mol.GetBonds():
        if not bond.IsInRing():
            continue
        u = bond.GetBeginAtomIdx()
        v = bond.GetEndAtomIdx()
        if token_index[u] < 0 or token_index[v] < 0:
            continue
        spans.append(abs(float(token_index[u]) - float(token_index[v])))
    if not spans:
        return {
            "ring_closure_jump_mean": 0.0,
            "ring_closure_jump_max": 0.0,
            "ring_closure_jump_p95": 0.0,
        }
    values = np.asarray(spans, dtype=float)
    return {
        "ring_closure_jump_mean": float(values.mean()),
        "ring_closure_jump_max": float(values.max()),
        "ring_closure_jump_p95": float(np.percentile(values, 95)),
    }


def compute_distortion_features(
    canonical_smiles: str,
    tokenizer_name: str,
    traversal: str,
    *,
    n_confs: int = DEFAULT_N_CONFS,
    conformer_cache: dict[Any, Any] | None = None,
    cache: dict[Any, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute exact distortion + topology features for one (mol, model) cell."""

    cache_key = (canonical_smiles, tokenizer_name, traversal, int(n_confs))
    if cache is not None and cache_key in cache:
        return dict(cache[cache_key])

    Chem = _import_rdkit()
    measure = _import_measure()
    mol = Chem.MolFromSmiles(canonical_smiles)
    if mol is None:
        return {}

    tokens = _encode_tokens(canonical_smiles, tokenizer_name, traversal)
    features: dict[str, Any] = {}
    try:
        metrics = measure.compute_distortion(
            mol,
            tokens,
            n_confs=int(n_confs),
            conformer_cache=conformer_cache,
        )
        for key in (
            "norm_edge_span",
            "norm_bandwidth",
            "ring_closure_stretch",
            "spearman_2d",
            "boltzmann_3d_distortion",
            "molwarp_distortion_W",
            "molwarp_w_2d",
            "molwarp_w_3d",
        ):
            features[key] = _safe_float(metrics.get(key))
    except Exception:  # noqa: BLE001 - leave NaNs, keep the row auditable
        for key in (
            "norm_edge_span",
            "norm_bandwidth",
            "ring_closure_stretch",
            "spearman_2d",
            "boltzmann_3d_distortion",
            "molwarp_distortion_W",
            "molwarp_w_2d",
            "molwarp_w_3d",
        ):
            features[key] = float("nan")

    features.update(_ring_closure_jump_stats(mol, tokens))
    features.update(graph_topology(mol))
    features["ring_span_bin"] = _span_bin(features.get(RING_SPAN_METRIC))

    if cache is not None:
        cache[cache_key] = dict(features)
    return features


def _prioritized_molecules(work: pd.DataFrame) -> list[str]:
    """Deterministically order molecules, prioritizing ``qm9_c7h10o2`` first.

    This guarantees the small C7H10O2 validation set is always fully covered
    by distortion features before the (much larger) scaffold split consumes the
    ``max_mols_distortion`` budget.  Ties / remaining molecules are ordered by
    canonical SMILES so the selection is reproducible.
    """

    if "canonical_smiles" not in work.columns:
        return []
    columns = ["canonical_smiles"]
    if "dataset" in work.columns:
        columns.append("dataset")
    mols = work.loc[:, columns].drop_duplicates()
    mols["canonical_smiles"] = mols["canonical_smiles"].astype(str)
    if "dataset" in mols.columns:
        dataset = mols["dataset"].astype(str).str.lower()
        is_c7 = dataset.str.contains("c7h10o2", regex=False)
        priority = mols.assign(_p=np.where(is_c7, 0, 1)).groupby(
            "canonical_smiles", sort=False
        )["_p"].min()
        ordered = sorted(priority.index, key=lambda smiles: (int(priority[smiles]), smiles))
    else:
        ordered = sorted(mols["canonical_smiles"].unique())
    return ordered


def attach_distortion_features(
    preds: pd.DataFrame,
    *,
    max_mols_distortion: int = DEFAULT_MAX_MOLS_DISTORTION,
    n_confs: int = DEFAULT_N_CONFS,
    conformer_cache: dict[Any, Any] | None = None,
) -> pd.DataFrame:
    """Join exact distortion/topology features onto prediction rows."""

    if preds.empty:
        return preds.copy()

    df = preds.copy()
    xgb_mask = _is_xgb_row(df)
    work = df.loc[~xgb_mask].copy()
    if "canonical_smiles" not in work.columns or work.empty:
        for column in FEATURE_COLUMNS:
            if column not in df.columns:
                df[column] = np.nan
        return df

    unique_mols = list(pd.unique(work["canonical_smiles"].dropna()))
    if max_mols_distortion and max_mols_distortion > 0:
        ordered = _prioritized_molecules(work)
        allowed = set(ordered[: int(max_mols_distortion)])
    else:
        allowed = set(unique_mols)
    subset = work[work["canonical_smiles"].isin(allowed)]

    key_columns = ["canonical_smiles", "tokenizer", "traversal"]
    combos = subset.loc[:, key_columns].drop_duplicates()

    if conformer_cache is None:
        conformer_cache = {}
    feature_cache: dict[Any, dict[str, Any]] = {}
    records: list[dict[str, Any]] = []
    for row in combos.itertuples(index=False):
        canonical = str(row.canonical_smiles)
        tokenizer = str(row.tokenizer)
        traversal = str(row.traversal)
        features = compute_distortion_features(
            canonical,
            tokenizer,
            traversal,
            n_confs=n_confs,
            conformer_cache=conformer_cache,
            cache=feature_cache,
        )
        if not features:
            continue
        record = {
            "canonical_smiles": canonical,
            "tokenizer": tokenizer,
            "traversal": traversal,
        }
        record.update(features)
        records.append(record)

    if records:
        features_df = pd.DataFrame(records)
        df = df.merge(features_df, on=key_columns, how="left", suffixes=("", "_feat"))
        # If the caller already carried feature names, prefer freshly computed.
        for column in FEATURE_COLUMNS:
            feat_col = f"{column}_feat"
            if feat_col in df.columns:
                df[column] = df[feat_col]
                df = df.drop(columns=[feat_col])
    for column in FEATURE_COLUMNS:
        if column not in df.columns:
            df[column] = np.nan
    return df


# ---------------------------------------------------------------------------
# XGBoost baseline matching
# ---------------------------------------------------------------------------


def attach_xgboost_baseline(preds: pd.DataFrame) -> pd.DataFrame:
    """Join matched XGBoost errors and derive excess Transformer error.

    The join prefers ``["mol_id", "dataset", "target_name"]`` and falls back to
    ``["canonical_smiles", "dataset", "target_name"]`` for artifacts whose
    molecule identifiers do not line up.  XGBoost baseline rows are flagged via
    ``is_xgboost_baseline`` and never receive an excess error themselves.
    """

    df = preds.copy()
    is_xgb = _is_xgb_row(df)
    df["is_xgboost_baseline"] = is_xgb

    if "xgboost_abs_error" in df.columns:
        df["xgboost_abs_error"] = pd.to_numeric(
            df["xgboost_abs_error"], errors="coerce"
        )
    else:
        df["xgboost_abs_error"] = np.nan

    primary_key = ["mol_id", "dataset", "target_name"]
    fallback_key = ["canonical_smiles", "dataset", "target_name"]

    if is_xgb.any():
        baseline = df.loc[is_xgb].copy()
        baseline["abs_error"] = pd.to_numeric(
            baseline["abs_error"], errors="coerce"
        )
        fill = pd.Series(np.nan, index=df.index, dtype=float)
        for keys in (primary_key, fallback_key):
            if not all(column in df.columns for column in keys):
                continue
            if not all(column in baseline.columns for column in keys):
                continue
            lookup = (
                baseline.groupby(keys, dropna=False)["abs_error"]
                .mean()
                .rename("_xgb_fill")
                .reset_index()
            )
            joined = df[keys].merge(lookup, on=keys, how="left", sort=False)
            joined.index = df.index
            fill = fill.where(fill.notna(), joined["_xgb_fill"].to_numpy())
        df["xgboost_abs_error"] = df["xgboost_abs_error"].where(
            df["xgboost_abs_error"].notna(), fill
        )

    abs_error = pd.to_numeric(df["abs_error"], errors="coerce")
    excess = abs_error - df["xgboost_abs_error"]
    df["excess_transformer_error"] = excess.where(~df["is_xgboost_baseline"], np.nan)
    return df


# ---------------------------------------------------------------------------
# Confound-controlled statistics
# ---------------------------------------------------------------------------


def _usable_controls(df: pd.DataFrame, controls: Sequence[str]) -> list[str]:
    """Drop missing, all-NaN and constant controls cleanly."""

    usable: list[str] = []
    for column in controls:
        if column not in df.columns:
            continue
        values = pd.to_numeric(df[column], errors="coerce")
        finite = values.dropna()
        if finite.empty:
            continue
        if finite.nunique() < 2:
            continue
        usable.append(column)
    return usable


def _control_matrix(df: pd.DataFrame, controls: Sequence[str]) -> np.ndarray:
    if not controls:
        return np.empty((len(df), 0), dtype=float)
    return np.column_stack(
        [pd.to_numeric(df[column], errors="coerce").to_numpy(dtype=float) for column in controls]
    )


def _residualize(values: np.ndarray, design: np.ndarray) -> np.ndarray:
    if design.shape[1] == 0:
        return values - values.mean() if values.size else values
    beta, *_ = np.linalg.lstsq(design, values, rcond=None)
    return values - design @ beta


def partial_correlation_stats(
    y: Sequence[float],
    x: Sequence[float],
    controls: np.ndarray | None = None,
) -> dict[str, float]:
    """Raw correlations plus residualized partial correlation and OLS R^2.

    ``controls`` is a ``(n, k)`` matrix without an intercept column; an
    intercept is added internally.  Returns NaNs for degenerate inputs.
    """

    y_arr = np.asarray(y, dtype=float).ravel()
    x_arr = np.asarray(x, dtype=float).ravel()
    if controls is None:
        ctrl = np.empty((y_arr.size, 0), dtype=float)
    else:
        ctrl = np.asarray(controls, dtype=float)
        if ctrl.ndim == 1:
            ctrl = ctrl[:, None]
        if ctrl.shape[0] != y_arr.size:
            raise ValueError("controls must have the same number of rows as y")

    mask = np.isfinite(y_arr) & np.isfinite(x_arr)
    if ctrl.size:
        mask &= np.isfinite(ctrl).all(axis=1)
    y_arr = y_arr[mask]
    x_arr = x_arr[mask]
    ctrl = ctrl[mask] if ctrl.size else ctrl

    result = {
        "n": float(y_arr.size),
        "raw_spearman": float("nan"),
        "raw_pearson": float("nan"),
        "partial_correlation": float("nan"),
        "partial_r2": float("nan"),
    }
    if y_arr.size < 3:
        return result

    result["raw_spearman"] = _safe_spearman(y_arr, x_arr)
    result["raw_pearson"] = _safe_pearson(y_arr, x_arr)

    design = np.ones((y_arr.size, 1), dtype=float)
    if ctrl.size:
        design = np.column_stack([design, ctrl])
    y_res = _residualize(y_arr, design)
    x_res = _residualize(x_arr, design)
    if np.unique(x_res).size < 2 or np.unique(y_res).size < 2:
        return result
    partial = _safe_pearson(y_res, x_res)
    result["partial_correlation"] = partial
    if math.isfinite(partial):
        result["partial_r2"] = float(partial * partial)
    return result


def _partial_correlation_fast(
    y: np.ndarray,
    x: np.ndarray,
    controls: np.ndarray | None,
) -> float:
    """Residualize ``y`` and ``x`` on ``[1, controls]`` and correlate leftovers."""

    n = y.size
    if n < 3:
        return float("nan")
    if controls is not None and controls.size:
        design = np.column_stack([np.ones(n), controls])
    else:
        design = np.ones((n, 1))
    stacked = np.column_stack([y, x])
    try:
        beta = np.linalg.solve(design.T @ design, design.T @ stacked)
        residuals = stacked - design @ beta
    except np.linalg.LinAlgError:  # pragma: no cover - singular controls
        residuals = np.column_stack(
            [_residualize(y, design), _residualize(x, design)]
        )
    if np.ptp(residuals[:, 0]) == 0 or np.ptp(residuals[:, 1]) == 0:
        return float("nan")
    return _safe_float(np.corrcoef(residuals[:, 0], residuals[:, 1])[0, 1])


def _bootstrap_ci(
    y: np.ndarray,
    x: np.ndarray,
    controls: np.ndarray | None,
    *,
    n_bootstrap: int,
    rng: np.random.Generator,
    max_n: int = DEFAULT_BOOTSTRAP_MAX_N,
) -> dict[str, tuple[float, float]]:
    keys = ("raw_spearman", "raw_pearson", "partial_correlation", "partial_r2")
    if n_bootstrap <= 0 or y.size < 4:
        return {key: (float("nan"), float("nan")) for key in keys}

    draws: dict[str, list[float]] = {key: [] for key in keys}
    n = y.size
    sample_size = int(min(n, max_n)) if max_n and max_n > 0 else n
    for _ in range(int(n_bootstrap)):
        idx = rng.integers(0, n, size=sample_size)
        ys = y[idx]
        xs = x[idx]
        cs = controls[idx] if controls is not None and controls.size else None
        partial = _partial_correlation_fast(ys, xs, cs)
        draws["partial_correlation"].append(partial)
        draws["partial_r2"].append(partial * partial if math.isfinite(partial) else float("nan"))
        draws["raw_pearson"].append(_safe_pearson(ys, xs))
        # ``_safe_spearman`` guards constant draws, eliminating the scipy
        # ``ConstantInputWarning`` that a direct ``spearmanr`` call would emit.
        draws["raw_spearman"].append(_safe_spearman(ys, xs))

    intervals: dict[str, tuple[float, float]] = {}
    for key, values in draws.items():
        arr = np.asarray(values, dtype=float)
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            intervals[key] = (float("nan"), float("nan"))
        else:
            intervals[key] = (
                float(np.percentile(arr, 2.5)),
                float(np.percentile(arr, 97.5)),
            )
    return intervals


def compute_partial_correlations(
    df: pd.DataFrame,
    *,
    n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
    seed: int = 0,
    bootstrap_max_n: int = DEFAULT_BOOTSTRAP_MAX_N,
) -> pd.DataFrame:
    """Raw + partial correlation sweep with bootstrap CIs and per-seed rows.

    The sweep covers:

    * pooled raw targets (``abs_error``, ``excess_transformer_error``,
      ``bits_per_heavy_atom``) plus pooled within-target z-standardized targets
      (``abs_error_z``, ``excess_transformer_error_z``) and per-seed subsets;
    * per-target scopes (``target_name=gap``, ``mu``, ``r2``, ``u0``) for the
      raw ``abs_error`` and ``excess_transformer_error`` targets;
    * per-dataset (``dataset=qm9_c7h10o2``, ``dataset=qm9_scaffold``) and
      per-architecture (``arch=rope__causal``, ...) scopes on the z-standardized
      targets.

    All scopes control for ``seq_len``, ``fertility`` and ``n_heavy_atoms``
    (constant / all-NaN controls are dropped per scope).
    """

    columns = [
        "target",
        "metric",
        "scope",
        "seed_scope",
        "n",
        "controls",
        "raw_spearman",
        "raw_spearman_lo",
        "raw_spearman_hi",
        "raw_pearson",
        "raw_pearson_lo",
        "raw_pearson_hi",
        "partial_correlation",
        "partial_correlation_lo",
        "partial_correlation_hi",
        "partial_r2",
        "partial_r2_lo",
        "partial_r2_hi",
    ]
    if df.empty:
        return pd.DataFrame(columns=columns)

    analysis = df.loc[~_is_xgb_row(df)].copy()
    if analysis.empty:
        return pd.DataFrame(columns=columns)

    rng = np.random.default_rng(int(seed))

    scopes: list[tuple[str, pd.DataFrame, tuple[str, ...]]] = [
        ("all", analysis, POOLED_TARGET_COLUMNS)
    ]
    if "seed" in analysis.columns:
        for seed_value, sub in analysis.groupby("seed", dropna=True):
            if len(sub) >= 3:
                scopes.append(
                    (f"seed={int(seed_value)}", sub, POOLED_TARGET_COLUMNS)
                )
    if "target_name" in analysis.columns:
        target_values = analysis["target_name"].astype(str)
        for name in PER_TARGET_NAMES:
            sub = analysis.loc[target_values == name]
            if len(sub) >= 3:
                scopes.append(
                    (
                        f"target_name={name}",
                        sub,
                        ("abs_error", "excess_transformer_error"),
                    )
                )
    if "dataset" in analysis.columns:
        dataset_values = analysis["dataset"].astype(str)
        for name in PER_DATASET_NAMES:
            sub = analysis.loc[dataset_values == name]
            if len(sub) >= 3:
                scopes.append((f"dataset={name}", sub, Z_TARGET_COLUMNS))
    if {"arch_pos_enc", "arch_mode"}.issubset(analysis.columns):
        pe_values = analysis["arch_pos_enc"].astype(str).str.lower()
        mode_values = analysis["arch_mode"].astype(str).str.lower()
        for pos_enc, mode in PER_ARCH_NAMES:
            sub = analysis.loc[(pe_values == pos_enc) & (mode_values == mode)]
            if len(sub) >= 3:
                scopes.append(
                    (f"arch={pos_enc}__{mode}", sub, Z_TARGET_COLUMNS)
                )

    rows: list[dict[str, Any]] = []
    for scope, sub, targets in scopes:
        controls = _usable_controls(sub, CONTROL_COLUMNS)
        ctrl = _control_matrix(sub, controls)
        for target in targets:
            if target not in sub.columns:
                continue
            y = pd.to_numeric(sub[target], errors="coerce").to_numpy(dtype=float)
            for metric in DISTORTION_METRICS:
                if metric not in sub.columns:
                    continue
                x = pd.to_numeric(sub[metric], errors="coerce").to_numpy(dtype=float)
                stats = partial_correlation_stats(y, x, ctrl)

                mask = np.isfinite(y) & np.isfinite(x)
                if ctrl.size:
                    mask &= np.isfinite(ctrl).all(axis=1)
                y_f = y[mask]
                x_f = x[mask]
                ctrl_f = ctrl[mask] if ctrl.size else ctrl

                intervals = _bootstrap_ci(
                    y_f,
                    x_f,
                    ctrl_f if ctrl.size else None,
                    n_bootstrap=n_bootstrap,
                    rng=rng,
                    max_n=bootstrap_max_n,
                )
                rows.append(
                    {
                        "target": target,
                        "metric": metric,
                        "scope": scope,
                        "seed_scope": scope,
                        "n": int(stats["n"]),
                        "controls": "|".join(controls) if controls else "",
                        "raw_spearman": stats["raw_spearman"],
                        "raw_spearman_lo": intervals["raw_spearman"][0],
                        "raw_spearman_hi": intervals["raw_spearman"][1],
                        "raw_pearson": stats["raw_pearson"],
                        "raw_pearson_lo": intervals["raw_pearson"][0],
                        "raw_pearson_hi": intervals["raw_pearson"][1],
                        "partial_correlation": stats["partial_correlation"],
                        "partial_correlation_lo": intervals["partial_correlation"][0],
                        "partial_correlation_hi": intervals["partial_correlation"][1],
                        "partial_r2": stats["partial_r2"],
                        "partial_r2_lo": intervals["partial_r2"][0],
                        "partial_r2_hi": intervals["partial_r2"][1],
                    }
                )
    return pd.DataFrame(rows, columns=columns)


# ---------------------------------------------------------------------------
# Stratified breakdowns
# ---------------------------------------------------------------------------


def _summarize(
    df: pd.DataFrame,
    group_columns: Sequence[str],
    extra_means: Sequence[str] = (),
) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=list(group_columns) + ["n", "mean_abs_error"])
    present_groups = [column for column in group_columns if column in df.columns]
    if not present_groups:
        return pd.DataFrame()

    work = df.copy()
    numeric = set(NUMERIC_SUMMARY_COLUMNS) | set(extra_means)
    for column in numeric:
        if column in work.columns:
            work[column] = pd.to_numeric(work[column], errors="coerce")

    grouped = work.groupby(present_groups, dropna=False)
    out = grouped.size().rename("n").reset_index()
    aggregates = {
        "mean_abs_error": "abs_error",
        "median_abs_error": "abs_error",
        "mean_sq_error": "sq_error",
        "mean_excess_transformer_error": "excess_transformer_error",
        "mean_bits_per_heavy_atom": "bits_per_heavy_atom",
        "mean_seq_len": "seq_len",
        "mean_fertility": "fertility",
    }
    for name, source in aggregates.items():
        if source not in work.columns:
            continue
        if name.startswith("median"):
            values = grouped[source].median()
        else:
            values = grouped[source].mean()
        out[name] = values.to_numpy()
    for column in extra_means:
        if column in work.columns:
            out[f"mean_{column}"] = grouped[column].mean().to_numpy()
    return out


def topology_stratified(df: pd.DataFrame) -> pd.DataFrame:
    return _summarize(
        df.loc[~_is_xgb_row(df)],
        ["topology_regime", "tokenizer", "arch_pos_enc", "arch_mode"],
        extra_means=("ring_closure_jump_max", "ring_closure_stretch"),
    )


def ring_span_bins(df: pd.DataFrame) -> pd.DataFrame:
    return _summarize(
        df.loc[~_is_xgb_row(df)],
        ["ring_span_bin", "tokenizer", "arch_pos_enc", "arch_mode"],
        extra_means=("ring_closure_jump_max",),
    )


def _formula(canonical_smiles: str, cache: dict[str, str]) -> str:
    if canonical_smiles in cache:
        return cache[canonical_smiles]
    Chem = _import_rdkit()
    formula = ""
    try:
        from rdkit.Chem import rdMolDescriptors

        mol = Chem.MolFromSmiles(canonical_smiles)
        if mol is not None:
            formula = rdMolDescriptors.CalcMolFormula(mol)
    except Exception:  # noqa: BLE001
        formula = ""
    cache[canonical_smiles] = formula
    return formula


def classify_target_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Attach a QM9 intensive / extensive / C7H10O2 target class column."""

    out = df.copy()
    formula_cache: dict[str, str] = {}
    classes: list[str] = []
    for row in out.itertuples(index=False):
        dataset = str(getattr(row, "dataset", "")).lower()
        target = str(getattr(row, "target_name", "")).strip().lower()
        smiles = str(getattr(row, "canonical_smiles", ""))
        formula = _formula(smiles, formula_cache).replace(" ", "")
        if "c7h10o2" in dataset or "c7h10o2" in target or formula == "C7H10O2":
            classes.append("c7h10o2_isomer")
        elif target in INTENSIVE_TARGETS:
            classes.append("intensive")
        elif target in EXTENSIVE_TARGETS:
            classes.append("extensive")
        else:
            classes.append("other")
    out["target_class"] = classes
    return out


def qm9_intensive_vs_extensive(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    classified = classify_target_rows(df)
    table = _summarize(
        classified,
        ["target_class", "target_name", "tokenizer", "arch_pos_enc", "arch_mode"],
        extra_means=("ring_closure_jump_max",),
    )
    isomers = classified[classified["target_class"] == "c7h10o2_isomer"]
    isomer_table = _summarize(
        isomers,
        ["canonical_smiles", "tokenizer", "arch_pos_enc", "arch_mode"],
        extra_means=("ring_closure_jump_max",),
    )
    return table, isomer_table


def _ols_slope(x: Sequence[float], y: Sequence[float]) -> dict[str, float]:
    x_arr = np.asarray(x, dtype=float).ravel()
    y_arr = np.asarray(y, dtype=float).ravel()
    mask = np.isfinite(x_arr) & np.isfinite(y_arr)
    x_arr = x_arr[mask]
    y_arr = y_arr[mask]
    result = {"slope": float("nan"), "intercept": float("nan"),
              "r2": float("nan"), "n": float(x_arr.size)}
    if x_arr.size < 3 or np.unique(x_arr).size < 2:
        return result
    design = np.column_stack([np.ones(x_arr.size), x_arr])
    beta, *_ = np.linalg.lstsq(design, y_arr, rcond=None)
    pred = design @ beta
    ss_res = float(((y_arr - pred) ** 2).sum())
    ss_tot = float(((y_arr - y_arr.mean()) ** 2).sum())
    result["slope"] = float(beta[1])
    result["intercept"] = float(beta[0])
    result["r2"] = (1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    return result


def mechanistic_slopes(df: pd.DataFrame) -> pd.DataFrame:
    """OLS slope of error on token ring-closure span across PE / mask arms."""

    columns = [
        "arch_pos_enc",
        "arch_mode",
        "target",
        "span_metric",
        "n",
        "slope",
        "intercept",
        "r2",
    ]
    if df.empty or RING_SPAN_METRIC not in df.columns:
        return pd.DataFrame(columns=columns)

    subset = df.loc[
        df["arch_pos_enc"].astype(str).str.lower().isin(["rope", "alibi", "nope"])
        & df["arch_mode"].astype(str).str.lower().isin(["causal", "mlm"])
    ]
    rows: list[dict[str, Any]] = []
    for (pe, mode), group in subset.groupby(["arch_pos_enc", "arch_mode"], dropna=False):
        for target in ("abs_error", "excess_transformer_error"):
            if target not in group.columns:
                continue
            stats = _ols_slope(group[RING_SPAN_METRIC], group[target])
            rows.append(
                {
                    "arch_pos_enc": pe,
                    "arch_mode": mode,
                    "target": target,
                    "span_metric": RING_SPAN_METRIC,
                    **stats,
                }
            )
    return pd.DataFrame(rows, columns=columns)


_TOKENIZER_ALIASES = {
    "canonicalsmiles": "canonical",
    "canonical_smiles": "canonical",
    "rcmsmiles": "rcm",
    "bfssmiles": "bfs",
    "spectralsmiles": "spectral",
    "randomizedsmiles": "randomized",
    "adversarialsmiles": "adversarial",
}


def _normalize_tokenizer_name(value: Any) -> str:
    lowered = str(value).strip().lower()
    return _TOKENIZER_ALIASES.get(lowered, lowered)


def causal_isolation_report(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["tokenizer", "n", "mean_abs_error"])

    work = df.copy()
    work["tokenizer"] = work["tokenizer"].map(_normalize_tokenizer_name)
    lowered = work["tokenizer"].astype(str).str.lower()
    mask = (
        lowered.isin(FIXED_VOCAB_TOKENIZERS)
        & work["arch_mode"].astype(str).str.lower().eq("causal")
        & work["arch_pos_enc"].astype(str).str.lower().eq("rope")
    )
    subset = work.loc[mask]
    return _summarize(
        subset,
        ["tokenizer"],
        extra_means=("ring_closure_jump_max", "ring_closure_stretch"),
    )


# ---------------------------------------------------------------------------
# Worst failure cases
# ---------------------------------------------------------------------------


def _bfs_hops(adjacency: Sequence[Sequence[int]], start: int) -> list[int]:
    distances = [-1] * len(adjacency)
    distances[start] = 0
    queue: deque[int] = deque([start])
    while queue:
        node = queue.popleft()
        for neighbour in adjacency[node]:
            if distances[neighbour] < 0:
                distances[neighbour] = distances[node] + 1
                queue.append(neighbour)
    return distances


def _molecule_details(
    canonical_smiles: str,
    tokenizer: str,
    traversal: str,
    *,
    n_confs: int,
    cache: dict[Any, dict[str, Any]],
) -> dict[str, Any]:
    key = (canonical_smiles, tokenizer, traversal, int(n_confs))
    if key in cache:
        return cache[key]

    Chem = _import_rdkit()
    measure = _import_measure()
    details: dict[str, Any] = {
        "atom_to_token": [],
        "ring_closure_jumps": [],
        "contacts_3d": [],
        "error": None,
    }
    mol = Chem.MolFromSmiles(canonical_smiles)
    if mol is None:
        details["error"] = "invalid SMILES"
        cache[key] = details
        return details

    try:
        tokens = _encode_tokens(canonical_smiles, tokenizer, traversal)
        alignment = measure.align_atoms_to_tokens(mol, tokens)
        token_index = alignment["token_index"]
        details["atom_to_token"] = [
            {"atom_index": int(atom), "token_index": int(token)}
            for atom, token in sorted(alignment["atom_to_token"].items())
        ]

        ring_jumps: list[dict[str, Any]] = []
        for bond in mol.GetBonds():
            if not bond.IsInRing():
                continue
            u = bond.GetBeginAtomIdx()
            v = bond.GetEndAtomIdx()
            if token_index[u] < 0 or token_index[v] < 0:
                continue
            ring_jumps.append(
                {
                    "atom_u": int(u),
                    "atom_v": int(v),
                    "token_u": int(token_index[u]),
                    "token_v": int(token_index[v]),
                    "token_span": int(abs(token_index[u] - token_index[v])),
                }
            )
        ring_jumps.sort(key=lambda item: item["token_span"], reverse=True)
        details["ring_closure_jumps"] = ring_jumps[:10]

        heavy = [
            idx
            for idx in range(mol.GetNumAtoms())
            if mol.GetAtomWithIdx(idx).GetAtomicNum() > 1
        ]
        heavy_set = set(heavy)
        adjacency: list[list[int]] = [[] for _ in range(mol.GetNumAtoms())]
        for bond in mol.GetBonds():
            u = bond.GetBeginAtomIdx()
            v = bond.GetEndAtomIdx()
            if u in heavy_set and v in heavy_set:
                adjacency[u].append(v)
                adjacency[v].append(u)

        hops: dict[tuple[int, int], int] = {}
        for u in heavy:
            distances = _bfs_hops(adjacency, u)
            for v in heavy:
                if v > u and distances[v] >= 0:
                    hops[(u, v)] = distances[v]

        ensemble = measure.compute_boltzmann_3d_distances(
            mol, n_confs=int(n_confs)
        )
        mean_distances = np.asarray(ensemble["mean_distances"], dtype=float)
        ensemble_heavy = list(ensemble["heavy_indices"])
        position = {atom: idx for idx, atom in enumerate(ensemble_heavy)}
        contacts: list[dict[str, Any]] = []
        for u in heavy:
            for v in heavy:
                if v <= u:
                    continue
                hop = hops.get((u, v))
                if hop is None or hop < 4:
                    continue
                try:
                    distance = float(mean_distances[position[u], position[v]])
                except KeyError:
                    continue
                if not math.isfinite(distance) or distance >= 4.5:
                    continue
                contacts.append(
                    {
                        "atom_u": int(u),
                        "atom_v": int(v),
                        "graph_hops": int(hop),
                        "distance_3d": distance,
                        "contact_gap": float(4.5 - distance),
                        "token_span": int(abs(token_index[u] - token_index[v])),
                    }
                )
        contacts.sort(key=lambda item: item["contact_gap"], reverse=True)
        details["contacts_3d"] = contacts[:10]
    except Exception as exc:  # noqa: BLE001 - keep the case, note the failure
        details["error"] = str(exc)

    cache[key] = details
    return details


def build_worst_failure_cases(
    df: pd.DataFrame,
    *,
    top_k: int = DEFAULT_TOP_K_WORST,
    n_confs: int = DEFAULT_N_CONFS,
) -> tuple[list[dict[str, Any]], str]:
    """Return top failure cases and the score column used."""

    if df.empty:
        return [], "abs_error"

    analysis = df.loc[~_is_xgb_row(df)].copy()
    if analysis.empty:
        analysis = df.copy()

    if (
        "excess_transformer_error" in analysis.columns
        and analysis["excess_transformer_error"].notna().any()
    ):
        score_column = "excess_transformer_error"
    else:
        score_column = "abs_error"

    analysis["_score"] = pd.to_numeric(analysis[score_column], errors="coerce")
    analysis = analysis.dropna(subset=["_score"])
    analysis = analysis.sort_values("_score", ascending=False)
    # One case per molecule keeps the audit diverse.
    dedup_column = "mol_id" if "mol_id" in analysis.columns else "canonical_smiles"
    analysis = analysis.drop_duplicates(subset=[dedup_column], keep="first")
    analysis = analysis.head(int(top_k))

    details_cache: dict[Any, dict[str, Any]] = {}
    cases: list[dict[str, Any]] = []
    for row in analysis.itertuples(index=False):
        tokenizer = str(getattr(row, "tokenizer", ""))
        traversal = str(getattr(row, "traversal", ""))
        canonical = str(getattr(row, "canonical_smiles", ""))
        details = _molecule_details(
            canonical,
            tokenizer,
            traversal,
            n_confs=n_confs,
            cache=details_cache,
        )
        case = {
            "mol_id": str(getattr(row, "mol_id", "")),
            "canonical_smiles": canonical,
            "dataset": str(getattr(row, "dataset", "")),
            "split": str(getattr(row, "split", "")),
            "tokenizer": tokenizer,
            "traversal": traversal,
            "arch_pos_enc": str(getattr(row, "arch_pos_enc", "")),
            "arch_mode": str(getattr(row, "arch_mode", "")),
            "target_name": str(getattr(row, "target_name", "")),
            "y_true": _safe_float(getattr(row, "y_true", float("nan"))),
            "y_pred": _safe_float(getattr(row, "y_pred", float("nan"))),
            "abs_error": _safe_float(getattr(row, "abs_error", float("nan"))),
            "excess_transformer_error": _safe_float(
                getattr(row, "excess_transformer_error", float("nan"))
            ),
            "score_column": score_column,
            "score": _safe_float(getattr(row, "_score", float("nan"))),
            "error": details.get("error"),
            "atom_to_token": details["atom_to_token"],
            "ring_closure_jumps": details["ring_closure_jumps"],
            "contacts_3d": details["contacts_3d"],
        }
        cases.append(_json_safe(case))
    return cases, score_column


def _write_worst_cases_markdown(
    path: Path, cases: Sequence[dict[str, Any]], score_column: str
) -> None:
    lines = [
        "# Stage 2 worst failure cases",
        "",
        f"Ranked by `{score_column}` (one case per molecule).",
        "",
        "| # | mol_id | smiles | tokenizer | PE / mask | abs_error | excess |",
        "|---|--------|--------|-----------|-----------|-----------|--------|",
    ]
    for i, case in enumerate(cases, start=1):
        lines.append(
            "| {i} | {mol_id} | `{smiles}` | {tokenizer} | {pe}/{mode} | "
            "{abs_error:.4g} | {excess} |".format(
                i=i,
                mol_id=case["mol_id"],
                smiles=case["canonical_smiles"],
                tokenizer=case["tokenizer"],
                pe=case["arch_pos_enc"],
                mode=case["arch_mode"],
                abs_error=case["abs_error"] if math.isfinite(case["abs_error"]) else float("nan"),
                excess=(
                    f"{case['excess_transformer_error']:.4g}"
                    if isinstance(case["excess_transformer_error"], (int, float))
                    else "n/a"
                ),
            )
        )
    lines.append("")
    for i, case in enumerate(cases, start=1):
        lines.append(f"## {i}. {case['mol_id']} — `{case['canonical_smiles']}`")
        lines.append("")
        lines.append(
            f"- model: `{case['tokenizer']}` / `{case['arch_pos_enc']}` / "
            f"`{case['arch_mode']}`; target `{case['target_name']}`"
        )
        if case.get("error"):
            lines.append(f"- detail error: {case['error']}")
        lines.append(
            f"- atom→token mappings: {len(case['atom_to_token'])} heavy atoms; "
            f"longest ring-closure jumps: "
            + ", ".join(
                str(jump["token_span"]) for jump in case["ring_closure_jumps"][:5]
            )
        )
        for contact in case["contacts_3d"][:5]:
            lines.append(
                "- 3D contact gap {gap:.3f} Å (d3D={dist:.3f}, hops={hops}, "
                "token span={span})".format(
                    gap=contact["contact_gap"],
                    dist=contact["distance_3d"],
                    hops=contact["graph_hops"],
                    span=contact["token_span"],
                )
            )
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Stage 3 handoff
# ---------------------------------------------------------------------------


def build_stage3_input(df: pd.DataFrame) -> pd.DataFrame:
    """Build a clean per-molecule feature + multi-model error matrix.

    Long-form rows keep every model-specific feature (so plots can filter by PE
    or mask) while ``error__<tokenizer>__<pe>__<mode>`` columns broadcast the
    matched per-molecule errors of every model.
    """

    if df.empty:
        return df.copy()

    key = ["mol_id", "canonical_smiles", "dataset", "split", "seed", "target_name"]
    key = [column for column in key if column in df.columns]

    work = df.copy()
    work["_model"] = (
        work["tokenizer"].astype(str)
        + "__"
        + work["arch_pos_enc"].astype(str)
        + "__"
        + work["arch_mode"].astype(str)
    )
    wide = work.pivot_table(
        index=key, columns="_model", values="abs_error", aggfunc="mean"
    )
    wide.columns = [f"error__{column}" for column in wide.columns]
    wide = wide.reset_index()

    long_key = key + [
        column
        for column in ("tokenizer", "traversal", "arch_pos_enc", "arch_mode")
        if column in work.columns
    ]
    base = work.sort_values(long_key, kind="stable").drop_duplicates(
        subset=long_key, keep="first"
    )
    base = base.drop(columns=["_model"])
    merged = base.merge(wide, on=key, how="left")
    return merged.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------


def _top_partial_table(
    partial: pd.DataFrame,
    target: str,
    scope: str,
    *,
    limit: int = 10,
) -> list[str]:
    header = [
        "| metric | partial ρ | 95% CI | partial R² | n |",
        "|--------|-----------|--------|-----------|---|",
    ]
    if partial.empty:
        return header + ["| — | — | — | — | — |"]
    subset = partial.loc[
        (partial["target"] == target) & (partial["scope"] == scope)
    ].copy()
    subset["_abs"] = subset["partial_correlation"].abs()
    subset = subset.dropna(subset=["_abs"]).sort_values("_abs", ascending=False)
    if subset.empty:
        return header + ["| — | — | — | — | — |"]
    lines = list(header)
    for row in subset.head(limit).itertuples(index=False):
        lines.append(
            "| {metric} | {pc:.3f} | [{lo:.3f}, {hi:.3f}] | {r2:.3f} | {n} |".format(
                metric=row.metric,
                pc=row.partial_correlation,
                lo=row.partial_correlation_lo,
                hi=row.partial_correlation_hi,
                r2=row.partial_r2,
                n=row.n,
            )
        )
    return lines


def _write_summary(
    path: Path,
    *,
    preds: pd.DataFrame,
    partial: pd.DataFrame,
    controls: Sequence[str],
    outputs: dict[str, Path],
    n_bootstrap: int,
    worst_score: str,
) -> None:
    lines = [
        "# Stage 2 failure diagnosis summary",
        "",
        f"- prediction rows: **{len(preds)}**",
        f"- unique molecules: **{preds['canonical_smiles'].nunique() if 'canonical_smiles' in preds else 0}**",
        f"- bootstrap resamples: **{n_bootstrap}**",
        f"- controls (after dropping constant/all-NaN): "
        + (", ".join(f"`{c}`" for c in controls) if controls else "none"),
        f"- worst-case ranking score: `{worst_score}`",
        "",
        "## Top confound-controlled partial correlations — `abs_error_z` (pooled, within-target standardized)",
        "",
    ]
    lines.extend(_top_partial_table(partial, "abs_error_z", "all"))
    lines.extend(
        [
            "",
            "## Top confound-controlled partial correlations — `excess_transformer_error_z` (pooled)",
            "",
        ]
    )
    lines.extend(_top_partial_table(partial, "excess_transformer_error_z", "all"))
    lines.extend(
        [
            "",
            "## Per-target highlights (`abs_error` / `excess_transformer_error`)",
            "",
        ]
    )
    for target_name in PER_TARGET_NAMES:
        for target in ("abs_error", "excess_transformer_error"):
            subset = partial.loc[
                (partial["target"] == target)
                & (partial["scope"] == f"target_name={target_name}")
            ].copy()
            subset["_abs"] = subset["partial_correlation"].abs()
            subset = subset.dropna(subset=["_abs"]).sort_values(
                "_abs", ascending=False
            )
            if subset.empty:
                continue
            best = subset.iloc[0]
            lines.append(
                "- `target_name={name}` / `{target}`: strongest metric `{metric}` "
                "partial ρ = {pc:.3f} [{lo:.3f}, {hi:.3f}], partial R² = {r2:.3f}, "
                "n = {n}".format(
                    name=target_name,
                    target=target,
                    metric=best["metric"],
                    pc=best["partial_correlation"],
                    lo=best["partial_correlation_lo"],
                    hi=best["partial_correlation_hi"],
                    r2=best["partial_r2"],
                    n=int(best["n"]),
                )
            )
    lines.extend(
        [
            "",
            "## Top confound-controlled partial correlations — `abs_error` (legacy pooled view)",
            "",
        ]
    )
    lines.extend(_top_partial_table(partial, "abs_error", "all"))

    lines.extend(["", "## Artifacts", ""])
    for name, out_path in outputs.items():
        # Render ports of the artifact name only: absolute Windows/local paths
        # (``D:\...``) make the checked-in summary non-portable.
        portable = Path(out_path).name
        lines.append(f"- `{name}` → `{portable}`")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def run_diagnostics(
    results_dir: str | Path = DEFAULT_RESULTS_DIR,
    out_dir: str | Path = DEFAULT_OUT_DIR,
    *,
    figures_dir: str | Path | None = None,
    n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
    max_mols_distortion: int = DEFAULT_MAX_MOLS_DISTORTION,
    top_k_worst: int = DEFAULT_TOP_K_WORST,
    n_confs: int = DEFAULT_N_CONFS,
    seed: int = 0,
) -> dict[str, Path]:
    """Run the full Stage 2 diagnosis and write all audit artifacts."""

    results_dir = Path(results_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    preds = load_predictions(results_dir)
    metrics = load_metrics(results_dir)

    outputs: dict[str, Path] = {}

    if not metrics.empty:
        manifest_path = out_dir / "metrics_manifest.csv"
        metrics.to_csv(manifest_path, index=False)
        outputs["metrics_manifest"] = manifest_path
        preds = _fill_flops_from_metrics(preds, metrics)

    if preds.empty:
        summary_path = out_dir / "stage2_summary.md"
        summary_path.write_text(
            "# Stage 2 failure diagnosis summary\n\nNo `preds_*.parquet` artifacts "
            f"found in `{Path(results_dir).name}`.\n",
            encoding="utf-8",
        )
        outputs["stage2_summary"] = summary_path
        return outputs

    conformer_cache: dict[Any, Any] = {}
    preds = attach_xgboost_baseline(preds)
    preds = _add_within_target_z_columns(preds)
    preds = attach_distortion_features(
        preds,
        max_mols_distortion=max_mols_distortion,
        n_confs=n_confs,
        conformer_cache=conformer_cache,
    )

    features_path = out_dir / "stage2_predictions_with_features.parquet"
    preds.to_parquet(features_path, index=False)
    outputs["stage2_predictions_with_features"] = features_path

    controls = _usable_controls(
        preds.loc[~_is_xgb_row(preds)], CONTROL_COLUMNS
    )
    partial = compute_partial_correlations(
        preds, n_bootstrap=n_bootstrap, seed=seed
    )
    partial_path = out_dir / "partial_correlations.csv"
    partial.to_csv(partial_path, index=False)
    outputs["partial_correlations"] = partial_path

    topology = topology_stratified(preds)
    topology_path = out_dir / "topology_stratified.csv"
    topology.to_csv(topology_path, index=False)
    outputs["topology_stratified"] = topology_path

    bins = ring_span_bins(preds)
    bins_path = out_dir / "ring_span_bins.csv"
    bins.to_csv(bins_path, index=False)
    outputs["ring_span_bins"] = bins_path

    qm9_table, isomer_table = qm9_intensive_vs_extensive(preds)
    qm9_path = out_dir / "qm9_intensive_vs_extensive.csv"
    qm9_table.to_csv(qm9_path, index=False)
    outputs["qm9_intensive_vs_extensive"] = qm9_path

    isomer_path = out_dir / "c7h10o2_isomer_breakdown.csv"
    isomer_table.to_csv(isomer_path, index=False)
    outputs["c7h10o2_isomer_breakdown"] = isomer_path

    slopes = mechanistic_slopes(preds)
    slopes_path = out_dir / "mechanistic_slopes.csv"
    slopes.to_csv(slopes_path, index=False)
    outputs["mechanistic_slopes"] = slopes_path

    causal = causal_isolation_report(preds)
    causal_path = out_dir / "causal_isolation_report.csv"
    causal.to_csv(causal_path, index=False)
    outputs["causal_isolation_report"] = causal_path

    stage3 = build_stage3_input(preds)
    stage3_path = out_dir / "stage3_autoresearch_input.parquet"
    stage3.to_parquet(stage3_path, index=False)
    outputs["stage3_autoresearch_input"] = stage3_path

    cases, worst_score = build_worst_failure_cases(
        preds, top_k=top_k_worst, n_confs=n_confs
    )
    cases_json = out_dir / "worst_failure_cases.json"
    cases_json.write_text(
        json.dumps(
            {
                "score_column": worst_score,
                "n_cases": len(cases),
                "cases": cases,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    outputs["worst_failure_cases_json"] = cases_json

    cases_md = out_dir / "worst_failure_cases.md"
    _write_worst_cases_markdown(cases_md, cases, worst_score)
    outputs["worst_failure_cases_md"] = cases_md

    summary_path = out_dir / "stage2_summary.md"
    _write_summary(
        summary_path,
        preds=preds,
        partial=partial,
        controls=controls,
        outputs=outputs,
        n_bootstrap=n_bootstrap,
        worst_score=worst_score,
    )
    outputs["stage2_summary"] = summary_path

    if figures_dir is not None:
        try:
            import plot_results

            generated = plot_results.generate_all_plots(
                results_dir,
                Path(figures_dir),
                stage2_dir=out_dir,
            )
            for name, path in generated.items():
                outputs[f"figure_{name}"] = Path(path)
        except Exception as exc:  # noqa: BLE001 - figures are optional
            sys.stderr.write(f"[diagnose] figure rendering skipped ({exc})\n")

    return outputs


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stage 2 confound-controlled failure diagnosis for molwarp."
    )
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--figures-dir", type=Path, default=None)
    parser.add_argument("--n-bootstrap", type=int, default=DEFAULT_N_BOOTSTRAP)
    parser.add_argument(
        "--max-mols-distortion", type=int, default=DEFAULT_MAX_MOLS_DISTORTION
    )
    parser.add_argument("--top-k-worst", type=int, default=DEFAULT_TOP_K_WORST)
    parser.add_argument("--n-confs", type=int, default=DEFAULT_N_CONFS)
    parser.add_argument("--seed", type=int, default=0)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    outputs = run_diagnostics(
        args.results_dir,
        args.out_dir,
        figures_dir=args.figures_dir,
        n_bootstrap=args.n_bootstrap,
        max_mols_distortion=args.max_mols_distortion,
        top_k_worst=args.top_k_worst,
        n_confs=args.n_confs,
        seed=args.seed,
    )
    for name, path in outputs.items():
        print(f"[diagnose] {name}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
