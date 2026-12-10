#!/usr/bin/env python3
"""Phase 2 metric-validity tests for the frozen MolWarp functional W*.

The script reads archived Wave-1 causal-LM JSONs and the Stage 2
``stage3_autoresearch_input.parquet`` (and, when available, the Phase 2 CPU
benchmark W* features) and asks whether W* predicts downstream
``val_bp_atom`` / MAE **beyond** the obvious confounds:

``fertility``, ``seq_len``, ``mean_edge_span`` and graph ``bandwidth``.

Reported statistics
-------------------
* Pearson r, Spearman rho, Kendall tau (raw).
* Partial Spearman & partial Kendall tau controlling for fertility + seq_len
  (and the full base-feature set) via rank-residualisation, with 1,000-resample
  bootstrap 95% CIs.
* Leave-one-tokenizer-out (LOTO) R^2 and Spearman for a base-feature model and
  for base features + W*.
* An explicit monotonicity-break test for the low-W*/low-fertility baselines
  (``smirk_gpe``, ``spe``, ``ape``, ``molwarp``).

Outputs ``experiments/results/phase2/phase2_metric_validity.json`` and a
markdown summary.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
DEFAULT_ARCHIVE_DIR = REPO_ROOT / "experiments" / "results_archive_prefix"
DEFAULT_PHASE2_DIR = REPO_ROOT / "experiments" / "results" / "phase2"
DEFAULT_OUT_DIR = DEFAULT_PHASE2_DIR

BASE_FEATURES: tuple[str, ...] = (
    "fertility",
    "seq_len",
    "norm_edge_span",
    "norm_bandwidth",
)
LOW_W_BASELINES: tuple[str, ...] = ("smirk_gpe", "spe", "ape", "molwarp")


# ---------------------------------------------------------------------------
# Correlation primitives
# ---------------------------------------------------------------------------


def _rank(values: Iterable[float]) -> np.ndarray:
    from scipy.stats import rankdata

    array = np.asarray(list(values), dtype=np.float64)
    return rankdata(array, method="average")


def _control_columns(controls: Any) -> list[np.ndarray]:
    """Normalise ``controls`` into a list of 1-D numeric columns."""

    if controls is None:
        return []
    if isinstance(controls, np.ndarray):
        if controls.ndim <= 1:
            return [np.asarray(controls, dtype=np.float64).reshape(-1)]
        return [np.asarray(controls[:, index], dtype=np.float64) for index in range(controls.shape[1])]
    columns: list[np.ndarray] = []
    for column in controls:
        array = np.asarray(column, dtype=np.float64)
        if array.ndim == 0:
            array = array.reshape(1)
        columns.append(array)
    return columns


def _clean_arrays(
    y: Iterable[float],
    x: Iterable[float],
    controls: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y_array = np.asarray(list(y), dtype=np.float64)
    x_array = np.asarray(list(x), dtype=np.float64)
    columns = _control_columns(controls)
    if columns:
        control_matrix = np.column_stack(columns)
    else:
        control_matrix = np.empty((y_array.size, 0), dtype=np.float64)
    mask = np.isfinite(y_array) & np.isfinite(x_array)
    if control_matrix.size:
        mask &= np.isfinite(control_matrix).all(axis=1)
    return y_array[mask], x_array[mask], control_matrix[mask]


def rank_residualize(
    values: Iterable[float], controls: Any
) -> np.ndarray:
    """Residualise ranks of ``values`` on ranks of ``controls`` (OLS)."""

    ranked = _rank(values)
    columns = _control_columns(controls)
    if not columns:
        return ranked - np.mean(ranked)
    design = np.column_stack([np.ones(ranked.size)] + [_rank(column) for column in columns])
    coefficients, *_ = np.linalg.lstsq(design, ranked, rcond=None)
    return ranked - design @ coefficients


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    from scipy.stats import pearsonr

    if x.size < 3 or np.std(x) == 0.0 or np.std(y) == 0.0:
        return 0.0
    value, _ = pearsonr(x, y)
    return float(value) if np.isfinite(value) else 0.0


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    from scipy.stats import spearmanr

    if x.size < 3 or np.std(x) == 0.0 or np.std(y) == 0.0:
        return 0.0
    value, _ = spearmanr(x, y)
    return float(value) if np.isfinite(value) else 0.0


def _kendall(x: np.ndarray, y: np.ndarray) -> float:
    from scipy.stats import kendalltau

    if x.size < 3 or np.std(x) == 0.0 or np.std(y) == 0.0:
        return 0.0
    value, _ = kendalltau(x, y)
    return float(value) if np.isfinite(value) else 0.0


def partial_spearman(
    y: Iterable[float],
    x: Iterable[float],
    controls: Iterable[Iterable[float]] | None,
) -> float:
    """Partial Spearman rho via rank residualisation."""

    y_clean, x_clean, control_matrix = _clean_arrays(y, x, controls)
    if y_clean.size < 3:
        return 0.0
    residual_y = rank_residualize(y_clean, control_matrix if control_matrix.size else None)
    residual_x = rank_residualize(x_clean, control_matrix if control_matrix.size else None)
    return _pearson(residual_x, residual_y)


def partial_kendall(
    y: Iterable[float],
    x: Iterable[float],
    controls: Iterable[Iterable[float]] | None,
) -> float:
    """Partial Kendall tau via rank residualisation."""

    y_clean, x_clean, control_matrix = _clean_arrays(y, x, controls)
    if y_clean.size < 3:
        return 0.0
    residual_y = rank_residualize(y_clean, control_matrix if control_matrix.size else None)
    residual_x = rank_residualize(x_clean, control_matrix if control_matrix.size else None)
    return _kendall(residual_x, residual_y)


def _bootstrap_ci(
    function: Any,
    y: np.ndarray,
    x: np.ndarray,
    controls: np.ndarray,
    *,
    n_bootstrap: int,
    seed: int,
    confidence: float = 0.95,
) -> tuple[float, float]:
    if y.size < 3 or n_bootstrap <= 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    stats = np.empty(int(n_bootstrap), dtype=np.float64)
    for index in range(int(n_bootstrap)):
        sample = rng.integers(0, y.size, size=y.size)
        sample_y = y[sample]
        sample_x = x[sample]
        sample_controls = controls[sample] if controls.size else controls
        try:
            stats[index] = function(sample_y, sample_x, sample_controls if sample_controls.size else None)
        except Exception:  # noqa: BLE001
            stats[index] = np.nan
    stats = stats[np.isfinite(stats)]
    if stats.size == 0:
        return float("nan"), float("nan")
    alpha = (1.0 - confidence) / 2.0
    low, high = np.percentile(stats, [100.0 * alpha, 100.0 * (1.0 - alpha)])
    return float(low), float(high)


def correlation_report(
    y: Iterable[float],
    x: Iterable[float],
    controls: Iterable[Iterable[float]] | None = None,
    *,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Raw + partial correlations with bootstrap CIs."""

    y_clean, x_clean, control_matrix = _clean_arrays(y, x, controls)
    report: dict[str, float] = {
        "n": float(y_clean.size),
        "pearson": _pearson(x_clean, y_clean),
        "spearman": _spearman(x_clean, y_clean),
        "kendall": _kendall(x_clean, y_clean),
    }
    if control_matrix.size:
        report["partial_spearman"] = partial_spearman(
            y_clean, x_clean, control_matrix
        )
        report["partial_kendall"] = partial_kendall(y_clean, x_clean, control_matrix)
        low, high = _bootstrap_ci(
            partial_spearman,
            y_clean,
            x_clean,
            control_matrix,
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
        report["partial_spearman_ci_low"] = low
        report["partial_spearman_ci_high"] = high
        low, high = _bootstrap_ci(
            partial_kendall,
            y_clean,
            x_clean,
            control_matrix,
            n_bootstrap=n_bootstrap,
            seed=seed + 1,
        )
        report["partial_kendall_ci_low"] = low
        report["partial_kendall_ci_high"] = high
    else:
        report["partial_spearman"] = float("nan")
        report["partial_kendall"] = float("nan")
    return report


# ---------------------------------------------------------------------------
# Leave-one-group-out cross validation
# ---------------------------------------------------------------------------


def _linear_fit_predict(
    x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray
) -> np.ndarray:
    design = np.column_stack([np.ones(x_train.shape[0]), x_train])
    test_design = np.column_stack([np.ones(x_test.shape[0]), x_test])
    coefficients, *_ = np.linalg.lstsq(design, y_train, rcond=None)
    return test_design @ coefficients


def loto_cv(
    frame: Any,
    *,
    group_column: str,
    target_column: str,
    feature_columns: Sequence[str],
) -> dict[str, float]:
    """Leave-one-tokenizer-out R^2 and Spearman (rows grouped by tokenizer)."""

    import pandas as pd

    data = frame.dropna(subset=[target_column, group_column]).copy()
    for column in feature_columns:
        if column not in data.columns:
            return {"r2": float("nan"), "spearman": float("nan"), "n": 0.0, "n_groups": 0.0}
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data = data.dropna(subset=list(feature_columns))
    if data.empty:
        return {"r2": float("nan"), "spearman": float("nan"), "n": 0.0, "n_groups": 0.0}

    groups = list(pd.unique(data[group_column]))
    predictions = np.full(len(data), np.nan, dtype=np.float64)
    targets = data[target_column].to_numpy(dtype=np.float64)
    for group in groups:
        test_mask = (data[group_column] == group).to_numpy()
        train_mask = ~test_mask
        if not np.any(train_mask) or not np.any(test_mask):
            continue
        train = data[train_mask]
        test = data[test_mask]
        prediction = _linear_fit_predict(
            train[list(feature_columns)].to_numpy(dtype=np.float64),
            train[target_column].to_numpy(dtype=np.float64),
            test[list(feature_columns)].to_numpy(dtype=np.float64),
        )
        predictions[test_mask] = prediction

    valid = np.isfinite(predictions)
    if not np.any(valid):
        return {"r2": float("nan"), "spearman": float("nan"), "n": 0.0, "n_groups": float(len(groups))}
    residual_sum = float(np.sum((targets[valid] - predictions[valid]) ** 2))
    total_sum = float(np.sum((targets[valid] - np.mean(targets[valid])) ** 2))
    r2 = 1.0 - residual_sum / total_sum if total_sum > 0.0 else float("nan")
    return {
        "r2": float(r2),
        "spearman": _spearman(predictions[valid], targets[valid]),
        "n": float(np.sum(valid)),
        "n_groups": float(len(groups)),
    }


def loto_feature_comparison(
    frame: Any,
    *,
    group_column: str = "tokenizer",
    target_column: str,
    base_features: Sequence[str] = BASE_FEATURES,
    extra_feature: str = "molwarp_distortion_W",
) -> dict[str, dict[str, float]]:
    base = loto_cv(
        frame,
        group_column=group_column,
        target_column=target_column,
        feature_columns=base_features,
    )
    augmented = loto_cv(
        frame,
        group_column=group_column,
        target_column=target_column,
        feature_columns=tuple(base_features) + (extra_feature,),
    )
    return {"base": base, "base_plus_W": augmented}


# ---------------------------------------------------------------------------
# Baseline monotonicity break test
# ---------------------------------------------------------------------------


def baseline_monotonicity_check(
    frame: Any,
    *,
    target_column: str,
    feature_column: str = "molwarp_distortion_W",
    baseline_names: Sequence[str] = LOW_W_BASELINES,
    group_column: str = "tokenizer",
) -> dict[str, Any]:
    """Test whether low-W*/low-fertility baselines break the monotone trend."""

    import pandas as pd

    data = frame.dropna(subset=[target_column, feature_column]).copy()
    data[feature_column] = pd.to_numeric(data[feature_column], errors="coerce")
    data = data.dropna(subset=[feature_column])
    baseline_mask = data[group_column].astype(str).isin(set(baseline_names))
    baseline = data[baseline_mask]
    others = data[~baseline_mask]
    result: dict[str, Any] = {
        "baseline_names": list(baseline_names),
        "n_baselines": int(len(baseline)),
        "n_others": int(len(others)),
        "overall_spearman_W_vs_target": _spearman(
            data[feature_column].to_numpy(dtype=np.float64),
            data[target_column].to_numpy(dtype=np.float64),
        ),
        "breaches_monotonicity": False,
        "mean_baseline_residual": float("nan"),
        "baseline_rows": [],
    }
    if len(baseline) < 2 or len(others) < 2:
        return result

    prediction = _linear_fit_predict(
        others[[feature_column]].to_numpy(dtype=np.float64),
        others[target_column].to_numpy(dtype=np.float64),
        baseline[[feature_column]].to_numpy(dtype=np.float64),
    )
    residuals = baseline[target_column].to_numpy(dtype=np.float64) - prediction
    mean_residual = float(np.mean(residuals))
    result["mean_baseline_residual"] = mean_residual
    result["breaches_monotonicity"] = bool(mean_residual > 0.0)
    result["baseline_spearman_W_vs_target"] = _spearman(
        baseline[feature_column].to_numpy(dtype=np.float64),
        baseline[target_column].to_numpy(dtype=np.float64),
    )
    for (_, row), residual in zip(baseline.iterrows(), residuals):
        result["baseline_rows"].append(
            {
                "tokenizer": str(row.get(group_column)),
                "W": float(row.get(feature_column)),
                "target": float(row.get(target_column)),
                "residual_vs_others": float(residual),
            }
        )
    return result


# ---------------------------------------------------------------------------
# Archived-data loaders
# ---------------------------------------------------------------------------


def load_causal_lm_runs(archive_dir: Path | str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path_text in sorted(glob.glob(str(Path(archive_dir) / "causal_lm__*.json"))):
        path = Path(path_text)
        if path.name.endswith("__frozen.json"):
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        config = data.get("config") or {}
        rows.append(
            {
                "tokenizer": str(config.get("tokenizer") or data.get("tokenizer_name")),
                "arch_pos_enc": str(config.get("pos_encoding") or ""),
                "arch_mode": str(config.get("arch") or ""),
                "val_bp_atom": data.get("val_bp_atom"),
                "val_metric": data.get("val_metric"),
                "source": path.name,
            }
        )
    return rows


def _read_stage2(archive_dir: Path | str) -> Any:
    import pandas as pd

    path = Path(archive_dir) / "stage2" / "stage3_autoresearch_input.parquet"
    if not path.exists():
        return None
    columns = [
        "tokenizer",
        "traversal",
        "arch_pos_enc",
        "arch_mode",
        "abs_error",
        "excess_transformer_error",
        "seq_len",
        "fertility",
        "n_heavy_atoms",
        "norm_edge_span",
        "norm_bandwidth",
        "ring_closure_stretch",
        "spearman_2d",
        "boltzmann_3d_distortion",
    ]
    try:
        return pd.read_parquet(path, columns=columns)
    except Exception:  # noqa: BLE001 - be tolerant of schema drift
        return pd.read_parquet(path)


def _stage2_tokenizer_aggregate(frame: Any) -> list[dict[str, Any]]:
    if frame is None or frame.empty:
        return []
    import pandas as pd

    working = frame.copy()
    for column in (
        "abs_error",
        "excess_transformer_error",
        "seq_len",
        "fertility",
        "norm_edge_span",
        "norm_bandwidth",
    ):
        if column in working.columns:
            working[column] = pd.to_numeric(working[column], errors="coerce")
    rows: list[dict[str, Any]] = []
    for tokenizer, group in working.groupby("tokenizer"):
        row: dict[str, Any] = {
            "tokenizer": str(tokenizer),
            "n": float(len(group)),
            "mae": float(group["abs_error"].mean()) if "abs_error" in group else float("nan"),
            "excess_mae": (
                float(group["excess_transformer_error"].mean())
                if "excess_transformer_error" in group
                else float("nan")
            ),
        }
        for column in ("seq_len", "fertility", "norm_edge_span", "norm_bandwidth"):
            row[column] = float(group[column].mean()) if column in group else float("nan")
        rows.append(row)
    return rows


def _stage2_ordering_aggregate(frame: Any) -> list[dict[str, Any]]:
    if frame is None or frame.empty:
        return []
    import pandas as pd

    working = frame.copy()
    for column in (
        "abs_error",
        "excess_transformer_error",
        "seq_len",
        "fertility",
        "norm_edge_span",
        "norm_bandwidth",
    ):
        if column in working.columns:
            working[column] = pd.to_numeric(working[column], errors="coerce")
    keys = [
        column
        for column in ("tokenizer", "arch_pos_enc", "arch_mode")
        if column in working.columns
    ]
    rows: list[dict[str, Any]] = []
    for key, group in working.groupby(keys):
        key_tuple = key if isinstance(key, tuple) else (key,)
        row: dict[str, Any] = dict(zip(keys, [str(part) for part in key_tuple]))
        row["tokenizer"] = str(row.get("tokenizer", ""))
        row["n"] = float(len(group))
        row["mae"] = float(group["abs_error"].mean()) if "abs_error" in group else float("nan")
        row["excess_mae"] = (
            float(group["excess_transformer_error"].mean())
            if "excess_transformer_error" in group
            else float("nan")
        )
        for column in ("seq_len", "fertility", "norm_edge_span", "norm_bandwidth"):
            row[column] = float(group[column].mean()) if column in group else float("nan")
        rows.append(row)
    return rows


def load_phase2_w_map(phase2_dir: Path | str) -> dict[str, float]:
    """Average W* per tokenizer from the Phase 2 CPU benchmark, if present."""

    phase2_dir = Path(phase2_dir)
    summary_path = phase2_dir / "phase2_summary.json"
    totals: dict[str, list[float]] = {}
    if summary_path.exists():
        try:
            payload = json.loads(summary_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            payload = {}
        for dataset in payload.get("dataset_summaries", []):
            for row in dataset.get("tokenizers", []):
                value = row.get("molwarp_distortion_W_mean")
                weight = float(row.get("n_molecules", 1.0) or 1.0)
                if isinstance(value, (int, float)) and math.isfinite(float(value)):
                    totals.setdefault(str(row["tokenizer"]), []).append(
                        [float(value), weight]  # type: ignore[arg-type]
                    )
    result: dict[str, float] = {}
    for tokenizer, pairs in totals.items():
        values = np.asarray([pair[0] for pair in pairs], dtype=np.float64)
        weights = np.asarray([pair[1] for pair in pairs], dtype=np.float64)
        result[tokenizer] = float(np.average(values, weights=weights))
    return result


def build_tokenizer_table(
    causal_rows: Sequence[dict[str, Any]],
    stage2_rows: Sequence[dict[str, Any]],
    w_map: dict[str, float],
    *,
    target_column: str = "val_bp_atom",
) -> list[dict[str, Any]]:
    features = {row["tokenizer"]: row for row in stage2_rows}
    rows: list[dict[str, Any]] = []
    for run in causal_rows:
        tokenizer = run.get("tokenizer")
        base = features.get(tokenizer, {})
        merged = {
            "tokenizer": tokenizer,
            "arch_pos_enc": run.get("arch_pos_enc"),
            "arch_mode": run.get("arch_mode"),
            target_column: run.get(target_column),
            "fertility": base.get("fertility"),
            "seq_len": base.get("seq_len"),
            "norm_edge_span": base.get("norm_edge_span"),
            "norm_bandwidth": base.get("norm_bandwidth"),
            "molwarp_distortion_W": w_map.get(tokenizer),
        }
        rows.append(merged)
    return rows


def build_ordering_table(
    stage2_rows: Sequence[dict[str, Any]],
    w_map: dict[str, float],
    *,
    target_column: str = "mae",
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in stage2_rows:
        merged = dict(row)
        merged[target_column] = row.get("mae")
        merged["molwarp_distortion_W"] = w_map.get(row.get("tokenizer"))
        rows.append(merged)
    return rows


# ---------------------------------------------------------------------------
# Analysis driver
# ---------------------------------------------------------------------------


def analyze_table(
    rows: Sequence[dict[str, Any]],
    *,
    label: str,
    target_column: str,
    base_features: Sequence[str] = BASE_FEATURES,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    import pandas as pd

    frame = pd.DataFrame(rows)
    result: dict[str, Any] = {
        "label": label,
        "target": target_column,
        "n_rows": int(len(frame)),
        "n_tokenizers": int(frame["tokenizer"].nunique()) if "tokenizer" in frame else 0,
        "correlations": {},
        "loto": {},
        "baseline_monotonicity": {},
    }
    if frame.empty or target_column not in frame.columns:
        return result

    frame[target_column] = pd.to_numeric(frame[target_column], errors="coerce")
    for column in list(base_features) + ["molwarp_distortion_W"]:
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")

    predictors = [column for column in ["molwarp_distortion_W", *base_features] if column in frame.columns]
    for predictor in predictors:
        controls = [column for column in base_features if column != predictor and column in frame.columns]
        valid = frame.dropna(subset=[target_column, predictor])
        controls_data = valid[controls].to_numpy(dtype=np.float64) if controls else None
        result["correlations"][predictor] = correlation_report(
            valid[target_column].to_numpy(dtype=np.float64),
            valid[predictor].to_numpy(dtype=np.float64),
            controls_data,
            n_bootstrap=n_bootstrap,
            seed=seed,
        )

    if "molwarp_distortion_W" in frame.columns:
        # Explicitly report the partial correlation controlling for the two
        # canonical confounds named in the Phase 2 contract (fertility, seq_len).
        simple_controls = [
            column for column in ("fertility", "seq_len") if column in frame.columns
        ]
        valid_w = frame.dropna(
            subset=[target_column, "molwarp_distortion_W"] + simple_controls
        )
        result["W_partial_fertility_seqlen"] = correlation_report(
            valid_w[target_column].to_numpy(dtype=np.float64),
            valid_w["molwarp_distortion_W"].to_numpy(dtype=np.float64),
            (
                valid_w[simple_controls].to_numpy(dtype=np.float64)
                if simple_controls
                else None
            ),
            n_bootstrap=n_bootstrap,
            seed=seed + 2,
        )
        result["loto"] = loto_feature_comparison(
            frame,
            target_column=target_column,
            base_features=base_features,
            extra_feature="molwarp_distortion_W",
        )

    result["baseline_monotonicity"] = baseline_monotonicity_check(
        frame, target_column=target_column
    )
    return result


def _markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# Phase 2 Metric Validity",
        "",
        f"Generated: {payload['generated_at']}",
        "",
    ]
    for key in ("val_bp_atom_analysis", "mae_analysis"):
        analysis = payload.get(key)
        if not analysis:
            continue
        lines.extend(
            [
                f"## {analysis['label']} (target `{analysis['target']}`)",
                "",
                f"- rows: {analysis['n_rows']}, tokenizers: {analysis['n_tokenizers']}",
                "",
                "| predictor | Pearson | Spearman | Kendall | partial Spearman [95% CI] | partial Kendall [95% CI] |",
                "| --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for predictor, report in analysis["correlations"].items():
            lines.append(
                "| {} | {:.3f} | {:.3f} | {:.3f} | {:.3f} [{:.3f}, {:.3f}] | {:.3f} [{:.3f}, {:.3f}] |".format(
                    predictor,
                    report.get("pearson", float("nan")),
                    report.get("spearman", float("nan")),
                    report.get("kendall", float("nan")),
                    report.get("partial_spearman", float("nan")),
                    report.get("partial_spearman_ci_low", float("nan")),
                    report.get("partial_spearman_ci_high", float("nan")),
                    report.get("partial_kendall", float("nan")),
                    report.get("partial_kendall_ci_low", float("nan")),
                    report.get("partial_kendall_ci_high", float("nan")),
                )
            )
        simple = analysis.get("W_partial_fertility_seqlen")
        if simple:
            lines.extend(
                [
                    "",
                    "W* partial controlling for fertility + seq_len: Spearman {:.3f} [{:.3f}, {:.3f}], Kendall {:.3f} [{:.3f}, {:.3f}]".format(
                        simple.get("partial_spearman", float("nan")),
                        simple.get("partial_spearman_ci_low", float("nan")),
                        simple.get("partial_spearman_ci_high", float("nan")),
                        simple.get("partial_kendall", float("nan")),
                        simple.get("partial_kendall_ci_low", float("nan")),
                        simple.get("partial_kendall_ci_high", float("nan")),
                    ),
                ]
            )
        loto = analysis.get("loto") or {}
        if loto:
            lines.extend(
                [
                    "",
                    "LOTO R^2 / Spearman: base {:.3f} / {:.3f}; base + W* {:.3f} / {:.3f}".format(
                        loto["base"].get("r2", float("nan")),
                        loto["base"].get("spearman", float("nan")),
                        loto["base_plus_W"].get("r2", float("nan")),
                        loto["base_plus_W"].get("spearman", float("nan")),
                    ),
                ]
            )
        monotonicity = analysis.get("baseline_monotonicity") or {}
        if monotonicity:
            lines.extend(
                [
                    "",
                    "Baseline monotonicity break: {} (mean residual {:.4f}, overall Spearman {:.3f})".format(
                        monotonicity.get("breaches_monotonicity"),
                        monotonicity.get("mean_baseline_residual", float("nan")),
                        monotonicity.get("overall_spearman_W_vs_target", float("nan")),
                    ),
                ]
            )
        lines.append("")
    return "\n".join(lines) + "\n"


def write_outputs(payload: dict[str, Any], out_dir: Path | str) -> tuple[Path, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "phase2_metric_validity.json"
    md_path = out_dir / "phase2_metric_validity.md"
    json_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    md_path.write_text(_markdown(payload), encoding="utf-8")
    return json_path, md_path


def run(
    *,
    archive_dir: Path | str = DEFAULT_ARCHIVE_DIR,
    phase2_dir: Path | str = DEFAULT_PHASE2_DIR,
    out_dir: Path | str = DEFAULT_OUT_DIR,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    archive_dir = Path(archive_dir)
    causal_rows = load_causal_lm_runs(archive_dir)
    stage2 = _read_stage2(archive_dir)
    stage2_tokenizer_rows = _stage2_tokenizer_aggregate(stage2)
    stage2_ordering_rows = _stage2_ordering_aggregate(stage2)
    w_map = load_phase2_w_map(phase2_dir)

    tokenizer_rows = build_tokenizer_table(
        causal_rows, stage2_tokenizer_rows, w_map, target_column="val_bp_atom"
    )
    ordering_rows = build_ordering_table(
        stage2_ordering_rows, w_map, target_column="mae"
    )

    payload: dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "archive_dir": str(archive_dir),
        "phase2_dir": str(phase2_dir),
        "n_bootstrap": int(n_bootstrap),
        "seed": int(seed),
        "n_causal_runs": len(causal_rows),
        "n_stage2_orderings": len(stage2_ordering_rows),
        "w_tokenizers": sorted(w_map),
        "val_bp_atom_analysis": analyze_table(
            tokenizer_rows,
            label="Wave-1 causal-LM tokenizer table",
            target_column="val_bp_atom",
            n_bootstrap=n_bootstrap,
            seed=seed,
        ),
        "mae_analysis": analyze_table(
            ordering_rows,
            label="Stage 2 tokenizer x ordering table",
            target_column="mae",
            n_bootstrap=n_bootstrap,
            seed=seed,
        ),
    }
    json_path, md_path = write_outputs(payload, out_dir)
    print(f"[phase2_metric_validity] wrote {json_path}")
    print(f"[phase2_metric_validity] wrote {md_path}")
    return payload


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-dir", type=Path, default=DEFAULT_ARCHIVE_DIR)
    parser.add_argument("--phase2-dir", type=Path, default=DEFAULT_PHASE2_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        run(
            archive_dir=args.archive_dir,
            phase2_dir=args.phase2_dir,
            out_dir=args.out_dir,
            n_bootstrap=args.bootstrap,
            seed=args.seed,
        )
    except Exception as exc:  # noqa: BLE001
        sys.stderr.write(f"[phase2_metric_validity] ERROR: {exc}\n")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
