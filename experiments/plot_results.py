#!/usr/bin/env python3
"""Publication-quality figures for the ``molwarp`` spatial-distortion study.

Reads whatever result artifacts are present under ``experiments/results/`` and
renders as many of the four canonical figures as the available data supports:

* ``fig1_distortion_vs_tokenizer.png``   -- CPU distortion metrics per tokenizer
  (from ``cpu_distortion_baselines.csv``/``.json``).
* ``fig2_causal_isolation_isoflops.png`` -- causal ordering controls at iso-FLOPs
  (from ``causal_isolation*.csv``/``.json``).
* ``fig3_mechanistic_pe_mask_heatmap.png`` -- RoPE/ALiBi/NoPE x mask attention
  alignment heatmap (from ``mechanistic_pe_mask*.json``/``.csv``).
* ``fig4_macrocycle_ring_span.png``       -- ring-closure stretch vs. ring size on
  macrocycles / bridged polycycles (from the per-molecule baseline dump).

Missing inputs are skipped gracefully with a log line, so this script is safe to
run at any stage of the project.  Import :func:`generate_all_plots` for tests.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RESULTS_DIR = REPO_ROOT / "experiments" / "results"
DEFAULT_FIGURES_DIR = REPO_ROOT / "experiments" / "figures"

PALETTE = [
    "#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3",
    "#937860", "#DA8BC3", "#8C8C8C", "#CCB974", "#64B5CD",
]

DISTORTION_METRICS = [
    "norm_edge_span",
    "norm_bandwidth",
    "boltzmann_3d_distortion",
    "ring_closure_stretch",
    "norm_cutwidth",
]

METRIC_LABELS = {
    "norm_edge_span": "2D edge span",
    "norm_bandwidth": "2D bandwidth",
    "boltzmann_3d_distortion": "3D Boltzmann",
    "ring_closure_stretch": "Ring-closure stretch",
    "norm_cutwidth": "Cutwidth",
    "val_metric": "Composite val_metric",
}


# ---------------------------------------------------------------------------
# Loading helpers
# ---------------------------------------------------------------------------


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 10.5,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.fontsize": 8.5,
            "legend.frameon": False,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
        }
    )


def _find_file(results_dir: Path, stems: Sequence[str]) -> Path | None:
    for stem in stems:
        for ext in (".csv", ".json"):
            candidate = results_dir / f"{stem}{ext}"
            if candidate.exists():
                return candidate
    return None


def _records_from_json(obj: Any) -> list[dict] | None:
    if isinstance(obj, list):
        return [r for r in obj if isinstance(r, dict)]
    if isinstance(obj, dict):
        for key in ("tokenizers", "records", "runs", "results", "data", "rows_data"):
            value = obj.get(key)
            if isinstance(value, list) and value and isinstance(value[0], dict):
                return value
    return None


def _load_table(path: Path) -> pd.DataFrame:
    if path.suffix == ".csv":
        return pd.read_csv(path)
    obj = json.loads(path.read_text(encoding="utf-8"))
    records = _records_from_json(obj)
    if records is not None:
        return pd.DataFrame(records)
    if isinstance(obj, dict) and "values" not in obj:
        try:
            return pd.DataFrame(obj)
        except Exception:  # noqa: BLE001
            pass
    raise ValueError(f"Could not interpret tabular JSON at {path}")


def _first_col(df: pd.DataFrame, names: Sequence[str]) -> str | None:
    for name in names:
        if name in df.columns:
            return name
    return None


def _save(fig, figures_dir: Path, stem: str, dpi: int, formats: Sequence[str]) -> Path:
    figures_dir.mkdir(parents=True, exist_ok=True)
    primary = None
    for ext in formats:
        out = figures_dir / f"{stem}.{ext}"
        fig.savefig(out, dpi=dpi, bbox_inches="tight")
        if primary is None:
            primary = out
    plt.close(fig)
    assert primary is not None
    return primary


# ---------------------------------------------------------------------------
# Figure 1: distortion vs tokenizer
# ---------------------------------------------------------------------------


def plot_fig1(results_dir: Path, figures_dir: Path, dpi: int = 300,
              formats: Sequence[str] = ("png",)) -> Path | None:
    path = _find_file(results_dir, ["cpu_distortion_baselines", "distortion_vs_tokenizer"])
    if path is None:
        return None
    df = _load_table(path)
    name_col = _first_col(df, ["tokenizer", "name", "model"])
    if name_col is None or df.empty:
        return None

    present = [m for m in DISTORTION_METRICS if m in df.columns]
    has_composite = "val_metric" in df.columns
    if not present and not has_composite:
        return None

    if has_composite:
        df = df.sort_values("val_metric", kind="stable").reset_index(drop=True)
    else:
        df = df.sort_values(name_col, kind="stable").reset_index(drop=True)

    metrics = present + (["val_metric"] if has_composite else [])
    n = len(df)
    x = np.arange(n)
    width = min(0.8 / max(len(metrics), 1), 0.16)

    fig, ax = plt.subplots(figsize=(max(7.5, 1.15 * n + 3), 4.6))
    for j, metric in enumerate(metrics):
        color = "#2C2C2C" if metric == "val_metric" else PALETTE[j % len(PALETTE)]
        offset = (j - (len(metrics) - 1) / 2.0) * width
        values = pd.to_numeric(df[metric], errors="coerce").fillna(0.0).to_numpy()
        ax.bar(x + offset, values, width=width, label=METRIC_LABELS.get(metric, metric),
               color=color, edgecolor="white", linewidth=0.4,
               zorder=3, alpha=0.95 if metric != "val_metric" else 1.0)

    ax.set_xticks(x)
    ax.set_xticklabels(df[name_col].astype(str), rotation=40, ha="right")
    ax.set_ylabel("Normalized distortion  (lower is better)")
    values_matrix = df[metrics].to_numpy(dtype=float)
    finite_vals = values_matrix[np.isfinite(values_matrix)]
    ymax = float(finite_vals.max()) if finite_vals.size else 0.05
    ax.set_ylim(0.0, max(0.05, ymax) * 1.18)
    ax.set_title("Spatial distortion by tokenizer (frozen Track A validation split)")
    ax.legend(ncol=min(len(metrics), 3), loc="upper left")
    ax.grid(axis="y", zorder=0)
    return _save(fig, figures_dir, "fig1_distortion_vs_tokenizer", dpi, formats)


# ---------------------------------------------------------------------------
# Figure 2: causal isolation at iso-FLOPs
# ---------------------------------------------------------------------------


def plot_fig2(results_dir: Path, figures_dir: Path, dpi: int = 300,
              formats: Sequence[str] = ("png",)) -> Path | None:
    path = _find_file(
        results_dir,
        [
            "causal_isolation_isoflops",
            "causal_isolation",
            "causal_controls",
            "track_b_causal",
            "isoflops_causal",
        ],
    )
    if path is None:
        return None
    df = _load_table(path)
    if df.empty:
        return None

    variant_col = _first_col(df, ["variant", "tokenizer", "ordering", "name", "model"])
    metric_col = _first_col(df, ["val_metric", "val_bp_atom", "metric", "score"])
    flops_col = _first_col(df, ["total_flops", "flops", "train_flops", "flops_processed"])
    if variant_col is None or metric_col is None:
        return None

    df = df.copy()
    df[metric_col] = pd.to_numeric(df[metric_col], errors="coerce")

    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    max_points_per_variant = 0
    if flops_col is not None:
        df[flops_col] = pd.to_numeric(df[flops_col], errors="coerce")
        counts = df.groupby(variant_col)[flops_col].nunique()
        max_points_per_variant = int(counts.max()) if len(counts) else 0

    # A FLOPs curve only makes sense when some arm was run at >=2 budgets.
    # Matched-budget sweeps (one point per arm) belong in the bar branch below.
    if flops_col is not None and max_points_per_variant > 1:
        for i, (variant, sub) in enumerate(df.groupby(variant_col, sort=True)):
            sub = sub.sort_values(flops_col)
            ax.plot(sub[flops_col], sub[metric_col], marker="o", linewidth=1.8,
                    color=PALETTE[i % len(PALETTE)], label=str(variant))
        ax.set_xscale("log")
        ax.set_xlabel("Training FLOPs (iso-FLOPs budget)")
        ax.set_ylabel(metric_col.replace("_", " "))
        ax.legend(title="Ordering", ncol=2)
        ax.set_title("Causal isolation of linearization order at iso-FLOPs")
    else:
        df = df.sort_values(metric_col, kind="stable").reset_index(drop=True)
        x = np.arange(len(df))
        ax.bar(x, df[metric_col].to_numpy(), color=[PALETTE[i % len(PALETTE)] for i in x],
               edgecolor="white", linewidth=0.5, zorder=3)
        ax.set_xticks(x)
        ax.set_xticklabels(df[variant_col].astype(str), rotation=35, ha="right")
        ax.set_ylabel(metric_col.replace("_", " "))
        if flops_col is not None:
            flops_val = df[flops_col].dropna()
            if len(flops_val):
                lo, hi = float(flops_val.min()), float(flops_val.max())
                budget = f"~{lo:.3g}" if math.isclose(lo, hi, rel_tol=1e-3) else f"{lo:.3g}-{hi:.3g}"
                ax.set_title(
                    f"Causal orderings at {budget} FLOPs "
                    "(constant atom vocabulary & sequence length)"
                )
        if not ax.get_title():
            ax.set_title("Causal ordering controls")
        ax.grid(axis="y", zorder=0)

    return _save(fig, figures_dir, "fig2_causal_isolation_isoflops", dpi, formats)


# ---------------------------------------------------------------------------
# Figure 3: mechanistic PE / mask heatmap
# ---------------------------------------------------------------------------


def _load_heatmap(path: Path) -> tuple[list[str], list[str], np.ndarray, str] | None:
    xlabel = "Graph-distance bin"
    ylabel = "Positional encoding / mask"
    if path.suffix == ".csv":
        df = pd.read_csv(path, index_col=0)
        df = df.apply(pd.to_numeric, errors="coerce")
        if df.empty:
            return None
        return [str(c) for c in df.columns], [str(i) for i in df.index], df.to_numpy(dtype=float), "value"

    obj = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(obj, dict) and "values" in obj and isinstance(obj["values"], list):
        values = np.asarray(obj["values"], dtype=float)
        rows = obj.get("rows") or obj.get("index") or [str(i) for i in range(values.shape[0])]
        cols = obj.get("columns") or obj.get("cols") or [str(j) for j in range(values.shape[1])]
        xlabel = obj.get("xlabel", xlabel)
        ylabel = obj.get("ylabel", ylabel)
        return [str(c) for c in cols], [str(r) for r in rows], values, obj.get("cbar_label", "value")
    if isinstance(obj, dict):
        try:
            df = pd.DataFrame(obj).apply(pd.to_numeric, errors="coerce")
        except Exception:  # noqa: BLE001
            return None
        if df.empty:
            return None
        return [str(c) for c in df.columns], [str(i) for i in df.index], df.to_numpy(dtype=float), "value"
    return None


def plot_fig3(results_dir: Path, figures_dir: Path, dpi: int = 300,
              formats: Sequence[str] = ("png",)) -> Path | None:
    path = _find_file(
        results_dir,
        ["mechanistic_pe_mask", "pe_mask_heatmap", "attention_alignment", "mechanistic_heatmap"],
    )
    if path is None:
        return None
    loaded = _load_heatmap(path)
    if loaded is None:
        return None
    columns, rows, values, cbar_label = loaded
    if values.size == 0:
        return None

    finite = values[np.isfinite(values)]
    vmin, vmax = (float(finite.min()), float(finite.max())) if finite.size else (0.0, 1.0)
    if math.isclose(vmin, vmax):
        vmax = vmin + 1e-9

    fig, ax = plt.subplots(figsize=(max(6.0, 0.7 * len(columns) + 3), max(4.0, 0.55 * len(rows) + 2)))
    im = ax.imshow(values, aspect="auto", cmap="viridis", vmin=vmin, vmax=vmax)
    ax.set_xticks(np.arange(len(columns)))
    ax.set_xticklabels(columns, rotation=40, ha="right")
    ax.set_yticks(np.arange(len(rows)))
    ax.set_yticklabels(rows)
    ax.set_xlabel("Graph-distance bin")
    ax.set_ylabel("PE type / mask")
    ax.grid(False)

    if values.shape[0] * values.shape[1] <= 144:
        threshold = vmin + 0.55 * (vmax - vmin)
        for i in range(values.shape[0]):
            for j in range(values.shape[1]):
                val = values[i, j]
                if np.isfinite(val):
                    ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7.5,
                            color="white" if val < threshold else "black")

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label(cbar_label)
    ax.set_title("Mechanistic alignment: positional encoding x causal mask")
    return _save(fig, figures_dir, "fig3_mechanistic_pe_mask_heatmap", dpi, formats)


# ---------------------------------------------------------------------------
# Figure 4: macrocycle ring span
# ---------------------------------------------------------------------------


def plot_fig4(results_dir: Path, figures_dir: Path, dpi: int = 300,
              formats: Sequence[str] = ("png",)) -> Path | None:
    per_mol = results_dir / "cpu_distortion_baselines_per_molecule.csv"
    path = per_mol if per_mol.exists() else _find_file(
        results_dir, ["macrocycle_ring_span", "ring_span", "macrocycle_span"]
    )
    if path is None:
        return None

    df = _load_table(path)
    tok_col = _first_col(df, ["tokenizer", "name", "model"])
    size_col = _first_col(df, ["max_ring_size", "ring_size", "num_ring_atoms", "largest_ring"])
    span_col = _first_col(df, ["ring_closure_stretch", "ring_span", "mean_ring_span"])
    if tok_col is None or size_col is None or span_col is None:
        return None

    df = df.copy()
    df[size_col] = pd.to_numeric(df[size_col], errors="coerce")
    df[span_col] = pd.to_numeric(df[span_col], errors="coerce")
    df = df.dropna(subset=[size_col, span_col])

    if "is_macrocycle" in df.columns:
        macro = df["is_macrocycle"]
        if macro.dtype == object:
            macro = macro.astype(str).str.lower().isin(["true", "1", "yes"])
        else:
            macro = macro.astype(bool)
        mask = macro | (df[size_col] >= 8)
        subset = df[mask]
        if subset.empty:
            subset = df
    else:
        subset = df[df[size_col] >= 8]
        if subset.empty:
            subset = df
    if subset.empty:
        return None

    grouped = subset.groupby([tok_col, size_col])[span_col].agg(["mean", "std", "count"]).reset_index()

    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    for i, (tokenizer, sub) in enumerate(grouped.groupby(tok_col, sort=True)):
        sub = sub.sort_values(size_col)
        color = PALETTE[i % len(PALETTE)]
        ax.plot(sub[size_col], sub["mean"], marker="o", linewidth=1.8, markersize=5,
                color=color, label=str(tokenizer))
        std = sub["std"].fillna(0.0).to_numpy()
        if np.any(std > 0):
            ax.fill_between(sub[size_col], sub["mean"] - std, sub["mean"] + std,
                            color=color, alpha=0.14, linewidth=0)

    ax.set_xlabel("Largest ring size (heavy atoms)")
    ax.set_ylabel("Ring-closure stretch  (lower is better)")
    ax.set_title("Macrocycle / bridged ring span in token space")
    if len(grouped[tok_col].unique()) <= 12:
        ax.legend(title="Tokenizer", ncol=2)
    return _save(fig, figures_dir, "fig4_macrocycle_ring_span", dpi, formats)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

FIGURES: tuple[tuple[str, Callable[..., Path | None]], ...] = (
    ("fig1_distortion_vs_tokenizer", plot_fig1),
    ("fig2_causal_isolation_isoflops", plot_fig2),
    ("fig3_mechanistic_pe_mask_heatmap", plot_fig3),
    ("fig4_macrocycle_ring_span", plot_fig4),
)


def generate_all_plots(
    results_dir: Path = DEFAULT_RESULTS_DIR,
    figures_dir: Path = DEFAULT_FIGURES_DIR,
    dpi: int = 300,
    formats: Sequence[str] = ("png",),
) -> dict[str, str]:
    """Render every figure whose data exists. Returns ``{name: path}``."""
    _configure_style()
    results_dir = Path(results_dir)
    figures_dir = Path(figures_dir)
    generated: dict[str, str] = {}
    for name, func in FIGURES:
        try:
            out = func(results_dir, figures_dir, dpi=dpi, formats=formats)
        except Exception as exc:  # noqa: BLE001 - never let one figure break the rest
            sys.stderr.write(f"[plot_results] {name}: skipped ({exc})\n")
            continue
        if out is None:
            sys.stderr.write(f"[plot_results] {name}: no matching data, skipped\n")
        else:
            generated[name] = str(out)
            print(f"[plot_results] wrote {out}")
    if not generated:
        print("[plot_results] no figures generated (results directory has no usable data yet).")
    return generated


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Render molwarp publication figures from result artifacts.")
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--formats", nargs="+", default=["png"], help="Output formats, e.g. png pdf svg.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    generate_all_plots(args.results_dir, args.figures_dir, dpi=args.dpi, formats=tuple(args.formats))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
