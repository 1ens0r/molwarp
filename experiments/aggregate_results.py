#!/usr/bin/env python3
"""Aggregate per-run training JSONs into comparison tables for the figures.

``run_gpu_suite.{ps1,sh}`` writes one metrics JSON per arm
(``<task>__<tokenizer>__<pe>__<arch>__<preset>.json``). ``plot_results.py``
expects *aggregate* artifacts instead, so without this step Fig 2 is silently
skipped even when the whole suite succeeded.

Outputs (into ``--out-dir``):

* ``causal_isolation.csv``  -- Phase 1 ordering controls: every ``causal_lm`` /
  ``causal`` / ``rope`` arm, i.e. identical architecture, mask and positional
  encoding, differing only in tokenizer/linearization, at matched iso-FLOPs.
* ``pe_mask_ablation.csv``  -- Phase 2 PE x mask matrix (row-wise record, used
  for audit tables; Fig 3 additionally needs attention probes, see README).
* ``suite_summary.csv``     -- every run, for provenance.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RESULTS_DIR = REPO_ROOT / "experiments" / "results"

# Aggregate artifacts that are inputs, not training runs.
NON_RUN_STEMS = {"cpu_distortion_baselines", "causal_isolation", "pe_mask_ablation", "suite_summary"}

SUMMARY_FIELDS = (
    "task",
    "tokenizer",
    "pos_encoding",
    "arch",
    "preset",
    "frozen",
    "val_metric",
    "val_bp_atom",
    "val_mae",
    "val_std_mae",
    "total_flops",
    "tokens_processed",
    "param_count",
    "num_steps",
    "mean_seq_len",
    "peak_vram_mb",
    "stop_reason",
    "device",
    "data_is_synthetic",
    "dataset_name",
    "amp_dtype",
    "grad_accum_steps",
    "truncated_frac",
    "run_id",
)

METRICS_PREFIX = "metrics_"
DONE_SUFFIX = ".DONE.json"


def _load_runs(results_dir: Path) -> list[dict[str, Any]]:
    """Load one row per run, de-duplicating ``metrics_<run>.json``/``<run>.json``.

    Each run may be written twice (backward-compatible ``<run>.json`` plus the
    newer ``metrics_<run>.json``).  Completion markers ``<run>.DONE.json`` are
    not metrics files.  We key on the canonical run id and prefer the primary
    ``<run>.json`` when both exist so nothing is double-counted.
    """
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
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        config = data.get("config")
        if not isinstance(config, dict) or "task" not in data:
            continue
        row = {
            "task": data.get("task") or config.get("task"),
            "tokenizer": config.get("tokenizer", data.get("tokenizer_name")),
            "pos_encoding": config.get("pos_encoding"),
            "arch": config.get("arch"),
            "preset": config.get("preset"),
            "frozen": bool(config.get("freeze_encoder", False)),
            "val_metric": data.get("val_metric"),
            "val_bp_atom": data.get("val_bp_atom"),
            "val_mae": data.get("val_mae"),
            "val_std_mae": data.get("val_std_mae"),
            "total_flops": data.get("total_flops"),
            "tokens_processed": data.get("tokens_processed"),
            "param_count": data.get("param_count"),
            "num_steps": data.get("num_steps"),
            "mean_seq_len": data.get("mean_seq_len"),
            "peak_vram_mb": data.get("peak_vram_mb"),
            "stop_reason": data.get("stop_reason"),
            "device": data.get("device"),
            "data_is_synthetic": data.get("data_is_synthetic"),
            "dataset_name": data.get("dataset_name") or config.get("dataset_name"),
            "amp_dtype": data.get("amp_dtype") or config.get("amp"),
            "grad_accum_steps": data.get("grad_accum_steps")
            or config.get("grad_accum_steps"),
            "truncated_frac": data.get("truncated_frac"),
            "run_id": run_id,
        }
        priority = 1 if is_metrics else 0
        previous = best.get(run_id)
        if previous is None or priority < previous[0]:
            best[run_id] = (priority, row)
    return [row for _, row in sorted(best.values(), key=lambda item: item[1]["run_id"])]


def _write(path: Path, rows: Sequence[dict[str, Any]], fields: Sequence[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"[aggregate] wrote {path} ({len(rows)} rows)")


def _distinct_datasets(rows: Sequence[dict[str, Any]]) -> set[str]:
    """Return the non-empty ``dataset_name`` values present in ``rows``."""

    return {str(row["dataset_name"]) for row in rows if row.get("dataset_name")}


def _drop_legacy_rows(
    rows: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Exclude legacy blank-dataset runs so multi-dataset tables stay clean.

    Only invoked when at least one row carries a non-empty ``dataset_name``;
    single-dataset / blank-dataset suites keep their exact historical rows.
    """

    return [row for row in rows if row.get("dataset_name")]



def aggregate(results_dir: Path, out_dir: Path | None = None) -> dict[str, Path]:
    results_dir = Path(results_dir)
    out_dir = Path(out_dir) if out_dir is not None else results_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = _load_runs(results_dir)
    if not runs:
        print(f"[aggregate] no training JSONs found in {results_dir}")
        return {}

    written: dict[str, Path] = {}

    summary_path = out_dir / "suite_summary.csv"
    _write(summary_path, runs, SUMMARY_FIELDS)
    written["suite_summary"] = summary_path

    # Fig 2 input: pure ordering controls (same arch, mask, PE, matched FLOPs).
    ordering = [
        r
        for r in runs
        if r["task"] == "causal_lm"
        and r["arch"] == "causal"
        and r["pos_encoding"] == "rope"
        and not r["frozen"]
    ]
    ordering_datasets = _distinct_datasets(ordering)
    if ordering_datasets:
        # A non-empty dataset provenance exists: drop legacy blanks (kept in
        # suite_summary for provenance) so they cannot masquerade as a curve.
        ordering = _drop_legacy_rows(ordering)
    multi_dataset_ordering = len(ordering_datasets) > 1
    for row in ordering:
        if multi_dataset_ordering:
            # Qualify by dataset so plot_fig2 never merges two datasets into a
            # single FLOPs-scaling curve.
            row["variant"] = f"{row['dataset_name']}:{row['tokenizer']}"
        else:
            row["variant"] = f"{row['tokenizer']}"
    ordering.sort(key=lambda r: (r["val_metric"] is None, r["val_metric"]))
    causal_path = out_dir / "causal_isolation.csv"
    _write(causal_path, ordering, ("variant",) + SUMMARY_FIELDS)
    written["causal_isolation"] = causal_path

    # Phase 2 matrix: PE x mask, kept for audit/tables (Fig 3 needs probes).
    ablation = [
        r for r in runs if r["task"] == "causal_lm" and not r["frozen"]
    ]
    ablation_datasets = _distinct_datasets(ablation)
    if ablation_datasets:
        ablation = _drop_legacy_rows(ablation)
    multi_dataset_ablation = len(ablation_datasets) > 1
    for row in ablation:
        if multi_dataset_ablation:
            row["variant"] = (
                f"{row['dataset_name']}/{row['tokenizer']}/"
                f"{row['pos_encoding']}/{row['arch']}"
            )
        else:
            row["variant"] = f"{row['tokenizer']}/{row['pos_encoding']}/{row['arch']}"
    ablation.sort(key=lambda r: (str(r["tokenizer"]), str(r["pos_encoding"]), str(r["arch"])))
    ablation_path = out_dir / "pe_mask_ablation.csv"
    _write(ablation_path, ablation, ("variant",) + SUMMARY_FIELDS)
    written["pe_mask_ablation"] = ablation_path

    return written


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Aggregate molwarp run metrics into figure inputs.")
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--out-dir", type=Path, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    aggregate(args.results_dir, args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
