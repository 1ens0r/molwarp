#!/usr/bin/env python3
"""Immutable Track B Evaluator: Single-GPU Fixed-Budget Model Search.

DO NOT MODIFY THIS FILE DURING AUTORESEARCH.
Runs autoresearch/train_candidate.py under a strict fixed wall-clock (300 s) and
2x hard kill timeout (600 s), verifies scaffold-split integrity (zero canonical
SMILES train/val overlap, zero test-set access), executes tests/invariants/,
checks GPU VRAM ceiling, and prints ONLY the machine-grep-able final block.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SPLITS_DIR = REPO_ROOT / "autoresearch" / "splits"
INVARIANTS_DIR = REPO_ROOT / "tests" / "invariants"
TRAIN_CANDIDATE = REPO_ROOT / "autoresearch" / "train_candidate.py"
METRICS_JSON = REPO_ROOT / "autoresearch" / "artifacts" / "track_b_last_run.json"
BASELINE_RECORD = REPO_ROOT / "autoresearch" / "artifacts" / "track_b_baseline.json"

DEFAULT_TRAIN_SPLIT = SPLITS_DIR / "track_b_train.jsonl"
DEFAULT_VAL_SPLIT = SPLITS_DIR / "track_b_val.jsonl"

BUDGET_SEC = int(os.environ.get("MOLWARP_TRACK_B_BUDGET_SEC", "300"))
HARD_TIMEOUT_SEC = BUDGET_SEC * 2
MAX_VRAM_MB = float(os.environ.get("MOLWARP_MAX_VRAM_MB", "22000.0"))


_TEST_DIR_NAMES = frozenset({"test", "tests", "testing", "test_data", "testdata", "locked_test"})


def _assert_not_test_path(path: Path) -> None:
    lowered = str(path.resolve()).lower().replace("\\", "/")
    parts = [part for part in lowered.split("/") if part]
    if not parts:
        return
    if any(part in _TEST_DIR_NAMES for part in parts[:-1]):
        raise RuntimeError(f"FORBIDDEN: Refusing to access potential test split path: {path}")
    name = parts[-1]
    if "locked_test" in name:
        raise RuntimeError(f"FORBIDDEN: Refusing to access potential test split path: {path}")
    tokens = [token for token in re.split(r"[^a-z0-9]+", name) if token]
    if any(token in _TEST_DIR_NAMES for token in tokens):
        raise RuntimeError(f"FORBIDDEN: Refusing to access potential test split path: {path}")


def _verify_scaffold_split_integrity(train_path: Path, val_path: Path) -> bool:
    """Verify both splits exist, are not test splits, and share zero canonical SMILES."""
    _assert_not_test_path(train_path)
    _assert_not_test_path(val_path)
    if not train_path.exists() or not val_path.exists():
        raise FileNotFoundError(
            f"Frozen Track B splits missing: train={train_path.exists()} ({train_path}), "
            f"val={val_path.exists()} ({val_path})."
        )

    def _read_smiles(p: Path) -> set[str]:
        out: set[str] = set()
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                if p.suffix == ".jsonl":
                    rec = json.loads(s)
                    smi = rec.get("canonical_smiles") or rec.get("smiles")
                    if smi:
                        out.add(str(smi))
                else:
                    out.add(s.split()[0])
        return out

    train_smiles = _read_smiles(train_path)
    val_smiles = _read_smiles(val_path)
    if not train_smiles or not val_smiles:
        sys.stderr.write("[eval_track_b] Empty train or val split.\n")
        return False
    overlap = train_smiles.intersection(val_smiles)
    if overlap:
        sys.stderr.write(f"[eval_track_b] LEAKAGE DETECTED: {len(overlap)} shared SMILES between train and val!\n")
        return False
    return True


def _run_invariants_pytest() -> bool:
    if not INVARIANTS_DIR.exists():
        return False
    test_files = sorted(INVARIANTS_DIR.glob("test_*.py"))
    if not test_files:
        sys.stderr.write("[eval_track_b] FAIL-CLOSED: No test_*.py files found in tests/invariants/.\n")
        return False
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", str(INVARIANTS_DIR)],
        cwd=str(REPO_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        sys.stderr.write(f"[eval_track_b] tests/invariants/ failed (rc={proc.returncode}):\n")
        sys.stderr.write("\n".join(proc.stdout.splitlines()[-40:]) + "\n")
        return False
    return True


def _load_baseline_metric() -> float:
    if BASELINE_RECORD.exists():
        data = json.loads(BASELINE_RECORD.read_text(encoding="utf-8"))
        return float(data["baseline_metric"])
    return float("nan")


def _emit_metrics(
    val_metric: float,
    baseline_metric: float,
    invariants_pass: bool,
    total_flops: float,
    peak_vram_mb: float,
    runtime_sec: float,
) -> None:
    if math.isfinite(baseline_metric) and baseline_metric > 0 and math.isfinite(val_metric):
        delta_pct = ((val_metric - baseline_metric) / baseline_metric) * 100.0
    else:
        delta_pct = float("nan")

    print(f"val_metric: {val_metric:.6f}")
    print(f"baseline_metric: {baseline_metric:.6f}")
    print(f"delta_pct: {delta_pct:.4f}")
    print(f"invariants_pass: {'true' if invariants_pass else 'false'}")
    print(f"flops_or_ms_per_mol: {total_flops:.6e}")
    print(f"peak_vram_mb: {peak_vram_mb:.2f}")
    print(f"runtime_sec: {runtime_sec:.4f}")


def _run_training_subprocess(
    train_path: Path, val_path: Path, baseline_mode: bool
) -> tuple[float, float, float, bool]:
    """Run train_candidate.py with strict 2x timeout and parse its JSON metrics output."""
    if not TRAIN_CANDIDATE.exists():
        raise FileNotFoundError(
            f"{TRAIN_CANDIDATE} not found. Delegate its creation to a DeepSeek worker before running Track B."
        )

    METRICS_JSON.parent.mkdir(parents=True, exist_ok=True)
    if METRICS_JSON.exists():
        METRICS_JSON.unlink()

    cmd = [
        sys.executable,
        str(TRAIN_CANDIDATE),
        "--train-split",
        str(train_path),
        "--val-split",
        str(val_path),
        "--budget-sec",
        str(BUDGET_SEC),
        "--metrics-out",
        str(METRICS_JSON),
    ]
    if baseline_mode:
        cmd.append("--baseline")

    proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=HARD_TIMEOUT_SEC,
        check=False,
    )
    if proc.returncode != 0:
        sys.stderr.write(f"[eval_track_b] train_candidate.py failed (rc={proc.returncode}):\n")
        sys.stderr.write("\n".join(proc.stdout.splitlines()[-40:]) + "\n")
        return float("inf"), float("nan"), float("nan"), False

    if not METRICS_JSON.exists():
        sys.stderr.write(f"[eval_track_b] Missing metrics output JSON at {METRICS_JSON}\n")
        return float("inf"), float("nan"), float("nan"), False

    data = json.loads(METRICS_JSON.read_text(encoding="utf-8"))
    val_metric = float(data["val_metric"])
    total_flops = float(data["total_flops"])
    peak_vram_mb = float(data.get("peak_vram_mb", 0.0))
    tokens_processed = int(data.get("tokens_processed", 0))
    param_count = int(data.get("param_count", 0))

    accounting_ok = (
        math.isfinite(val_metric)
        and math.isfinite(total_flops)
        and total_flops > 0
        and tokens_processed > 0
        and param_count > 0
        and peak_vram_mb <= MAX_VRAM_MB
    )
    if peak_vram_mb > MAX_VRAM_MB:
        sys.stderr.write(f"[eval_track_b] VRAM ceiling exceeded: {peak_vram_mb:.1f} MB > {MAX_VRAM_MB:.1f} MB\n")
    if not accounting_ok:
        sys.stderr.write("[eval_track_b] Iso-FLOPs accounting or VRAM check failed.\n")

    return val_metric, total_flops, peak_vram_mb, accounting_ok


def main() -> int:
    parser = argparse.ArgumentParser(description="Immutable Track B Autoresearch Evaluator.")
    parser.add_argument("--train-split", type=Path, default=DEFAULT_TRAIN_SPLIT)
    parser.add_argument("--val-split", type=Path, default=DEFAULT_VAL_SPLIT)
    parser.add_argument("--init-baseline", action="store_true", help="Run baseline config and record iter 0.")
    parser.add_argument("--results-tsv", type=Path, default=None, help="Optional TSV ledger to append iter 0.")
    args = parser.parse_args()

    t_start = time.perf_counter()
    try:
        split_ok = _verify_scaffold_split_integrity(args.train_split, args.val_split)
        inv_ok = _run_invariants_pytest()
        val_metric, total_flops, peak_vram_mb, acct_ok = _run_training_subprocess(
            args.train_split, args.val_split, baseline_mode=args.init_baseline
        )
        invariants_pass = bool(split_ok and inv_ok and acct_ok)
        runtime_sec = time.perf_counter() - t_start

        if args.init_baseline:
            BASELINE_RECORD.parent.mkdir(parents=True, exist_ok=True)
            BASELINE_RECORD.write_text(
                json.dumps(
                    {
                        "baseline_metric": val_metric,
                        "total_flops": total_flops,
                        "peak_vram_mb": peak_vram_mb,
                        "invariants_pass": invariants_pass,
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            if args.results_tsv is not None:
                if not args.results_tsv.exists():
                    args.results_tsv.write_text(
                        "iter\tcommit\tval_metric\tdelta_pct\tinvariants\tcost\tstatus\tdescription\n",
                        encoding="utf-8",
                    )
                commit = subprocess.check_output(
                    ["git", "rev-parse", "--short", "HEAD"], cwd=str(REPO_ROOT), text=True
                ).strip()
                with args.results_tsv.open("a", encoding="utf-8") as fh:
                    fh.write(
                        f"0\t{commit}\t{val_metric:.6f}\t0.0000\t"
                        f"{'true' if invariants_pass else 'false'}\t{total_flops:.3e}FLOPs\t"
                        f"baseline\tTrack B fixed-budget baseline\n"
                    )
            _emit_metrics(val_metric, val_metric, invariants_pass, total_flops, peak_vram_mb, runtime_sec)
            return 0 if invariants_pass else 1

        baseline_metric = _load_baseline_metric()
        _emit_metrics(val_metric, baseline_metric, invariants_pass, total_flops, peak_vram_mb, runtime_sec)
        return 0 if invariants_pass else 1
    except subprocess.TimeoutExpired:
        sys.stderr.write(f"[eval_track_b] TIMEOUT: Exceeded {HARD_TIMEOUT_SEC}s hard kill limit.\n")
        runtime_sec = time.perf_counter() - t_start
        _emit_metrics(float("inf"), _load_baseline_metric(), False, float("nan"), float("nan"), runtime_sec)
        return 124
    except Exception as exc:  # noqa: BLE001 — fail closed on any error
        sys.stderr.write(f"[eval_track_b] ERROR: {exc}\n")
        runtime_sec = time.perf_counter() - t_start
        _emit_metrics(float("inf"), _load_baseline_metric(), False, float("nan"), float("nan"), runtime_sec)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
