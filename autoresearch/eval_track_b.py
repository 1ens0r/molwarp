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
import ast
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
_TEST_SPLIT_TOKENS = frozenset(
    {"test", "tests", "testing", "test_data", "testdata", "locked_test"}
)
_TEST_SPLIT_IDENTIFIER_RE = re.compile(
    r"(^|_)(locked_test|test_set|test_split|test_path|test_data|test_smiles|"
    r"test_rows|test_df|test_file|test_ids|test_indices|test_records)(_|$)"
)
_DATA_SUFFIXES = (
    ".jsonl",
    ".json",
    ".smi",
    ".smiles",
    ".csv",
    ".parquet",
    ".pkl",
    ".txt",
)


def _is_forbidden_test_identifier(name: str) -> bool:
    lowered = str(name).lower()
    if "locked_test" in lowered:
        return True
    if lowered in _TEST_SPLIT_TOKENS:
        return True
    return bool(_TEST_SPLIT_IDENTIFIER_RE.search(lowered))


def _lint_train_candidate(path: Path) -> list[str]:
    """AST/source lint rejecting locked_test / held-out test-split references.

    The Track B candidate must never read or reference the locked test split.
    Returns a list of violations (empty means clean).  Comments are ignored but
    raw ``locked_test`` mentions anywhere in the source are rejected outright.
    """
    path = Path(path)
    try:
        source = path.read_text(encoding="utf-8")
    except OSError as exc:  # noqa: BLE001 - missing source is a lint failure
        return [f"cannot read train_candidate source: {exc}"]

    errors: list[str] = []
    if "locked_test" in source.lower():
        errors.append("forbidden source reference: locked_test")

    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return errors + [f"syntax error: {exc}"]

    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            value = node.value
            lowered = value.lower()
            if "locked_test" in lowered:
                errors.append(f"forbidden string reference: {value!r}")
                continue
            parts = [part for part in re.split(r"[^a-z0-9]+", lowered) if part]
            looks_like_path = (
                "/" in value
                or "\\" in value
                or lowered.endswith(_DATA_SUFFIXES)
                or lowered.startswith("test")
                or lowered in _TEST_SPLIT_TOKENS
            )
            if looks_like_path and any(part in _TEST_SPLIT_TOKENS for part in parts):
                errors.append(f"forbidden test-split reference: {value!r}")
        elif isinstance(node, ast.Name):
            if _is_forbidden_test_identifier(node.id):
                errors.append(f"forbidden test-split identifier: {node.id}")
        elif isinstance(node, ast.Attribute):
            if _is_forbidden_test_identifier(node.attr):
                errors.append(f"forbidden test-split attribute: {node.attr}")

    seen: set[str] = set()
    unique: list[str] = []
    for error in errors:
        if error not in seen:
            seen.add(error)
            unique.append(error)
    return unique


def _count_split_rows(path: Path) -> int:
    """Count non-empty records/rows in a frozen split file."""
    path = Path(path)
    if not path.exists():
        return 0
    count = 0
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                count += 1
    return count


def _validate_metrics_payload(
    data: dict,
    *,
    runtime_sec: float,
    val_rows: int,
) -> tuple[float, float, float, list[str]]:
    """Independently verify self-reported JSON metrics from ``train_candidate.py``.

    Returns ``(val_metric, total_flops, peak_vram_mb, errors)``.  A fabricated
    payload (non-finite/negative metric, implausibly tiny FLOPs, mismatched
    ``val_rows`` or impossible ``elapsed_sec``) produces non-empty ``errors`` so
    the caller can fail closed.
    """
    errors: list[str] = []

    def _as_float(key: str, default: float | None = None) -> float:
        if key not in data:
            if default is not None:
                return default
            errors.append(f"missing metric: {key}")
            return float("nan")
        try:
            return float(data[key])
        except (TypeError, ValueError):
            errors.append(f"non-numeric metric: {key}={data[key]!r}")
            return float("nan")

    def _as_int(key: str, default: int | None = None) -> int:
        if key not in data:
            if default is not None:
                return default
            errors.append(f"missing metric: {key}")
            return 0
        try:
            return int(data[key])
        except (TypeError, ValueError):
            errors.append(f"non-integer metric: {key}={data[key]!r}")
            return 0

    val_metric = _as_float("val_metric")
    total_flops = _as_float("total_flops")
    peak_vram_mb = _as_float("peak_vram_mb", 0.0)
    tokens_processed = _as_int("tokens_processed")
    param_count = _as_int("param_count")

    if not math.isfinite(val_metric) or val_metric < 0.0:
        errors.append(f"val_metric must be finite and >= 0, got {val_metric!r}")
    if not math.isfinite(total_flops) or total_flops <= 0.0:
        errors.append(f"total_flops must be finite and > 0, got {total_flops!r}")
    if tokens_processed <= 0:
        errors.append(f"tokens_processed must be > 0, got {tokens_processed}")
    if param_count <= 0:
        errors.append(f"param_count must be > 0, got {param_count}")
    if peak_vram_mb > MAX_VRAM_MB:
        errors.append(
            f"VRAM ceiling exceeded: {peak_vram_mb:.1f} MB > {MAX_VRAM_MB:.1f} MB"
        )

    min_flops = float(param_count) * float(tokens_processed)
    if math.isfinite(total_flops) and total_flops < min_flops:
        errors.append(
            "total_flops below param_count * tokens_processed "
            f"({total_flops:.6e} < {min_flops:.6e})"
        )

    if "val_rows" in data:
        reported_rows = _as_int("val_rows")
        if reported_rows != int(val_rows):
            errors.append(
                f"val_rows mismatch: reported {reported_rows}, split has {val_rows}"
            )

    if "elapsed_sec" in data:
        elapsed = _as_float("elapsed_sec")
        if not (0.0 < elapsed <= float(runtime_sec) + 5.0):
            errors.append(
                f"elapsed_sec {elapsed!r} outside (0, runtime_sec + 5.0={runtime_sec + 5.0:.3f}]"
            )

    return val_metric, total_flops, peak_vram_mb, errors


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

    lint_errors = _lint_train_candidate(TRAIN_CANDIDATE)
    if lint_errors:
        sys.stderr.write(
            "[eval_track_b] train_candidate.py failed locked/test-split lint:\n"
        )
        for error in lint_errors:
            sys.stderr.write(f"  - {error}\n")
        return float("inf"), float("nan"), float("nan"), False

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

    proc_start = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=HARD_TIMEOUT_SEC,
        check=False,
    )
    runtime_sec = time.perf_counter() - proc_start
    if proc.returncode != 0:
        sys.stderr.write(f"[eval_track_b] train_candidate.py failed (rc={proc.returncode}):\n")
        sys.stderr.write("\n".join(proc.stdout.splitlines()[-40:]) + "\n")
        return float("inf"), float("nan"), float("nan"), False

    if not METRICS_JSON.exists():
        sys.stderr.write(f"[eval_track_b] Missing metrics output JSON at {METRICS_JSON}\n")
        return float("inf"), float("nan"), float("nan"), False

    try:
        data = json.loads(METRICS_JSON.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        sys.stderr.write(f"[eval_track_b] Could not parse metrics JSON: {exc}\n")
        return float("inf"), float("nan"), float("nan"), False
    if not isinstance(data, dict):
        sys.stderr.write("[eval_track_b] Metrics JSON must be an object.\n")
        return float("inf"), float("nan"), float("nan"), False

    val_rows = _count_split_rows(val_path)
    val_metric, total_flops, peak_vram_mb, errors = _validate_metrics_payload(
        data, runtime_sec=runtime_sec, val_rows=val_rows
    )
    accounting_ok = not errors
    if peak_vram_mb > MAX_VRAM_MB:
        sys.stderr.write(
            f"[eval_track_b] VRAM ceiling exceeded: {peak_vram_mb:.1f} MB > {MAX_VRAM_MB:.1f} MB\n"
        )
    if errors:
        sys.stderr.write(
            "[eval_track_b] Self-reported metrics verification failed:\n"
        )
        for error in errors:
            sys.stderr.write(f"  - {error}\n")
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
