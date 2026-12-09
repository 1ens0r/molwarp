#!/usr/bin/env python3
"""Immutable Track A Evaluator: CPU Tokenizer & Linearization Spatial Distortion.

DO NOT MODIFY THIS FILE DURING AUTORESEARCH.
Loads ONLY frozen validation splits (fails closed on any path containing 'test'),
executes tests/invariants/ programmatically, verifies 100% InChIKey bijection,
determinism, and CPU throughput ceiling, and prints ONLY the machine-grep-able
metrics block to stdout.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
SPLITS_DIR = REPO_ROOT / "autoresearch" / "splits"
INVARIANTS_DIR = REPO_ROOT / "tests" / "invariants"
BASELINE_RECORD = REPO_ROOT / "autoresearch" / "artifacts" / "track_a_baseline.json"

DEFAULT_VAL_SPLIT = SPLITS_DIR / "track_a_val.smi"
MAX_MS_PER_MOL = float(os.environ.get("MOLWARP_MAX_MS_PER_MOL", "2.0"))

# Composite distortion weights (must match docs/MATH_SPEC.md once finalized)
W_SPAN = 0.45
W_BW = 0.25
W_3D = 0.30


def _assert_not_test_path(path: Path) -> None:
    """Hard gate: refuse any path referencing a held-out test split."""
    lowered = str(path.resolve()).lower()
    if "test" in lowered.split(os.sep)[-1] or "/test/" in lowered or "_test" in lowered or "test_" in lowered:
        raise RuntimeError(f"FORBIDDEN: Refusing to access potential test split path: {path}")


def _load_validation_smiles(split_path: Path) -> list[str]:
    _assert_not_test_path(split_path)
    if not split_path.exists():
        raise FileNotFoundError(
            f"Frozen validation split not found at {split_path}. "
            "Generate the Bemis-Murcko validation split under autoresearch/splits/ before running Track A."
        )
    smiles_list: list[str] = []
    with split_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            smiles_list.append(s.split()[0])
    if not smiles_list:
        raise RuntimeError(f"Validation split {split_path} is empty.")
    return smiles_list


def _run_invariants_pytest() -> bool:
    """Execute tests/invariants/ programmatically. Fail closed on any error."""
    if not INVARIANTS_DIR.exists():
        return False
    test_files = sorted(INVARIANTS_DIR.glob("test_*.py"))
    if not test_files:
        # Fail closed until invariant tests exist and pass.
        sys.stderr.write("[eval_track_a] FAIL-CLOSED: No test_*.py files found in tests/invariants/.\n")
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
        sys.stderr.write(f"[eval_track_a] tests/invariants/ failed (rc={proc.returncode}):\n")
        sys.stderr.write("\n".join(proc.stdout.splitlines()[-40:]) + "\n")
        return False
    return True


def _load_candidate() -> Any:
    if str(SRC_DIR) not in sys.path:
        sys.path.insert(0, str(SRC_DIR))
    mod = importlib.import_module("molwarp.candidate_tokenizer")
    if hasattr(mod, "CandidateTokenizer"):
        return mod.CandidateTokenizer()
    if hasattr(mod, "encode") and hasattr(mod, "decode"):
        return mod
    raise RuntimeError(
        "src/molwarp/candidate_tokenizer.py must expose CandidateTokenizer or encode()/decode()."
    )


def _load_measure_module() -> Any:
    if str(SRC_DIR) not in sys.path:
        sys.path.insert(0, str(SRC_DIR))
    try:
        return importlib.import_module("molwarp.measure")
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "molwarp.measure is not yet implemented in src/molwarp/measure.py. "
            "Delegate its implementation before running Track A evaluations."
        ) from exc


def _evaluate_tokenizer(tokenizer: Any, smiles_list: list[str], measure_mod: Any) -> tuple[float, bool, float]:
    """Return (val_metric, bijection_and_determinism_ok, mean_ms_per_mol)."""
    try:
        from rdkit import Chem
        from rdkit.Chem import inchi
    except ModuleNotFoundError as exc:
        raise RuntimeError("RDKit is required to run eval_track_a.py.") from exc

    total_span = 0.0
    total_bw = 0.0
    total_3d = 0.0
    n_valid = 0
    bijection_ok = True

    t0 = time.perf_counter()
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        ref_ik = inchi.MolToInchiKey(mol)

        tokens_1 = tokenizer.encode(mol)
        tokens_2 = tokenizer.encode(mol)
        if tokens_1 != tokens_2:
            sys.stderr.write(f"[eval_track_a] Non-deterministic encoding for {smi}\n")
            bijection_ok = False
            break

        decoded = tokenizer.decode(tokens_1)
        dec_mol = Chem.MolFromSmiles(decoded) if isinstance(decoded, str) else decoded
        if dec_mol is None or inchi.MolToInchiKey(dec_mol) != ref_ik:
            sys.stderr.write(f"[eval_track_a] InChIKey bijection failed for {smi}\n")
            bijection_ok = False
            break

        metrics = measure_mod.compute_distortion(mol, tokens_1)
        total_span += float(metrics["norm_edge_span"])
        total_bw += float(metrics["norm_bandwidth"])
        total_3d += float(metrics.get("boltzmann_3d_distortion", 0.0))
        n_valid += 1

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    mean_ms = elapsed_ms / max(n_valid, 1)

    if n_valid == 0:
        return float("inf"), False, mean_ms

    val_metric = (
        W_SPAN * (total_span / n_valid)
        + W_BW * (total_bw / n_valid)
        + W_3D * (total_3d / n_valid)
    )
    if mean_ms > MAX_MS_PER_MOL:
        sys.stderr.write(
            f"[eval_track_a] Throughput ceiling exceeded: {mean_ms:.3f} ms/mol > {MAX_MS_PER_MOL:.3f} ms/mol\n"
        )
        bijection_ok = False

    return val_metric, bijection_ok, mean_ms


def _load_baseline_metric() -> float:
    if BASELINE_RECORD.exists():
        data = json.loads(BASELINE_RECORD.read_text(encoding="utf-8"))
        return float(data["baseline_metric"])
    return float("nan")


def _emit_metrics(
    val_metric: float,
    baseline_metric: float,
    invariants_pass: bool,
    ms_per_mol: float,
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
    print(f"flops_or_ms_per_mol: {ms_per_mol:.6f}")
    print(f"peak_vram_mb: 0.000000")
    print(f"runtime_sec: {runtime_sec:.4f}")


def _run_init_baseline(split_path: Path, results_tsv: Path | None) -> int:
    """Evaluate frozen baselines (Canonical SMILES, etc.) and record iter 0."""
    t_start = time.perf_counter()
    smiles_list = _load_validation_smiles(split_path)
    measure_mod = _load_measure_module()
    inv_ok = _run_invariants_pytest()

    if str(SRC_DIR) not in sys.path:
        sys.path.insert(0, str(SRC_DIR))
    try:
        baselines_mod = importlib.import_module("molwarp.baselines")
        baseline_tok = baselines_mod.CanonicalSmilesTokenizer()
    except (ModuleNotFoundError, AttributeError) as exc:
        raise RuntimeError(
            "molwarp.baselines.CanonicalSmilesTokenizer is not yet implemented. "
            "Delegate baseline tokenizers (Canonical SMILES, SPE, SAFE, SELFIES) to a DeepSeek worker first."
        ) from exc

    val_metric, tok_ok, ms_per_mol = _evaluate_tokenizer(baseline_tok, smiles_list, measure_mod)
    invariants_pass = bool(inv_ok and tok_ok)
    runtime_sec = time.perf_counter() - t_start

    BASELINE_RECORD.parent.mkdir(parents=True, exist_ok=True)
    BASELINE_RECORD.write_text(
        json.dumps(
            {
                "baseline_name": "CanonicalSmilesTokenizer",
                "baseline_metric": val_metric,
                "ms_per_mol": ms_per_mol,
                "invariants_pass": invariants_pass,
                "val_split": str(split_path.relative_to(REPO_ROOT)),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    if results_tsv is not None:
        if not results_tsv.exists():
            results_tsv.write_text(
                "iter\tcommit\tval_metric\tdelta_pct\tinvariants\tcost\tstatus\tdescription\n",
                encoding="utf-8",
            )
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=str(REPO_ROOT), text=True
        ).strip()
        with results_tsv.open("a", encoding="utf-8") as fh:
            fh.write(
                f"0\t{commit}\t{val_metric:.6f}\t0.0000\t"
                f"{'true' if invariants_pass else 'false'}\t{ms_per_mol:.4f}ms\t"
                f"baseline\tCanonicalSmilesTokenizer baseline\n"
            )

    _emit_metrics(val_metric, val_metric, invariants_pass, ms_per_mol, runtime_sec)
    return 0 if invariants_pass else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Immutable Track A Autoresearch Evaluator.")
    parser.add_argument("--val-split", type=Path, default=DEFAULT_VAL_SPLIT)
    parser.add_argument("--init-baseline", action="store_true", help="Run frozen baseline and record iter 0.")
    parser.add_argument("--results-tsv", type=Path, default=None, help="Optional TSV ledger to append iter 0.")
    args = parser.parse_args()

    t_start = time.perf_counter()
    try:
        if args.init_baseline:
            return _run_init_baseline(args.val_split, args.results_tsv)

        smiles_list = _load_validation_smiles(args.val_split)
        measure_mod = _load_measure_module()
        candidate = _load_candidate()
        inv_ok = _run_invariants_pytest()
        val_metric, tok_ok, ms_per_mol = _evaluate_tokenizer(candidate, smiles_list, measure_mod)
        invariants_pass = bool(inv_ok and tok_ok)
        baseline_metric = _load_baseline_metric()
        runtime_sec = time.perf_counter() - t_start
        _emit_metrics(val_metric, baseline_metric, invariants_pass, ms_per_mol, runtime_sec)
        return 0 if invariants_pass else 1
    except Exception as exc:  # noqa: BLE001 — fail closed on any error
        sys.stderr.write(f"[eval_track_a] ERROR: {exc}\n")
        runtime_sec = time.perf_counter() - t_start
        _emit_metrics(float("inf"), _load_baseline_metric(), False, float("inf"), runtime_sec)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
