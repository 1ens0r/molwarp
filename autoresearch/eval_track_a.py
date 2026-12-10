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
import pickle
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
SPLITS_DIR = REPO_ROOT / "autoresearch" / "splits"
INVARIANTS_DIR = REPO_ROOT / "tests" / "invariants"
ARTIFACTS_DIR = REPO_ROOT / "autoresearch" / "artifacts"
BASELINE_RECORD = ARTIFACTS_DIR / "track_a_baseline.json"

DEFAULT_VAL_SPLIT = SPLITS_DIR / "track_a_val.smi"
MAX_MS_PER_MOL = float(os.environ.get("MOLWARP_MAX_MS_PER_MOL", "2.0"))

# Deterministic shared conformer cache (Stage 4 Track A speed contract).
CONFORMER_CACHE_PATH = ARTIFACTS_DIR / "track_a_conformer_cache.pkl"
FALLBACK_CONFORMER_CACHE_PATH = Path(
    "/home/raghav/molwarp/autoresearch/artifacts/track_a_conformer_cache.pkl"
)
N_CONFS = 5
SEED = 42

# Legacy composite distortion weights (diagnostic only; primary val_metric is
# now the frozen molwarp_distortion_W).
W_SPAN = 0.45
W_BW = 0.25
W_3D = 0.30


_TEST_DIR_NAMES = frozenset({"test", "tests", "testing", "test_data", "testdata", "locked_test"})


def _assert_not_test_path(path: Path) -> None:
    """Hard gate: refuse any path referencing a held-out test split."""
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
    """Execute the frozen invariant/tokenizer tests. Fail closed on any error.

    If ``tests/invariants/test_*.py`` exist they are run (the authoritative
    frozen suite).  Otherwise ``tests/test_measure.py`` and
    ``tests/test_tokenizers.py`` are run, preserving the untouched
    ``tests/invariants/`` directory.
    """
    invariant_files = (
        sorted(INVARIANTS_DIR.glob("test_*.py")) if INVARIANTS_DIR.exists() else []
    )
    if invariant_files:
        targets = [str(INVARIANTS_DIR)]
    else:
        fallback = [
            REPO_ROOT / "tests" / "test_measure.py",
            REPO_ROOT / "tests" / "test_tokenizers.py",
        ]
        if not all(path.exists() for path in fallback):
            sys.stderr.write(
                "[eval_track_a] FAIL-CLOSED: neither frozen invariant tests nor "
                "tests/test_measure.py + tests/test_tokenizers.py are available.\n"
            )
            return False
        targets = [str(path) for path in fallback]

    env = dict(os.environ)
    pythonpath_parts = [str(SRC_DIR), str(REPO_ROOT)]
    if env.get("PYTHONPATH"):
        pythonpath_parts.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(pythonpath_parts)

    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", *targets],
        cwd=str(REPO_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
        env=env,
    )
    if proc.returncode != 0:
        sys.stderr.write(
            f"[eval_track_a] invariant suite failed (rc={proc.returncode}):\n"
        )
        sys.stderr.write("\n".join(proc.stdout.splitlines()[-40:]) + "\n")
        return False
    return True


def _check_hf_interface(tokenizer: Any) -> bool:
    """Verify the HuggingFace-compatible tokenizer surface exists."""
    for name in (
        "tokenize",
        "encode",
        "decode",
        "convert_tokens_to_ids",
        "convert_ids_to_tokens",
    ):
        if not callable(getattr(tokenizer, name, None)):
            return False
    if not hasattr(tokenizer, "vocab_size"):
        return False
    try:
        return int(tokenizer.vocab_size) > 0
    except (TypeError, ValueError):
        return False


def _canonical_smiles(mol: Any) -> str:
    from rdkit import Chem

    try:
        return Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
    except Exception:  # noqa: BLE001 - fall back to a non-isomeric form
        return Chem.MolToSmiles(mol, canonical=True)


def _prepare_conformer_cache(smiles_list: list[str], measure_mod: Any) -> dict[Any, Any]:
    """Load or build the deterministic shared Track A conformer cache.

    Preference order: local ``autoresearch/artifacts/track_a_conformer_cache.pkl``
    then a read-only fallback at ``/home/raghav/molwarp/autoresearch/artifacts/``.
    Missing validation molecules are generated once and the merged cache is
    persisted locally (never written back to the fallback path).
    """
    from rdkit import Chem

    loaded: dict[Any, Any] | None = None
    for candidate in (CONFORMER_CACHE_PATH, FALLBACK_CONFORMER_CACHE_PATH):
        try:
            if not candidate.exists():
                continue
            with candidate.open("rb") as fh:
                payload = pickle.load(fh)
            if isinstance(payload, dict):
                loaded = payload
                break
        except Exception as exc:  # noqa: BLE001 - corrupt caches are rebuilt
            sys.stderr.write(
                f"[eval_track_a] Could not read conformer cache {candidate}: {exc}\n"
            )

    module_cache = getattr(measure_mod, "_CONFORMER_CACHE", None)
    if not isinstance(module_cache, dict):
        return {}

    if loaded:
        for key, entry in loaded.items():
            if (
                isinstance(key, tuple)
                and isinstance(entry, dict)
                and "mean_distances" in entry
                and "ref_ranks" in entry
            ):
                module_cache.setdefault(key, entry)

    missing: list[Any] = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        key = (_canonical_smiles(mol), N_CONFS, SEED)
        entry = module_cache.get(key)
        if not (isinstance(entry, dict) and "ref_ranks" in entry):
            missing.append(mol)

    if missing:
        for mol in missing:
            try:
                measure_mod.compute_boltzmann_3d_distances(
                    mol, n_confs=N_CONFS, seed=SEED
                )
            except Exception as exc:  # noqa: BLE001 - fall back to 2D scoring
                sys.stderr.write(
                    f"[eval_track_a] Conformer generation failed for a molecule: {exc}\n"
                )

    if missing or loaded is None:
        merged = {
            key: entry
            for key, entry in module_cache.items()
            if isinstance(key, tuple)
            and len(key) == 3
            and isinstance(entry, dict)
        }
        try:
            CONFORMER_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
            with CONFORMER_CACHE_PATH.open("wb") as fh:
                pickle.dump(merged, fh, protocol=pickle.HIGHEST_PROTOCOL)
        except Exception as exc:  # noqa: BLE001 - cache is an optimization only
            sys.stderr.write(
                f"[eval_track_a] Could not persist conformer cache: {exc}\n"
            )

    return module_cache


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


def _evaluate_tokenizer(
    tokenizer: Any,
    smiles_list: list[str],
    measure_mod: Any,
    conformer_cache: dict[Any, Any] | None = None,
) -> tuple[float, bool, float, dict[str, float]]:
    """Return ``(val_metric, ok, mean_ms_per_mol, aggregates)``.

    The primary ``val_metric`` is the mean frozen ``molwarp_distortion_W`` (lower
    is better).  ``mean_ms_per_mol`` measures strictly ``encode(mol) + decode``
    latency and excludes conformer generation / distortion scoring.
    """
    try:
        from rdkit import Chem
        from rdkit.Chem import inchi
    except ModuleNotFoundError as exc:
        raise RuntimeError("RDKit is required to run eval_track_a.py.") from exc

    if not _check_hf_interface(tokenizer):
        sys.stderr.write(
            "[eval_track_a] HuggingFace interface check failed "
            "(tokenize/encode/decode/convert_*/vocab_size).\n"
        )
        return float("inf"), False, float("inf"), {}

    totals = {
        "w": 0.0,
        "span": 0.0,
        "bw": 0.0,
        "3d": 0.0,
        "w_2d": 0.0,
        "w_3d": 0.0,
        "fertility": 0.0,
    }
    n_valid = 0
    bijection_ok = True
    total_encdec_seconds = 0.0
    unk_token = getattr(tokenizer, "unk_token", "[UNK]")

    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        ref_ik = inchi.MolToInchiKey(mol)
        ref_canonical = _canonical_smiles(mol)

        # Strictly timed region: encode(mol) + decode(tokens) only.
        try:
            t0 = time.perf_counter()
            tokens_1 = list(tokenizer.encode(mol))
            decoded = tokenizer.decode(tokens_1)
            t1 = time.perf_counter()
        except Exception as exc:  # noqa: BLE001 - fail closed on tokenizer errors
            sys.stderr.write(f"[eval_track_a] Tokenizer error for {smi}: {exc}\n")
            bijection_ok = False
            break
        total_encdec_seconds += t1 - t0

        # Determinism and atom-order invariance (untimed gates).
        try:
            tokens_2 = list(tokenizer.encode(mol))
            reversed_order = list(range(mol.GetNumAtoms() - 1, -1, -1))
            permuted_mol = Chem.RenumberAtoms(mol, reversed_order)
            tokens_permuted = list(tokenizer.encode(permuted_mol))
        except Exception as exc:  # noqa: BLE001
            sys.stderr.write(f"[eval_track_a] Tokenizer error for {smi}: {exc}\n")
            bijection_ok = False
            break

        if tokens_1 != tokens_2:
            sys.stderr.write(f"[eval_track_a] Non-deterministic encoding for {smi}\n")
            bijection_ok = False
            break
        if tokens_1 != tokens_permuted:
            sys.stderr.write(
                f"[eval_track_a] Atom-order-dependent encoding for {smi}\n"
            )
            bijection_ok = False
            break

        dec_mol = Chem.MolFromSmiles(decoded) if isinstance(decoded, str) else decoded
        if (
            dec_mol is None
            or inchi.MolToInchiKey(dec_mol) != ref_ik
            or _canonical_smiles(dec_mol) != ref_canonical
        ):
            sys.stderr.write(
                f"[eval_track_a] InChIKey/canonical-SMILES bijection failed for {smi}\n"
            )
            bijection_ok = False
            break

        if any(token == unk_token for token in tokens_1):
            sys.stderr.write(f"[eval_track_a] [UNK] token emitted for {smi}\n")
            bijection_ok = False
            break

        try:
            ids = tokenizer.convert_tokens_to_ids(tokens_1)
            back = list(tokenizer.convert_ids_to_tokens(ids))
        except Exception as exc:  # noqa: BLE001
            sys.stderr.write(f"[eval_track_a] HF id conversion failed for {smi}: {exc}\n")
            bijection_ok = False
            break
        if back != tokens_1:
            sys.stderr.write(
                f"[eval_track_a] token<->id round-trip failed for {smi}\n"
            )
            bijection_ok = False
            break

        metrics = measure_mod.compute_distortion(
            mol, tokens_1, conformer_cache=conformer_cache
        )
        totals["w"] += float(metrics["molwarp_distortion_W"])
        totals["span"] += float(metrics["norm_edge_span"])
        totals["bw"] += float(metrics["norm_bandwidth"])
        totals["3d"] += float(metrics.get("boltzmann_3d_distortion", 0.0))
        totals["w_2d"] += float(metrics.get("molwarp_w_2d", 0.0))
        totals["w_3d"] += float(metrics.get("molwarp_w_3d", 0.0))
        totals["fertility"] += float(metrics.get("fertility", 0.0))
        n_valid += 1

    mean_ms = (total_encdec_seconds * 1000.0) / max(n_valid, 1)
    if n_valid == 0:
        return float("inf"), False, mean_ms, {}

    means = {key: value / n_valid for key, value in totals.items()}
    aggregates = {
        "legacy_composite": (
            W_SPAN * means["span"] + W_BW * means["bw"] + W_3D * means["3d"]
        ),
        "norm_edge_span": means["span"],
        "norm_bandwidth": means["bw"],
        "boltzmann_3d_distortion": means["3d"],
        "molwarp_w_2d": means["w_2d"],
        "molwarp_w_3d": means["w_3d"],
        "mean_fertility": means["fertility"],
    }

    val_metric = means["w"]
    if mean_ms > MAX_MS_PER_MOL:
        sys.stderr.write(
            f"[eval_track_a] Throughput ceiling exceeded: {mean_ms:.3f} ms/mol > {MAX_MS_PER_MOL:.3f} ms/mol\n"
        )
        bijection_ok = False

    return val_metric, bijection_ok, mean_ms, aggregates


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
    aggregates: dict[str, float] | None = None,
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
    if aggregates:
        print(f"legacy_composite: {aggregates.get('legacy_composite', float('nan')):.6f}")
        print(f"norm_edge_span: {aggregates.get('norm_edge_span', float('nan')):.6f}")
        print(f"norm_bandwidth: {aggregates.get('norm_bandwidth', float('nan')):.6f}")
        print(
            "boltzmann_3d_distortion: "
            f"{aggregates.get('boltzmann_3d_distortion', float('nan')):.6f}"
        )
        print(f"molwarp_w_2d: {aggregates.get('molwarp_w_2d', float('nan')):.6f}")
        print(f"molwarp_w_3d: {aggregates.get('molwarp_w_3d', float('nan')):.6f}")
        print(f"mean_fertility: {aggregates.get('mean_fertility', float('nan')):.6f}")


def _run_init_baseline(split_path: Path, results_tsv: Path | None) -> int:
    """Evaluate frozen baselines (Canonical SMILES, etc.) and record iter 0."""
    t_start = time.perf_counter()
    smiles_list = _load_validation_smiles(split_path)
    measure_mod = _load_measure_module()
    conformer_cache = _prepare_conformer_cache(smiles_list, measure_mod)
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

    val_metric, tok_ok, ms_per_mol, aggregates = _evaluate_tokenizer(
        baseline_tok, smiles_list, measure_mod, conformer_cache=conformer_cache
    )
    invariants_pass = bool(inv_ok and tok_ok)
    runtime_sec = time.perf_counter() - t_start

    BASELINE_RECORD.parent.mkdir(parents=True, exist_ok=True)
    BASELINE_RECORD.write_text(
        json.dumps(
            {
                "baseline_name": "CanonicalSmilesTokenizer",
                "baseline_metric": val_metric,
                "baseline_metric_name": "mean_molwarp_distortion_W",
                "baseline_components": aggregates,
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

    _emit_metrics(
        val_metric,
        val_metric,
        invariants_pass,
        ms_per_mol,
        runtime_sec,
        aggregates,
    )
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
        conformer_cache = _prepare_conformer_cache(smiles_list, measure_mod)
        candidate = _load_candidate()
        inv_ok = _run_invariants_pytest()
        val_metric, tok_ok, ms_per_mol, aggregates = _evaluate_tokenizer(
            candidate, smiles_list, measure_mod, conformer_cache=conformer_cache
        )
        invariants_pass = bool(inv_ok and tok_ok)
        baseline_metric = _load_baseline_metric()
        runtime_sec = time.perf_counter() - t_start
        _emit_metrics(
            val_metric,
            baseline_metric,
            invariants_pass,
            ms_per_mol,
            runtime_sec,
            aggregates,
        )
        return 0 if invariants_pass else 1
    except Exception as exc:  # noqa: BLE001 — fail closed on any error
        sys.stderr.write(f"[eval_track_a] ERROR: {exc}\n")
        runtime_sec = time.perf_counter() - t_start
        _emit_metrics(float("inf"), _load_baseline_metric(), False, float("inf"), runtime_sec)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
