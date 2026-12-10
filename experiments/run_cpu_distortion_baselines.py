#!/usr/bin/env python3
"""CPU spatial-distortion sweep over every available molwarp baseline tokenizer.

Loads the frozen Track A validation split (``autoresearch/splits/track_a_val.smi``),
runs every tokenizer exposed by ``molwarp.baselines`` (fixed-vocab causal control
arms + external baselines), and reports all 12 ``molwarp.measure`` distortion
metrics from ``docs/MATH_SPEC.md`` §5 alongside:

* ``bijection_rate``        -- fraction with ``InChIKey(decode(encode(mol))) == InChIKey(mol)``
* ``smiles_roundtrip_rate`` -- fraction with canonical isomeric SMILES equality
* ``unk_rate``              -- fraction of emitted tokens that are ``[UNK]``
* ``ms_per_mol``            -- mean encode+decode wall-clock latency

Outputs
-------
``experiments/results/cpu_distortion_baselines.csv``
``experiments/results/cpu_distortion_baselines.json``
``experiments/results/cpu_distortion_baselines_per_molecule.csv``

The per-molecule CSV additionally records ring size / macrocycle flags so
``plot_results.py`` can render the macrocycle ring-span figure without rerunning
RDKit physics.

``molwarp`` is imported lazily so this module can be imported (e.g. by tooling)
without the package being installed.
"""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
DEFAULT_VAL_SPLIT = REPO_ROOT / "autoresearch" / "splits" / "track_a_val.smi"
DEFAULT_OUT_DIR = REPO_ROOT / "experiments" / "results"

# The 12 mandatory metrics from docs/MATH_SPEC.md §5.
METRIC_KEYS: tuple[str, ...] = (
    "norm_edge_span",
    "norm_bandwidth",
    "boltzmann_3d_distortion",
    "atom_norm_edge_span",
    "atom_norm_bandwidth",
    "ring_closure_stretch",
    "norm_cutwidth",
    "spearman_2d",
    "num_tokens",
    "num_heavy_atoms",
    "fertility",
    "num_3d_contacts",
)

W_SPAN, W_BW, W_3D = 0.45, 0.25, 0.30
MACROCYCLE_RING_SIZE = 12

FIXED_KEYWORDS = (
    "canonical", "rcm", "spectral", "bfs", "dfs", "adversarial", "random",
    "minla", "smiles", "candidate", "molwarp", "atomorder", "order",
)
EXTERNAL_KEYWORDS = (
    "spe", "ape", "safe", "selfies", "smirk", "bpe", "atomin", "atom_in",
    "tsmi", "frag", "gpe", "sentencepiece", "wordpiece",
)
UNK_LITERALS = {"[unk]", "<unk>", "unk", "<unknown>", "[unknown]", "<mask>", "[mask]"}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _add_src_to_path() -> None:
    if str(SRC_DIR) not in sys.path:
        sys.path.insert(0, str(SRC_DIR))


_TEST_DIR_NAMES = frozenset({"test", "tests", "testing", "test_data", "testdata", "locked_test"})


def _assert_not_test_path(path: Path | str) -> None:
    lowered = str(Path(path).resolve()).lower().replace("\\", "/")
    parts = [part for part in lowered.split("/") if part]
    blocked = bool(parts) and (
        any(part in _TEST_DIR_NAMES for part in parts[:-1])
        or "locked_test" in parts[-1]
        or any(
            token in _TEST_DIR_NAMES
            for token in re.split(r"[^a-z0-9]+", parts[-1])
            if token
        )
    )
    if blocked:
        raise RuntimeError(f"FORBIDDEN: refusing to read held-out test split {path}")


def _assert_not_test_filename(path: Path) -> None:
    """Backward-compatible alias for :func:`_assert_not_test_path`."""
    _assert_not_test_path(path)


def load_val_smiles(path: Path) -> list[str]:
    _assert_not_test_filename(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Validation split not found: {path}. Run experiments/prepare_splits.py first."
        )
    smiles: list[str] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            text = line.strip()
            if not text or text.startswith("#"):
                continue
            smiles.append(text.split()[0])
    if not smiles:
        raise RuntimeError(f"Validation split {path} is empty.")
    return smiles


def _classify(name: str) -> str:
    lowered = name.lower()
    for kw in EXTERNAL_KEYWORDS:
        if kw in lowered:
            return "external"
    for kw in FIXED_KEYWORDS:
        if kw in lowered:
            return "fixed"
    return "other"


def _looks_like_tokenizer(obj: Any) -> bool:
    return hasattr(obj, "encode") and hasattr(obj, "decode")


def _instantiate(obj: Any) -> Any | None:
    # NB: classes also expose ``encode``/``decode`` as attributes, so the
    # isinstance(type) check must come *before* the duck-typing check.
    if isinstance(obj, type):
        try:
            inst = obj()
        except Exception:  # noqa: BLE001 - optional/abstract tokenizer
            return None
        return inst if _looks_like_tokenizer(inst) else None
    if _looks_like_tokenizer(obj):
        return obj
    return None


def discover_tokenizers(baselines_mod: Any) -> dict[str, Any]:
    """Best-effort discovery of tokenizers exposed by ``molwarp.baselines``."""
    found: dict[str, Any] = {}

    def _record(name: str, obj: Any) -> None:
        inst = _instantiate(obj)
        if inst is not None:
            found.setdefault(name, inst)

    # 1) Explicit provider functions.
    for attr in ("get_baselines", "build_baselines", "default_baselines", "make_baselines"):
        fn = getattr(baselines_mod, attr, None)
        if not callable(fn):
            continue
        try:
            provided = fn()
        except Exception:  # noqa: BLE001
            continue
        if isinstance(provided, dict):
            for key, val in provided.items():
                _record(str(key), val)
        elif isinstance(provided, (list, tuple)):
            for val in provided:
                _record(getattr(val, "name", type(val).__name__), val)

    # 2) Explicit registries.
    for attr in ("BASELINE_TOKENIZERS", "BASELINES", "TOKENIZERS", "REGISTRY"):
        registry = getattr(baselines_mod, attr, None)
        if isinstance(registry, dict):
            for key, val in registry.items():
                _record(str(key), val)
        elif isinstance(registry, (list, tuple)):
            for val in registry:
                _record(getattr(val, "name", type(val).__name__), val)

    # 3) Class / instance scan (tokenizer-looking public attributes).
    for name in dir(baselines_mod):
        if name.startswith("_"):
            continue
        try:
            obj = getattr(baselines_mod, name)
        except Exception:  # noqa: BLE001
            continue
        if isinstance(obj, type) and "token" in name.lower():
            _record(name, obj)
        elif _looks_like_tokenizer(obj) and not isinstance(obj, type):
            _record(name, obj)

    if not found and _looks_like_tokenizer(baselines_mod):
        found["molwarp.baselines"] = baselines_mod
    return found


def _call_encode(tokenizer: Any, mol: Any, smiles: str) -> list[str]:
    try:
        tokens = tokenizer.encode(mol)
    except Exception:  # noqa: BLE001 - accept str-only tokenizers
        tokens = tokenizer.encode(smiles)
    return list(tokens)


def _call_decode(tokenizer: Any, tokens: list[str]) -> str:
    decoded = tokenizer.decode(tokens)
    if isinstance(decoded, str):
        return decoded
    from rdkit import Chem

    return Chem.MolToSmiles(decoded, isomericSmiles=True, canonical=True)


def _is_unk_token(token: Any) -> bool:
    lowered = str(token).strip().lower()
    if lowered in UNK_LITERALS:
        return True
    return "unk" in lowered and len(lowered) <= 12


def _ring_stats(mol: Any) -> tuple[int, int, bool]:
    ring_info = mol.GetRingInfo()
    max_ring_size = max((len(r) for r in ring_info.AtomRings()), default=0)
    return len(ring_info.AtomRings()), max_ring_size, max_ring_size >= MACROCYCLE_RING_SIZE


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def evaluate_tokenizer(
    name: str,
    tokenizer: Any,
    smiles_list: Sequence[str],
    measure_mod: Any,
    max_molecules: int | None = None,
) -> tuple[dict, list[dict]]:
    from rdkit import Chem
    from rdkit.Chem import inchi

    metric_sums = {k: 0.0 for k in METRIC_KEYS}
    n_ok = 0
    n_bijection = 0
    n_smiles_match = 0
    n_unk = 0
    n_tokens = 0
    n_molecules = 0
    elapsed = 0.0
    per_molecule: list[dict] = []

    subset = list(smiles_list[:max_molecules]) if max_molecules is not None else list(smiles_list)

    for smiles in subset:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            continue
        n_molecules += 1
        try:
            ref_ik = inchi.MolToInchiKey(mol)
            ref_can = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)

            t0 = time.perf_counter()
            tokens = _call_encode(tokenizer, mol, smiles)
            decoded = _call_decode(tokenizer, tokens)
            elapsed += time.perf_counter() - t0

            n_tokens += len(tokens)
            n_unk += sum(1 for tok in tokens if _is_unk_token(tok))

            dec_mol = Chem.MolFromSmiles(decoded)
            bijection = dec_mol is not None and inchi.MolToInchiKey(dec_mol) == ref_ik
            smiles_match = (
                dec_mol is not None
                and Chem.MolToSmiles(dec_mol, isomericSmiles=True, canonical=True) == ref_can
            )
            n_bijection += int(bijection)
            n_smiles_match += int(smiles_match)

            metrics = measure_mod.compute_distortion(mol, tokens)
            for key in METRIC_KEYS:
                if key in metrics and metrics[key] is not None:
                    metric_sums[key] += float(metrics[key])

            num_rings, max_ring_size, is_macro = _ring_stats(mol)
            per_molecule.append(
                {
                    "tokenizer": name,
                    "canonical_smiles": ref_can,
                    "num_heavy_atoms": int(mol.GetNumHeavyAtoms()),
                    "num_rings": num_rings,
                    "max_ring_size": max_ring_size,
                    "is_macrocycle": bool(is_macro),
                    "ring_closure_stretch": float(metrics.get("ring_closure_stretch", 0.0)),
                    "norm_edge_span": float(metrics.get("norm_edge_span", 0.0)),
                    "norm_bandwidth": float(metrics.get("norm_bandwidth", 0.0)),
                    "boltzmann_3d_distortion": float(
                        metrics.get("boltzmann_3d_distortion", 0.0)
                    ),
                    "bijection": bool(bijection),
                }
            )
            n_ok += 1
        except Exception as exc:  # noqa: BLE001 - never let one molecule kill the sweep
            sys.stderr.write(f"[cpu_baselines] {name}: skipped {smiles!r} ({exc})\n")

    denom = max(n_ok, 1)
    row: dict[str, Any] = {
        "tokenizer": name,
        "tokenizer_type": _classify(name),
        "num_molecules": n_molecules,
        "num_ok": n_ok,
        "bijection_rate": n_bijection / denom,
        "smiles_roundtrip_rate": n_smiles_match / denom,
        "unk_rate": (n_unk / n_tokens) if n_tokens else 0.0,
        "ms_per_mol": (elapsed * 1000.0) / denom if n_ok else float("nan"),
    }
    for key in METRIC_KEYS:
        row[key] = metric_sums[key] / denom if n_ok else float("nan")
    row["val_metric"] = (
        W_SPAN * row["norm_edge_span"]
        + W_BW * row["norm_bandwidth"]
        + W_3D * row["boltzmann_3d_distortion"]
    )
    return row, per_molecule


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------


def _sort_rows(rows: Iterable[dict]) -> list[dict]:
    def _key(row):
        value = row.get("val_metric")
        finite = isinstance(value, (int, float)) and math.isfinite(value)
        return (0 if finite else 1, value if finite else float("inf"), row["tokenizer"])

    return sorted(rows, key=_key)


COLUMNS = ["tokenizer", "tokenizer_type", "num_molecules", "num_ok", "bijection_rate",
           "smiles_roundtrip_rate", "unk_rate", "ms_per_mol", *METRIC_KEYS, "val_metric"]


def _write_results(rows: list[dict], per_molecule: list[dict], out_dir: Path,
                   val_split: Path, skipped: list[dict]) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "cpu_distortion_baselines.csv"
    json_path = out_dir / "cpu_distortion_baselines.json"
    per_mol_path = out_dir / "cpu_distortion_baselines_per_molecule.csv"

    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "val_split": str(val_split),
        "metric_keys": list(METRIC_KEYS),
        "composite_weights": {"norm_edge_span": W_SPAN, "norm_bandwidth": W_BW,
                              "boltzmann_3d_distortion": W_3D},
        "num_tokenizers": len(rows),
        "skipped": skipped,
        "tokenizers": rows,
    }
    json_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    if per_molecule:
        pm_columns = list(per_molecule[0].keys())
        with per_mol_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=pm_columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(per_molecule)
    return csv_path, json_path


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def run(
    val_split: Path = DEFAULT_VAL_SPLIT,
    out_dir: Path = DEFAULT_OUT_DIR,
    max_molecules: int | None = None,
    tokenizer_filter: str | None = None,
    list_only: bool = False,
) -> dict:
    _add_src_to_path()
    try:
        baselines_mod = importlib.import_module("molwarp.baselines")
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "molwarp.baselines is not available. Install/molwarp the package first "
            "(it is implemented on the tokenizer worker branch)."
        ) from exc
    try:
        measure_mod = importlib.import_module("molwarp.measure")
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "molwarp.measure is not available. Install the package first."
        ) from exc

    tokenizers = discover_tokenizers(baselines_mod)
    if tokenizer_filter:
        pattern = re.compile(tokenizer_filter, re.IGNORECASE)
        tokenizers = {k: v for k, v in tokenizers.items() if pattern.search(k)}
    if not tokenizers:
        raise RuntimeError(
            "No tokenizers discovered in molwarp.baselines. Expected classes with "
            "encode()/decode() (e.g. CanonicalSmilesTokenizer, SpeTokenizer, SelfiesTokenizer, ...)."
        )
    if list_only:
        for name in sorted(tokenizers):
            print(f"{name}\t{_classify(name)}")
        return {"tokenizers": sorted(tokenizers)}

    smiles_list = load_val_smiles(Path(val_split))
    rows: list[dict] = []
    per_molecule: list[dict] = []
    skipped: list[dict] = []
    for name in sorted(tokenizers):
        sys.stderr.write(f"[cpu_baselines] evaluating {name} on {len(smiles_list)} molecules...\n")
        try:
            row, pm = evaluate_tokenizer(
                name, tokenizers[name], smiles_list, measure_mod, max_molecules=max_molecules
            )
        except Exception as exc:  # noqa: BLE001
            sys.stderr.write(f"[cpu_baselines] {name}: FAILED ({exc})\n")
            skipped.append({"tokenizer": name, "error": str(exc)})
            continue
        rows.append(row)
        per_molecule.extend(pm)

    rows = _sort_rows(rows)
    if not rows:
        raise RuntimeError("Every tokenizer failed to evaluate; see stderr for details.")

    csv_path, json_path = _write_results(rows, per_molecule, Path(out_dir), Path(val_split), skipped)
    print(f"[cpu_baselines] wrote {csv_path}")
    print(f"[cpu_baselines] wrote {json_path}")
    best = rows[0]
    print(
        f"[cpu_baselines] best val_metric={best['val_metric']:.6f} "
        f"({best['tokenizer']}, bijection={best['bijection_rate']:.3f}, "
        f"unk={best['unk_rate']:.3f}, {best['ms_per_mol']:.3f} ms/mol)"
    )
    return {"csv": str(csv_path), "json": str(json_path), "rows": rows, "skipped": skipped}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run all molwarp CPU baseline tokenizers on Track A val split.")
    parser.add_argument("--val-split", type=Path, default=DEFAULT_VAL_SPLIT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--max-molecules", type=int, default=None)
    parser.add_argument("--filter", dest="tokenizer_filter", default=None, help="Regex over tokenizer names.")
    parser.add_argument("--list", action="store_true", help="List discovered tokenizers and exit.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        run(
            val_split=args.val_split,
            out_dir=args.out_dir,
            max_molecules=args.max_molecules,
            tokenizer_filter=args.tokenizer_filter,
            list_only=args.list,
        )
    except Exception as exc:  # noqa: BLE001
        sys.stderr.write(f"[cpu_baselines] ERROR: {exc}\n")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
