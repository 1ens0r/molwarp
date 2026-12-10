"""Deliverable 4 integration gate for the Stage 1-2 molwarp pipeline.

This is the end-to-end verification that the dataset builder, baseline trainer,
Stage 2 failure diagnosis and figure rendering all agree on the on-disk schema
and CLI contract.  It exercises the *real* code paths (offline corpus, no
network) so cross-module regressions -- e.g. the ``qm9_scaffold`` /
``qm9_standard`` dataset-name resolution or the Stage 2 ``--out-dir`` /
``--stage2-dir`` wiring -- fail loudly in CI.

The four gates are:

1. ``download_datasets.py --smoke --offline`` produces zero-leakage splits for
   every dataset (identical canonical SMILES / InChIKey never straddle
   train/val/test; scaffold-based splits never share a Bemis-Murcko scaffold).
2. The C7H10O2 family is exclusively C7H10O2 with 1-to-1 aligned DFT 3D
   coordinates of shape ``(n_heavy_atoms, 3)``.
3. A mini CPU pipeline (canonical + rcm regression + XGBoost + ZINC causal LM)
   feeds ``diagnose_failures.py`` and ``plot_results.py`` end to end, producing
   finite partial-correlation CIs, a non-empty Stage 3 hand-off and figures 5-8.
4. The bash/PowerShell drivers are syntactically valid, share the same env-var
   contract and the Python entry points are pathlib-only (no hardcoded
   Windows-style separators).
"""

from __future__ import annotations

import itertools
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS_DIR = REPO_ROOT / "experiments"
if str(EXPERIMENTS_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS_DIR))


def _usable_bash() -> str:
    """Return a working bash executable, or skip when none is available."""
    candidates: list[str] = []
    if sys.platform == "win32":
        git_bash = Path(r"C:\Program Files\Git\bin\bash.exe")
        if git_bash.exists():
            candidates.append(str(git_bash))
        which = shutil.which("bash")
        if which:
            candidates.append(which)
    else:
        candidates.append(shutil.which("bash") or "bash")

    for candidate in candidates:
        try:
            probe = subprocess.run(
                [candidate, "-c", "exit 0"],
                capture_output=True,
                text=True,
                timeout=10,
            )
        except (OSError, subprocess.SubprocessError):
            continue
        if probe.returncode == 0:
            return candidate
    pytest.skip("no usable bash executable (install Git Bash or bash)")


import download_datasets as dd  # noqa: E402

SPLIT_NAMES = ("train", "val", "test")

#: Datasets whose splits are built by whole Bemis-Murcko scaffold / cluster
#: groups.  The ``qm9:standard`` split is the *intentional* random control split
#: used for standard QM9 comparisons (manifest leakage contract: canonical
#: SMILES + InChIKey), so scaffold sharing there is expected by design.
SCAFFOLD_SPLIT_DATASETS = {"qm9:scaffold", "qm9_c7h10o2:scaffold", "zinc250k:scaffold", "macrocycles:parent"}


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def offline_smoke_data(tmp_path_factory) -> Path:
    data_dir = tmp_path_factory.mktemp("stage1_2_offline_data")
    code = dd.main(["--offline", "--smoke", "--data-dir", str(data_dir)])
    assert code == 0
    return data_dir


def _manifest(data_dir: Path) -> dict:
    return json.loads((data_dir / "processed" / "manifest.json").read_text(encoding="utf-8"))


def _read_split(data_dir: Path, relative: str) -> pd.DataFrame:
    return pd.read_parquet(data_dir / relative)


def _values(frame: pd.DataFrame, field: str) -> set[str]:
    if field not in frame.columns:
        return set()
    return {str(value) for value in frame[field].tolist() if str(value)}


# ---------------------------------------------------------------------------
# Dataset-name resolution (train_baselines --dataset-name contract)
# ---------------------------------------------------------------------------


def test_stage1_dataset_name_resolution(offline_smoke_data: Path) -> None:
    import argparse

    import train_baselines as tb

    def resolve(dataset: str) -> tuple[Path, Path]:
        args = argparse.Namespace(
            dataset_name=dataset,
            data_path=None,
            val_path=None,
            data_dir=offline_smoke_data,
        )
        data_path, val_path, _name = tb._resolve_input_paths(args)
        assert data_path is not None and val_path is not None
        return Path(data_path), Path(val_path)

    qm9 = offline_smoke_data / "processed" / "qm9"
    train, val = resolve("qm9_scaffold")
    assert train == qm9 / "train.parquet"
    assert val == qm9 / "val.parquet"

    train, val = resolve("qm9_standard")
    assert train == qm9 / "train_standard.parquet"
    assert val == qm9 / "val_standard.parquet"

    train, val = resolve("qm9_c7h10o2")
    assert train == offline_smoke_data / "processed" / "qm9_c7h10o2" / "train.parquet"
    assert val == offline_smoke_data / "processed" / "qm9_c7h10o2" / "val.parquet"


# ---------------------------------------------------------------------------
# Gate 1: zero leakage for every dataset
# ---------------------------------------------------------------------------


def test_stage1_offline_splits_have_zero_leakage(offline_smoke_data: Path) -> None:
    data_dir = offline_smoke_data
    manifest = _manifest(data_dir)
    seen: set[str] = set()

    for dataset_name, entry in manifest["datasets"].items():
        for split_name, split in entry.get("splits", {}).items():
            label = f"{dataset_name}:{split_name}"
            seen.add(label)
            frames = {
                key: _read_split(data_dir, relative)
                for key, relative in split["files"].items()
            }
            # Identical molecules must never leak between any two splits.
            fields = {"canonical_smiles", "inchikey"}
            fields.update(split.get("leakage_fields", []))
            # Verify the full Bemis-Murcko scaffold for every scaffold-based
            # split; the random standard split intentionally shares scaffolds.
            if label in SCAFFOLD_SPLIT_DATASETS:
                fields.add("scaffold")
            for field in sorted(fields):
                value_sets = {name: _values(frames[name], field) for name in SPLIT_NAMES}
                for left, right in itertools.combinations(SPLIT_NAMES, 2):
                    overlap = value_sets[left] & value_sets[right]
                    assert not overlap, (
                        f"{label} leaked {field} between {left}/{right}: "
                        f"{sorted(overlap)[:3]}"
                    )

    # Every expected Stage 1 dataset was actually built.
    assert {
        "qm9:scaffold",
        "qm9:standard",
        "qm9_c7h10o2:scaffold",
        "zinc250k:scaffold",
        "macrocycles:parent",
    } <= seen


# ---------------------------------------------------------------------------
# Gate 2: C7H10O2 formula + aligned DFT 3D coordinates
# ---------------------------------------------------------------------------


def test_stage1_c7h10o2_formula_and_coordinate_alignment(offline_smoke_data: Path) -> None:
    data_dir = offline_smoke_data
    frames = {
        "train": _read_split(data_dir, "processed/qm9_c7h10o2/train.parquet"),
        "val": _read_split(data_dir, "processed/qm9_c7h10o2/val.parquet"),
        "test": _read_split(data_dir, "locked_test/qm9_c7h10o2_test_locked.parquet"),
    }
    combined = pd.concat(frames.values(), ignore_index=True)
    assert not combined.empty
    assert (combined["formula"] == "C7H10O2").all()
    for smiles in combined["canonical_smiles"]:
        mol = Chem.MolFromSmiles(smiles)
        assert mol is not None, smiles
        assert rdMolDescriptors.CalcMolFormula(mol) == "C7H10O2"

    coords_path = data_dir / "processed/qm9_c7h10o2/coords_3d.npz"
    assert coords_path.exists()
    with np.load(coords_path) as archive:
        keys = set(archive.files)
        for _, row in combined.iterrows():
            key = str(int(row["mol_id"]))
            assert key in keys, f"missing 3D coords for C7H10O2 molecule {key}"
            coords = archive[key]
            assert coords.shape == (int(row["n_heavy_atoms"]), 3)
            assert np.isfinite(coords).all()


# ---------------------------------------------------------------------------
# Gate 3: end-to-end mini pipeline
# ---------------------------------------------------------------------------


def _train(data_dir: Path, out_dir: Path, extra: list[str]) -> None:
    import train_baselines as tb

    argv = [
        "--device", "cpu",
        "--preset", "tiny",
        "--batch-size", "8",
        "--max-seq-len", "96",
        "--iso-flops", "2e8",
        "--budget-sec", "60",
        "--amp", "none",
        "--seed", "0",
        "--save-predictions",
        # The offline corpus is intentionally synthetic (is_synthetic_targets=True),
        # so this integration gate exercises the trainer without the real-data guard.
        "--allow-synthetic-data",
        "--data-dir", str(data_dir),
        "--output-dir", str(out_dir),
    ] + extra
    assert tb.main(argv) == 0


def test_stage1_2_end_to_end_cpu_pipeline(
    offline_smoke_data: Path, tmp_path: Path
) -> None:
    import diagnose_failures
    import plot_results

    data_dir = offline_smoke_data
    results_dir = tmp_path / "results"
    stage2_dir = tmp_path / "stage2"
    figures_dir = tmp_path / "figures"

    common = ["--dataset-name", "qm9_c7h10o2", "--targets", "gap,mu,r2,u0"]
    _train(
        data_dir,
        results_dir,
        common + [
            "--run-name", "pipe__canonical",
            "--task", "qm9_intensive",
            "--tokenizer", "canonical",
            "--pos-encoding", "rope",
            "--arch", "causal",
        ],
    )
    _train(
        data_dir,
        results_dir,
        common + [
            "--run-name", "pipe__rcm",
            "--task", "qm9_intensive",
            "--tokenizer", "rcm",
            "--pos-encoding", "rope",
            "--arch", "causal",
        ],
    )
    _train(
        data_dir,
        results_dir,
        common + [
            "--run-name", "pipe__xgb",
            "--task", "classical_xgb",
            "--tokenizer", "canonical_smiles",
            "--pos-encoding", "rope",
            "--arch", "causal",
        ],
    )
    _train(
        data_dir,
        results_dir,
        [
            "--run-name", "pipe__zinc_lm",
            "--dataset-name", "zinc250k",
            "--task", "causal_lm",
            "--tokenizer", "canonical",
            "--pos-encoding", "rope",
            "--arch", "causal",
        ],
    )

    diagnose_failures.main(
        [
            "--results-dir", str(results_dir),
            "--out-dir", str(stage2_dir),
            "--n-bootstrap", "20",
            "--n-confs", "1",
            "--max-mols-distortion", "20",
            "--top-k-worst", "3",
        ]
    )

    partial_path = stage2_dir / "partial_correlations.csv"
    stage3_path = stage2_dir / "stage3_autoresearch_input.parquet"
    worst_json = stage2_dir / "worst_failure_cases.json"
    worst_md = stage2_dir / "worst_failure_cases.md"
    for path in (partial_path, stage3_path, worst_json, worst_md):
        assert path.exists() and path.stat().st_size > 0, path

    partial = pd.read_csv(partial_path)
    assert not partial.empty
    assert {"target", "metric", "partial_correlation",
            "partial_correlation_lo", "partial_correlation_hi"}.issubset(partial.columns)
    finite_values = np.isfinite(partial["partial_correlation"].to_numpy(dtype=float))
    assert finite_values.any(), "no finite partial correlations were computed"
    ci_low = partial["partial_correlation_lo"].to_numpy(dtype=float)
    ci_high = partial["partial_correlation_hi"].to_numpy(dtype=float)
    assert (np.isfinite(ci_low) & np.isfinite(ci_high)).any(), "no finite bootstrap CI"

    stage3 = pd.read_parquet(stage3_path)
    assert len(stage3) > 0
    assert {"ring_closure_jump_max", "abs_error", "arch_pos_enc"}.issubset(stage3.columns)

    payload = json.loads(worst_json.read_text(encoding="utf-8"))
    assert payload["n_cases"] >= 1
    assert "# Stage 2 worst failure cases" in worst_md.read_text(encoding="utf-8")

    code = plot_results.main(
        [
            "--results-dir", str(results_dir),
            "--figures-dir", str(figures_dir),
            "--stage2-dir", str(stage2_dir),
            "--dpi", "70",
        ]
    )
    assert code == 0
    for stem in (
        "fig5_error_vs_ring_span_pe",
        "fig6_partial_correlation_heatmap",
        "fig7_qm9_intensive_vs_extensive",
        "fig8_c7h10o2_isomer_breakdown",
    ):
        figure = figures_dir / f"{stem}.png"
        assert figure.exists() and figure.stat().st_size > 0, f"missing {stem}"


# ---------------------------------------------------------------------------
# Gate 4: script hygiene and driver parity
# ---------------------------------------------------------------------------


def _strip_powershell(text: str) -> tuple[str, str | None]:
    """Remove comments/strings; return ``(code, unterminated_quote_state)``."""

    out: list[str] = []
    index = 0
    state: str | None = None
    length = len(text)
    while index < length:
        char = text[index]
        if state is None:
            if char == "#":
                while index < length and text[index] not in "\r\n":
                    index += 1
                continue
            if char in ('"', "'"):
                state = char
                index += 1
                continue
            if char == "`":
                index += 2
                continue
            out.append(char)
            index += 1
        else:
            if char == "`" and state == '"':
                index += 2
                continue
            if char == state:
                if index + 1 < length and text[index + 1] == state:
                    index += 2
                    continue
                state = None
                index += 1
                continue
            index += 1
    return "".join(out), state


def test_stage1_2_scripts_are_valid_and_consistent() -> None:
    sh_path = REPO_ROOT / "scripts" / "run_stage1_2_gpu.sh"
    ps1_path = REPO_ROOT / "scripts" / "run_stage1_2_gpu.ps1"
    sh_text = sh_path.read_text(encoding="utf-8")
    ps1_text = ps1_path.read_text(encoding="utf-8")

    result = subprocess.run(
        [_usable_bash(), "-n", sh_path.as_posix()],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr

    code, state = _strip_powershell(ps1_text)
    assert state is None, f"unterminated quote in {ps1_path.name}"
    for opener, closer in (("{", "}"), ("(", ")"), ("[", "]")):
        assert code.count(opener) == code.count(closer), (
            f"unbalanced {opener}{closer} in {ps1_path.name}"
        )

    for token in (
        "smoke",
        "causal_priority",
        "full_baselines",
        "MOLWARP_MICRO_BATCH",
        "EFFECTIVE_BATCH_SIZE",
        "MAX_SEQ_LEN",
        "ISO_FLOPS",
        "BUDGET_SEC",
        "N_BOOTSTRAP",
        "DATA_DIR",
        "OUT_DIR",
        "FIGURES_DIR",
        "STAGE2_DIR",
        "FORCE",
        "OFFLINE",
        "qm9_c7h10o2",
        "qm9_scaffold",
        "zinc250k",
        "macrocycles",
        "diagnose_failures.py",
        "plot_results.py",
    ):
        assert token in sh_text, f"missing {token!r} in bash driver"
        assert token in ps1_text, f"missing {token!r} in PowerShell driver"

    # Python entry points must be pathlib-based and free of Windows-style
    # hardcoded separators (``\\`` used as a path separator).
    for name in (
        "train_baselines.py",
        "download_datasets.py",
        "diagnose_failures.py",
        "plot_results.py",
        "aggregate_results.py",
    ):
        source = (EXPERIMENTS_DIR / name).read_text(encoding="utf-8")
        assert "from pathlib import Path" in source, f"{name} does not use pathlib"
        compile(source, name, "exec")
        assert not re.search(r"[A-Za-z0-9_.]\\\\[A-Za-z0-9_.]", source), (
            f"{name} contains a hardcoded backslash path separator"
        )
        assert not re.search(r"[A-Za-z]:\\\\", source), (
            f"{name} contains a hardcoded Windows drive path"
        )
