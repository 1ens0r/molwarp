"""Tests for ``experiments/prepare_splits.py`` and ``experiments/plot_results.py``.

Covers the scientific invariants that matter for the split/eval/plot pipeline:

* the bundled curated corpus is rich, valid, deduplicated and covers
  macrocycles + stereo chemistry;
* Bemis--Murcko scaffold and Butina cluster splits have **zero** train/val
  leakage (canonical SMILES, InChIKey, scaffold-level for scaffold splits and
  cluster-level for Butina splits);
* no held-out test split is ever created, and test-looking filenames are refused;
* every figure renders from synthetic result artifacts and plotting degrades
  gracefully when data is missing.

Run with::

    uv run --with rdkit --with numpy --with pandas --with matplotlib \
        --with pytest pytest -q tests/test_splits_and_plots.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS_DIR = REPO_ROOT / "experiments"
if str(EXPERIMENTS_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS_DIR))

import plot_results  # noqa: E402
import aggregate_results  # noqa: E402
import prepare_splits  # noqa: E402

METRIC_KEYS = [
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
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _read_jsonl(path: Path) -> list[dict]:
    records: list[dict] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _read_val_smi(path: Path) -> set[str]:
    smiles: set[str] = set()
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            smiles.add(line.split()[0])
    return smiles


def _canonical(smiles: str) -> str:
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None, f"invalid SMILES: {smiles}"
    return Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)


# ---------------------------------------------------------------------------
# Built-in corpus
# ---------------------------------------------------------------------------


def test_builtin_corpus_is_rich_valid_and_deduplicated() -> None:
    entries = prepare_splits.load_builtin_corpus()
    records, counts = prepare_splits.standardize_and_dedup(entries)

    assert counts["total_input"] >= 250
    assert counts["invalid"] == 0, "curated corpus must contain only valid SMILES"
    assert counts["valid_unique"] >= 250, f"expected ~250 unique molecules, got {counts['valid_unique']}"

    canon = [r["canonical_smiles"] for r in records]
    inchis = [r["inchikey"] for r in records]
    assert len(set(canon)) == len(canon), "canonical SMILES must be unique"
    assert len({i for i in inchis if i}) == len([i for i in inchis if i]), "InChIKeys must be unique"

    assert any(r["is_macrocycle"] for r in records), "corpus must include macrocycles"
    assert any(r["num_rings"] >= 2 for r in records), "corpus must include bridged/spiro polycycles"
    assert any(r.get("is_bridged_spiro") for r in records), "corpus must include bridged/spiro rings"
    stereo = any(("@" in s) or ("/" in s) or ("\\" in s) for s in canon)
    assert stereo, "corpus must include stereochemistry"


# ---------------------------------------------------------------------------
# Split leakage
# ---------------------------------------------------------------------------


def test_scaffold_split_has_zero_leakage(tmp_path: Path) -> None:
    out_dir = tmp_path / "scaffold_splits"
    manifest = prepare_splits.prepare_splits(
        prepare_splits.SplitConfig(out_dir=out_dir, method="scaffold", val_fraction=0.2)
    )

    train = _read_jsonl(out_dir / "track_b_train.jsonl")
    val = _read_jsonl(out_dir / "track_b_val.jsonl")
    assert train and val

    train_canon = {r["canonical_smiles"] for r in train}
    val_canon = {r["canonical_smiles"] for r in val}
    train_ik = {r["inchikey"] for r in train if r["inchikey"]}
    val_ik = {r["inchikey"] for r in val if r["inchikey"]}
    train_scaf = {r["scaffold"] for r in train}
    val_scaf = {r["scaffold"] for r in val}

    assert train_canon.isdisjoint(val_canon), "canonical SMILES leaked across train/val"
    assert train_ik.isdisjoint(val_ik), "InChIKey leaked across train/val"
    assert train_scaf.isdisjoint(val_scaf), "Bemis-Murcko scaffold leaked across train/val"

    assert manifest["overlap"] == {
        "canonical_smiles": 0,
        "inchikey": 0,
        "scaffold": 0,
        "group": 0,
    }

    # The Track A validation split must explicitly contain hard cases.
    val_strata = manifest["strata"]["val"]
    assert val_strata["macrocycle"] >= 1, "validation split must include macrocycles"
    assert val_strata["bridged_spiro"] >= 1, "validation split must include bridged/spiro rings"
    assert val_strata["stereo"] >= 1, "validation split must include stereochemistry"

    # Track A validation SMILES == Track B validation canonical SMILES.
    assert _read_val_smi(out_dir / "track_a_val.smi") == val_canon

    # All emitted smiles are canonical isomeric.
    for smi in val_canon:
        assert _canonical(smi) == smi

    # Zero test-split access: no produced file may look like a test split.
    assert not any("test" in p.name.lower() for p in out_dir.iterdir())

    # The two JSONL splits partition the unique corpus exactly.
    union = train_canon | val_canon
    assert len(union) == len(train_canon) + len(val_canon)
    assert len(union) == manifest["counts"]["valid_unique"]


def test_butina_split_has_zero_cluster_leakage(tmp_path: Path) -> None:
    out_dir = tmp_path / "butina_splits"
    manifest = prepare_splits.prepare_splits(
        prepare_splits.SplitConfig(
            out_dir=out_dir, method="butina", val_fraction=0.2, butina_cutoff=0.4
        )
    )

    train = _read_jsonl(out_dir / "track_b_train.jsonl")
    val = _read_jsonl(out_dir / "track_b_val.jsonl")
    assert train and val

    assert {r["canonical_smiles"] for r in train}.isdisjoint(
        {r["canonical_smiles"] for r in val}
    )
    assert {r["inchikey"] for r in train}.isdisjoint({r["inchikey"] for r in val})
    assert {r["group"] for r in train}.isdisjoint({r["group"] for r in val}), (
        "Butina cluster leaked across train/val"
    )
    assert manifest["overlap"]["canonical_smiles"] == 0
    assert manifest["overlap"]["inchikey"] == 0
    assert manifest["overlap"]["group"] == 0
    assert not any("test" in p.name.lower() for p in out_dir.iterdir())


# ---------------------------------------------------------------------------
# Deduplication + custom inputs
# ---------------------------------------------------------------------------


def test_custom_input_dedup_and_invalid_handling(tmp_path: Path) -> None:
    custom = tmp_path / "custom.smi"
    custom.write_text(
        "# comment line\n"
        "c1ccccc1\n"          # benzene
        "C1=CC=CC=C1\n"       # benzene (kekule duplicate)
        "CC(=O)O\n"           # acetic acid
        "O=C(O)C\n"           # acetic acid (duplicate)
        "not_a_smiles\n",     # invalid
        encoding="utf-8",
    )

    out_dir = tmp_path / "custom_splits"
    manifest = prepare_splits.prepare_splits(
        prepare_splits.SplitConfig(
            out_dir=out_dir,
            inputs_smi=[custom],
            use_builtin=False,
            method="scaffold",
            val_fraction=0.5,
        )
    )

    counts = manifest["counts"]
    assert counts["total_input"] == 5
    assert counts["invalid"] == 1
    assert counts["duplicate"] == 2
    assert counts["valid_unique"] == 2
    assert counts["train"] == 1 and counts["val"] == 1
    assert manifest["overlap"]["canonical_smiles"] == 0
    assert manifest["overlap"]["inchikey"] == 0


def test_test_split_filenames_are_refused(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError):
        prepare_splits.assert_not_test_filename(Path("track_b_test.jsonl"))
    with pytest.raises(RuntimeError):
        prepare_splits.assert_not_test_filename(Path("test_split.smi"))
    # A normal validation file must be allowed.
    prepare_splits.assert_not_test_filename(Path("track_a_val.smi"))


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------


def _write_synthetic_results(results_dir: Path) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for i, name in enumerate(["CanonicalSMILES", "RCM", "SELFIES"]):
        row = {
            "tokenizer": name,
            "tokenizer_type": "fixed" if name != "SELFIES" else "external",
            "num_molecules": 50,
            "num_ok": 50,
            "bijection_rate": 1.0,
            "smiles_roundtrip_rate": 1.0,
            "unk_rate": 0.0,
            "ms_per_mol": 0.5 + i,
        }
        for j, key in enumerate(METRIC_KEYS):
            row[key] = 0.1 + 0.03 * i + 0.01 * j
        row["val_metric"] = 0.12 + 0.04 * i
        rows.append(row)
    pd.DataFrame(rows).to_csv(results_dir / "cpu_distortion_baselines.csv", index=False)

    # Per-molecule dump driving fig4 (bridge/macro/bridged ring sizes).
    per_mol = []
    for name in ["CanonicalSMILES", "RCM"]:
        for ring_size in [6, 8, 12, 15, 18]:
            per_mol.append(
                {
                    "tokenizer": name,
                    "canonical_smiles": f"C{ring_size}",
                    "num_heavy_atoms": ring_size,
                    "num_rings": 1,
                    "max_ring_size": ring_size,
                    "is_macrocycle": ring_size >= 12,
                    "ring_closure_stretch": 0.3 + 0.02 * ring_size + (0.05 if name == "RCM" else 0.0),
                    "norm_edge_span": 0.2,
                    "norm_bandwidth": 0.25,
                    "boltzmann_3d_distortion": 0.1,
                    "bijection": True,
                }
            )
    pd.DataFrame(per_mol).to_csv(
        results_dir / "cpu_distortion_baselines_per_molecule.csv", index=False
    )

    # Causal isolation at multiple FLOP budgets -> line plot branch.
    causal = []
    for variant in ["Canonical DFS", "MinLA", "Adversarial"]:
        for k, flops in enumerate([1e17, 4e17, 1.6e18]):
            causal.append(
                {
                    "variant": variant,
                    "val_metric": 0.5 - 0.1 * k + (0.05 if variant == "Adversarial" else 0.0),
                    "total_flops": flops,
                }
            )
    pd.DataFrame(causal).to_csv(results_dir / "causal_isolation.csv", index=False)

    # Mechanistic PE x mask heatmap.
    heatmap = {
        "rows": ["RoPE + causal", "ALiBi + causal", "NoPE + causal", "RoPE + bidirectional"],
        "columns": ["d=1", "d=2", "d=3", "d=4", "d>=5"],
        "values": np.linspace(0.1, 0.9, 20).reshape(4, 5).tolist(),
        "xlabel": "Graph-distance bin",
        "ylabel": "Positional encoding / mask",
    }
    (results_dir / "mechanistic_pe_mask.json").write_text(json.dumps(heatmap), encoding="utf-8")


def test_plots_render_from_synthetic_results(tmp_path: Path) -> None:
    results_dir = tmp_path / "results"
    figures_dir = tmp_path / "figures"
    _write_synthetic_results(results_dir)

    generated = plot_results.generate_all_plots(results_dir, figures_dir, dpi=80)

    expected = {
        "fig1_distortion_vs_tokenizer",
        "fig2_causal_isolation_isoflops",
        "fig3_mechanistic_pe_mask_heatmap",
        "fig4_macrocycle_ring_span",
    }
    assert set(generated) == expected
    for path_str in generated.values():
        path = Path(path_str)
        assert path.exists()
        assert path.stat().st_size > 0
        assert path.suffix == ".png"


def test_plots_generate_only_available_figures(tmp_path: Path) -> None:
    results_dir = tmp_path / "results"
    figures_dir = tmp_path / "figures"
    results_dir.mkdir(parents=True)
    # Only the fig1 table is present.
    pd.DataFrame(
        [
            {
                "tokenizer": "CanonicalSMILES",
                "val_metric": 0.4,
                **{key: 0.2 for key in METRIC_KEYS},
            }
        ]
    ).to_csv(results_dir / "cpu_distortion_baselines.csv", index=False)

    generated = plot_results.generate_all_plots(results_dir, figures_dir, dpi=80)
    assert set(generated) == {"fig1_distortion_vs_tokenizer"}


def _write_run_json(results_dir: Path, name: str, **overrides) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "task": "causal_lm",
        "tokenizer": "canonical",
        "pos_encoding": "rope",
        "arch": "causal",
        "preset": "10m",
        "freeze_encoder": False,
    }
    config.update(overrides.pop("config", {}))
    payload = {
        "task": config["task"],
        "val_metric": 3.0,
        "val_bp_atom": 3.0,
        "total_flops": 5e12,
        "tokens_processed": 4e5,
        "param_count": 1e7,
        "num_steps": 200.0,
        "mean_seq_len": 20.0,
        "peak_vram_mb": 430.0,
        "stop_reason": "iso_flops",
        "device": "cuda",
        "data_is_synthetic": False,
        "config": config,
    }
    payload.update(overrides)
    (results_dir / f"{name}.json").write_text(json.dumps(payload), encoding="utf-8")


def test_aggregate_results_builds_figure_inputs(tmp_path: Path) -> None:
    """Phase 1 ordering controls only, so fig2 is never fed a mixed matrix."""
    results_dir = tmp_path / "results"
    _write_run_json(results_dir, "causal_lm__canonical__rope__causal__10m", val_metric=3.5)
    _write_run_json(
        results_dir,
        "causal_lm__rcm__rope__causal__10m",
        val_metric=4.0,
        config={"tokenizer": "rcm"},
    )
    # Must be excluded from the ordering-control table: different mask / PE.
    _write_run_json(
        results_dir,
        "causal_lm__canonical__rope__mlm__10m",
        val_metric=0.7,
        config={"arch": "mlm"},
    )
    _write_run_json(
        results_dir,
        "causal_lm__canonical__alibi__causal__10m",
        val_metric=3.3,
        config={"pos_encoding": "alibi"},
    )
    # Must be excluded: frozen random-encoder control.
    _write_run_json(
        results_dir,
        "causal_lm__canonical__rope__causal__10m__frozen",
        val_metric=5.0,
        config={"freeze_encoder": True},
    )
    # Non-run artifacts must be ignored rather than parsed as runs.
    (results_dir / "cpu_distortion_baselines.json").write_text("{}", encoding="utf-8")

    written = aggregate_results.aggregate(results_dir)

    assert set(written) == {"suite_summary", "causal_isolation", "pe_mask_ablation"}

    ordering = pd.read_csv(written["causal_isolation"])
    assert list(ordering["variant"]) == ["rcm", "canonical"] or list(ordering["variant"]) == [
        "canonical",
        "rcm",
    ]
    assert set(ordering["variant"]) == {"canonical", "rcm"}
    assert (ordering["arch"] == "causal").all()
    assert (ordering["pos_encoding"] == "rope").all()
    assert (ordering["stop_reason"] == "iso_flops").all()

    summary = pd.read_csv(written["suite_summary"])
    assert len(summary) == 5

    # The aggregated table must actually drive fig2.
    figures_dir = tmp_path / "figures"
    out = plot_results.plot_fig2(results_dir, figures_dir, dpi=80)
    assert out is not None and Path(out).exists() and Path(out).stat().st_size > 0


def test_aggregate_results_multi_dataset_no_variant_collision(
    tmp_path: Path,
) -> None:
    """Dataset-qualified variants must never merge unrelated FLOPs curves."""
    results_dir = tmp_path / "results"
    for dataset, base in (("qm9_c7h10o2", 3.0), ("zinc250k", 4.0)):
        for tokenizer in ("canonical", "rcm"):
            _write_run_json(
                results_dir,
                f"causal_lm__{dataset}__{tokenizer}__rope__causal__10m",
                val_metric=base + (0.5 if tokenizer == "rcm" else 0.0),
                config={"tokenizer": tokenizer, "dataset_name": dataset},
            )
    # A legacy blank-dataset run must be dropped from the figure inputs but
    # retained in suite_summary for provenance.
    _write_run_json(
        results_dir,
        "causal_lm__canonical__rope__causal__10m",
        val_metric=9.0,
    )

    written = aggregate_results.aggregate(results_dir)

    assert set(written) == {"suite_summary", "causal_isolation", "pe_mask_ablation"}

    ordering = pd.read_csv(written["causal_isolation"])
    assert not ordering["dataset_name"].isna().any(), "legacy run leaked into fig2"
    assert set(ordering["variant"]) == {
        "qm9_c7h10o2:canonical",
        "qm9_c7h10o2:rcm",
        "zinc250k:canonical",
        "zinc250k:rcm",
    }
    assert ordering["variant"].is_unique

    ablation = pd.read_csv(written["pe_mask_ablation"])
    assert not ablation["dataset_name"].isna().any()
    assert ablation["variant"].is_unique
    assert ablation["variant"].str.contains("qm9_c7h10o2|zinc250k").all()

    summary = pd.read_csv(written["suite_summary"])
    assert len(summary) == 5, "legacy run must stay in suite_summary"

    figures_dir = tmp_path / "figures"
    out = plot_results.plot_fig2(results_dir, figures_dir, dpi=60)
    assert out is not None and Path(out).exists() and Path(out).stat().st_size > 0


def test_plots_gracefully_skip_empty_results(tmp_path: Path) -> None:
    results_dir = tmp_path / "empty_results"
    figures_dir = tmp_path / "empty_figures"
    results_dir.mkdir(parents=True)

    generated = plot_results.generate_all_plots(results_dir, figures_dir, dpi=80)
    assert generated == {}
