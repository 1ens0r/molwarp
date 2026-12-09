"""Tests for the immutable Stage 3 metric autoresearch harness.

Covers the AST zero-ML gate, the parameter budget, the mathematical axiom
suite, scaffold-CV fold isolation, leave-one-tokenizer-out CV, and an
end-to-end evaluation on a tiny synthetic parquet fixture.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
AUTORESEARCH_DIR = REPO_ROOT / "autoresearch"
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(AUTORESEARCH_DIR) not in sys.path:
    sys.path.insert(0, str(AUTORESEARCH_DIR))

import eval_stage3_metric as ev  # noqa: E402


def _load_candidate():
    return ev._load_candidate(AUTORESEARCH_DIR / "candidate_metric.py")


# ---------------------------------------------------------------------------
# Gates
# ---------------------------------------------------------------------------


def test_ast_zero_ml_gate_catches_black_boxes_and_readers():
    forbidden = [
        "import sklearn\n",
        "import torch\n",
        "from xgboost import XGBRegressor\n",
        "import pickle\n",
        "import pandas as pd\n",
        "open('secret.txt')\n",
        "from pathlib import Path\nPath('secret.txt')\n",
        "import scipy.optimize as opt\n",
        "import urllib.request\n",
        "import requests\n",
    ]
    for source in forbidden:
        assert ev.ast_lint_candidate(source), source

    clean = (
        "import numpy as np\n"
        "PARAMS = {'rho': 4.0}\n"
        "def compute_w(graph_data):\n"
        "    return 0.0\n"
    )
    assert ev.ast_lint_candidate(clean) == []

    actual = (AUTORESEARCH_DIR / "candidate_metric.py").read_text(encoding="utf-8")
    assert ev.ast_lint_candidate(actual) == []


def test_parameter_budget_gate():
    assert ev.check_params({"rho": 4.0, "beta": 0.5, "lam": 2.0}) == []
    assert ev.check_params({"a": 1.0, "b": 2.0, "c": 3.0, "d": 4.0, "e": 5.0})
    assert ev.check_params(["not", "a", "dict"])
    assert ev.check_params({"rho": float("nan"), "beta": 0.5, "lam": 2.0})
    assert ev.check_params({"rho": True, "beta": 0.5, "lam": 2.0})

    candidate = _load_candidate()
    assert isinstance(candidate.PARAMS, dict)
    assert len(candidate.PARAMS) <= 4
    assert ev.check_params(candidate.PARAMS) == []


# ---------------------------------------------------------------------------
# Axioms
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def synthetic_graphs() -> dict[str, dict]:
    return ev._synthetic_graphs(n_confs=1, seed=42)


def test_axiom_suite_passes_for_starter(synthetic_graphs):
    candidate = _load_candidate()
    values = [float(candidate.compute_w(graph)) for graph in synthetic_graphs.values()]
    ok, details = ev.run_axiom_checks(
        candidate, synthetic_graphs, values, n_confs=1, seed=42
    )
    assert ok, details["failures"]
    assert details["permutation_checked"] == 5
    assert details["stretch_cases"] == 2
    assert details["ms_per_mol"] < 1.0


def test_axiom_suite_rejects_unbounded_metric(synthetic_graphs):
    class BadCandidate:
        @staticmethod
        def compute_w(graph_data):
            return 2.0

    values = [2.0 for _ in synthetic_graphs]
    ok, details = ev.run_axiom_checks(
        BadCandidate, synthetic_graphs, values, n_confs=1, seed=42
    )
    assert not ok
    assert any("boundedness" in message or "outside" in message for message in details["failures"])


def test_nonneg_bounded_and_zero_on_single_atom(synthetic_graphs):
    candidate = _load_candidate()
    for smiles, graph in synthetic_graphs.items():
        value = float(candidate.compute_w(graph))
        assert np.isfinite(value), smiles
        assert -1e-12 <= value <= 1.0 + 1e-9, (smiles, value)
    assert abs(float(candidate.compute_w(synthetic_graphs["C"]))) < 1e-12
    assert abs(float(candidate.compute_w(synthetic_graphs["C.C"]))) < 1e-12


def test_permutation_invariance(synthetic_graphs):
    candidate = _load_candidate()
    rng = np.random.default_rng(7)
    for smiles in ("CCC", "C1CCCCC1", "C1C2CC3CC1CC(C2)C3", "C1CCCCCCCCCCCCCCC1", "CC(C)CC(C)C"):
        graph = synthetic_graphs[smiles]
        base = float(candidate.compute_w(graph))
        permuted = ev._permute_graph_data(graph, rng.permutation(graph["n_atoms"]))
        assert abs(float(candidate.compute_w(permuted)) - base) < 1e-10, smiles


def test_edge_stretch_monotonicity(synthetic_graphs):
    candidate = _load_candidate()
    strict_increase = False
    for smiles in ("C1CCCCC1", "CC(C)C"):
        graph = synthetic_graphs[smiles]
        base = float(candidate.compute_w(graph))
        stretched, edge = ev._stretch_edge(graph, delta=4)
        assert edge is not None
        value = float(candidate.compute_w(stretched))
        assert value >= base - 1e-12, (smiles, value, base)
        if value > base + 1e-12:
            strict_increase = True
    assert strict_increase


# ---------------------------------------------------------------------------
# Cross-validation structure
# ---------------------------------------------------------------------------


def test_scaffold_folds_are_disjoint_and_five_way():
    scaffolds = [f"scaf-{idx}" for idx in range(20)] + ["scaf-0", "scaf-1"]
    fold_map = ev.assign_scaffold_folds(scaffolds)
    assert len(set(fold_map.values())) == 5
    for scaffold, fold in fold_map.items():
        assert 0 <= fold < 5
    assert len(fold_map) == len(set(scaffolds))

    scaffold_array = np.array(scaffolds)
    folds = np.array([fold_map[scaffold] for scaffold in scaffolds])
    X = np.ones((len(scaffolds), 2))
    for train, valid, _, _ in ev._make_scaffold_projectors(X, folds):
        assert set(scaffold_array[train]).isdisjoint(set(scaffold_array[valid]))


def test_loto_projectors_hold_out_exactly_one_tokenizer():
    X = np.ones((12, 2))
    tokenizers = np.array(["canonical"] * 3 + ["rcm"] * 3 + ["randomized"] * 3 + ["adversarial"] * 3)
    projectors = ev._make_loto_projectors(X, tokenizers)
    assert len(projectors) == 4
    held_out = set()
    for train, valid, _, _ in projectors:
        present = set(tokenizers[valid])
        assert len(present) == 1
        held_out |= present
        for tokenizer in tokenizers[train]:
            assert tokenizer not in present
    assert held_out == set(tokenizers)


def test_assert_not_test_path_fails_closed():
    ev._assert_not_test_path(REPO_ROOT / "experiments" / "results" / "stage2" / "stage3_autoresearch_input.parquet")
    with pytest.raises(RuntimeError):
        ev._assert_not_test_path(Path("data/locked_test/secret.parquet"))
    with pytest.raises(RuntimeError):
        ev._assert_not_test_path(Path("some/test/split.parquet"))


# ---------------------------------------------------------------------------
# End-to-end on a tiny synthetic parquet
# ---------------------------------------------------------------------------


def _write_fixture(path: Path) -> None:
    from molwarp.baselines import get_tokenizer
    from rdkit import Chem

    rng = np.random.default_rng(0)
    c7 = [
        "CCO", "CC(=O)O", "CCC", "CCCC", "C1CCCCC1", "c1ccccc1",
        "CC(C)C", "CCN", "CCCl", "CCOC", "CC#N", "CC(=O)N",
    ]
    scaffold = [
        "C1CC2CCC1CC2", "C1CCC2CCCCC2C1", "c1ccc2ccccc2c1", "C1CCCCCCCCC1",
        "CC(C)CC(C)C", "C1COCCO1", "C1CC1", "c1ccncc1",
        "C1=CC2=CC=CC=C2C=C1", "CC(F)(F)F", "O=S(=O)(N)C", "C1CCCCCCCCCCCCCCC1",
    ]
    tokenizers = ["canonical", "rcm", "randomized", "adversarial"]
    architectures = [("rope", "causal"), ("rope", "mlm"), ("nope", "causal"), ("nope", "mlm")]
    targets = ["gap", "mu", "r2", "u0"]

    rows = []
    for dataset, smiles_list in (("qm9_c7h10o2", c7), ("qm9_scaffold", scaffold)):
        for mol_index, smiles in enumerate(smiles_list):
            mol = Chem.MolFromSmiles(smiles)
            n_heavy = int(mol.GetNumAtoms())
            for tokenizer in tokenizers:
                seq_len = len(get_tokenizer(tokenizer).encode(smiles))
                fertility = seq_len / max(n_heavy, 1)
                base = 0.1 + 0.05 * mol_index + (0.2 if tokenizer in {"rcm", "adversarial"} else 0.0)
                for pos_enc, mode in architectures:
                    for target_index, target in enumerate(targets):
                        error = (
                            base
                            + 0.05 * target_index
                            + (0.03 if pos_enc == "nope" else 0.0)
                            + (0.02 if mode == "mlm" else 0.0)
                            + float(rng.normal(0.0, 0.01))
                        )
                        rows.append(
                            {
                                "mol_id": f"{dataset}:{mol_index}",
                                "canonical_smiles": smiles,
                                "dataset": dataset,
                                "split": "val",
                                "seed": 0,
                                "tokenizer": tokenizer,
                                "traversal": tokenizer,
                                "arch_pos_enc": pos_enc,
                                "arch_mode": mode,
                                "target_name": target,
                                "seq_len": seq_len,
                                "n_heavy_atoms": n_heavy,
                                "fertility": fertility,
                                "abs_error": abs(error),
                                "abs_error_z": error,
                                "excess_transformer_error": abs(error) * 0.5 if dataset == "qm9_c7h10o2" else np.nan,
                                "excess_transformer_error_z": error * 0.5 if dataset == "qm9_c7h10o2" else np.nan,
                                "norm_edge_span": float(rng.random()),
                                "norm_bandwidth": float(rng.random()),
                                "ring_closure_stretch": float(rng.random()),
                                "ring_closure_jump_mean": float(rng.random() * 10.0),
                                "ring_closure_jump_max": float(rng.random() * 20.0),
                                "spearman_2d": float(rng.uniform(-1.0, 1.0)),
                                "boltzmann_3d_distortion": float(rng.random()),
                            }
                        )
    pd.DataFrame(rows).to_parquet(path, index=False)


def test_end_to_end_tiny_fixture(tmp_path, capsys):
    fixture = tmp_path / "stage3_autoresearch_input.parquet"
    cache = tmp_path / "cache.pkl"
    baseline = tmp_path / "baseline.json"
    json_out = tmp_path / "report.json"
    tsv = tmp_path / "results.tsv"
    _write_fixture(fixture)

    code = ev.main(
        [
            "--input-parquet", str(fixture),
            "--cache-path", str(cache),
            "--baseline-path", str(baseline),
            "--n-bootstrap", "5",
            "--n-confs", "1",
            "--jobs", "1",
            "--init-baseline",
            "--json-out", str(json_out),
            "--results-tsv", str(tsv),
        ]
    )
    captured = capsys.readouterr()
    out = captured.out

    assert code == 0, captured.err
    assert cache.exists()
    assert baseline.exists()
    assert json_out.exists()
    assert tsv.exists()

    for line in (
        "val_metric:",
        "baseline_metric:",
        "delta_pct:",
        "invariants_pass: true",
        "flops_or_ms_per_mol:",
        "scaffold_cv_abs_rho:",
        "scaffold_cv_exc_rho:",
        "loto_cv_abs_rho:",
        "loto_cv_exc_rho:",
        "within_mol_abs_rho:",
        "within_mol_exc_rho:",
        "param_count: 3",
        "beats_legacy_composite:",
        "runtime_sec:",
    ):
        assert line in out, line

    report = json.loads(json_out.read_text(encoding="utf-8"))
    assert report["invariants_pass"] is True
    assert report["param_count"] <= 4
    assert report["ast_errors"] == []
    assert report["param_errors"] == []
    assert np.isfinite(report["val_metric"])
    assert "legacy_table" in report and "legacy_composite" in report["legacy_table"]
    assert "candidate" in report["legacy_table"]
    assert "breakdown" in report and report["breakdown"]
