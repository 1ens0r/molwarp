"""Hardening tests for the immutable autoresearch evaluators.

Covers the Track A anti-degeneracy gate, Track B candidate self-report
independent verification / locked-test linting, and the Stage 3 AST /
cache / ``--require-beats-all`` contract.
"""

from __future__ import annotations

import importlib
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
AUTORESEARCH_DIR = REPO_ROOT / "autoresearch"
for _path in (REPO_ROOT / "src", AUTORESEARCH_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import eval_stage3_metric as evs3  # noqa: E402
import eval_track_a as eva  # noqa: E402
import eval_track_b as evb  # noqa: E402


# ---------------------------------------------------------------------------
# Track A: anti-degeneracy gate + diagnostics
# ---------------------------------------------------------------------------


def test_track_a_token_heavy_atom_counter():
    assert eva._token_heavy_atom_count("C") == 1
    assert eva._token_heavy_atom_count("[C@@H]") == 1
    assert eva._token_heavy_atom_count("[2H]") == 0
    assert eva._token_heavy_atom_count("CC") == 2
    assert eva._token_heavy_atom_count("C(=O)") == 2
    assert eva._token_heavy_atom_count("Cl") == 1
    assert eva._token_heavy_atom_count("c1ccccc1") == 6
    assert eva._token_heavy_atom_count("-") == 0
    assert eva._token_heavy_atom_count("1") == 0


def test_track_a_anti_degeneracy_flags_whole_molecule_token():
    violations, max_seen = eva._anti_degeneracy_violations(
        [["[UNK]", "CC", "CCOCCCCOCC"]], vocab_size=64
    )
    assert violations
    assert max_seen > eva.MAX_HEAVY_ATOMS_PER_TOKEN


def test_track_a_anti_degeneracy_flags_oversized_vocab():
    violations, _ = eva._anti_degeneracy_violations(
        [["CC"]], vocab_size=eva.MAX_VOCAB_SIZE + 1
    )
    assert any("vocab" in violation for violation in violations)


def test_track_a_anti_degeneracy_ignores_special_and_accepts_two_atoms():
    violations, max_seen = eva._anti_degeneracy_violations(
        [["[UNK]", "[PAD]", "<s>", "CC"]], vocab_size=8
    )
    assert violations == []
    assert max_seen == 2


def test_track_a_defaults_and_env_overrides(monkeypatch):
    monkeypatch.delenv("MOLWARP_MAX_ATOMS_PER_TOKEN", raising=False)
    monkeypatch.delenv("MOLWARP_MAX_VOCAB_SIZE", raising=False)
    module = importlib.reload(eva)
    try:
        assert module.MAX_HEAVY_ATOMS_PER_TOKEN == 2
        assert module.MAX_VOCAB_SIZE == 512
    finally:
        monkeypatch.delenv("MOLWARP_MAX_ATOMS_PER_TOKEN", raising=False)
        monkeypatch.delenv("MOLWARP_MAX_VOCAB_SIZE", raising=False)
        importlib.reload(eva)

    monkeypatch.setenv("MOLWARP_MAX_ATOMS_PER_TOKEN", "3")
    monkeypatch.setenv("MOLWARP_MAX_VOCAB_SIZE", "256")
    module = importlib.reload(eva)
    try:
        assert module.MAX_HEAVY_ATOMS_PER_TOKEN == 3
        assert module.MAX_VOCAB_SIZE == 256
    finally:
        monkeypatch.delenv("MOLWARP_MAX_ATOMS_PER_TOKEN", raising=False)
        monkeypatch.delenv("MOLWARP_MAX_VOCAB_SIZE", raising=False)
        importlib.reload(eva)


def test_track_a_shared_conformer_cache_env_only(monkeypatch, tmp_path):
    monkeypatch.delenv("MOLWARP_SHARED_CONFORMER_CACHE", raising=False)
    module = importlib.reload(eva)
    try:
        assert module.FALLBACK_CONFORMER_CACHE_PATH is None
    finally:
        monkeypatch.delenv("MOLWARP_SHARED_CONFORMER_CACHE", raising=False)
        importlib.reload(eva)

    shared = tmp_path / "shared_track_a_cache.pkl"
    monkeypatch.setenv("MOLWARP_SHARED_CONFORMER_CACHE", str(shared))
    module = importlib.reload(eva)
    try:
        assert module.FALLBACK_CONFORMER_CACHE_PATH == shared
    finally:
        monkeypatch.delenv("MOLWARP_SHARED_CONFORMER_CACHE", raising=False)
        importlib.reload(eva)


class _WholeMoleculeTokenizer:
    """Lossless but degenerate tokenizer that emits each molecule as one token."""

    unk_token = "[UNK]"

    def __init__(self) -> None:
        self._specials = ["[UNK]", "[PAD]", "[CLS]", "[SEP]"]
        self._vocab = {token: idx for idx, token in enumerate(self._specials)}

    @property
    def vocab_size(self) -> int:
        return len(self._vocab)

    def encode(self, mol_or_smiles):
        from rdkit import Chem

        mol = Chem.MolFromSmiles(mol_or_smiles) if isinstance(mol_or_smiles, str) else mol_or_smiles
        return [Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)]

    def tokenize(self, smiles):
        return self.encode(smiles)

    def decode(self, tokens):
        return "".join(tokens)

    def convert_tokens_to_ids(self, tokens):
        ids = []
        for token in tokens:
            if token not in self._vocab:
                self._vocab[token] = len(self._vocab)
            ids.append(self._vocab[token])
        return ids

    def convert_ids_to_tokens(self, ids):
        inverse = {value: key for key, value in self._vocab.items()}
        return [inverse.get(int(idx), self.unk_token) for idx in ids]


def test_track_a_evaluator_fails_closed_on_degenerate_tokenizer(monkeypatch):
    measure_mod = importlib.import_module("molwarp.measure")
    monkeypatch.setattr(eva, "MAX_MS_PER_MOL", 1000.0)
    val_metric, ok, _ms, aggregates, diagnostics = eva._evaluate_tokenizer(
        _WholeMoleculeTokenizer(), ["CCC"], measure_mod, conformer_cache={}
    )
    assert ok is False
    assert math.isfinite(val_metric)
    assert aggregates
    assert diagnostics["max_heavy_atoms_per_token"] >= 3.0
    assert 0.0 <= diagnostics["conformer_3d_valid_rate"] <= 1.0


def test_track_a_emit_metrics_prints_diagnostics(capsys):
    eva._emit_metrics(
        0.25,
        0.5,
        True,
        0.5,
        1.0,
        aggregates={"legacy_composite": 0.1},
        diagnostics={
            "max_heavy_atoms_per_token": 2.0,
            "conformer_3d_valid_rate": 0.75,
        },
    )
    out = capsys.readouterr().out
    assert "max_heavy_atoms_per_token: 2.000000" in out
    assert "conformer_3d_valid_rate: 0.750000" in out
    assert "val_metric: 0.250000" in out
    assert "legacy_composite: 0.100000" in out


# ---------------------------------------------------------------------------
# Track B: locked-test lint + independent metric verification
# ---------------------------------------------------------------------------


def test_lint_train_candidate_accepts_repo_candidate():
    assert evb._lint_train_candidate(evb.TRAIN_CANDIDATE) == []


def test_lint_train_candidate_rejects_locked_test(tmp_path):
    script = tmp_path / "candidate_locked.py"
    script.write_text('path = "autoresearch/splits/locked_test.jsonl"\n', encoding="utf-8")
    assert evb._lint_train_candidate(script)


def test_lint_train_candidate_rejects_test_split_path(tmp_path):
    script = tmp_path / "candidate_split.py"
    script.write_text('path = "autoresearch/splits/test/val.jsonl"\n', encoding="utf-8")
    assert evb._lint_train_candidate(script)


def test_lint_train_candidate_rejects_test_split_identifier(tmp_path):
    script = tmp_path / "candidate_ident.py"
    script.write_text("test_split = load_split()\n", encoding="utf-8")
    assert evb._lint_train_candidate(script)


def test_lint_train_candidate_accepts_clean_script(tmp_path):
    script = tmp_path / "candidate_clean.py"
    script.write_text(
        "import json\n"
        "def run(val_path):\n"
        "    return {'val_metric': 0.1}\n",
        encoding="utf-8",
    )
    assert evb._lint_train_candidate(script) == []


def test_count_split_rows(tmp_path):
    split = tmp_path / "val.jsonl"
    split.write_text('{"smiles": "C"}\n\n{"smiles": "CC"}\n', encoding="utf-8")
    assert evb._count_split_rows(split) == 2
    assert evb._count_split_rows(tmp_path / "missing.jsonl") == 0


def _payload(**overrides):
    data = {
        "val_metric": 0.5,
        "total_flops": 1.0e6,
        "tokens_processed": 1000,
        "param_count": 1000,
        "peak_vram_mb": 100.0,
        "val_rows": 10,
        "elapsed_sec": 1.0,
    }
    data.update(overrides)
    return data


def test_validate_metrics_payload_accepts_consistent_report():
    _, _, _, errors = evb._validate_metrics_payload(
        _payload(), runtime_sec=2.0, val_rows=10
    )
    assert errors == []


def test_validate_metrics_payload_rejects_fabricated_flops():
    _, _, _, errors = evb._validate_metrics_payload(
        _payload(total_flops=1.0), runtime_sec=2.0, val_rows=10
    )
    assert any("total_flops below" in error for error in errors)


def test_validate_metrics_payload_rejects_bad_val_metric():
    for bad in (float("nan"), float("inf"), -0.5):
        _, _, _, errors = evb._validate_metrics_payload(
            _payload(val_metric=bad), runtime_sec=2.0, val_rows=10
        )
        assert any("val_metric" in error for error in errors)


def test_validate_metrics_payload_rejects_val_rows_mismatch():
    _, _, _, errors = evb._validate_metrics_payload(
        _payload(val_rows=9), runtime_sec=2.0, val_rows=10
    )
    assert any("val_rows mismatch" in error for error in errors)


def test_validate_metrics_payload_rejects_impossible_elapsed_sec():
    for bad in (0.0, -1.0, 100.0):
        _, _, _, errors = evb._validate_metrics_payload(
            _payload(elapsed_sec=bad), runtime_sec=2.0, val_rows=10
        )
        assert any("elapsed_sec" in error for error in errors)


def test_validate_metrics_payload_rejects_oversized_vram():
    _, _, _, errors = evb._validate_metrics_payload(
        _payload(peak_vram_mb=evb.MAX_VRAM_MB + 1.0), runtime_sec=2.0, val_rows=10
    )
    assert any("VRAM" in error for error in errors)


def test_invariants_fail_closed_without_directory(monkeypatch, tmp_path):
    monkeypatch.setattr(evb, "INVARIANTS_DIR", tmp_path / "missing_invariants")
    assert evb._run_invariants_pytest() is False


def _write_candidate_script(path: Path, total_flops: float, val_rows: int) -> None:
    path.write_text(
        "import argparse\n"
        "import json\n"
        "parser = argparse.ArgumentParser()\n"
        "parser.add_argument('--train-split')\n"
        "parser.add_argument('--val-split')\n"
        "parser.add_argument('--budget-sec')\n"
        "parser.add_argument('--metrics-out')\n"
        "parser.add_argument('--baseline', action='store_true')\n"
        "args = parser.parse_args()\n"
        "payload = {\n"
        "    'val_metric': 0.5,\n"
        f"    'total_flops': {total_flops!r},\n"
        "    'tokens_processed': 1000,\n"
        "    'param_count': 1000,\n"
        "    'peak_vram_mb': 50.0,\n"
        f"    'val_rows': {val_rows},\n"
        "    'elapsed_sec': 0.001,\n"
        "}\n"
        "with open(args.metrics_out, 'w', encoding='utf-8') as fh:\n"
        "    json.dump(payload, fh)\n",
        encoding="utf-8",
    )


def test_run_training_subprocess_rejects_fabricated_json(monkeypatch, tmp_path):
    script = tmp_path / "candidate_fabricated.py"
    _write_candidate_script(script, total_flops=1.0, val_rows=2)
    train = tmp_path / "train.jsonl"
    val = tmp_path / "val.jsonl"
    train.write_text('{"smiles": "C"}\n{"smiles": "CC"}\n', encoding="utf-8")
    val.write_text('{"smiles": "CCC"}\n{"smiles": "CCCC"}\n', encoding="utf-8")
    metrics = tmp_path / "metrics.json"
    monkeypatch.setattr(evb, "TRAIN_CANDIDATE", script)
    monkeypatch.setattr(evb, "METRICS_JSON", metrics)

    _metric, _flops, _vram, accounting_ok = evb._run_training_subprocess(
        train, val, baseline_mode=False
    )
    assert accounting_ok is False


def test_run_training_subprocess_accepts_consistent_json(monkeypatch, tmp_path):
    script = tmp_path / "candidate_consistent.py"
    _write_candidate_script(script, total_flops=1.0e9, val_rows=2)
    train = tmp_path / "train.jsonl"
    val = tmp_path / "val.jsonl"
    train.write_text('{"smiles": "C"}\n{"smiles": "CC"}\n', encoding="utf-8")
    val.write_text('{"smiles": "CCC"}\n{"smiles": "CCCC"}\n', encoding="utf-8")
    metrics = tmp_path / "metrics.json"
    monkeypatch.setattr(evb, "TRAIN_CANDIDATE", script)
    monkeypatch.setattr(evb, "METRICS_JSON", metrics)

    _metric, _flops, _vram, accounting_ok = evb._run_training_subprocess(
        train, val, baseline_mode=False
    )
    assert accounting_ok is True


# ---------------------------------------------------------------------------
# Stage 3: expanded AST gate, cache env, --require-beats-all
# ---------------------------------------------------------------------------


def test_stage3_ast_lint_blocks_expanded_imports():
    new_roots = [
        "importlib",
        "builtins",
        "os",
        "sys",
        "subprocess",
        "shutil",
        "glob",
        "pathlib",
        "io",
        "ctypes",
        "socket",
        "http",
        "inspect",
        "marshal",
        "shelve",
        "sqlite3",
        "h5py",
        "json",
        "csv",
    ]
    for root in new_roots:
        assert evs3.ast_lint_candidate(f"import {root}\n"), root


def test_stage3_ast_lint_blocks_expanded_calls():
    new_calls = [
        "getattr",
        "setattr",
        "delattr",
        "compile",
        "globals",
        "locals",
        "vars",
        "breakpoint",
        "input",
        "memoryview",
    ]
    for name in new_calls:
        assert evs3.ast_lint_candidate(f"{name}(1)\n"), name


def test_stage3_ast_lint_blocks_dunder_name_references():
    assert evs3.ast_lint_candidate("value = __builtins__\n")
    assert evs3.ast_lint_candidate("value = __import__\n")


def test_stage3_ast_lint_still_accepts_candidate():
    source = (AUTORESEARCH_DIR / "candidate_metric.py").read_text(encoding="utf-8")
    assert evs3.ast_lint_candidate(source) == []


def test_stage3_shared_cache_env_only(monkeypatch, tmp_path):
    monkeypatch.delenv("MOLWARP_SHARED_STAGE3_CACHE", raising=False)
    module = importlib.reload(evs3)
    try:
        assert module.SHARED_CACHE is None
    finally:
        monkeypatch.delenv("MOLWARP_SHARED_STAGE3_CACHE", raising=False)
        importlib.reload(evs3)

    shared = tmp_path / "shared_stage3_cache.pkl"
    monkeypatch.setenv("MOLWARP_SHARED_STAGE3_CACHE", str(shared))
    module = importlib.reload(evs3)
    try:
        assert module.SHARED_CACHE == shared
    finally:
        monkeypatch.delenv("MOLWARP_SHARED_STAGE3_CACHE", raising=False)
        importlib.reload(evs3)


def test_stage3_build_cache_records_conformer_n_confs(monkeypatch, tmp_path):
    monkeypatch.setattr(
        evs3,
        "_build_molecule_task",
        lambda task: (task[0], "", []),
    )
    frame = pd.DataFrame(
        [
            {
                "canonical_smiles": "CCO",
                "tokenizer": "canonical",
                "traversal": "canonical",
                "norm_edge_span": 0.1,
            },
            {
                "canonical_smiles": "c1ccccc1",
                "tokenizer": "rcm",
                "traversal": "rcm",
                "norm_edge_span": 0.2,
            },
        ]
    )
    input_parquet = tmp_path / "input.parquet"
    frame.to_parquet(input_parquet, index=False)
    cache_path = tmp_path / "cache.pkl"

    payload = evs3.build_cache(input_parquet, cache_path, n_confs=7, seed=42, jobs=1)
    assert payload["meta"]["conformer_n_confs"] == 7
    assert payload["meta"]["n_confs"] == 7
    assert cache_path.exists()


def test_stage3_legacy_comparison_helper():
    table = {
        "norm_edge_span": {"val_metric": 0.5},
        "legacy_composite": {"val_metric": 0.4},
    }
    beats_all, beats_composite, delta, composite = evs3._legacy_comparison(table, 0.6)
    assert beats_all is True
    assert beats_composite is True
    assert delta == pytest.approx(0.2)
    assert composite == pytest.approx(0.4)

    beats_all, beats_composite, _delta, _composite = evs3._legacy_comparison(table, 0.3)
    assert beats_all is False
    assert beats_composite is False


def test_stage3_require_beats_all_flag_defaults_false():
    args = evs3._build_parser().parse_args([])
    assert args.require_beats_all is False


def _patch_stage3_pipeline(monkeypatch, tmp_path):
    payload = {"entries": {}, "scaffolds": {}, "meta": {}}
    monkeypatch.setattr(
        evs3,
        "load_or_build_cache",
        lambda *args, **kwargs: (payload, tmp_path / "cache.pkl"),
    )
    monkeypatch.setattr(
        evs3,
        "_load_candidate",
        lambda path: SimpleNamespace(
            PARAMS={"a": 1.0},
            METRIC_NAME="test_metric",
            FAMILY="test_family",
            compute_w=lambda graph: 0.0,
        ),
    )
    monkeypatch.setattr(evs3, "_entry_values", lambda candidate, entries: ({}, {}))
    monkeypatch.setattr(
        evs3,
        "run_axiom_checks",
        lambda *args, **kwargs: (True, {"ms_per_mol": 0.05, "failures": []}),
    )
    columns = [
        "target_name",
        "arch_pos_enc",
        "arch_mode",
        "dataset",
        "fold",
        "tokenizer",
        "scaffold",
        "canonical_smiles",
        "seq_len",
        "fertility",
        "n_heavy_atoms",
    ]
    frame = pd.DataFrame({name: [] for name in columns})
    monkeypatch.setattr(evs3, "_prepare_frame", lambda *args, **kwargs: frame)
    monkeypatch.setattr(evs3, "_build_contexts", lambda frame: [])


def test_stage3_require_beats_all_fails_closed(monkeypatch, tmp_path, capsys):
    _patch_stage3_pipeline(monkeypatch, tmp_path)
    json_out = tmp_path / "report.json"
    code = evs3.main(
        [
            "--json-out",
            str(json_out),
            "--n-bootstrap",
            "1",
            "--require-beats-all",
        ]
    )
    capsys.readouterr()
    assert code == 1
    report = json.loads(json_out.read_text(encoding="utf-8"))
    assert report["beats_all_legacy"] is False
    assert report["invariants_pass"] is False
    assert report["require_beats_all"] is True


def test_stage3_without_require_flag_exposes_beats_all(monkeypatch, tmp_path, capsys):
    _patch_stage3_pipeline(monkeypatch, tmp_path)
    json_out = tmp_path / "report_ok.json"
    code = evs3.main(["--json-out", str(json_out), "--n-bootstrap", "1"])
    capsys.readouterr()
    assert code == 0
    report = json.loads(json_out.read_text(encoding="utf-8"))
    assert report["beats_all_legacy"] is False
    assert report["invariants_pass"] is True
    assert report["require_beats_all"] is False
