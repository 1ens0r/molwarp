"""Deterministic generator for the pre-registered Google Colab ``experiments/manifest.json``.

Reads exact SHA-256 dataset fingerprints, selection-split frozen hyperparameters
(``stage2_selection_frozen.json``), Stage 2B power analysis (6 primary seeds),
and exact ``MolWarpTransformer`` parameter counts to emit a fully specified,
priority-ordered one-shot execution manifest with explicit A100/L4/T4 estimates
and a dedicated T4-safe (~6-8h) fallback subset.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from molwarp.flops import count_linear_parameters
from molwarp.models.transformer import MolWarpTransformer


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_hash() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except Exception:
        return "unknown"


def _tokenizer_code_hash() -> str:
    h = hashlib.sha256()
    for rel in ("src/molwarp/tokenizer_v3.py", "src/molwarp/tokenizer_v2.py", "src/molwarp/baselines_v3.py", "src/molwarp/baselines.py"):
        h.update(_sha256_file(REPO_ROOT / rel).encode("utf-8"))
    return h.hexdigest()[:16]


def _param_counts(preset: str, vocab_est: int) -> Dict[str, int]:
    m = MolWarpTransformer.from_preset(preset, vocab_size=max(vocab_est, 169))
    c = count_linear_parameters(m)
    return {
        "param_count_total": int(c["param_count_total"]),
        "param_count_non_embed": int(c["param_count_body"]),
        "param_count_token": int(c["param_count_token"]),
    }


def _scale_lr(pilot_lr: float, preset: str) -> float:
    """Deterministic muP-inspired width scaling from 1.23M (d=160) -> 10m (d=320) -> 30m (d=512)."""

    if preset == "10m":
        return round(min(pilot_lr * 0.5, 1.5e-3), 6)
    if preset == "30m":
        return round(min(pilot_lr * 0.3, 9.0e-4), 6)
    return float(pilot_lr)


def main() -> None:
    ds_manifest = json.loads((REPO_ROOT / "data" / "processed" / "manifest.json").read_text(encoding="utf-8"))
    mn_manifest = json.loads((REPO_ROOT / "data" / "processed" / "moleculenet" / "manifest.json").read_text(encoding="utf-8"))
    frozen_s2 = json.loads((REPO_ROOT / "experiments" / "results" / "stage2_v3" / "stage2_selection_frozen.json").read_text(encoding="utf-8"))
    pilot_s2 = json.loads((REPO_ROOT / "experiments" / "results" / "stage2_v3" / "stage2_pilot_report.json").read_text(encoding="utf-8"))

    tok_hash = _tokenizer_code_hash()
    primary_seeds = list(range(42, 42 + int(pilot_s2["gate2"]["recommended_colab_seeds_90pct_power"])))  # 6 seeds: 42..47
    downstream_seeds = [42, 43, 44, 45, 46]  # 5 seeds
    scale_seeds = [42, 43, 44]  # 3 seeds

    runs: List[Dict[str, Any]] = []
    q_idx = 0

    def _add_run(entry: Dict[str, Any]) -> None:
        nonlocal q_idx
        q_idx += 1
        entry["queue_order"] = q_idx
        entry["tokenizer_version_hash"] = tok_hash
        runs.append(entry)

    # Helper to look up frozen Stage 2 selection config cleanly.
    def _cfg(ds: str, arm: str) -> Dict[str, Any]:
        return frozen_s2["frozen_arms"][ds][arm]

    # ------------------------------------------------------------------
    # PRIORITY 1 (Tier 1 Core): ZINC250k Small (10M) Iso-FLOPs + 10k MOSES Generation
    # ------------------------------------------------------------------
    zinc_sha = ds_manifest["files"]["processed/zinc250k/train.parquet"]
    zinc_arms_core = [
        ("molwarp_v3_mi_uncap", True),
        ("bpe_canon", True),
        ("bpe_canon_vocab_matched", True),
        ("lifo_atomic", True),
        ("deepsmiles_bpe", True),
        ("canonical", True),
        ("spe", False),
        ("lifo_pure", False),
        ("selfies", False),
        ("randomized", False),
    ]
    for arm, in_fb in zinc_arms_core:
        c = _cfg("zinc250k", arm)
        p = _param_counts("10m", int(c["actual_vocab_size"]))
        for s_i, seed in enumerate(primary_seeds):
            _add_run(
                {
                    "run_id": f"t1_zinc_10m_isoflops_{arm}_s{seed}",
                    "priority_tier": 1,
                    "group": "T1_ZINC250k_10M_IsoFLOPs_MOSES",
                    "in_t4_fallback": bool(in_fb and s_i < 5),
                    "task": "causal_lm",
                    "dataset": "zinc250k",
                    "dataset_sha256": zinc_sha,
                    "tokenizer_arm": arm,
                    "tokenizer_family": c["family"],
                    "vocab_limit": c["vocab_limit"],
                    "vocab_size_est": int(c["actual_vocab_size"]),
                    "model_preset": "10m",
                    **p,
                    "pos_encoding": "rope",
                    "parity_regime": "iso_flops",
                    "iso_flops": 5.0e13,
                    "lr": _scale_lr(float(c["lr"]), "10m"),
                    "batch_tokens": 2048,
                    "micro_batch_size": 32,
                    "warmup_frac": 0.05,
                    "weight_decay": 0.01,
                    "dropout": 0.0,
                    "seed": seed,
                    "precision": "bf16",
                    "n_generate_samples": 10000,
                    "expected_vram_gb": 1.8,
                    "est_wall_min_a100": 2.0,
                    "est_wall_min_l4": 4.0,
                    "est_wall_min_t4": 6.5,
                    "checkpoint_interval_steps": 250,
                    "evaluation_target": "Table B: ZINC250k val_bp_atom + 10k MOSES/FCD/Strain + MoleculeNet pretrained ckpt",
                }
            )

    # ------------------------------------------------------------------
    # PRIORITY 2 (Tier 1 Core): Macrocycles OOD Small (10M) Iso-FLOPs
    # ------------------------------------------------------------------
    macro_sha = ds_manifest["files"]["processed/macrocycles/train.parquet"]
    macro_arms_core = [
        ("molwarp_v3_mi_uncap", True),
        ("molwarp_v3_mi", False),  # m_max=2 control alongside uncap
        ("bpe_canon", True),
        ("bpe_canon_vocab_matched", True),
        ("lifo_atomic", True),
        ("deepsmiles_bpe", True),
        ("canonical", True),
        ("spe", False),
    ]
    for arm, in_fb in macro_arms_core:
        c = _cfg("macrocycles", arm)
        p = _param_counts("10m", int(c["actual_vocab_size"]))
        for s_i, seed in enumerate(primary_seeds):
            _add_run(
                {
                    "run_id": f"t1_macro_10m_isoflops_{arm}_s{seed}",
                    "priority_tier": 1,
                    "group": "T1_Macrocycles_10M_IsoFLOPs",
                    "in_t4_fallback": bool(in_fb and s_i < 5),
                    "task": "causal_lm",
                    "dataset": "macrocycles",
                    "dataset_sha256": macro_sha,
                    "tokenizer_arm": arm,
                    "tokenizer_family": c["family"],
                    "vocab_limit": c["vocab_limit"],
                    "vocab_size_est": int(c["actual_vocab_size"]),
                    "model_preset": "10m",
                    **p,
                    "pos_encoding": "rope",
                    "parity_regime": "iso_flops",
                    "iso_flops": 3.0e13,
                    "lr": _scale_lr(float(c["lr"]), "10m"),
                    "batch_tokens": 2048,
                    "micro_batch_size": 32,
                    "warmup_frac": 0.05,
                    "weight_decay": 0.01,
                    "dropout": 0.0,
                    "seed": seed,
                    "precision": "bf16",
                    "n_generate_samples": 0,
                    "expected_vram_gb": 1.8,
                    "est_wall_min_a100": 1.2,
                    "est_wall_min_l4": 2.4,
                    "est_wall_min_t4": 4.0,
                    "checkpoint_interval_steps": 250,
                    "evaluation_target": "Table B: Macrocycles OOD val_bp_atom (never sole claim)",
                }
            )

    # ------------------------------------------------------------------
    # PRIORITY 3 (Tier 1 Dual Parity): ZINC250k + Macrocycles Iso-Data (5 seeds)
    # ------------------------------------------------------------------
    for ds, sha, epochs, a100_m, t4_m in [
        ("zinc250k", zinc_sha, 3.0, 2.2, 7.0),
        ("macrocycles", macro_sha, 8.0, 1.2, 3.8),
    ]:
        for arm in ("molwarp_v3_mi_uncap", "lifo_atomic", "bpe_canon", "bpe_canon_vocab_matched", "deepsmiles_bpe", "canonical"):
            c = _cfg(ds, arm)
            p = _param_counts("10m", int(c["actual_vocab_size"]))
            for s_i, seed in enumerate(downstream_seeds):
                _add_run(
                    {
                        "run_id": f"t1_{ds}_10m_isodata_{arm}_s{seed}",
                        "priority_tier": 1,
                        "group": f"T1_{ds}_10M_IsoData",
                        "in_t4_fallback": False,
                        "task": "causal_lm",
                        "dataset": ds,
                        "dataset_sha256": sha,
                        "tokenizer_arm": arm,
                        "tokenizer_family": c["family"],
                        "vocab_limit": c["vocab_limit"],
                        "vocab_size_est": int(c["actual_vocab_size"]),
                        "model_preset": "10m",
                        **p,
                        "pos_encoding": "rope",
                        "parity_regime": "iso_data",
                        "iso_data_epochs": epochs,
                        "lr": _scale_lr(float(c["lr"]), "10m"),
                        "batch_tokens": 2048,
                        "micro_batch_size": 32,
                        "warmup_frac": 0.05,
                        "weight_decay": 0.01,
                        "dropout": 0.0,
                        "seed": seed,
                        "precision": "bf16",
                        "n_generate_samples": 0,
                        "expected_vram_gb": 1.8,
                        "est_wall_min_a100": a100_m,
                        "est_wall_min_l4": a100_m * 2.0,
                        "est_wall_min_t4": t4_m,
                        "checkpoint_interval_steps": 250,
                        "evaluation_target": f"Table B: {ds} strict iso-data Pareto frontier",
                    }
                )

    # ------------------------------------------------------------------
    # PRIORITY 4 (Tier 1 Downstream): QM9 Scaffold + C7H10O2 12-Target Regression (5 seeds)
    # ------------------------------------------------------------------
    qm9_arms = ("molwarp_v3_mi_uncap", "lifo_atomic", "bpe_canon", "deepsmiles_bpe", "canonical")
    for ds, sha_key, epochs, a100_m, t4_m in [
        ("qm9", "processed/qm9/train.parquet", 15, 1.8, 5.5),
        ("qm9_c7h10o2", "processed/qm9_c7h10o2/train.parquet", 30, 0.4, 1.2),
    ]:
        sha = ds_manifest["files"][sha_key]
        for arm in qm9_arms:
            c = _cfg("qm9", arm)
            p = _param_counts("10m", int(c["actual_vocab_size"]))
            for s_i, seed in enumerate(downstream_seeds):
                _add_run(
                    {
                        "run_id": f"t1_{ds}_10m_reg_{arm}_s{seed}",
                        "priority_tier": 1,
                        "group": f"T1_{ds}_10M_Regression",
                        "in_t4_fallback": bool(s_i < 3),
                        "task": "qm9_regression",
                        "dataset": ds,
                        "dataset_sha256": sha,
                        "tokenizer_arm": arm,
                        "tokenizer_family": c["family"],
                        "vocab_limit": c["vocab_limit"],
                        "vocab_size_est": int(c["actual_vocab_size"]),
                        "model_preset": "10m",
                        **p,
                        "pos_encoding": "rope",
                        "parity_regime": "iso_data",
                        "epochs": epochs,
                        "batch_size": 64,
                        "lr": 3e-4,
                        "warmup_frac": 0.05,
                        "weight_decay": 0.01,
                        "dropout": 0.1,
                        "seed": seed,
                        "precision": "bf16",
                        "expected_vram_gb": 1.6,
                        "est_wall_min_a100": a100_m,
                        "est_wall_min_l4": a100_m * 2.0,
                        "est_wall_min_t4": t4_m,
                        "checkpoint_interval_steps": 500,
                        "evaluation_target": f"Table B: {ds} 6-intensive vs 6-extensive MAE",
                    }
                )

    # ------------------------------------------------------------------
    # PRIORITY 5 (Tier 1 Downstream): MoleculeNet 6 Scaffold-Split Tasks (5 seeds, Pretrained ZINC250k)
    # ------------------------------------------------------------------
    mn_tasks = ("bbbp", "bace", "clintox", "esol", "freesolv", "lipophilicity")
    mn_fb_tasks = {"bbbp", "bace", "lipophilicity"}
    for mn_ds in mn_tasks:
        mn_sha = mn_manifest["datasets"][mn_ds]["sha256"]["train"]
        for arm in qm9_arms:
            c = _cfg("zinc250k", arm)
            p = _param_counts("10m", int(c["actual_vocab_size"]))
            for s_i, seed in enumerate(downstream_seeds):
                _add_run(
                    {
                        "run_id": f"t1_mn_{mn_ds}_10m_{arm}_s{seed}",
                        "priority_tier": 1,
                        "group": "T1_MoleculeNet_6Task_Finetune",
                        "in_t4_fallback": bool((mn_ds in mn_fb_tasks) and s_i < 3),
                        "task": "moleculenet_finetune",
                        "dataset": f"moleculenet:{mn_ds}",
                        "dataset_sha256": mn_sha,
                        "pretrained_run_id": f"t1_zinc_10m_isoflops_{arm}_s{seed}",
                        "tokenizer_arm": arm,
                        "tokenizer_family": c["family"],
                        "vocab_limit": c["vocab_limit"],
                        "vocab_size_est": int(c["actual_vocab_size"]),
                        "model_preset": "10m",
                        **p,
                        "pos_encoding": "rope",
                        "parity_regime": "iso_data",
                        "epochs": 20,
                        "batch_size": 32,
                        "lr": 3e-4,
                        "warmup_frac": 0.1,
                        "weight_decay": 0.01,
                        "dropout": 0.1,
                        "seed": seed,
                        "precision": "bf16",
                        "expected_vram_gb": 1.4,
                        "est_wall_min_a100": 0.4,
                        "est_wall_min_l4": 0.8,
                        "est_wall_min_t4": 1.2,
                        "checkpoint_interval_steps": 500,
                        "evaluation_target": f"Table B: MoleculeNet {mn_ds} scaffold-split ROC-AUC/RMSE",
                    }
                )

    # ------------------------------------------------------------------
    # PRIORITY 6 (Tier 1 Scaling + Mechanism): Medium 30M Scaling Check + PE Probe (3 seeds)
    # ------------------------------------------------------------------
    for ds, sha in [("zinc250k", zinc_sha), ("macrocycles", macro_sha)]:
        for arm in ("molwarp_v3_mi_uncap", "lifo_atomic", "bpe_canon", "canonical"):
            c = _cfg(ds, arm)
            p = _param_counts("30m", int(c["actual_vocab_size"]))
            for seed in scale_seeds:
                _add_run(
                    {
                        "run_id": f"t1_{ds}_30m_isoflops_{arm}_s{seed}",
                        "priority_tier": 1,
                        "group": "T1_Medium_30M_Scaling_Check",
                        "in_t4_fallback": False,
                        "task": "causal_lm",
                        "dataset": ds,
                        "dataset_sha256": sha,
                        "tokenizer_arm": arm,
                        "tokenizer_family": c["family"],
                        "vocab_limit": c["vocab_limit"],
                        "vocab_size_est": int(c["actual_vocab_size"]),
                        "model_preset": "30m",
                        **p,
                        "pos_encoding": "rope",
                        "parity_regime": "iso_flops",
                        "iso_flops": 1.5e14,
                        "lr": _scale_lr(float(c["lr"]), "30m"),
                        "batch_tokens": 4096,
                        "micro_batch_size": 16,
                        "warmup_frac": 0.05,
                        "weight_decay": 0.01,
                        "dropout": 0.0,
                        "seed": seed,
                        "precision": "bf16",
                        "n_generate_samples": 0,
                        "expected_vram_gb": 4.6,
                        "est_wall_min_a100": 4.5,
                        "est_wall_min_l4": 9.0,
                        "est_wall_min_t4": 15.0,
                        "checkpoint_interval_steps": 250,
                        "evaluation_target": f"Table B: 2-point scaling check (10M -> 30M) on {ds}",
                    }
                )

    # Mechanistic PE Probe (ALiBi + NoPE on Macrocycles; RoPE already in Priority 2).
    for pe in ("alibi", "nope"):
        for arm in ("molwarp_v3_mi_uncap", "lifo_atomic", "canonical"):
            c = _cfg("macrocycles", arm)
            p = _param_counts("10m", int(c["actual_vocab_size"]))
            for seed in scale_seeds:
                _add_run(
                    {
                        "run_id": f"t1_macro_10m_pe_{pe}_{arm}_s{seed}",
                        "priority_tier": 1,
                        "group": "T1_Mechanistic_PE_Probe",
                        "in_t4_fallback": False,
                        "task": "causal_lm",
                        "dataset": "macrocycles",
                        "dataset_sha256": macro_sha,
                        "tokenizer_arm": arm,
                        "tokenizer_family": c["family"],
                        "vocab_limit": c["vocab_limit"],
                        "vocab_size_est": int(c["actual_vocab_size"]),
                        "model_preset": "10m",
                        **p,
                        "pos_encoding": pe,
                        "parity_regime": "iso_flops",
                        "iso_flops": 3.0e13,
                        "lr": _scale_lr(float(c["lr"]), "10m"),
                        "batch_tokens": 2048,
                        "micro_batch_size": 32,
                        "warmup_frac": 0.05,
                        "weight_decay": 0.01,
                        "dropout": 0.0,
                        "seed": seed,
                        "precision": "bf16",
                        "n_generate_samples": 0,
                        "expected_vram_gb": 1.8,
                        "est_wall_min_a100": 1.2,
                        "est_wall_min_l4": 2.4,
                        "est_wall_min_t4": 4.0,
                        "checkpoint_interval_steps": 250,
                        "evaluation_target": f"Pillar 3 Mechanistic PE ablation ({pe} vs rope) on Macrocycles",
                    }
                )

    # Summarize estimated GPU hours per group.
    group_summary: Dict[str, Dict[str, Any]] = {}
    for r in runs:
        g = r["group"]
        rec = group_summary.setdefault(
            g,
            {
                "n_runs": 0,
                "n_t4_fallback": 0,
                "est_hours_a100": 0.0,
                "est_hours_l4": 0.0,
                "est_hours_t4_full": 0.0,
                "est_hours_t4_fallback": 0.0,
            },
        )
        rec["n_runs"] += 1
        rec["est_hours_a100"] += r["est_wall_min_a100"] / 60.0
        rec["est_hours_l4"] += r["est_wall_min_l4"] / 60.0
        rec["est_hours_t4_full"] += r["est_wall_min_t4"] / 60.0
        if r["in_t4_fallback"]:
            rec["n_t4_fallback"] += 1
            rec["est_hours_t4_fallback"] += r["est_wall_min_t4"] / 60.0

    for g in group_summary.values():
        for k in ("est_hours_a100", "est_hours_l4", "est_hours_t4_full", "est_hours_t4_fallback"):
            g[k] = round(g[k], 2)

    totals = {
        "total_runs": len(runs),
        "t4_fallback_runs": sum(1 for r in runs if r["in_t4_fallback"]),
        "total_est_hours_a100": round(sum(r["est_wall_min_a100"] for r in runs) / 60.0, 2),
        "total_est_hours_l4": round(sum(r["est_wall_min_l4"] for r in runs) / 60.0, 2),
        "total_est_hours_t4_fallback": round(sum(r["est_wall_min_t4"] for r in runs if r["in_t4_fallback"]) / 60.0, 2),
    }

    manifest = {
        "schema_version": 3,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "git_hash": _git_hash(),
        "tokenizer_version_hash": tok_hash,
        "primary_candidate": "molwarp_v3_mi_uncap",
        "selection_frozen_source": "experiments/results/stage2_v3/stage2_selection_frozen.json",
        "power_analysis_source": "experiments/results/stage2_v3/stage2_pilot_report.json",
        "totals": totals,
        "group_summary": group_summary,
        "runs": runs,
    }
    out_path = REPO_ROOT / "experiments" / "manifest.json"
    out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[manifest] Wrote {totals['total_runs']} runs -> {out_path}", flush=True)
    print(json.dumps({"totals": totals, "group_summary": group_summary}, indent=2), flush=True)


if __name__ == "__main__":
    main()
