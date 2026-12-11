"""Stage 2B: Frozen 10-Seed 1.23M-Param CPU Pilot & Gate 2 Kill-Test.

Consumes ONLY ``experiments/results/stage2_v3/stage2_selection_frozen.json``
(zero hyperparameter or vocab tuning on ``val.parquet``; never touches
``data/locked_test/``).

Evaluates:
* **Regime A (Strict Iso-FLOPs):** 1.0e12 non-embedding FLOPs, 1.23M body params,
  10 seeds (42..51), 3 datasets (QM9, ZINC250k, Macrocycles), ALL 22 arms
  (including full 2x2 ring x bracket ablation, ordering-only, vocab-only,
  length-matched & vocab-matched BPE controls, DeepSMILES, Ucak AIS, SPE, APE,
  Smirk-GPE, Unigram, SELFIES, SAFE, compute-matched randomized SMILES).
* **Regime B (Strict Iso-Data):** Exact fixed molecule presentation budget
  (5,000 molecule presentations), 10 seeds, 3 datasets, core 11 arms, logging
  exact FLOPs and per-molecule inference tokens alongside ``val_bp_atom``.
* **Statistics & Power Analysis:** Mean +/- std over 10 seeds, paired two-sided
  t-tests + Wilcoxon signed-rank + Holm-Bonferroni correction, Cohen's d &
  seed-std margin, exact noncentral-t power analysis fixing Colab seed count,
  and automated Gate 2 PASS/FAIL verdict.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import random
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from rdkit import rdBase
from scipy.stats import nct, t as student_t, ttest_rel, wilcoxon

from experiments.stage1_metric_validity import (
    _build_token_id_map,
    _encode_ids,
    _evaluate_val_bp_atom,
    _load_split_smiles,
    _pad_batch,
    _set_seed,
    _train_single_causal_lm,
)
from experiments.stage2_selection_sweep import (
    DATASETS,
    PILOT_PRESET_CFG,
    PILOT_PRESET_NAME,
    _encode_split,
    build_stage2_tokenizer,
)
from molwarp.flops import FLOPsAccountant
from molwarp.models.transformer import MolWarpTransformer

MolWarpTransformer.PRESETS[PILOT_PRESET_NAME] = PILOT_PRESET_CFG
PILOT_SEEDS = tuple(range(42, 52))  # 10 seeds: 42..51
CANDIDATE_FAMILY_SET = {"molwarp_v3_mi", "molwarp_v3_mi_uncap", "molwarp_v3_freq"}
LIFO_ARMS_SET = CANDIDATE_FAMILY_SET | {"lifo_atomic", "lifo_pure"}


def _git_hash() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except Exception:
        return "unknown"


def _train_iso_data_causal_lm(
    train_examples: Sequence[Tuple[List[int], int]],
    val_examples: Sequence[Tuple[List[int], int]],
    vocab_size: int,
    pad_id: int,
    *,
    preset: str = PILOT_PRESET_NAME,
    mol_presentations: int = 5000,
    batch_tokens: int = 512,
    micro_batch_size: int = 16,
    lr: float = 1e-3,
    weight_decay: float = 0.01,
    warmup_frac: float = 0.1,
    seed: int = 42,
) -> Dict[str, Any]:
    """Exact iso-data causal LM training: stops after exactly ``mol_presentations`` molecules."""

    _set_seed(seed)
    model = MolWarpTransformer.from_preset(
        preset,
        vocab_size=vocab_size,
        pos_encoding="rope",
        arch="causal",
        dropout=0.0,
    )
    accountant = FLOPsAccountant.from_model(
        model, n_layers=model.n_layers, d_model=model.d_model
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    sample_lens = [max(len(e[0]) - 1, 1) for e in train_examples[:256]]
    mean_eff_len = float(np.mean(sample_lens))
    est_total_steps = max(int((mol_presentations * mean_eff_len) / max(batch_tokens, 1)), 10)
    warmup_steps = max(int(est_total_steps * warmup_frac), 1)

    order = list(range(len(train_examples)))
    rng = random.Random(seed)
    rng.shuffle(order)
    cursor = 0
    mols_seen = 0
    opt_steps = 0
    model.train()
    t0 = time.perf_counter()

    while mols_seen < mol_presentations:
        if opt_steps < warmup_steps:
            cur_lr = lr * float(opt_steps + 1) / float(warmup_steps)
        else:
            prog = min(1.0, float(opt_steps - warmup_steps) / float(max(est_total_steps - warmup_steps, 1)))
            cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        step_micros: List[List[Tuple[List[int], int]]] = []
        step_toks = 0
        while step_toks < batch_tokens and mols_seen < mol_presentations:
            mb: List[Tuple[List[int], int]] = []
            for _ in range(micro_batch_size):
                if mols_seen >= mol_presentations:
                    break
                if cursor >= len(order):
                    rng.shuffle(order)
                    cursor = 0
                ex = train_examples[order[cursor]]
                cursor += 1
                mols_seen += 1
                mb.append(ex)
                step_toks += max(len(ex[0]) - 1, 1)
                if step_toks >= batch_tokens:
                    break
            if mb:
                step_micros.append(mb)

        optimizer.zero_grad(set_to_none=True)
        for mb in step_micros:
            ids_list = [e[0] for e in mb]
            x, mask = _pad_batch(ids_list, pad_id)
            inp = x[:, :-1]
            labels = x[:, 1:].clone()
            labels[mask[:, 1:] == 0] = -100
            logits = model(inp, attention_mask=mask[:, :-1])
            loss_sum = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                labels.reshape(-1),
                ignore_index=-100,
                reduction="sum",
            )
            (loss_sum / float(max(step_toks, 1))).backward()
            eff_lens = [max(len(s) - 1, 1) for s in ids_list]
            accountant.record_step(len(eff_lens), eff_lens)

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        opt_steps += 1

    val_bp_atom = _evaluate_val_bp_atom(model, val_examples, pad_id=pad_id)
    return {
        "val_bp_atom": float(val_bp_atom),
        "total_flops": float(accountant.total_flops),
        "tokens_processed": int(accountant.tokens_processed),
        "molecules_seen": int(mols_seen),
        "optimizer_steps": int(opt_steps),
        "param_count_body": int(accountant.param_count_body),
        "wall_sec": float(time.perf_counter() - t0),
        "stop_reason": "iso_data",
    }


def _pilot_arm_worker(
    args: Tuple[str, str, Dict[str, Any], float, int, bool, int, int, Sequence[int]]
) -> List[Dict[str, Any]]:
    """Run all 10 seeds for one (dataset, arm) under iso-FLOPs (and optionally iso-data)."""

    (
        dataset,
        arm_name,
        arm_cfg,
        iso_flops,
        iso_data_mols,
        run_iso_data,
        train_limit,
        val_limit,
        seeds,
    ) = args
    rdBase.DisableLog("rdApp.*")
    torch.set_num_threads(2)
    MolWarpTransformer.PRESETS[PILOT_PRESET_NAME] = PILOT_PRESET_CFG

    tr_smi, tr_atoms = _load_split_smiles(dataset, "train", train_limit, sample_seed=101)
    va_smi, va_atoms = _load_split_smiles(dataset, "val", val_limit, sample_seed=101)

    family = arm_cfg["family"]
    vocab_limit = arm_cfg["vocab_limit"]
    lr = float(arm_cfg["lr"])
    bt = int(arm_cfg["batch_tokens"])

    tok = build_stage2_tokenizer(family, tr_smi, vocab_limit=vocab_limit, seed=42)
    tr_seqs_base = _encode_split(tok, family, tr_smi, is_train=True, seed=42)
    va_seqs = _encode_split(tok, family, va_smi, is_train=False, seed=42)
    id_map = _build_token_id_map(tok, tr_seqs_base, tok_name=family)
    va_ex, val_unk, val_tot, val_trunc = _encode_ids(va_seqs, va_atoms, id_map)

    fert = sum(len(x) for x in va_seqs) / max(sum(va_atoms), 1)
    mean_len = float(np.mean([len(x) for x in va_seqs]))
    rows: List[Dict[str, Any]] = []

    for seed in seeds:
        # For randomized SMILES, draw seed-specific fold permutation on train (compute-matched augmentation).
        if family == "randomized":
            tr_seqs = _encode_split(tok, family, tr_smi, is_train=True, seed=seed)
        else:
            tr_seqs = tr_seqs_base
        tr_ex, *_ = _encode_ids(tr_seqs, tr_atoms, id_map)

        r_flops = _train_single_causal_lm(
            tr_ex,
            va_ex,
            vocab_size=len(id_map),
            pad_id=id_map["<pad>"],
            preset=PILOT_PRESET_NAME,
            iso_flops=iso_flops,
            batch_tokens=bt,
            micro_batch_size=16,
            lr=lr,
            seed=seed,
        )
        r_flops.update(
            {
                "dataset": dataset,
                "arm": arm_name,
                "family": family,
                "regime": "iso_flops",
                "seed": int(seed),
                "vocab_size": len(id_map),
                "lr": lr,
                "batch_tokens": bt,
                "fertility": float(fert),
                "mean_seq_len": mean_len,
                "val_unk_rate": float(val_unk / max(val_tot, 1)),
                "val_truncated": int(val_trunc),
            }
        )
        rows.append(r_flops)

        if run_iso_data:
            r_data = _train_iso_data_causal_lm(
                tr_ex,
                va_ex,
                vocab_size=len(id_map),
                pad_id=id_map["<pad>"],
                preset=PILOT_PRESET_NAME,
                mol_presentations=iso_data_mols,
                batch_tokens=bt,
                micro_batch_size=16,
                lr=lr,
                seed=seed,
            )
            r_data.update(
                {
                    "dataset": dataset,
                    "arm": arm_name,
                    "family": family,
                    "regime": "iso_data",
                    "seed": int(seed),
                    "vocab_size": len(id_map),
                    "lr": lr,
                    "batch_tokens": bt,
                    "fertility": float(fert),
                    "mean_seq_len": mean_len,
                    "val_unk_rate": float(val_unk / max(val_tot, 1)),
                    "val_truncated": int(val_trunc),
                }
            )
            rows.append(r_data)
    return rows


def _holm_bonferroni(pvals: Sequence[float]) -> List[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [1.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def _min_seeds_for_power(dz: float, *, alpha: float = 0.05, n_comparisons: int = 10, target_power: float = 0.90) -> int:
    """Exact two-sided paired t-test sample size via noncentral-t distribution."""

    if not math.isfinite(dz) or abs(dz) < 1e-6:
        return 999
    alpha_adj = alpha / max(n_comparisons, 1)
    for n in range(3, 51):
        df = n - 1
        t_crit = float(student_t.ppf(1.0 - alpha_adj / 2.0, df))
        nc = abs(dz) * math.sqrt(n)
        # Two-sided power: P(|T| > t_crit)
        power = float(1.0 - nct.cdf(t_crit, df, nc) + nct.cdf(-t_crit, df, nc))
        if power >= target_power:
            return n
    return 50


def build_report(runs_df: pd.DataFrame, frozen_cfg: Dict[str, Any], out_dir: Path) -> Dict[str, Any]:
    primary_cand = str(frozen_cfg["winning_candidate_family"])
    manifest = json.loads((REPO_ROOT / "data" / "processed" / "manifest.json").read_text(encoding="utf-8"))

    stats_by_regime: Dict[str, Any] = {}
    gate2_per_dataset: Dict[str, Any] = {}

    for regime in ("iso_flops", "iso_data"):
        sub_r = runs_df[runs_df["regime"] == regime]
        stats_by_regime[regime] = {}
        for ds in DATASETS:
            sub = sub_r[sub_r["dataset"] == ds]
            if sub.empty:
                continue
            agg = (
                sub.groupby("arm")
                .agg(
                    mean=("val_bp_atom", "mean"),
                    std=("val_bp_atom", "std"),
                    n=("val_bp_atom", "count"),
                    fertility=("fertility", "mean"),
                    mean_seq_len=("mean_seq_len", "mean"),
                    vocab_size=("vocab_size", "first"),
                    lr=("lr", "first"),
                    batch_tokens=("batch_tokens", "first"),
                    mean_flops=("total_flops", "mean"),
                    val_unk=("val_unk_rate", "mean"),
                )
                .sort_values("mean")
                .reset_index()
            )
            # Paired comparison of primary_cand against EVERY baseline.
            cand_df = sub[sub["arm"] == primary_cand].sort_values("seed")
            cand_vals = cand_df["val_bp_atom"].to_numpy(dtype=float)
            cand_mean = float(np.mean(cand_vals))
            cand_std = float(np.std(cand_vals, ddof=1))

            pairwise: List[Dict[str, Any]] = []
            for _, row in agg.iterrows():
                base_arm = str(row["arm"])
                if base_arm == primary_cand:
                    continue
                b_df = sub[sub["arm"] == base_arm].sort_values("seed")
                b_vals = b_df["val_bp_atom"].to_numpy(dtype=float)
                diff = cand_vals - b_vals  # negative means candidate is BETTER (lower bp/atom)
                gain = -diff  # positive means candidate beats baseline
                t_stat, p_t = ttest_rel(cand_vals, b_vals)
                try:
                    _w, p_w = wilcoxon(cand_vals, b_vals)
                except Exception:
                    p_w = float("nan")
                b_std = float(np.std(b_vals, ddof=1))
                pooled_std = math.sqrt(0.5 * (cand_std ** 2 + b_std ** 2))
                seed_std_margin = float(np.mean(gain) / max(pooled_std, 1e-9))
                dz = float(np.mean(gain) / max(float(np.std(gain, ddof=1)), 1e-9))
                se_gain = float(np.std(gain, ddof=1) / math.sqrt(len(gain)))
                t_95 = float(student_t.ppf(0.975, len(gain) - 1))
                pairwise.append(
                    {
                        "baseline": base_arm,
                        "is_external_baseline": base_arm not in LIFO_ARMS_SET,
                        "cand_mean": cand_mean,
                        "cand_std": cand_std,
                        "base_mean": float(np.mean(b_vals)),
                        "base_std": b_std,
                        "gain_bpa": float(np.mean(gain)),
                        "gain_ci95_lo": float(np.mean(gain) - t_95 * se_gain),
                        "gain_ci95_hi": float(np.mean(gain) + t_95 * se_gain),
                        "seed_std_margin": seed_std_margin,
                        "cohens_dz": dz,
                        "t_stat": float(t_stat),
                        "p_ttest": float(p_t),
                        "p_wilcoxon": float(p_w),
                    }
                )
            p_adj = _holm_bonferroni([p["p_ttest"] for p in pairwise])
            for p, pa in zip(pairwise, p_adj):
                p["p_holm"] = float(pa)

            # Identify best-tuned external (non-LIFO) baseline on this dataset & regime.
            ext_bases = [p for p in pairwise if p["is_external_baseline"]]
            best_base = min(ext_bases, key=lambda x: x["base_mean"]) if ext_bases else None
            stats_by_regime[regime][ds] = {
                "leaderboard": agg.to_dict(orient="records"),
                "pairwise_vs_primary": pairwise,
                "best_external_baseline": best_base,
            }
            if regime == "iso_flops" and best_base is not None:
                gate2_per_dataset[ds] = {
                    "primary_candidate": primary_cand,
                    "best_baseline": best_base["baseline"],
                    "cand_mean": best_base["cand_mean"],
                    "cand_std": best_base["cand_std"],
                    "best_base_mean": best_base["base_mean"],
                    "best_base_std": best_base["base_std"],
                    "gain_bpa": best_base["gain_bpa"],
                    "seed_std_margin": best_base["seed_std_margin"],
                    "cohens_dz": best_base["cohens_dz"],
                    "p_holm": best_base["p_holm"],
                    "beats_by_gt_2_seed_std": bool(best_base["seed_std_margin"] > 2.0),
                    "loses_by_gt_1_seed_std": bool(best_base["seed_std_margin"] < -1.0),
                    "min_seeds_90pct_power_holm10": _min_seeds_for_power(best_base["cohens_dz"], n_comparisons=10),
                }

    n_beats_2std = sum(1 for v in gate2_per_dataset.values() if v["beats_by_gt_2_seed_std"])
    any_loss_1std = any(v["loses_by_gt_1_seed_std"] for v in gate2_per_dataset.values())
    gate2_verdict = "PASS" if (n_beats_2std >= 2 and not any_loss_1std) else "FAIL"

    # Recommended Colab seed count from power analysis (clamped to practical >= 5 seeds).
    power_seeds = [v["min_seeds_90pct_power_holm10"] for v in gate2_per_dataset.values() if v["seed_std_margin"] > 0]
    recommended_colab_seeds = max(5, min(10, max(power_seeds) if power_seeds else 5))

    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "git_hash": _git_hash(),
        "data_fingerprints": {
            ds: {
                "train_sha256": manifest["files"][f"processed/{ds}/train.parquet"],
                "val_sha256": manifest["files"][f"processed/{ds}/val.parquet"],
            }
            for ds in DATASETS
        },
        "primary_candidate": primary_cand,
        "model_config": PILOT_PRESET_CFG,
        "n_seeds": len(PILOT_SEEDS),
        "n_total_runs": len(runs_df),
        "gate2": {
            "verdict": gate2_verdict,
            "datasets_beating_best_baseline_by_gt_2_seed_std": n_beats_2std,
            "any_dataset_losing_by_gt_1_seed_std": any_loss_1std,
            "per_dataset": gate2_per_dataset,
            "recommended_colab_seeds_90pct_power": recommended_colab_seeds,
        },
        "regimes": stats_by_regime,
    }
    (out_dir / "stage2_pilot_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Render clean deterministic Markdown report.
    lines = [
        "# Stage 2 CPU Pilot & Gate 2 Kill-Test Report (1.23M Params, 10 Seeds)",
        "",
        f"- **Generated:** `{report['generated_at']}`",
        f"- **Git Hash:** `{report['git_hash']}`",
        f"- **Primary Pre-Selected Candidate (from selection split):** `{primary_cand}`",
        f"- **Model Size:** `1.23M` non-embedding body params (`d_model=160, n_layers=4, n_heads=4, d_ff=640`), `10` seeds (`42..51`), `{len(runs_df)}` total runs",
        f"- **Gate 2 Verdict:** **`{gate2_verdict}`** (`{n_beats_2std}/3` datasets > 2 seed-std over best-tuned baseline; any loss > 1 seed-std: `{any_loss_1std}`)",
        f"- **Power Analysis (90% power, Holm alpha=0.05/10):** Recommended Colab one-shot seed count = **`{recommended_colab_seeds}` seeds**",
        "",
        "## Gate 2 Head-to-Head vs. Best-Tuned External Baseline (Iso-FLOPs 1.0e12, 10 Seeds)",
        "",
        "| Dataset | Candidate (`val_bp_atom`) | Best-Tuned Baseline (`val_bp_atom`) | Gain (bpa) | Seed-Std Margin | Paired Cohen d_z | Holm p_adj | Min Seeds (90% pwr) | Gate 2 |",
        "|---|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for ds in DATASETS:
        g = gate2_per_dataset[ds]
        lines.append(
            f"| `{ds}` | `{g['primary_candidate']}` `{g['cand_mean']:.4f} +/- {g['cand_std']:.4f}` | "
            f"`{g['best_baseline']}` `{g['best_base_mean']:.4f} +/- {g['best_base_std']:.4f}` | "
            f"`{g['gain_bpa']:+.4f}` | **`{g['seed_std_margin']:+.2f}`** | `{g['cohens_dz']:+.2f}` | "
            f"`{g['p_holm']:.2e}` | `{g['min_seeds_90pct_power_holm10']}` | "
            f"{'PASS' if g['beats_by_gt_2_seed_std'] else ('FAIL-LOSS' if g['loses_by_gt_1_seed_std'] else 'BELOW 2-STD')} |"
        )

    for regime in ("iso_flops", "iso_data"):
        lines.extend(["", f"## Full Leaderboard — `{regime}` (10 Seeds)", ""])
        for ds in DATASETS:
            if ds not in stats_by_regime[regime]:
                continue
            lines.append(f"### {ds} (`{regime}`)")
            lines.append("| Rank | Arm | val_bp_atom (mean +/- std) | Fertility | Seq Len | Vocab | LR | BT | Mean FLOPs | Val UNK |")
            lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|")
            for rk, r in enumerate(stats_by_regime[regime][ds]["leaderboard"], 1):
                lines.append(
                    f"| {rk} | `{r['arm']}` | `{r['mean']:.4f} +/- {r['std']:.4f}` | {r['fertility']:.3f} | "
                    f"{r['mean_seq_len']:.1f} | {int(r['vocab_size'])} | {r['lr']:.0e} | {int(r['batch_tokens'])} | "
                    f"{r['mean_flops']:.2e} | {r['val_unk']:.5f} |"
                )
            lines.append("")

    (out_dir / "stage2_pilot_report.md").write_text("\n".join(lines), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--iso-flops", type=float, default=1.0e12)
    parser.add_argument("--iso-data-mols", type=int, default=5000)
    parser.add_argument("--train-limit", type=int, default=15000)
    parser.add_argument("--val-limit", type=int, default=2000)
    parser.add_argument("--out-dir", type=str, default="experiments/results/stage2_v3")
    args = parser.parse_args()

    out_dir = REPO_ROOT / args.out_dir
    frozen_path = out_dir / "stage2_selection_frozen.json"
    frozen_cfg = json.loads(frozen_path.read_text(encoding="utf-8"))
    primary_cand = str(frozen_cfg["winning_candidate_family"])

    iso_data_arms = {
        primary_cand,
        "lifo_atomic",
        "lifo_pure",
        "bpe_canon",
        "bpe_canon_vocab_matched",
        "bpe_canon_length_matched",
        "deepsmiles_bpe",
        "spe",
        "smiles_regex",
        "canonical",
        "randomized",
    }

    jobs = []
    for ds in DATASETS:
        for arm_name, arm_cfg in frozen_cfg["frozen_arms"][ds].items():
            jobs.append(
                (
                    ds,
                    arm_name,
                    arm_cfg,
                    args.iso_flops,
                    args.iso_data_mols,
                    arm_name in iso_data_arms,
                    args.train_limit,
                    args.val_limit,
                    PILOT_SEEDS,
                )
            )

    print(
        f"[stage2B] Launching {len(jobs)} (dataset, arm) jobs x 10 seeds across {args.workers} workers...",
        flush=True,
    )
    t0 = time.perf_counter()
    all_rows: List[Dict[str, Any]] = []
    done = 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(_pilot_arm_worker, j): (j[0], j[1]) for j in jobs}
        for fut in concurrent.futures.as_completed(futs):
            ds, arm = futs[fut]
            part = fut.result()
            all_rows.extend(part)
            done += 1
            if done % 6 == 0 or done == len(jobs):
                flops_bp = [x["val_bp_atom"] for x in part if x["regime"] == "iso_flops"]
                print(
                    f"[stage2B] {done}/{len(jobs)} arms done ({time.perf_counter()-t0:.1f}s) | "
                    f"latest: {ds}/{arm} iso_flops={np.mean(flops_bp):.4f}+/-{np.std(flops_bp, ddof=1):.4f}",
                    flush=True,
                )

    runs_df = pd.DataFrame(all_rows).sort_values(["regime", "dataset", "arm", "seed"]).reset_index(drop=True)
    runs_df.to_csv(out_dir / "stage2_pilot_runs.csv", index=False)
    report = build_report(runs_df, frozen_cfg, out_dir)
    print(
        f"[stage2B] DONE in {time.perf_counter()-t0:.1f}s | Gate 2 Verdict: {report['gate2']['verdict']}",
        flush=True,
    )
    print(json.dumps(report["gate2"], indent=2), flush=True)


if __name__ == "__main__":
    main()
