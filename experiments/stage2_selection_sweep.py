"""Stage 2A: Strictly Train-Carved Selection-Split Vocab Sweep & Fair Hparam Freeze.

NEVER reads ``val.parquet`` or ``data/locked_test/``. For each dataset (QM9,
ZINC250k, Macrocycles), carves a Bemis-Murcko scaffold-disjoint
``(sel_train, sel_val)`` strictly from ``train.parquet`` and runs:

1. **Vocab-Size Sweep** over ``V in {256, 384, 512, 1024, 2048, 4096}`` for EVERY
   learned-vocab method (``molwarp_v3_mi``, ``molwarp_v3_mi_uncap``,
   ``molwarp_v3_freq``, ``bpe_canon``, ``spe``, ``ape``, ``smirk_gpe``,
   ``deepsmiles_bpe``, ``deepsmiles_rings_bpe``, ``unigram_canon``) to pick each
   method's BEST ``V*`` strictly on ``sel_val``.
2. **Fair Per-Tokenizer LR x Batch-Tokens Grid** (``lr in {3e-4, 1e-3, 3e-3}`` x
   ``batch_tokens in {512, 1024}``) on a ``1.23M``-body-param Transformer
   (``d_model=160, n_layers=4, n_heads=4, d_ff=640``) across all 19 Stage 2 arms
   (including length-matched and vocab-matched ``bpe_canon`` controls!).
3. Freezes ``experiments/results/stage2_v3/stage2_selection_frozen.json`` for
   zero-tuning execution of the 10-seed Stage 2 CPU pilot (``stage2_cpu_pilot.py``).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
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
from rdkit import Chem, rdBase
from scipy.stats import kendalltau

from experiments.stage1_metric_validity import (
    _build_token_id_map,
    _encode_ids,
    _train_single_causal_lm,
)
from molwarp.baselines_v3 import get_v3_tokenizer
from molwarp.models.transformer import MolWarpTransformer
from molwarp.tokenizer_v3 import MolWarpV3Tokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("qm9", "zinc250k", "macrocycles")
PILOT_PRESET_NAME = "pilot_1.2m"
PILOT_PRESET_CFG = {
    "d_model": 160,
    "n_layers": 4,
    "n_heads": 4,
    "d_ff": 640,
    "max_seq_len": 512,
}
MolWarpTransformer.PRESETS[PILOT_PRESET_NAME] = PILOT_PRESET_CFG

VOCAB_SWEEP_GRID = (256, 384, 512, 1024, 2048, 4096)
LEARNED_FAMILIES = (
    "molwarp_v3_mi",
    "molwarp_v3_mi_uncap",
    "molwarp_v3_freq",
    "bpe_canon",
    "spe",
    "ape",
    "smirk_gpe",
    "deepsmiles_bpe",
    "unigram_canon",
)
FIXED_ARMS = (
    "lifo_atomic",
    "lifo_pure",
    "canonical",
    "smiles_regex",
    "deepsmiles_rings",
    "deepsmiles_full",
    "selfies",
    "safe",
    "ais_ucak",
    "rcm",
    "randomized",
)
LR_GRID = (3e-4, 1e-3, 3e-3)
BT_GRID = (512, 1024)


def _git_hash() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except Exception:
        return "unknown"


def carve_train_selection_split(
    dataset: str,
    *,
    n_train: int = 8000,
    n_val: int = 1000,
    split_seed: int = 2027,
) -> Tuple[List[str], List[int], List[str], List[int]]:
    """Carve a Bemis-Murcko scaffold-disjoint selection split strictly from train.parquet."""

    df = pd.read_parquet(REPO_ROOT / "data" / "processed" / dataset / "train.parquet")
    scaf_col = "scaffold" if "scaffold" in df.columns else "generic_scaffold"
    scafs = sorted(df[scaf_col].astype(str).unique().tolist())
    rng = np.random.default_rng(split_seed)
    rng.shuffle(scafs)
    cut = int(0.85 * len(scafs))
    tr_scafs = set(scafs[:cut])
    df_tr = df[df[scaf_col].astype(str).isin(tr_scafs)]
    df_va = df[~df[scaf_col].astype(str).isin(tr_scafs)]

    tr_idx = np.sort(rng.choice(len(df_tr), size=min(n_train, len(df_tr)), replace=False))
    va_idx = np.sort(rng.choice(len(df_va), size=min(n_val, len(df_va)), replace=False))
    df_tr_s = df_tr.iloc[tr_idx]
    df_va_s = df_va.iloc[va_idx]

    col = "canonical_smiles" if "canonical_smiles" in df.columns else "smiles"
    s_tr = df_tr_s[col].astype(str).tolist()
    s_va = df_va_s[col].astype(str).tolist()
    a_tr = [int(x) for x in df_tr_s["n_heavy_atoms"].tolist()]
    a_va = [int(x) for x in df_va_s["n_heavy_atoms"].tolist()]
    return s_tr, a_tr, s_va, a_va


def build_stage2_tokenizer(
    family: str,
    train_smiles: Sequence[str],
    *,
    vocab_limit: Optional[int] = None,
    seed: int = 42,
) -> Any:
    """Factory covering all Stage 2 candidate & baseline tokenizers."""

    fam = family.strip().lower()
    v = int(vocab_limit) if vocab_limit is not None else 384
    if fam == "molwarp_v3_mi":
        return MolWarpV3Tokenizer(
            corpus=train_smiles,
            vocab_limit=v,
            merge_objective="mi",
            max_heavy_atoms=2,
            atomic_brackets=True,
            name=f"molwarp_v3_mi_{v}",
        )
    if fam == "molwarp_v3_mi_uncap":
        return MolWarpV3Tokenizer(
            corpus=train_smiles,
            vocab_limit=v,
            merge_objective="mi",
            max_heavy_atoms=None,
            atomic_brackets=True,
            name=f"molwarp_v3_mi_uncap_{v}",
        )
    if fam == "molwarp_v3_freq":
        return MolWarpV3Tokenizer(
            corpus=train_smiles,
            vocab_limit=v,
            merge_objective="freq",
            max_heavy_atoms=2,
            atomic_brackets=True,
            name=f"molwarp_v3_freq_{v}",
        )
    if fam in ("bpe_canon", "spe", "ape", "smirk_gpe", "deepsmiles_bpe", "deepsmiles_rings_bpe", "unigram_canon"):
        return get_v3_tokenizer(f"{fam}_{v}", train_smiles=train_smiles, seed=seed)
    return get_v3_tokenizer(fam, train_smiles=train_smiles, seed=seed)


def _encode_split(tok: Any, family: str, smiles: Sequence[str], is_train: bool, seed: int = 42) -> List[List[str]]:
    if family == "randomized":
        if is_train:
            return [tok.encode(s, fold=(i + seed) % 10) for i, s in enumerate(smiles)]
        return [tok.encode(s, fold=0) for s in smiles]
    return [tok.encode(s) for s in smiles]


def _vocab_sweep_worker(args: Tuple[str, str, Sequence[int], float]) -> List[Dict[str, Any]]:
    dataset, family, v_grid, iso_flops = args
    rdBase.DisableLog("rdApp.*")
    torch.set_num_threads(2)
    MolWarpTransformer.PRESETS[PILOT_PRESET_NAME] = PILOT_PRESET_CFG

    s_tr, a_tr, s_va, a_va = carve_train_selection_split(dataset)
    out: List[Dict[str, Any]] = []
    for v in v_grid:
        # Unigram EM is slower at 4096; cap Unigram sweep at 2048.
        if family == "unigram_canon" and v > 2048:
            continue
        tok = build_stage2_tokenizer(family, s_tr, vocab_limit=v, seed=42)
        tr_seqs = _encode_split(tok, family, s_tr, is_train=True)
        va_seqs = _encode_split(tok, family, s_va, is_train=False)
        id_map = _build_token_id_map(tok, tr_seqs, tok_name=family)
        tr_ex, *_ = _encode_ids(tr_seqs, a_tr, id_map)
        va_ex, val_unk, val_tot, _ = _encode_ids(va_seqs, a_va, id_map)
        res = _train_single_causal_lm(
            tr_ex,
            va_ex,
            vocab_size=len(id_map),
            pad_id=id_map["<pad>"],
            preset=PILOT_PRESET_NAME,
            iso_flops=iso_flops,
            batch_tokens=512,
            micro_batch_size=16,
            lr=1e-3,
            seed=42,
        )
        fert = sum(len(x) for x in va_seqs) / max(sum(a_va), 1)
        out.append(
            {
                "dataset": dataset,
                "family": family,
                "vocab_limit": int(v),
                "actual_vocab_size": len(id_map),
                "fertility": float(fert),
                "sel_val_bp_atom": float(res["val_bp_atom"]),
                "val_unk_rate": float(val_unk / max(val_tot, 1)),
                "steps": int(res["optimizer_steps"]),
                "total_flops": float(res["total_flops"]),
            }
        )
    return out


def _hparam_grid_worker(
    args: Tuple[str, str, Optional[int], str, float]
) -> List[Dict[str, Any]]:
    dataset, arm_name, vocab_limit, family, iso_flops = args
    rdBase.DisableLog("rdApp.*")
    torch.set_num_threads(2)
    MolWarpTransformer.PRESETS[PILOT_PRESET_NAME] = PILOT_PRESET_CFG

    s_tr, a_tr, s_va, a_va = carve_train_selection_split(dataset)
    tok = build_stage2_tokenizer(family, s_tr, vocab_limit=vocab_limit, seed=42)
    tr_seqs = _encode_split(tok, family, s_tr, is_train=True)
    va_seqs = _encode_split(tok, family, s_va, is_train=False)
    id_map = _build_token_id_map(tok, tr_seqs, tok_name=family)
    tr_ex, *_ = _encode_ids(tr_seqs, a_tr, id_map)
    va_ex, val_unk, val_tot, _ = _encode_ids(va_seqs, a_va, id_map)
    fert = sum(len(x) for x in va_seqs) / max(sum(a_va), 1)

    rows: List[Dict[str, Any]] = []
    for lr in LR_GRID:
        for bt in BT_GRID:
            res = _train_single_causal_lm(
                tr_ex,
                va_ex,
                vocab_size=len(id_map),
                pad_id=id_map["<pad>"],
                preset=PILOT_PRESET_NAME,
                iso_flops=iso_flops,
                batch_tokens=bt,
                micro_batch_size=16,
                lr=lr,
                seed=42,
            )
            rows.append(
                {
                    "dataset": dataset,
                    "arm": arm_name,
                    "family": family,
                    "vocab_limit": int(vocab_limit) if vocab_limit is not None else -1,
                    "actual_vocab_size": len(id_map),
                    "fertility": float(fert),
                    "lr": float(lr),
                    "batch_tokens": int(bt),
                    "sel_val_bp_atom": float(res["val_bp_atom"]),
                    "val_unk_rate": float(val_unk / max(val_tot, 1)),
                    "steps": int(res["optimizer_steps"]),
                }
            )
    return rows


def _find_length_matched_bpe_vocab(dataset: str, target_fertility: float) -> int:
    """Find the canonical BPE vocab_limit whose selection fertility best matches target_fertility."""

    s_tr, _a_tr, s_va, a_va = carve_train_selection_split(dataset)
    denom = max(sum(a_va), 1)
    best_v = 256
    best_diff = 1e9
    for v in (192, 224, 256, 288, 320, 384, 448, 512, 640, 768, 1024):
        tok = build_stage2_tokenizer("bpe_canon", s_tr, vocab_limit=v)
        va_seqs = [tok.encode(s) for s in s_va]
        fert = sum(len(x) for x in va_seqs) / denom
        diff = abs(fert - target_fertility)
        if diff < best_diff:
            best_diff = diff
            best_v = v
    return best_v


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--iso-flops", type=float, default=6.0e11)
    parser.add_argument("--out-dir", type=str, default="experiments/results/stage2_v3")
    args = parser.parse_args()

    out_dir = REPO_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    # Step 1: Vocab-size sweep across ALL learned-vocab families on selection split.
    v_jobs = [(ds, fam, VOCAB_SWEEP_GRID, args.iso_flops) for ds in DATASETS for fam in LEARNED_FAMILIES]
    print(f"[stage2A] Step 1: Vocab sweep ({len(v_jobs)} jobs) across {args.workers} workers...", flush=True)
    v_rows: List[Dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        for part in pool.map(_vocab_sweep_worker, v_jobs):
            v_rows.extend(part)
    v_df = pd.DataFrame(v_rows).sort_values(["dataset", "family", "vocab_limit"])
    v_df.to_csv(out_dir / "stage2_vocab_sweep.csv", index=False)
    print(f"[stage2A] Step 1 done in {time.perf_counter()-t0:.1f}s ({len(v_df)} runs)", flush=True)

    # Pick each learned family's BEST V* per dataset strictly on sel_val!
    best_v: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for (ds, fam), grp in v_df.groupby(["dataset", "family"]):
        row = grp.sort_values("sel_val_bp_atom").iloc[0]
        best_v[(ds, fam)] = {
            "vocab_limit": int(row["vocab_limit"]),
            "actual_vocab_size": int(row["actual_vocab_size"]),
            "fertility": float(row["fertility"]),
            "sel_val_bp_atom": float(row["sel_val_bp_atom"]),
        }

    # Pick the single winning MolWarpV3 candidate design strictly on selection split (lowest mean sel_val across 3 datasets).
    cand_means = {}
    for cfam in ("molwarp_v3_mi", "molwarp_v3_mi_uncap", "molwarp_v3_freq"):
        cand_means[cfam] = float(np.mean([best_v[(ds, cfam)]["sel_val_bp_atom"] for ds in DATASETS]))
    winning_cand_family = min(cand_means, key=cand_means.get)
    print(f"[stage2A] Selection-split candidate comparison: {cand_means} -> winner={winning_cand_family}", flush=True)

    # Build Step 2 fair LR x batch_tokens grid jobs across ALL arms + vocab-matched & length-matched BPE controls!
    hp_jobs: List[Tuple[str, str, Optional[int], str, float]] = []
    for ds in DATASETS:
        win_v = best_v[(ds, winning_cand_family)]["vocab_limit"]
        win_fert = best_v[(ds, winning_cand_family)]["fertility"]
        lm_v = _find_length_matched_bpe_vocab(ds, win_fert)

        for fam in LEARNED_FAMILIES:
            hp_jobs.append((ds, fam, best_v[(ds, fam)]["vocab_limit"], fam, args.iso_flops))
        hp_jobs.append((ds, "bpe_canon_vocab_matched", win_v, "bpe_canon", args.iso_flops))
        hp_jobs.append((ds, "bpe_canon_length_matched", lm_v, "bpe_canon", args.iso_flops))
        for fam in FIXED_ARMS:
            hp_jobs.append((ds, fam, None, fam, args.iso_flops))

    print(f"[stage2A] Step 2: Fair LR x batch_tokens grid ({len(hp_jobs)} arms x 6 configs = {len(hp_jobs)*6} runs)...", flush=True)
    hp_rows: List[Dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        for part in pool.map(_hparam_grid_worker, hp_jobs):
            hp_rows.extend(part)
    hp_df = pd.DataFrame(hp_rows).sort_values(["dataset", "arm", "lr", "batch_tokens"])
    hp_df.to_csv(out_dir / "stage2_hparam_grid.csv", index=False)

    # Freeze best (vocab_limit, lr, batch_tokens) per (dataset, arm) & log LR rank-flip tau!
    frozen: Dict[str, Any] = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "git_hash": _git_hash(),
        "model_preset": PILOT_PRESET_NAME,
        "model_config": PILOT_PRESET_CFG,
        "selection_iso_flops": float(args.iso_flops),
        "winning_candidate_family": winning_cand_family,
        "candidate_selection_means": cand_means,
        "rank_flip_audit": {},
        "frozen_arms": {},
    }
    for ds in DATASETS:
        sub = hp_df[hp_df["dataset"] == ds]
        frozen["frozen_arms"][ds] = {}
        for arm, grp in sub.groupby("arm"):
            best_row = grp.sort_values("sel_val_bp_atom").iloc[0]
            frozen["frozen_arms"][ds][arm] = {
                "family": str(best_row["family"]),
                "vocab_limit": None if int(best_row["vocab_limit"]) < 0 else int(best_row["vocab_limit"]),
                "actual_vocab_size": int(best_row["actual_vocab_size"]),
                "fertility": float(best_row["fertility"]),
                "lr": float(best_row["lr"]),
                "batch_tokens": int(best_row["batch_tokens"]),
                "sel_val_bp_atom": float(best_row["sel_val_bp_atom"]),
            }
        # Rank flip check between lr=3e-4 and lr=3e-3 at batch_tokens=512.
        piv = sub[sub["batch_tokens"] == 512].pivot(index="arm", columns="lr", values="sel_val_bp_atom").dropna()
        tau = float(kendalltau(piv[3e-4], piv[3e-3])[0]) if len(piv) >= 3 else float("nan")
        frozen["rank_flip_audit"][ds] = {"kendall_tau_3e-4_vs_3e-3": tau}

    (out_dir / "stage2_selection_frozen.json").write_text(json.dumps(frozen, indent=2), encoding="utf-8")
    print(f"[stage2A] COMPLETE in {time.perf_counter()-t0:.1f}s -> {out_dir / 'stage2_selection_frozen.json'}", flush=True)
    for ds in DATASETS:
        ranked = sorted(frozen["frozen_arms"][ds].items(), key=lambda kv: kv[1]["sel_val_bp_atom"])
        print(f"  [{ds}] top-6 on selection split (tau={frozen['rank_flip_audit'][ds]['kendall_tau_3e-4_vs_3e-3']:.3f}):", flush=True)
        for rank_i, (arm, cfg) in enumerate(ranked[:6], 1):
            print(f"    #{rank_i} {arm:26s} bp={cfg['sel_val_bp_atom']:.4f} V={cfg['actual_vocab_size']} lr={cfg['lr']} bt={cfg['batch_tokens']} fert={cfg['fertility']:.3f}", flush=True)


if __name__ == "__main__":
    main()
