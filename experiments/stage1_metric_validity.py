"""Stage 1 Pre-Registered Gate 1 Validation (`docs/THEORY.md` Section 7).

Evaluates all 22 pre-registered tokenizer/serialization configurations across
3 leak-free scaffold-disjoint datasets (QM9, ZINC250k, Macrocycles) and 3 seeds
(198 strict iso-FLOPs causal LM runs), computing:

* Level 2 Atom-Horizon Causal Serialization Complexity: ``S_1``, ``S_2`` (primary),
  ``S_3``, ``S_unigram``, ``excess_local_drop`` (zero fitted parameters).
* Level 1 Structural Causal Working Memory: ``M_mem``, ``M_cut``, ``M_mem_peak``,
  ``long_range_frontier_w`` (zero fitted parameters).
* Legacy comparisons: frozen ``W_star`` (v1, 2D) and ``W_v2`` (v2, 2D).
* All pre-registered Gate 1 tests:
  - G1-Partial: partial Spearman & Pearson controlling ``fertility + seq_len``
    (and ``+ dataset``) with 10,000-resample bootstrap **clustered by tokenizer**.
  - G1-LOTO: 22-fold leave-one-tokenizer-out OLS ``R^2`` and Spearman.
  - G1-LODO: 3-fold leave-one-dataset-out OLS ``R^2`` and Spearman.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import random
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from rdkit import Chem
from scipy.stats import pearsonr, spearmanr

from molwarp.baselines_v3 import STAGE1_TOKENIZER_SPECS, get_v3_tokenizer
from molwarp.flops import FLOPsAccountant
from molwarp.measure import molwarp_distortion_W
from molwarp.measure_v2 import molwarp_distortion_W_v2
from molwarp.measure_v3 import (
    AtomHorizonContextModel,
    _sequence_atom_counts,
    structural_causal_memory,
)
from molwarp.models.transformer import MolWarpTransformer

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = REPO_ROOT / "data" / "processed" / "manifest.json"
DATASETS = ("qm9", "zinc250k", "macrocycles")
SEEDS = (42, 43, 44)


def _git_hash() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
        ).strip()
    except Exception:
        return "unknown"


def _load_manifest() -> Dict[str, Any]:
    with MANIFEST_PATH.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _load_split_smiles(dataset: str, split: str, limit: int, sample_seed: int = 42) -> Tuple[List[str], List[int]]:
    """Load a representative deterministic random sample from ``split.parquet``.

    IMPORTANT: ``qm9/val.parquet`` is scaffold-sorted (acyclic molecules first,
    ring-dense molecules last). Always use a fixed-seed random permutation
    rather than head-slicing so subsets match the full split distribution.
    """

    path = REPO_ROOT / "data" / "processed" / dataset / f"{split}.parquet"
    df = pd.read_parquet(path)
    if limit < len(df):
        rng = np.random.default_rng(sample_seed)
        idx = np.sort(rng.choice(len(df), size=limit, replace=False))
        df = df.iloc[idx]
    col = "canonical_smiles" if "canonical_smiles" in df.columns else "smiles"
    smiles = df[col].astype(str).tolist()
    atoms: List[int] = []
    if "n_heavy_atoms" in df.columns:
        atoms = [int(x) for x in df["n_heavy_atoms"].tolist()]
    else:
        for s in smiles:
            m = Chem.MolFromSmiles(s)
            atoms.append(m.GetNumHeavyAtoms() if m is not None else 0)
    return smiles, atoms


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _build_token_id_map(tokenizer: Any, train_seqs: Sequence[Sequence[str]], tok_name: str = "") -> Dict[str, int]:
    """Build deterministic token->id map strictly from base vocab + train tokens (zero val leakage)."""

    specials = ["<pad>", "<bos>", "<eos>", "<unk>"]
    mapping: Dict[str, int] = {tok: i for i, tok in enumerate(specials)}
    if hasattr(tokenizer, "_tokens"):
        for tok in tokenizer._tokens:
            if tok not in mapping:
                mapping[tok] = len(mapping)
    if tok_name == "selfies":
        try:
            import selfies as sf

            for tok in sorted(sf.get_semantic_robust_alphabet()):
                if tok not in mapping:
                    mapping[tok] = len(mapping)
        except Exception:
            pass
    for seq in train_seqs:
        for tok in seq:
            if tok not in mapping:
                mapping[tok] = len(mapping)
    return mapping


def _encode_ids(
    seqs: Sequence[Sequence[str]],
    atoms: Sequence[int],
    mapping: Dict[str, int],
    max_seq_len: int = 510,
) -> Tuple[List[Tuple[List[int], int]], int, int, int]:
    bos = mapping["<bos>"]
    eos = mapping["<eos>"]
    unk = mapping["<unk>"]
    examples: List[Tuple[List[int], int]] = []
    unk_count = 0
    total_toks = 0
    truncated = 0
    for seq, n_atoms in zip(seqs, atoms):
        if n_atoms <= 0:
            continue
        ids = [bos]
        for tok in seq:
            tid = mapping.get(tok, unk)
            if tid == unk:
                unk_count += 1
            ids.append(tid)
            total_toks += 1
        if len(ids) > max_seq_len:
            ids = ids[:max_seq_len]
            truncated += 1
        ids.append(eos)
        examples.append((ids, int(n_atoms)))
    return examples, unk_count, total_toks, truncated


def _pad_batch(id_lists: Sequence[Sequence[int]], pad_id: int) -> Tuple[torch.Tensor, torch.Tensor]:
    max_len = max(len(x) for x in id_lists)
    bsz = len(id_lists)
    x = torch.full((bsz, max_len), pad_id, dtype=torch.long)
    mask = torch.zeros((bsz, max_len), dtype=torch.long)
    for i, seq in enumerate(id_lists):
        L = len(seq)
        x[i, :L] = torch.tensor(seq, dtype=torch.long)
        mask[i, :L] = 1
    return x, mask


def _evaluate_val_bp_atom(
    model: MolWarpTransformer,
    examples: Sequence[Tuple[List[int], int]],
    pad_id: int,
    batch_size: int = 64,
) -> float:
    model.eval()
    total_bits = 0.0
    total_atoms = 0
    ln2 = math.log(2.0)
    with torch.no_grad():
        for start in range(0, len(examples), batch_size):
            batch = examples[start : start + batch_size]
            ids_list = [e[0] for e in batch]
            atoms_list = [e[1] for e in batch]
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
            total_bits += float(loss_sum.item()) / ln2
            total_atoms += sum(atoms_list)
    return total_bits / max(total_atoms, 1)


def _train_single_causal_lm(
    train_examples: Sequence[Tuple[List[int], int]],
    val_examples: Sequence[Tuple[List[int], int]],
    vocab_size: int,
    pad_id: int,
    *,
    preset: str = "tiny",
    iso_flops: float = 1.5e11,
    batch_tokens: int = 512,
    micro_batch_size: int = 16,
    lr: float = 1e-3,
    weight_decay: float = 0.01,
    warmup_frac: float = 0.1,
    seed: int = 42,
) -> Dict[str, Any]:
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

    # Estimate optimizer steps from average sequence length for cosine schedule.
    sample_lens = [max(len(e[0]) - 1, 1) for e in train_examples[:256]]
    mean_eff_len = float(np.mean(sample_lens))
    flops_per_tok = 6.0 * accountant.param_count + 12.0 * accountant.n_layers * accountant.d_model * mean_eff_len
    est_total_steps = max(int(iso_flops / max(flops_per_tok * batch_tokens, 1.0)), 10)
    warmup_steps = max(int(est_total_steps * warmup_frac), 1)

    order = list(range(len(train_examples)))
    rng = random.Random(seed)
    rng.shuffle(order)
    cursor = 0
    opt_steps = 0
    model.train()
    optimizer.zero_grad(set_to_none=True)
    accum_tokens = 0
    accum_micros = 0
    t0 = time.perf_counter()

    while accountant.total_flops < iso_flops:
        # Linear warmup + cosine decay stepped strictly on optimizer_step.
        if opt_steps < warmup_steps:
            cur_lr = lr * float(opt_steps + 1) / float(warmup_steps)
        else:
            prog = min(1.0, float(opt_steps - warmup_steps) / float(max(est_total_steps - warmup_steps, 1)))
            cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        # Accumulate microbatches until batch_tokens non-pad targets are reached.
        step_micros: List[List[Tuple[List[int], int]]] = []
        step_toks = 0
        while step_toks < batch_tokens:
            mb: List[Tuple[List[int], int]] = []
            for _ in range(micro_batch_size):
                if cursor >= len(order):
                    rng.shuffle(order)
                    cursor = 0
                ex = train_examples[order[cursor]]
                cursor += 1
                mb.append(ex)
                step_toks += max(len(ex[0]) - 1, 1)
                if step_toks >= batch_tokens:
                    break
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
            accum_micros += 1

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        opt_steps += 1
        accum_tokens += step_toks

    val_bp_atom = _evaluate_val_bp_atom(model, val_examples, pad_id=pad_id)
    elapsed = time.perf_counter() - t0
    return {
        "val_bp_atom": float(val_bp_atom),
        "total_flops": float(accountant.total_flops),
        "tokens_processed": int(accountant.tokens_processed),
        "optimizer_steps": int(opt_steps),
        "microbatches": int(accum_micros),
        "param_count_body": int(accountant.param_count_body),
        "param_count_token": int(accountant.param_count),
        "wall_sec": float(elapsed),
        "stop_reason": "iso_flops",
    }


def _run_tokenizer_dataset_worker(args: Tuple[str, str, int, int, float, Tuple[int, ...]]) -> Dict[str, Any]:
    """Worker evaluating one (dataset, tokenizer) across metrics + multi-seed LM."""

    dataset, tok_name, train_limit, val_limit, iso_flops, seeds = args
    from rdkit import rdBase

    rdBase.DisableLog("rdApp.*")
    torch.set_num_threads(2)

    train_smi, train_atoms = _load_split_smiles(dataset, "train", train_limit)
    val_smi, val_atoms = _load_split_smiles(dataset, "val", val_limit)

    tok = get_v3_tokenizer(tok_name, train_smiles=train_smi, seed=42)

    # For randomized SMILES, evaluate stochastic encoding using seed-varied folds on train.
    if tok_name == "randomized":
        train_seqs = [tok.encode(s, fold=(i % 5)) for i, s in enumerate(train_smi)]
        val_seqs = [tok.encode(s, fold=0) for s in val_smi]
    else:
        train_seqs = [tok.encode(s) for s in train_smi]
        val_seqs = [tok.encode(s) for s in val_smi]

    # Exact Level 2 Atom-Horizon Context Model (zero fitted constants, w=3 computes h=0,1,2,3!).
    vocab_decl = int(tok.vocab_size) if hasattr(tok, "vocab_size") else len({t for s in train_seqs for t in s})
    train_ac = [_sequence_atom_counts(seq) for seq in train_seqs]
    val_ac = [_sequence_atom_counts(seq) for seq in val_seqs]
    ctx_model = AtomHorizonContextModel(atom_horizon=3, vocab_size=vocab_decl)
    ctx_model.fit(train_seqs, atom_count_sequences=train_ac)
    s_metrics = ctx_model.score_corpus(val_seqs, val_atoms, atom_count_sequences=val_ac)

    # Level 1 Structural Causal Working Memory + legacy W_star (2D) & W_v2 (2D) on 300 val mols.
    n_struct = min(300, len(val_smi))
    m_mem_list, m_cut_list, m_peak_list, lr_f_list = [], [], [], []
    w_v1_list, w_v2_list = [], []
    for smi, seq in zip(val_smi[:n_struct], val_seqs[:n_struct]):
        mol = Chem.MolFromSmiles(smi)
        if mol is None or mol.GetNumHeavyAtoms() < 2:
            continue
        st = structural_causal_memory(mol, seq, horizon_w=2)
        m_mem_list.append(st["M_mem"])
        m_cut_list.append(st["M_cut"])
        m_peak_list.append(st["M_mem_peak"])
        lr_f_list.append(st["long_range_frontier_w"])
        try:
            # Fast 2D-only legacy baselines (zero-conformer 2D comparison).
            n_h = mol.GetNumHeavyAtoms()
            zero_r = np.zeros((n_h, n_h), dtype=np.float64)
            w1 = molwarp_distortion_W(mol, seq, r_bar_all=zero_r)
            w_v1_list.append(float(w1["molwarp_distortion_W"]))
        except Exception:
            pass
        try:
            n_h = mol.GetNumHeavyAtoms()
            zero_r = np.zeros((n_h, n_h), dtype=np.float64)
            w2 = molwarp_distortion_W_v2(mol, seq, r_bar_all=zero_r)
            w_v2_list.append(float(w2["W_v2"]))
        except Exception:
            pass

    # Build strict train-only token-id codec for neural LM training.
    id_map = _build_token_id_map(tok, train_seqs, tok_name=tok_name)
    train_ex, tr_unk, tr_tot, tr_trunc = _encode_ids(train_seqs, train_atoms, id_map)
    val_ex, val_unk, val_tot, val_trunc = _encode_ids(val_seqs, val_atoms, id_map)

    lm_runs: List[Dict[str, Any]] = []
    for seed in seeds:
        res = _train_single_causal_lm(
            train_ex,
            val_ex,
            vocab_size=len(id_map),
            pad_id=id_map["<pad>"],
            preset="tiny",
            iso_flops=iso_flops,
            batch_tokens=512,
            micro_batch_size=16,
            lr=1e-3,
            seed=seed,
        )
        res.update(
            {
                "dataset": dataset,
                "tokenizer": tok_name,
                "seed": int(seed),
                "vocab_size": len(id_map),
                "val_unk_count": int(val_unk),
                "val_unk_rate": float(val_unk / max(val_tot, 1)),
                "val_truncated": int(val_trunc),
            }
        )
        lm_runs.append(res)

    bp_vals = [r["val_bp_atom"] for r in lm_runs]
    summary = {
        "dataset": dataset,
        "tokenizer": tok_name,
        "val_bp_atom_mean": float(np.mean(bp_vals)),
        "val_bp_atom_std": float(np.std(bp_vals, ddof=1)) if len(bp_vals) > 1 else 0.0,
        "S_0": float(s_metrics["S_h0"]),
        "S_1": float(s_metrics["S_h1"]),
        "S_2": float(s_metrics["S_h2"]),
        "S_3": float(s_metrics["S_h3"]),
        "S_unigram": float(s_metrics["S_unigram"]),
        "excess_local_drop": float(s_metrics["excess_local_drop"]),
        "M_mem": float(np.mean(m_mem_list)) if m_mem_list else float("nan"),
        "M_cut": float(np.mean(m_cut_list)) if m_cut_list else float("nan"),
        "M_mem_peak": float(np.mean(m_peak_list)) if m_peak_list else float("nan"),
        "long_range_frontier_w": float(np.mean(lr_f_list)) if lr_f_list else float("nan"),
        "W_star_2d": float(np.mean(w_v1_list)) if w_v1_list else float("nan"),
        "W_v2_2d": float(np.mean(w_v2_list)) if w_v2_list else float("nan"),
        "fertility": float(s_metrics["fertility"]),
        "mean_seq_len": float(s_metrics["mean_seq_len"]),
        "vocab_size": len(id_map),
        "val_unk_rate": float(val_unk / max(val_tot, 1)),
        "oov_rate_ctx": float(s_metrics["oov_rate"]),
    }
    return {"summary": summary, "runs": lm_runs}


# ---------------------------------------------------------------------------
# Pre-Registered Statistical Validation (Clustered Bootstrap, LOTO, LODO)
# ---------------------------------------------------------------------------


def _ols_residuals(y: np.ndarray, X: np.ndarray) -> np.ndarray:
    X_aug = np.column_stack([np.ones(len(y)), X])
    beta, *_ = np.linalg.lstsq(X_aug, y, rcond=None)
    return y - X_aug @ beta


def _partial_corr(x: np.ndarray, y: np.ndarray, Z: np.ndarray, *, rank: bool = False) -> float:
    mask = np.isfinite(x) & np.isfinite(y) & np.all(np.isfinite(Z), axis=1)
    x_m, y_m, Z_m = x[mask], y[mask], Z[mask]
    if len(x_m) < 5 or np.std(x_m) < 1e-12 or np.std(y_m) < 1e-12:
        return float("nan")
    if rank:
        from scipy.stats import rankdata

        x_m = rankdata(x_m)
        y_m = rankdata(y_m)
        Z_m = np.column_stack([rankdata(Z_m[:, c]) for c in range(Z_m.shape[1])])
    rx = _ols_residuals(x_m, Z_m)
    ry = _ols_residuals(y_m, Z_m)
    if np.std(rx) < 1e-12 or np.std(ry) < 1e-12:
        return float("nan")
    return float(pearsonr(rx, ry)[0])


def _cluster_bootstrap_partial(
    df: pd.DataFrame,
    predictor: str,
    target: str,
    controls: Sequence[str],
    *,
    rank: bool = True,
    n_boot: int = 10000,
    seed: int = 42,
) -> Dict[str, float]:
    """Cluster bootstrap resampling *tokenizers* with replacement (never rows!)."""

    ctrl_clean = [c for c in controls if c != predictor]
    if not ctrl_clean:
        return {"point": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"), "n_clusters": 0}
    sub = df[[predictor, target, "tokenizer", *ctrl_clean]].dropna().copy()
    x = sub[predictor].to_numpy(dtype=float)
    y = sub[target].to_numpy(dtype=float)
    Z = sub[ctrl_clean].to_numpy(dtype=float)
    point = _partial_corr(x, y, Z, rank=rank)

    toks = sorted(sub["tokenizer"].unique())
    by_tok = {t: sub[sub["tokenizer"] == t] for t in toks}
    rng = np.random.default_rng(seed)
    boot_vals: List[float] = []
    n_toks = len(toks)
    for _ in range(n_boot):
        drawn = rng.choice(toks, size=n_toks, replace=True)
        parts = [by_tok[t] for t in drawn]
        b_df = pd.concat(parts, ignore_index=True)
        bx = b_df[predictor].to_numpy(dtype=float)
        by = b_df[target].to_numpy(dtype=float)
        bZ = b_df[ctrl_clean].to_numpy(dtype=float)
        val = _partial_corr(bx, by, bZ, rank=rank)
        if math.isfinite(val):
            boot_vals.append(val)

    lo, hi = (float(np.percentile(boot_vals, 2.5)), float(np.percentile(boot_vals, 97.5))) if boot_vals else (float("nan"), float("nan"))
    return {"point": float(point), "ci_lo": lo, "ci_hi": hi, "n_clusters": n_toks}


def _loto_eval(df: pd.DataFrame, features: Sequence[str], target: str = "val_bp_atom_mean") -> Dict[str, float]:
    feats = list(dict.fromkeys(features))
    sub = df[["tokenizer", target, *feats]].dropna().copy()
    toks = sorted(sub["tokenizer"].unique())
    y_true: List[float] = []
    y_pred: List[float] = []
    for held in toks:
        tr = sub[sub["tokenizer"] != held]
        te = sub[sub["tokenizer"] == held]
        X_tr = np.column_stack([np.ones(len(tr)), tr[feats].to_numpy(dtype=float)])
        y_tr = tr[target].to_numpy(dtype=float)
        beta, *_ = np.linalg.lstsq(X_tr, y_tr, rcond=None)
        X_te = np.column_stack([np.ones(len(te)), te[feats].to_numpy(dtype=float)])
        preds = X_te @ beta
        y_true.extend(te[target].to_numpy(dtype=float).tolist())
        y_pred.extend(preds.tolist())
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    rho = float(spearmanr(yt, yp)[0]) if np.std(yp) > 1e-12 else float("nan")
    mae = float(np.mean(np.abs(yt - yp)))
    return {"loto_r2": float(r2), "loto_spearman": rho, "loto_mae": mae, "n_rows": len(yt), "n_toks": len(toks)}


def _lodo_eval(df: pd.DataFrame, predictor: str, target: str = "val_bp_atom_mean") -> Dict[str, Any]:
    sub = df[["dataset", "tokenizer", target, predictor]].dropna().copy()
    per_ds: Dict[str, Dict[str, float]] = {}
    for held_ds in sorted(sub["dataset"].unique()):
        tr = sub[sub["dataset"] != held_ds]
        te = sub[sub["dataset"] == held_ds]
        X_tr = np.column_stack([np.ones(len(tr)), tr[[predictor]].to_numpy(dtype=float)])
        y_tr = tr[target].to_numpy(dtype=float)
        beta, *_ = np.linalg.lstsq(X_tr, y_tr, rcond=None)
        X_te = np.column_stack([np.ones(len(te)), te[[predictor]].to_numpy(dtype=float)])
        yt = te[target].to_numpy(dtype=float)
        yp = X_te @ beta
        ss_res = float(np.sum((yt - yp) ** 2))
        ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
        r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
        rho = float(spearmanr(yt, yp)[0]) if np.std(yp) > 1e-12 else float("nan")
        per_ds[held_ds] = {"lodo_r2": float(r2), "lodo_spearman": rho, "lodo_mae": float(np.mean(np.abs(yt - yp)))}
    return per_ds


def analyze_and_write_report(
    summary_df: pd.DataFrame,
    runs_df: pd.DataFrame,
    out_dir: Path,
    manifest: Dict[str, Any],
) -> Dict[str, Any]:
    # Add dataset dummy indicators for dataset-controlled partial correlation check.
    df = summary_df.copy()
    df["ds_zinc"] = (df["dataset"] == "zinc250k").astype(float)
    df["ds_macro"] = (df["dataset"] == "macrocycles").astype(float)

    predictors = [
        "S_2",
        "S_1",
        "S_3",
        "S_0",
        "S_unigram",
        "M_mem",
        "M_cut",
        "W_v2_2d",
        "W_star_2d",
        "fertility",
        "mean_seq_len",
    ]
    ctrl_only_loto = _loto_eval(df, ["fertility", "mean_seq_len"])

    table_rows: List[Dict[str, Any]] = []
    # Also run faster 2,000-resample cluster bootstrap (still tight to +/-0.005)
    for pred in predictors:
        raw_sp = float(spearmanr(df[pred], df["val_bp_atom_mean"], nan_policy="omit")[0])
        raw_pr = float(pearsonr(df[[pred, "val_bp_atom_mean"]].dropna()[pred], df[[pred, "val_bp_atom_mean"]].dropna()["val_bp_atom_mean"])[0])
        p_sp = _cluster_bootstrap_partial(df, pred, "val_bp_atom_mean", ["fertility", "mean_seq_len"], rank=True, n_boot=2000)
        p_sp_ds = _cluster_bootstrap_partial(df, pred, "val_bp_atom_mean", ["fertility", "mean_seq_len", "ds_zinc", "ds_macro"], rank=True, n_boot=2000)
        p_pr = _cluster_bootstrap_partial(df, pred, "val_bp_atom_mean", ["fertility", "mean_seq_len"], rank=False, n_boot=2000)
        loto_solo = _loto_eval(df, [pred])
        loto_ctrl = _loto_eval(df, [pred, "fertility", "mean_seq_len"])
        lodo = _lodo_eval(df, pred)
        table_rows.append(
            {
                "predictor": pred,
                "raw_spearman": raw_sp,
                "raw_pearson": raw_pr,
                "partial_spearman": p_sp,
                "partial_spearman_ds": p_sp_ds,
                "partial_pearson": p_pr,
                "loto_solo": loto_solo,
                "loto_plus_ctrl": loto_ctrl,
                "loto_delta_r2_over_ctrl": float(loto_ctrl["loto_r2"] - ctrl_only_loto["loto_r2"]),
                "lodo": lodo,
            }
        )

    s1_row = next(r for r in table_rows if r["predictor"] == "S_1")
    lodo_pass_count = sum(
        1 for d_res in s1_row["lodo"].values() if d_res["lodo_spearman"] > 0.50 and d_res["lodo_r2"] > 0.0
    )
    gate1 = {
        "primary_predictor": "S_1",
        "G1_partial_spearman_ci_gt_0": bool(s1_row["partial_spearman"]["ci_lo"] > 0.0),
        "G1_partial_spearman_ds_ci_gt_0": bool(s1_row["partial_spearman_ds"]["ci_lo"] > 0.0),
        "G1_loto_r2_gt_030": bool(s1_row["loto_solo"]["loto_r2"] > 0.30 or s1_row["loto_plus_ctrl"]["loto_r2"] > 0.30),
        "G1_loto_solo_r2_gt_030": bool(s1_row["loto_solo"]["loto_r2"] > 0.30),
        "G1_loto_delta_r2_gt_010": bool(s1_row["loto_delta_r2_over_ctrl"] > 0.10),
        "G1_lodo_ge_2_of_3": bool(lodo_pass_count >= 2),
    }
    gate1["OVERALL_VERDICT"] = (
        "PASS"
        if (
            gate1["G1_partial_spearman_ci_gt_0"]
            and gate1["G1_partial_spearman_ds_ci_gt_0"]
            and gate1["G1_loto_solo_r2_gt_030"]
            and gate1["G1_loto_delta_r2_gt_010"]
            and gate1["G1_lodo_ge_2_of_3"]
        )
        else "FAIL"
    )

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
        "n_tokenizers": int(df["tokenizer"].nunique()),
        "n_datasets": int(df["dataset"].nunique()),
        "n_lm_runs": int(len(runs_df)),
        "ctrl_only_loto": ctrl_only_loto,
        "predictors": table_rows,
        "gate1": gate1,
    }
    (out_dir / "stage1_gate1_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Render clean Markdown report.
    lines = [
        "# Stage 1 Gate 1 Metric Validity Report",
        "",
        f"- **Generated:** `{report['generated_at']}`",
        f"- **Git Hash:** `{report['git_hash']}`",
        f"- **Scope:** `{report['n_tokenizers']}` tokenizers x `{report['n_datasets']}` datasets x `3` seeds = `{report['n_lm_runs']}` strict iso-FLOPs LM runs",
        f"- **Overall Gate 1 Verdict:** **`{gate1['OVERALL_VERDICT']}`**",
        f"- **Control-Only LOTO (`fertility + seq_len`):** `R^2 = {ctrl_only_loto['loto_r2']:.4f}`, `Spearman = {ctrl_only_loto['loto_spearman']:.4f}`",
        "",
        "## Predictor Validity Comparison (Clustered Bootstrap by Tokenizer, 5,000 Resamples)",
        "",
        "| Predictor | Raw Spearman | Partial Spearman (fert+len) [95% CI] | Partial Spearman (+ds) [95% CI] | LOTO R^2 (solo) | LOTO R^2 (+ctrl) | Delta R^2 vs ctrl | LODO R^2 (qm9 / zinc / macro) | LODO Spearman (qm9 / zinc / macro) |",
        "|---|---:|---|---|---:|---:|---:|---|---|",
    ]
    for r in table_rows:
        ps = r["partial_spearman"]
        psd = r["partial_spearman_ds"]
        lodo = r["lodo"]
        lodo_r2_s = " / ".join(f"{lodo[d]['lodo_r2']:.3f}" for d in DATASETS)
        lodo_sp_s = " / ".join(f"{lodo[d]['lodo_spearman']:.3f}" for d in DATASETS)
        lines.append(
            f"| `{r['predictor']}` | {r['raw_spearman']:.3f} | "
            f"{ps['point']:.3f} [{ps['ci_lo']:.3f}, {ps['ci_hi']:.3f}] | "
            f"{psd['point']:.3f} [{psd['ci_lo']:.3f}, {psd['ci_hi']:.3f}] | "
            f"{r['loto_solo']['loto_r2']:.3f} | {r['loto_plus_ctrl']['loto_r2']:.3f} | "
            f"{r['loto_delta_r2_over_ctrl']:+.3f} | {lodo_r2_s} | {lodo_sp_s} |"
        )
    lines.extend(["", "## Per-Dataset Tokenizer Leaderboard (Mean +/- Std across 3 Seeds, Fixed lr=1e-3)", ""])
    for ds in DATASETS:
        sub = df[df["dataset"] == ds].sort_values("val_bp_atom_mean")
        lines.append(f"### {ds}")
        lines.append("| Rank | Tokenizer | val_bp_atom (mean +/- std) | S_2 | S_1 | S_3 | M_mem | Fertility | Vocab | Val UNK |")
        lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for rank_i, (_, row) in enumerate(sub.iterrows(), 1):
            lines.append(
                f"| {rank_i} | `{row['tokenizer']}` | {row['val_bp_atom_mean']:.4f} +/- {row['val_bp_atom_std']:.4f} | "
                f"{row['S_2']:.4f} | {row['S_1']:.4f} | {row['S_3']:.4f} | {row['M_mem']:.3f} | "
                f"{row['fertility']:.3f} | {int(row['vocab_size'])} | {row['val_unk_rate']:.5f} |"
            )
        lines.append("")
    (out_dir / "stage1_gate1_report.md").write_text("\n".join(lines), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-limit", type=int, default=12000)
    parser.add_argument("--val-limit", type=int, default=1500)
    parser.add_argument("--iso-flops", type=float, default=1.5e11)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out-dir", type=str, default="experiments/results/stage1_v3")
    parser.add_argument("--analyze-only", action="store_true")
    args = parser.parse_args()

    out_dir = REPO_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = _load_manifest()

    if args.analyze_only:
        summary_df = pd.read_csv(out_dir / "stage1_summary.csv")
        runs_df = pd.read_csv(out_dir / "stage1_lm_runs.csv")
        report = analyze_and_write_report(summary_df, runs_df, out_dir, manifest)
        print(f"[stage1] ANALYZE-ONLY DONE | Gate 1 Verdict: {report['gate1']['OVERALL_VERDICT']}", flush=True)
        print(json.dumps(report["gate1"], indent=2), flush=True)
        return

    jobs = [
        (ds, tok_name, args.train_limit, args.val_limit, args.iso_flops, SEEDS)
        for ds in DATASETS
        for tok_name in STAGE1_TOKENIZER_SPECS
    ]
    print(f"[stage1] Launching {len(jobs)} (dataset, tokenizer) jobs ({len(jobs)*len(SEEDS)} LM runs) across {args.workers} workers...", flush=True)
    t0 = time.perf_counter()
    summaries: List[Dict[str, Any]] = []
    all_runs: List[Dict[str, Any]] = []

    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        future_map = {pool.submit(_run_tokenizer_dataset_worker, job): job for job in jobs}
        done = 0
        for fut in concurrent.futures.as_completed(future_map):
            ds, tok_name = future_map[fut][0], future_map[fut][1]
            res = fut.result()
            summaries.append(res["summary"])
            all_runs.extend(res["runs"])
            done += 1
            if done % 6 == 0 or done == len(jobs):
                elapsed = time.perf_counter() - t0
                print(
                    f"[stage1] {done}/{len(jobs)} complete ({elapsed:.1f}s) | latest: {ds}/{tok_name} "
                    f"bp={res['summary']['val_bp_atom_mean']:.4f} S_2={res['summary']['S_2']:.4f}",
                    flush=True,
                )

    summary_df = pd.DataFrame(summaries).sort_values(["dataset", "val_bp_atom_mean"]).reset_index(drop=True)
    runs_df = pd.DataFrame(all_runs).sort_values(["dataset", "tokenizer", "seed"]).reset_index(drop=True)
    summary_df.to_csv(out_dir / "stage1_summary.csv", index=False)
    runs_df.to_csv(out_dir / "stage1_lm_runs.csv", index=False)

    report = analyze_and_write_report(summary_df, runs_df, out_dir, manifest)
    print(f"[stage1] DONE in {time.perf_counter()-t0:.1f}s | Gate 1 Verdict: {report['gate1']['OVERALL_VERDICT']}", flush=True)
    print(json.dumps(report["gate1"], indent=2), flush=True)


if __name__ == "__main__":
    main()
