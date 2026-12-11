"""Self-contained, idempotent, Drive-checkpointed One-Shot Google Colab Runner.

Executes the pre-registered ``experiments/manifest.json`` matrix on Google Colab
(A100 40GB / L4 24GB / T4 16GB) or CPU (for dry-run testing) with:

* **Priority-ordered queue execution** (highest-information arms first).
* **Exact idempotent checkpoint & resume** directly on Google Drive keyed by
  ``<git_hash_short>/<run_id>/`` preserving exact model, optimizer, scaler,
  Python/NumPy/PyTorch/CUDA RNG state, dataloader cursor, and FLOPsAccountant.
* **Gate 3 5-minute smoke test** (``--mode smoke``): runs 10 steps of EVERY arm
  to measure exact peak VRAM, real tokens/s, MFU, and projected wall-clock hours,
  aborting loudly if projected wall-time exceeds ``--budget-hours``.
* **Per-arm stop rules:** catches NaN/Inf loss, diverged loss, or CUDA OOM,
  logs ``FAILED.json`` with diagnostics, frees VRAM, and continues the queue.
* **Strict locked-test quarantine:** ``data/locked_test/`` is inaccessible in
  ``smoke``, ``full``, and ``fallback_t4`` modes, and may be evaluated ONCE via
  ``--mode locked_test_final --confirm-frozen-tag``.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, rdBase
from sklearn.metrics import roc_auc_score

from experiments.stage1_metric_validity import (
    _build_token_id_map,
    _encode_ids,
    _evaluate_val_bp_atom,
    _pad_batch,
)
from experiments.stage2_selection_sweep import (
    PILOT_PRESET_CFG,
    PILOT_PRESET_NAME,
    _encode_split,
    build_stage2_tokenizer,
)
from molwarp.eval_generation import evaluate_generation_suite
from molwarp.flops import FLOPsAccountant, peak_vram_mb, reset_peak_vram
from molwarp.models.transformer import MolWarpTransformer

MolWarpTransformer.PRESETS[PILOT_PRESET_NAME] = PILOT_PRESET_CFG

QM9_INTENSIVE = ("mu", "alpha", "homo", "lumo", "gap", "r2")
QM9_EXTENSIVE = ("u0", "u298", "h298", "g298", "cv", "zpve")
QM9_ALL_12 = QM9_INTENSIVE + QM9_EXTENSIVE

# In-memory caches so repeated seeds / tasks never re-tokenize 200k ZINC molecules on CPU.
_DF_CACHE: Dict[Tuple[str, str, Optional[int], str], pd.DataFrame] = {}
_TOK_CACHE: Dict[Tuple[str, str, Optional[int], int, str], Any] = {}
_ENC_CACHE: Dict[Tuple[str, str, str, Optional[int], int, Optional[int], str], Tuple[List[List[str]], List[int]]] = {}


def _get_cached_tokenizer(
    dataset: str,
    family: str,
    vocab_limit: Optional[int],
    fit_corpus: Sequence[str],
    fit_limit: int,
    seed: int,
    data_root: Path,
) -> Any:
    if family == "randomized":
        return build_stage2_tokenizer(family, list(fit_corpus[:fit_limit]), vocab_limit=vocab_limit, seed=seed)
    key = (dataset, family, vocab_limit, fit_limit, str(data_root))
    if key not in _TOK_CACHE:
        _TOK_CACHE[key] = build_stage2_tokenizer(family, list(fit_corpus[:fit_limit]), vocab_limit=vocab_limit, seed=42)
    return _TOK_CACHE[key]


def _get_cached_encoded(
    tok: Any,
    dataset: str,
    split: str,
    family: str,
    vocab_limit: Optional[int],
    fit_limit: int,
    max_rows: Optional[int],
    smiles: Sequence[str],
    atoms: Sequence[int],
    *,
    is_train: bool,
    seed: int,
    data_root: Path,
) -> Tuple[List[List[str]], List[int]]:
    if family == "randomized" and is_train:
        return _encode_split(tok, family, list(smiles), is_train=True, seed=seed), list(atoms)
    key = (dataset, split, family, vocab_limit, fit_limit, max_rows, str(data_root))
    if key not in _ENC_CACHE:
        seqs = _encode_split(tok, family, list(smiles), is_train=is_train, seed=42)
        _ENC_CACHE[key] = (seqs, list(atoms))
    return _ENC_CACHE[key]


def _git_hash() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except Exception:
        return "unknown"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _capture_rng_state() -> Dict[str, Any]:
    state: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state: Dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if torch.cuda.is_available() and "torch_cuda" in state:
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def _resolve_device_and_precision(requested_precision: str) -> Tuple[torch.device, str, bool]:
    if not torch.cuda.is_available():
        return torch.device("cpu"), "fp32", False
    device = torch.device("cuda")
    if requested_precision == "bf16" and torch.cuda.is_bf16_supported():
        return device, "bf16", True
    if requested_precision in ("bf16", "fp16"):
        return device, "fp16", True
    return device, "fp32", False


def _autocast_ctx(device: torch.device, amp_mode: str, amp_enabled: bool):
    if not amp_enabled or device.type != "cuda":
        return torch.autocast(device_type="cpu", enabled=False)
    dtype = torch.bfloat16 if amp_mode == "bf16" else torch.float16
    return torch.amp.autocast(device_type="cuda", dtype=dtype, enabled=True)


def _load_dataset_split(
    dataset: str,
    split: str,
    max_rows: Optional[int] = None,
    data_root: Optional[Path] = None,
) -> pd.DataFrame:
    """Load hash-verified processed parquet (strictly forbids locked_test unless explicit)."""

    root = data_root if data_root is not None else (REPO_ROOT / "data")
    if split == "locked_test":
        if dataset.startswith("moleculenet:"):
            ds_name = dataset.split(":", 1)[1]
            path = root / "processed" / "moleculenet" / ds_name / "test_locked.parquet"
        else:
            locked_map = {
                "zinc250k": "zinc250k_test_locked.parquet",
                "macrocycles": "macrocycles_test_locked.parquet",
                "qm9": "qm9_scaffold_test_locked.parquet",
                "qm9_standard": "qm9_standard_test_locked.parquet",
                "qm9_c7h10o2": "qm9_c7h10o2_test_locked.parquet",
            }
            path = root / "locked_test" / locked_map[dataset]
    elif dataset.startswith("moleculenet:"):
        ds_name = dataset.split(":", 1)[1]
        path = root / "processed" / "moleculenet" / ds_name / f"{split}.parquet"
    elif dataset == "qm9_standard":
        path = root / "processed" / "qm9" / f"{split}_standard.parquet"
    else:
        path = root / "processed" / dataset / f"{split}.parquet"

    df = _DF_CACHE.get((dataset, split, max_rows, str(root)))
    if df is None:
        df = pd.read_parquet(path)
        if max_rows is not None and max_rows < len(df):
            rng = np.random.default_rng(101)
            idx = np.sort(rng.choice(len(df), size=max_rows, replace=False))
            df = df.iloc[idx].reset_index(drop=True)
        _DF_CACHE[(dataset, split, max_rows, str(root))] = df
    return df


def _sample_autoregressive(
    model: MolWarpTransformer,
    tokenizer: Any,
    id_map: Dict[str, int],
    *,
    n_samples: int = 10000,
    max_len: int = 160,
    temperature: float = 1.0,
    batch_size: int = 256,
    device: torch.device,
    amp_mode: str,
    amp_enabled: bool,
    seed: int = 42,
) -> List[str]:
    """Generate ``n_samples`` molecules autoregressively at temperature 1.0."""

    _set_all_seeds(seed + 10000)
    inv_map = {v: k for k, v in id_map.items()}
    bos_id = id_map["<bos>"]
    eos_id = id_map["<eos>"]
    pad_id = id_map["<pad>"]
    model.eval()
    decoded_smiles: List[str] = []

    with torch.no_grad():
        remaining = n_samples
        while remaining > 0:
            bsz = min(batch_size, remaining)
            seq = torch.full((bsz, 1), bos_id, dtype=torch.long, device=device)
            finished = torch.zeros(bsz, dtype=torch.bool, device=device)
            for _step in range(max_len):
                with _autocast_ctx(device, amp_mode, amp_enabled):
                    logits = model(seq)[:, -1, :] / max(temperature, 1e-6)
                logits[:, pad_id] = -1e9
                logits[:, bos_id] = -1e9
                probs = F.softmax(logits.float(), dim=-1)
                next_tok = torch.multinomial(probs, num_samples=1)
                next_tok = torch.where(finished.unsqueeze(1), torch.full_like(next_tok, eos_id), next_tok)
                seq = torch.cat([seq, next_tok], dim=1)
                finished = finished | (next_tok.squeeze(1) == eos_id)
                if bool(finished.all()):
                    break
            for row in seq.cpu().tolist():
                toks: List[str] = []
                for tid in row[1:]:
                    if tid == eos_id or tid == pad_id:
                        break
                    toks.append(inv_map.get(tid, ""))
                try:
                    decoded_smiles.append(tokenizer.decode(toks))
                except Exception:
                    decoded_smiles.append("")
            remaining -= bsz
    return decoded_smiles


def _run_causal_lm_arm(
    run_cfg: Dict[str, Any],
    run_dir: Path,
    device: torch.device,
    amp_mode: str,
    amp_enabled: bool,
    *,
    smoke_steps: Optional[int] = None,
    checkpoint_interval_steps: int = 250,
    eval_split: str = "val",
    data_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Execute one causal LM arm with exact checkpoint/resume and stop-on-NaN/OOM."""

    rdBase.DisableLog("rdApp.*")
    dataset = str(run_cfg["dataset"])
    family = str(run_cfg["tokenizer_family"])
    vocab_limit = run_cfg.get("vocab_limit")
    preset = str(run_cfg["model_preset"])
    seed = int(run_cfg["seed"])
    lr = float(run_cfg["lr"])
    batch_tokens = int(run_cfg["batch_tokens"])
    micro_batch_size = int(run_cfg.get("micro_batch_size", 16))
    weight_decay = float(run_cfg.get("weight_decay", 0.01))
    warmup_frac = float(run_cfg.get("warmup_frac", 0.05))
    dropout = float(run_cfg.get("dropout", 0.0))
    parity_regime = str(run_cfg.get("parity_regime", "iso_flops"))
    iso_flops = float(run_cfg.get("iso_flops", 0.0))
    iso_data_epochs = float(run_cfg.get("iso_data_epochs", 0.0))
    fit_limit = int(run_cfg.get("fit_train_limit", 50000))
    max_train = run_cfg.get("max_train_mols")
    max_val = run_cfg.get("max_val_mols")

    root = data_root if data_root is not None else (REPO_ROOT / "data")
    df_tr = _load_dataset_split(dataset, "train", max_rows=max_train, data_root=root)
    df_ev = _load_dataset_split(dataset, eval_split, max_rows=max_val, data_root=root)
    tr_smi = df_tr["canonical_smiles"].astype(str).tolist()
    tr_atoms = [int(x) for x in df_tr["n_heavy_atoms"].tolist()]
    ev_smi = df_ev["canonical_smiles"].astype(str).tolist()
    ev_atoms = [int(x) for x in df_ev["n_heavy_atoms"].tolist()]

    tok = _get_cached_tokenizer(dataset, family, vocab_limit, tr_smi, fit_limit, seed, root)
    tr_seqs, _ = _get_cached_encoded(
        tok, dataset, "train", family, vocab_limit, fit_limit, max_train, tr_smi, tr_atoms,
        is_train=True, seed=seed, data_root=root,
    )
    ev_seqs, _ = _get_cached_encoded(
        tok, dataset, eval_split, family, vocab_limit, fit_limit, max_val, ev_smi, ev_atoms,
        is_train=False, seed=seed, data_root=root,
    )
    id_map = _build_token_id_map(tok, tr_seqs, tok_name=family)
    pad_id = id_map["<pad>"]

    tr_ex, _tr_unk, _tr_tot, tr_trunc = _encode_ids(tr_seqs, tr_atoms, id_map)
    ev_ex, ev_unk, ev_tot, ev_trunc = _encode_ids(ev_seqs, ev_atoms, id_map)

    if len(ev_ex) > 0 and (ev_trunc / len(ev_ex)) > 0.005:
        raise RuntimeError(f"Truncation rate {ev_trunc}/{len(ev_ex)} exceeds 0.5% hard limit.")

    _set_all_seeds(seed)
    model = MolWarpTransformer.from_preset(
        preset,
        vocab_size=len(id_map),
        pos_encoding=str(run_cfg.get("pos_encoding", "rope")),
        arch="causal",
        dropout=dropout,
    ).to(device)
    accountant = FLOPsAccountant.from_model(model, n_layers=model.n_layers, d_model=model.d_model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_enabled and amp_mode == "fp16"))

    sample_lens = [max(len(e[0]) - 1, 1) for e in tr_ex[:256]]
    mean_eff_len = float(np.mean(sample_lens))
    target_mols = int(round(iso_data_epochs * len(tr_ex))) if parity_regime == "iso_data" else 0
    if parity_regime == "iso_flops":
        flops_per_tok = 6.0 * accountant.param_count + 12.0 * accountant.n_layers * accountant.d_model * mean_eff_len
        est_total_steps = max(int(iso_flops / max(flops_per_tok * batch_tokens, 1.0)), 10)
    else:
        est_total_steps = max(int((target_mols * mean_eff_len) / max(batch_tokens, 1)), 10)
    warmup_steps = max(int(est_total_steps * warmup_frac), 1)

    order = list(range(len(tr_ex)))
    rng = random.Random(seed)
    rng.shuffle(order)
    cursor = 0
    opt_steps = 0
    mols_seen = 0
    elapsed_prev = 0.0

    ckpt_path = run_dir / "checkpoint_latest.pt"
    if ckpt_path.exists() and smoke_steps is None:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if "scaler" in ckpt and amp_enabled and amp_mode == "fp16":
            scaler.load_state_dict(ckpt["scaler"])
        order = list(ckpt["order"])
        cursor = int(ckpt["cursor"])
        opt_steps = int(ckpt["opt_steps"])
        mols_seen = int(ckpt["mols_seen"])
        elapsed_prev = float(ckpt["elapsed_sec"])
        rng.setstate(ckpt["loader_rng"])
        accountant.tokens_processed = int(ckpt["acc_tokens"])
        accountant.sequences_processed = int(ckpt["acc_seqs"])
        accountant.attention_seq_sq = float(ckpt["acc_attn_sq"])
        accountant.num_steps = int(ckpt["acc_num_steps"])
        _restore_rng_state(ckpt["rng_state"])
        print(f"  [resume] {run_cfg['run_id']} resumed at step={opt_steps} flops={accountant.total_flops:.3e}", flush=True)

    reset_peak_vram(device)
    t_start = time.perf_counter()
    model.train()
    metrics_log_path = run_dir / "train_metrics.jsonl"
    last_loss = float("nan")

    def _done() -> bool:
        if smoke_steps is not None:
            return opt_steps >= smoke_steps
        if parity_regime == "iso_flops":
            return accountant.total_flops >= iso_flops
        return mols_seen >= target_mols

    while not _done():
        if opt_steps < warmup_steps:
            cur_lr = lr * float(opt_steps + 1) / float(warmup_steps)
        else:
            prog = min(1.0, float(opt_steps - warmup_steps) / float(max(est_total_steps - warmup_steps, 1)))
            cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        step_micros: List[List[Tuple[List[int], int]]] = []
        step_toks = 0
        while step_toks < batch_tokens:
            mb: List[Tuple[List[int], int]] = []
            for _ in range(micro_batch_size):
                if parity_regime == "iso_data" and smoke_steps is None and mols_seen >= target_mols:
                    break
                if cursor >= len(order):
                    rng.shuffle(order)
                    cursor = 0
                ex = tr_ex[order[cursor]]
                cursor += 1
                mols_seen += 1
                mb.append(ex)
                step_toks += max(len(ex[0]) - 1, 1)
                if step_toks >= batch_tokens:
                    break
            if mb:
                step_micros.append(mb)
            if parity_regime == "iso_data" and smoke_steps is None and mols_seen >= target_mols:
                break

        if not step_micros:
            break

        optimizer.zero_grad(set_to_none=True)
        step_loss_sum = 0.0
        for mb in step_micros:
            ids_list = [e[0] for e in mb]
            x, mask = _pad_batch(ids_list, pad_id)
            x = x.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            inp = x[:, :-1]
            labels = x[:, 1:].clone()
            labels[mask[:, 1:] == 0] = -100
            with _autocast_ctx(device, amp_mode, amp_enabled):
                logits = model(inp, attention_mask=mask[:, :-1])
                loss_sum = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    labels.reshape(-1),
                    ignore_index=-100,
                    reduction="sum",
                )
                scaled_loss = loss_sum / float(max(step_toks, 1))
            if not torch.isfinite(scaled_loss):
                raise RuntimeError(f"Non-finite loss detected at step {opt_steps}: {scaled_loss.item()}")
            step_loss_sum += float(loss_sum.item())
            scaler.scale(scaled_loss).backward()
            eff_lens = [max(len(s) - 1, 1) for s in ids_list]
            accountant.record_step(len(eff_lens), eff_lens)

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        opt_steps += 1
        last_loss = step_loss_sum / float(max(step_toks, 1))
        if opt_steps > warmup_steps + 20 and last_loss > 20.0:
            raise RuntimeError(f"Diverged loss {last_loss:.4f} > 20.0 at step {opt_steps}")

        if smoke_steps is None and (opt_steps % checkpoint_interval_steps == 0):
            elapsed_now = elapsed_prev + (time.perf_counter() - t_start)
            _save_ckpt(
                ckpt_path,
                model,
                optimizer,
                scaler,
                order,
                cursor,
                opt_steps,
                mols_seen,
                elapsed_now,
                rng,
                accountant,
            )
            with metrics_log_path.open("a", encoding="utf-8") as mf:
                mf.write(
                    json.dumps(
                        {
                            "step": opt_steps,
                            "train_loss": round(last_loss, 5),
                            "flops": accountant.total_flops,
                            "tokens": accountant.tokens_processed,
                            "elapsed_sec": round(elapsed_now, 2),
                        }
                    )
                    + "\n"
                )

    wall_sec = elapsed_prev + (time.perf_counter() - t_start)
    vram_mb = peak_vram_mb(device)

    # Save final checkpoint (used for MoleculeNet fine-tuning and single-shot locked_test!).
    if smoke_steps is None:
        torch.save(
            {
                "model": model.state_dict(),
                "id_map": id_map,
                "run_cfg": run_cfg,
                "preset": preset,
            },
            run_dir / "model_final.pt",
        )
        if ckpt_path.exists():
            ckpt_path.unlink()

    # Exact validation evaluation on eval_split.
    eval_bs = 64 if device.type == "cuda" else 32
    model.eval()
    total_bits = 0.0
    total_atoms = 0
    ln2 = math.log(2.0)
    with torch.no_grad():
        for start in range(0, len(ev_ex), eval_bs):
            batch = ev_ex[start : start + eval_bs]
            ids_list = [e[0] for e in batch]
            atoms_list = [e[1] for e in batch]
            x, mask = _pad_batch(ids_list, pad_id)
            x = x.to(device)
            mask = mask.to(device)
            inp = x[:, :-1]
            labels = x[:, 1:].clone()
            labels[mask[:, 1:] == 0] = -100
            with _autocast_ctx(device, amp_mode, amp_enabled):
                logits = model(inp, attention_mask=mask[:, :-1])
                loss_sum = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    labels.reshape(-1),
                    ignore_index=-100,
                    reduction="sum",
                )
            total_bits += float(loss_sum.item()) / ln2
            total_atoms += sum(atoms_list)
    val_bp_atom = total_bits / max(total_atoms, 1)

    gen_metrics: Optional[Dict[str, Any]] = None
    n_gen = int(run_cfg.get("n_generate_samples", 0))
    if smoke_steps is None and n_gen > 0:
        gen_smi = _sample_autoregressive(
            model,
            tok,
            id_map,
            n_samples=n_gen,
            device=device,
            amp_mode=amp_mode,
            amp_enabled=amp_enabled,
            seed=seed,
        )
        (run_dir / "generated_smiles.txt").write_text("\n".join(gen_smi), encoding="utf-8")
        gen_metrics = evaluate_generation_suite(
            gen_smi,
            tr_smi,
            ev_smi,
            device=str(device),
            seed=seed,
        )

    achieved_tps = accountant.tokens_processed / max(wall_sec, 1e-6)
    achieved_tflops = (accountant.total_flops / 1e12) / max(wall_sec, 1e-6)
    est_full_sec = wall_sec
    if smoke_steps is not None:
        if parity_regime == "iso_flops" and accountant.total_flops > 0:
            est_full_sec = wall_sec * (iso_flops / accountant.total_flops)
        elif parity_regime == "iso_data" and mols_seen > 0:
            est_full_sec = wall_sec * (target_mols / mols_seen)

    return {
        "run_id": run_cfg["run_id"],
        "task": "causal_lm",
        "dataset": dataset,
        "eval_split": eval_split,
        "tokenizer_family": family,
        "vocab_size": len(id_map),
        "model_preset": preset,
        "param_count_total": int(accountant.param_count_total),
        "param_count_body": int(accountant.param_count_body),
        "param_count_token": int(accountant.param_count),
        "parity_regime": parity_regime,
        "seed": seed,
        "val_bp_atom": float(val_bp_atom),
        "train_loss_last": float(last_loss),
        "total_flops": float(accountant.total_flops),
        "tokens_processed": int(accountant.tokens_processed),
        "molecules_seen": int(mols_seen),
        "optimizer_steps": int(opt_steps),
        "fertility": float(sum(len(s) for s in ev_seqs) / max(sum(ev_atoms), 1)),
        "mean_seq_len": float(np.mean([len(s) for s in ev_seqs])),
        "val_unk_rate": float(ev_unk / max(ev_tot, 1)),
        "val_truncated": int(ev_trunc),
        "wall_sec": float(wall_sec),
        "est_full_wall_sec": float(est_full_sec),
        "tokens_per_sec": float(achieved_tps),
        "achieved_tflops": float(achieved_tflops),
        "peak_vram_mb": float(vram_mb),
        "precision": amp_mode,
        "generation": gen_metrics,
        "stop_reason": "smoke" if smoke_steps is not None else parity_regime,
    }


def _save_ckpt(
    ckpt_path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: Any,
    order: List[int],
    cursor: int,
    opt_steps: int,
    mols_seen: int,
    elapsed_sec: float,
    loader_rng: random.Random,
    accountant: FLOPsAccountant,
) -> None:
    tmp = ckpt_path.with_suffix(".pt.tmp")
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "order": order,
            "cursor": cursor,
            "opt_steps": opt_steps,
            "mols_seen": mols_seen,
            "elapsed_sec": elapsed_sec,
            "loader_rng": loader_rng.getstate(),
            "rng_state": _capture_rng_state(),
            "acc_tokens": accountant.tokens_processed,
            "acc_seqs": accountant.sequences_processed,
            "acc_attn_sq": accountant.attention_seq_sq,
            "acc_num_steps": accountant.num_steps,
        },
        tmp,
    )
    tmp.replace(ckpt_path)


def _encode_hidden(backbone: MolWarpTransformer, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Extract final-layer hidden states [B, S, d_model] from MolWarpTransformer."""

    key_padding_mask = (attention_mask == 0)
    x = backbone.embed_dropout(backbone.embedding(input_ids))
    for block in backbone.blocks:
        x = block(x, key_padding_mask=key_padding_mask, causal=backbone.is_causal, probe_store=None)
    return backbone.final_norm(x)


def _run_property_arm(
    run_cfg: Dict[str, Any],
    run_dir: Path,
    out_root: Path,
    device: torch.device,
    amp_mode: str,
    amp_enabled: bool,
    *,
    smoke_steps: Optional[int] = None,
    eval_split: str = "val",
    data_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Execute QM9 12-target regression OR MoleculeNet scaffold-split fine-tuning."""

    rdBase.DisableLog("rdApp.*")
    task = str(run_cfg["task"])
    dataset = str(run_cfg["dataset"])
    family = str(run_cfg["tokenizer_family"])
    vocab_limit = run_cfg.get("vocab_limit")
    preset = str(run_cfg["model_preset"])
    seed = int(run_cfg["seed"])
    lr = float(run_cfg.get("lr", 3e-4))
    epochs = int(run_cfg.get("epochs", 30))
    batch_size = int(run_cfg.get("batch_size", 32))
    pretrained_run_id = run_cfg.get("pretrained_run_id")

    root = data_root if data_root is not None else (REPO_ROOT / "data")
    df_tr = _load_dataset_split(dataset, "train", max_rows=run_cfg.get("max_train_mols"), data_root=root)
    df_ev = _load_dataset_split(dataset, eval_split, max_rows=run_cfg.get("max_val_mols"), data_root=root)
    tr_smi = df_tr["canonical_smiles"].astype(str).tolist()
    ev_smi = df_ev["canonical_smiles"].astype(str).tolist()

    if task == "qm9_regression":
        target_cols = list(QM9_ALL_12)
        task_type = "regression"
    else:
        target_cols = [c for c in df_tr.columns if c.startswith("y_")]
        mn_manifest = json.loads((root / "processed" / "moleculenet" / "manifest.json").read_text())
        ds_key = dataset.split(":", 1)[1]
        task_type = mn_manifest["datasets"][ds_key]["task_type"]

    # Reuse exact vocabulary & pretrained weights if pretrained_run_id exists.
    pretrained_ckpt = None
    if pretrained_run_id:
        cand_path = out_root / str(pretrained_run_id) / "model_final.pt"
        if cand_path.exists():
            pretrained_ckpt = torch.load(cand_path, map_location=device, weights_only=False)

    fit_corpus = tr_smi
    if pretrained_ckpt is not None:
        id_map = pretrained_ckpt["id_map"]
        zinc_df = _load_dataset_split("zinc250k", "train", max_rows=50000, data_root=root)
        tok = _get_cached_tokenizer(
            "zinc250k", family, vocab_limit, zinc_df["canonical_smiles"].astype(str).tolist(), 50000, seed, root
        )
    else:
        tok = _get_cached_tokenizer(dataset, family, vocab_limit, fit_corpus, 50000, seed, root)
        tr_seqs_tmp, _ = _get_cached_encoded(
            tok, dataset, "train", family, vocab_limit, 50000, run_cfg.get("max_train_mols"), tr_smi, [1] * len(tr_smi),
            is_train=True, seed=seed, data_root=root,
        )
        id_map = _build_token_id_map(tok, tr_seqs_tmp, tok_name=family)

    pad_id = id_map["<pad>"]
    tr_seqs, _ = _get_cached_encoded(
        tok, dataset, "train", family, vocab_limit, 50000, run_cfg.get("max_train_mols"), tr_smi, [1] * len(tr_smi),
        is_train=True, seed=seed, data_root=root,
    )
    ev_seqs, _ = _get_cached_encoded(
        tok, dataset, eval_split, family, vocab_limit, 50000, run_cfg.get("max_val_mols"), ev_smi, [1] * len(ev_smi),
        is_train=False, seed=seed, data_root=root,
    )
    tr_ids, *_ = _encode_ids(tr_seqs, [1] * len(tr_seqs), id_map)
    ev_ids, ev_unk, ev_tot, _ = _encode_ids(ev_seqs, [1] * len(ev_seqs), id_map)

    y_tr_raw = df_tr[target_cols].to_numpy(dtype=np.float32)
    y_ev_raw = df_ev[target_cols].to_numpy(dtype=np.float32)
    if task_type == "regression":
        y_mean = np.nanmean(y_tr_raw, axis=0)
        y_std = np.maximum(np.nanstd(y_tr_raw, axis=0), 1e-6)
        y_tr = (y_tr_raw - y_mean) / y_std
    else:
        y_mean = np.zeros(len(target_cols), dtype=np.float32)
        y_std = np.ones(len(target_cols), dtype=np.float32)
        y_tr = y_tr_raw

    _set_all_seeds(seed)
    backbone = MolWarpTransformer.from_preset(
        preset,
        vocab_size=len(id_map),
        pos_encoding=str(run_cfg.get("pos_encoding", "rope")),
        arch="causal",
        dropout=float(run_cfg.get("dropout", 0.1)),
    ).to(device)
    if pretrained_ckpt is not None:
        backbone.load_state_dict(pretrained_ckpt["model"], strict=False)

    head = nn.Sequential(
        nn.LayerNorm(backbone.d_model),
        nn.Linear(backbone.d_model, len(target_cols)),
    ).to(device)

    params = list(backbone.parameters()) + list(head.parameters())
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_enabled and amp_mode == "fp16"))

    reset_peak_vram(device)
    t0 = time.perf_counter()
    rng = random.Random(seed)
    n_tr = len(tr_ids)
    total_steps = 0
    max_steps = smoke_steps if smoke_steps is not None else (epochs * max(1, (n_tr + batch_size - 1) // batch_size))

    backbone.train()
    head.train()
    for _ep in range(epochs):
        order = list(range(n_tr))
        rng.shuffle(order)
        for start in range(0, n_tr, batch_size):
            if total_steps >= max_steps:
                break
            idxs = order[start : start + batch_size]
            ids_list = [tr_ids[i][0] for i in idxs]
            x, mask = _pad_batch(ids_list, pad_id)
            x = x.to(device)
            mask = mask.to(device)
            yb = torch.tensor(y_tr[idxs], dtype=torch.float32, device=device)
            valid_mask = torch.isfinite(yb)
            yb_clean = torch.where(valid_mask, yb, torch.zeros_like(yb))

            optimizer.zero_grad(set_to_none=True)
            with _autocast_ctx(device, amp_mode, amp_enabled):
                hidden = _encode_hidden(backbone, x, mask)
                denom = mask.sum(dim=1, keepdim=True).clamp(min=1).to(hidden.dtype)
                pooled = (hidden * mask.unsqueeze(-1).to(hidden.dtype)).sum(dim=1) / denom
                preds = head(pooled)
                if task_type == "regression":
                    loss_mat = F.l1_loss(preds, yb_clean, reduction="none") if task == "qm9_regression" else F.mse_loss(preds, yb_clean, reduction="none")
                else:
                    loss_mat = F.binary_cross_entropy_with_logits(preds, yb_clean, reduction="none")
                loss = (loss_mat * valid_mask.to(loss_mat.dtype)).sum() / valid_mask.sum().clamp(min=1)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(optimizer)
            scaler.update()
            total_steps += 1
        if total_steps >= max_steps:
            break

    wall_sec = time.perf_counter() - t0
    vram_mb = peak_vram_mb(device)

    # Evaluate on eval_split.
    backbone.eval()
    head.eval()
    all_preds: List[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(ev_ids), 64):
            ids_list = [ev_ids[i][0] for i in range(start, min(start + 64, len(ev_ids)))]
            x, mask = _pad_batch(ids_list, pad_id)
            x = x.to(device)
            mask = mask.to(device)
            with _autocast_ctx(device, amp_mode, amp_enabled):
                hidden = _encode_hidden(backbone, x, mask)
                denom = mask.sum(dim=1, keepdim=True).clamp(min=1).to(hidden.dtype)
                pooled = (hidden * mask.unsqueeze(-1).to(hidden.dtype)).sum(dim=1) / denom
                preds = head(pooled).float().cpu().numpy()
            all_preds.append(preds)
    preds_np = np.vstack(all_preds) if all_preds else np.zeros_like(y_ev_raw)

    metrics: Dict[str, Any] = {}
    if task == "qm9_regression":
        preds_native = preds_np * y_std + y_mean
        per_t_mae: Dict[str, float] = {}
        for i, col in enumerate(target_cols):
            m = np.isfinite(y_ev_raw[:, i])
            per_t_mae[col] = float(np.mean(np.abs(preds_native[m, i] - y_ev_raw[m, i])))
        metrics["per_target_mae"] = per_t_mae
        metrics["intensive_mean_z_mae"] = float(
            np.mean([per_t_mae[c] / float(y_std[target_cols.index(c)]) for c in QM9_INTENSIVE])
        )
        metrics["extensive_mean_z_mae"] = float(
            np.mean([per_t_mae[c] / float(y_std[target_cols.index(c)]) for c in QM9_EXTENSIVE])
        )
        metrics["primary_metric"] = metrics["intensive_mean_z_mae"]
    elif task_type == "regression":
        preds_native = preds_np * y_std + y_mean
        m = np.isfinite(y_ev_raw)
        rmse = float(math.sqrt(np.mean((preds_native[m] - y_ev_raw[m]) ** 2)))
        metrics["rmse"] = rmse
        metrics["primary_metric"] = rmse
    else:
        aucs: List[float] = []
        for i in range(len(target_cols)):
            m = np.isfinite(y_ev_raw[:, i])
            yt = y_ev_raw[m, i]
            yp = preds_np[m, i]
            if len(np.unique(yt)) >= 2:
                aucs.append(float(roc_auc_score(yt, yp)))
        mean_auc = float(np.mean(aucs)) if aucs else float("nan")
        metrics["roc_auc"] = mean_auc
        metrics["primary_metric"] = mean_auc

    if smoke_steps is None:
        torch.save({"backbone": backbone.state_dict(), "head": head.state_dict(), "id_map": id_map, "y_mean": y_mean, "y_std": y_std}, run_dir / "model_final.pt")

    est_full_sec = wall_sec
    if smoke_steps is not None and total_steps > 0:
        full_steps = epochs * max(1, (n_tr + batch_size - 1) // batch_size)
        est_full_sec = wall_sec * (full_steps / total_steps)

    return {
        "run_id": run_cfg["run_id"],
        "task": task,
        "dataset": dataset,
        "eval_split": eval_split,
        "tokenizer_family": family,
        "vocab_size": len(id_map),
        "model_preset": preset,
        "seed": seed,
        "pretrained_loaded": pretrained_ckpt is not None,
        "steps": total_steps,
        "wall_sec": float(wall_sec),
        "est_full_wall_sec": float(est_full_sec),
        "peak_vram_mb": float(vram_mb),
        "val_unk_rate": float(ev_unk / max(ev_tot, 1)),
        **metrics,
    }


def _eval_locked_test_from_checkpoint(
    run_cfg: Dict[str, Any],
    run_dir: Path,
    device: torch.device,
    amp_mode: str,
    amp_enabled: bool,
    *,
    data_root: Path,
) -> Optional[Dict[str, Any]]:
    """Forward-only evaluation of a saved model_final.pt checkpoint on locked_test (no retraining)."""

    ckpt_path = run_dir / "model_final.pt"
    if not ckpt_path.exists():
        return None
    rdBase.DisableLog("rdApp.*")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    id_map: Dict[str, int] = ckpt["id_map"]
    pad_id = id_map["<pad>"]
    task = str(run_cfg["task"])
    dataset = str(run_cfg["dataset"])
    family = str(run_cfg["tokenizer_family"])
    vocab_limit = run_cfg.get("vocab_limit")
    preset = str(run_cfg["model_preset"])
    seed = int(run_cfg["seed"])
    fit_limit = int(run_cfg.get("fit_train_limit", 50000))

    df_ev = _load_dataset_split(dataset, "locked_test", max_rows=run_cfg.get("max_val_mols"), data_root=data_root)
    ev_smi = df_ev["canonical_smiles"].astype(str).tolist()
    ev_atoms = [int(x) for x in df_ev["n_heavy_atoms"].tolist()] if "n_heavy_atoms" in df_ev.columns else [1] * len(ev_smi)

    if run_cfg.get("pretrained_run_id"):
        zinc_df = _load_dataset_split("zinc250k", "train", max_rows=50000, data_root=data_root)
        tok = _get_cached_tokenizer("zinc250k", family, vocab_limit, zinc_df["canonical_smiles"].astype(str).tolist(), 50000, seed, data_root)
    else:
        df_tr = _load_dataset_split(dataset, "train", max_rows=run_cfg.get("max_train_mols"), data_root=data_root)
        tok = _get_cached_tokenizer(dataset, family, vocab_limit, df_tr["canonical_smiles"].astype(str).tolist(), fit_limit, seed, data_root)

    ev_seqs, _ = _get_cached_encoded(
        tok, dataset, "locked_test", family, vocab_limit, fit_limit, run_cfg.get("max_val_mols"), ev_smi, ev_atoms,
        is_train=False, seed=seed, data_root=data_root,
    )
    ev_ex, ev_unk, ev_tot, ev_trunc = _encode_ids(ev_seqs, ev_atoms, id_map)

    t0 = time.perf_counter()
    if task == "causal_lm":
        model = MolWarpTransformer.from_preset(
            preset,
            vocab_size=len(id_map),
            pos_encoding=str(run_cfg.get("pos_encoding", "rope")),
            arch="causal",
            dropout=0.0,
        ).to(device)
        model.load_state_dict(ckpt["model"])
        model.eval()
        total_bits = 0.0
        total_atoms = 0
        ln2 = math.log(2.0)
        eval_bs = 64 if device.type == "cuda" else 32
        with torch.no_grad():
            for start in range(0, len(ev_ex), eval_bs):
                batch = ev_ex[start : start + eval_bs]
                ids_list = [e[0] for e in batch]
                atoms_list = [e[1] for e in batch]
                x, mask = _pad_batch(ids_list, pad_id)
                x = x.to(device)
                mask = mask.to(device)
                inp = x[:, :-1]
                labels = x[:, 1:].clone()
                labels[mask[:, 1:] == 0] = -100
                with _autocast_ctx(device, amp_mode, amp_enabled):
                    logits = model(inp, attention_mask=mask[:, :-1])
                    loss_sum = F.cross_entropy(
                        logits.reshape(-1, logits.size(-1)),
                        labels.reshape(-1),
                        ignore_index=-100,
                        reduction="sum",
                    )
                total_bits += float(loss_sum.item()) / ln2
                total_atoms += sum(atoms_list)
        return {
            "run_id": run_cfg["run_id"],
            "task": "causal_lm",
            "dataset": dataset,
            "eval_split": "locked_test",
            "tokenizer_family": family,
            "vocab_size": len(id_map),
            "model_preset": preset,
            "seed": seed,
            "locked_test_bp_atom": float(total_bits / max(total_atoms, 1)),
            "val_bp_atom": float(total_bits / max(total_atoms, 1)),
            "locked_test_unk_rate": float(ev_unk / max(ev_tot, 1)),
            "locked_test_truncated": int(ev_trunc),
            "wall_sec": float(time.perf_counter() - t0),
            "peak_vram_mb": float(peak_vram_mb(device)),
        }

    # Property / regression locked_test evaluation.
    if task == "qm9_regression":
        target_cols = list(QM9_ALL_12)
        task_type = "regression"
    else:
        target_cols = [c for c in df_ev.columns if c.startswith("y_")]
        mn_manifest = json.loads((data_root / "processed" / "moleculenet" / "manifest.json").read_text())
        task_type = mn_manifest["datasets"][dataset.split(":", 1)[1]]["task_type"]

    backbone = MolWarpTransformer.from_preset(
        preset,
        vocab_size=len(id_map),
        pos_encoding=str(run_cfg.get("pos_encoding", "rope")),
        arch="causal",
        dropout=0.0,
    ).to(device)
    head = nn.Sequential(nn.LayerNorm(backbone.d_model), nn.Linear(backbone.d_model, len(target_cols))).to(device)
    backbone.load_state_dict(ckpt["backbone"])
    head.load_state_dict(ckpt["head"])
    y_mean = np.asarray(ckpt["y_mean"], dtype=np.float32)
    y_std = np.asarray(ckpt["y_std"], dtype=np.float32)
    y_ev_raw = df_ev[target_cols].to_numpy(dtype=np.float32)

    backbone.eval()
    head.eval()
    all_preds: List[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(ev_ex), 64):
            ids_list = [ev_ex[i][0] for i in range(start, min(start + 64, len(ev_ex)))]
            x, mask = _pad_batch(ids_list, pad_id)
            x = x.to(device)
            mask = mask.to(device)
            with _autocast_ctx(device, amp_mode, amp_enabled):
                hidden = _encode_hidden(backbone, x, mask)
                denom = mask.sum(dim=1, keepdim=True).clamp(min=1).to(hidden.dtype)
                pooled = (hidden * mask.unsqueeze(-1).to(hidden.dtype)).sum(dim=1) / denom
                preds = head(pooled).float().cpu().numpy()
            all_preds.append(preds)
    preds_np = np.vstack(all_preds) if all_preds else np.zeros_like(y_ev_raw)

    metrics: Dict[str, Any] = {}
    if task == "qm9_regression":
        preds_native = preds_np * y_std + y_mean
        per_t_mae: Dict[str, float] = {}
        for i, col in enumerate(target_cols):
            m = np.isfinite(y_ev_raw[:, i])
            per_t_mae[col] = float(np.mean(np.abs(preds_native[m, i] - y_ev_raw[m, i])))
        metrics["per_target_mae"] = per_t_mae
        metrics["intensive_mean_z_mae"] = float(np.mean([per_t_mae[c] / float(y_std[target_cols.index(c)]) for c in QM9_INTENSIVE]))
        metrics["extensive_mean_z_mae"] = float(np.mean([per_t_mae[c] / float(y_std[target_cols.index(c)]) for c in QM9_EXTENSIVE]))
        metrics["primary_metric"] = metrics["intensive_mean_z_mae"]
    elif task_type == "regression":
        preds_native = preds_np * y_std + y_mean
        m = np.isfinite(y_ev_raw)
        rmse = float(math.sqrt(np.mean((preds_native[m] - y_ev_raw[m]) ** 2)))
        metrics["rmse"] = rmse
        metrics["primary_metric"] = rmse
    else:
        aucs: List[float] = []
        for i in range(len(target_cols)):
            m = np.isfinite(y_ev_raw[:, i])
            yt = y_ev_raw[m, i]
            yp = preds_np[m, i]
            if len(np.unique(yt)) >= 2:
                aucs.append(float(roc_auc_score(yt, yp)))
        mean_auc = float(np.mean(aucs)) if aucs else float("nan")
        metrics["roc_auc"] = mean_auc
        metrics["primary_metric"] = mean_auc

    return {
        "run_id": run_cfg["run_id"],
        "task": task,
        "dataset": dataset,
        "eval_split": "locked_test",
        "tokenizer_family": family,
        "vocab_size": len(id_map),
        "model_preset": preset,
        "seed": seed,
        "locked_test_unk_rate": float(ev_unk / max(ev_tot, 1)),
        "wall_sec": float(time.perf_counter() - t0),
        "peak_vram_mb": float(peak_vram_mb(device)),
        **metrics,
    }


def _arm_signature(run_cfg: Dict[str, Any]) -> Tuple[Any, ...]:
    return (
        run_cfg["task"],
        run_cfg["dataset"],
        run_cfg["tokenizer_family"],
        run_cfg.get("vocab_limit"),
        run_cfg["model_preset"],
        run_cfg.get("pos_encoding", "rope"),
        run_cfg.get("parity_regime", "iso_flops"),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=str, default="experiments/manifest.json")
    parser.add_argument("--out-dir", type=str, required=True, help="Output dir (Google Drive path on Colab)")
    parser.add_argument("--mode", type=str, default="smoke", choices=["smoke", "full", "fallback_t4", "locked_test_final"])
    parser.add_argument("--budget-hours", type=float, default=12.0, help="Hard Colab GPU hour budget for smoke-test gate")
    parser.add_argument("--smoke-steps", type=int, default=10)
    parser.add_argument("--fallback-only", action="store_true", help="In smoke mode, test & project only in_t4_fallback runs")
    parser.add_argument("--checkpoint-interval", type=int, default=250)
    parser.add_argument("--data-root", type=str, default=None, help="Optional override for data/ directory")
    parser.add_argument("--confirm-frozen-tag", action="store_true", help="Required for single-shot locked_test_final")
    args = parser.parse_args()

    data_root = Path(args.data_root) if args.data_root else (REPO_ROOT / "data")
    manifest_path = Path(args.manifest) if Path(args.manifest).is_absolute() else (REPO_ROOT / args.manifest)
    manifest_sha = _sha256_file(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    git_hash = _git_hash()

    out_root = Path(args.out_dir) / f"{git_hash[:8]}_{manifest_sha[:8]}"
    out_root.mkdir(parents=True, exist_ok=True)

    runs: List[Dict[str, Any]] = list(manifest["runs"])
    if args.mode == "fallback_t4" or (args.mode == "smoke" and args.fallback_only):
        runs = [r for r in runs if bool(r.get("in_t4_fallback", False))]
    elif args.mode == "locked_test_final":
        if not args.confirm_frozen_tag:
            raise RuntimeError("locked_test_final requires --confirm-frozen-tag after freezing and tagging.")
        lock_file = out_root / "LOCKED_TEST_COMPLETE.json"
        if lock_file.exists():
            raise RuntimeError(f"Locked test was ALREADY evaluated once ({lock_file}); refusing second evaluation.")

    # Execute strictly in priority order (lowest priority number first).
    runs.sort(key=lambda r: (int(r.get("priority_tier", 1)), int(r.get("queue_order", 0)), r["run_id"]))

    # In smoke mode, run 1 representative seed per unique arm and multiply est_full_wall_sec by seed count.
    arm_seed_counts: Dict[str, int] = {}
    arm_fallback_counts: Dict[str, int] = {}
    if args.mode == "smoke":
        reps: List[Dict[str, Any]] = []
        sig_to_rep_id: Dict[Tuple[Any, ...], str] = {}
        for r in runs:
            sig = _arm_signature(r)
            if sig not in sig_to_rep_id:
                sig_to_rep_id[sig] = r["run_id"]
                arm_seed_counts[r["run_id"]] = 0
                arm_fallback_counts[r["run_id"]] = 0
                reps.append(r)
            rep_id = sig_to_rep_id[sig]
            arm_seed_counts[rep_id] += 1
            if bool(r.get("in_t4_fallback", False)):
                arm_fallback_counts[rep_id] += 1
        print(
            f"[oneshot] smoke deduplicated {len(runs)} total runs -> {len(reps)} unique arms (1 seed/arm)",
            flush=True,
        )
        runs = reps

    print(
        f"[oneshot] mode={args.mode} runs={len(runs)} git={git_hash[:8]} "
        f"manifest_sha={manifest_sha[:8]} out={out_root}",
        flush=True,
    )

    smoke_results: List[Dict[str, Any]] = []
    completed = 0
    failed = 0
    skipped = 0

    for idx, run_cfg in enumerate(runs, 1):
        run_id = str(run_cfg["run_id"])
        run_dir = out_root / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        if args.mode == "smoke":
            done_path = run_dir / "SMOKE_DONE.json"
        elif args.mode == "locked_test_final":
            done_path = run_dir / "LOCKED_TEST_DONE.json"
        else:
            done_path = run_dir / "DONE.json"
        fail_path = run_dir / "FAILED.json"

        if args.mode not in ("smoke", "locked_test_final") and done_path.exists():
            prev = json.loads(done_path.read_text(encoding="utf-8"))
            if prev.get("manifest_sha256") == manifest_sha:
                skipped += 1
                continue

        device, amp_mode, amp_enabled = _resolve_device_and_precision(str(run_cfg.get("precision", "bf16")))
        s_steps = args.smoke_steps if args.mode == "smoke" else None

        try:
            print(f"[oneshot] ({idx}/{len(runs)}) START {run_id} ({run_cfg['task']}, {run_cfg['dataset']}, {run_cfg['tokenizer_family']})", flush=True)
            if args.mode == "locked_test_final":
                res = _eval_locked_test_from_checkpoint(
                    run_cfg,
                    run_dir,
                    device,
                    amp_mode,
                    amp_enabled,
                    data_root=data_root,
                )
                if res is None:
                    skipped += 1
                    print(f"[oneshot] ({idx}/{len(runs)}) SKIP  {run_id} (no model_final.pt checkpoint)", flush=True)
                    continue
            elif run_cfg["task"] == "causal_lm":
                res = _run_causal_lm_arm(
                    run_cfg,
                    run_dir,
                    device,
                    amp_mode,
                    amp_enabled,
                    smoke_steps=s_steps,
                    checkpoint_interval_steps=args.checkpoint_interval,
                    eval_split="val",
                    data_root=data_root,
                )
            else:
                res = _run_property_arm(
                    run_cfg,
                    run_dir,
                    out_root,
                    device,
                    amp_mode,
                    amp_enabled,
                    smoke_steps=s_steps,
                    eval_split="val",
                    data_root=data_root,
                )
            res["git_hash"] = git_hash
            res["manifest_sha256"] = manifest_sha
            res["finished_at"] = datetime.now().isoformat(timespec="seconds")
            done_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
            if fail_path.exists():
                fail_path.unlink()
            completed += 1
            if args.mode == "smoke":
                res["seed_multiplier"] = int(arm_seed_counts.get(run_id, 1))
                res["fallback_seed_multiplier"] = int(arm_fallback_counts.get(run_id, 0))
                smoke_results.append(res)
            print(
                f"[oneshot] ({idx}/{len(runs)}) DONE  {run_id} wall={res['wall_sec']:.1f}s "
                f"vram={res['peak_vram_mb']:.0f}MB metric={res.get('val_bp_atom', res.get('primary_metric'))}",
                flush=True,
            )
        except Exception as exc:
            failed += 1
            err_payload = {
                "run_id": run_id,
                "error_type": type(exc).__name__,
                "error": str(exc),
                "traceback": traceback.format_exc(),
                "failed_at": datetime.now().isoformat(timespec="seconds"),
            }
            fail_path.write_text(json.dumps(err_payload, indent=2), encoding="utf-8")
            print(f"[oneshot] ({idx}/{len(runs)}) FAIL  {run_id}: {type(exc).__name__}: {exc}", flush=True)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()

    if args.mode == "smoke":
        total_est_hours = sum(
            r.get("est_full_wall_sec", 0.0) * r.get("seed_multiplier", 1) for r in smoke_results
        ) / 3600.0
        fallback_est_hours = sum(
            r.get("est_full_wall_sec", 0.0) * r.get("fallback_seed_multiplier", 0) for r in smoke_results
        ) / 3600.0
        max_vram = max((r.get("peak_vram_mb", 0.0) for r in smoke_results), default=0.0)
        gate3_pass = (failed == 0) and (total_est_hours <= args.budget_hours)
        smoke_summary = {
            "gate3_verdict": "PASS" if gate3_pass else "FAIL",
            "completed_unique_arms": completed,
            "completed": completed,
            "failed": failed,
            "projected_total_gpu_hours": round(total_est_hours, 3),
            "projected_t4_fallback_gpu_hours": round(fallback_est_hours, 3),
            "budget_hours": args.budget_hours,
            "max_peak_vram_mb": round(max_vram, 1),
            "git_hash": git_hash,
            "manifest_sha256": manifest_sha,
            "per_arm": [
                {
                    "run_id": r["run_id"],
                    "seeds": r.get("seed_multiplier", 1),
                    "est_single_seed_min": round(r.get("est_full_wall_sec", 0.0) / 60.0, 2),
                    "est_all_seeds_min": round((r.get("est_full_wall_sec", 0.0) * r.get("seed_multiplier", 1)) / 60.0, 2),
                    "peak_vram_mb": round(r.get("peak_vram_mb", 0.0), 1),
                    "tokens_per_sec": round(r.get("tokens_per_sec", 0.0), 1),
                }
                for r in smoke_results
            ],
        }
        (out_root / "GATE3_SMOKE_SUMMARY.json").write_text(json.dumps(smoke_summary, indent=2), encoding="utf-8")
        print(json.dumps(smoke_summary, indent=2), flush=True)
        if not gate3_pass:
            print("[oneshot] GATE 3 SMOKE FAILED — halting before full run!", flush=True)
            sys.exit(2)
    elif args.mode == "locked_test_final":
        (out_root / "LOCKED_TEST_COMPLETE.json").write_text(
            json.dumps(
                {
                    "completed": completed,
                    "skipped_no_checkpoint": skipped,
                    "failed": failed,
                    "git_hash": git_hash,
                    "manifest_sha256": manifest_sha,
                    "finished_at": datetime.now().isoformat(timespec="seconds"),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    print(f"[oneshot] FINISHED mode={args.mode}: completed={completed} skipped={skipped} failed={failed}", flush=True)


if __name__ == "__main__":
    main()
