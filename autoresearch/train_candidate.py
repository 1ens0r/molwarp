#!/usr/bin/env python3
"""Track B mutable training candidate (fixed wall-clock iso-FLOPs search).

Matches the CLI contract of ``autoresearch/eval_track_b.py``::

    train_candidate.py --train-split PATH --val-split PATH \\
        --budget-sec 300 --metrics-out PATH [--baseline]

The script trains a single-GPU (or CPU fallback) molecular Transformer on the
frozen scaffold splits and writes exact iso-FLOPs metrics to ``--metrics-out``.
Only this file may be modified during Track B autoresearch; the evaluation
harness, invariants, and splits are immutable.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
EXPERIMENTS_DIR = REPO_ROOT / "experiments"
for _p in (str(SRC_DIR), str(EXPERIMENTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import train_baselines as tb  # noqa: E402  (stable infra, not the mutable target)

QM9_TARGETS = ("mu", "alpha", "gap", "homo", "lumo", "r2")


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if hasattr(obj, "item"):
        try:
            return obj.item()
        except Exception:
            pass
    return str(obj)


def _read_split(path: Path) -> tuple[list[str], list[list[float]] | None]:
    smiles: list[str] = []
    targets: list[list[float]] = []
    all_targets = True
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line) if path.suffix == ".jsonl" else {"smiles": line.split()[0]}
            smi = rec.get("canonical_smiles") or rec.get("smiles") or rec.get("smi")
            if not smi:
                continue
            smiles.append(str(smi))
            if all(k in rec for k in QM9_TARGETS):
                targets.append([float(rec[k]) for k in QM9_TARGETS])
            else:
                all_targets = False
    if not smiles:
        raise ValueError(f"Empty split: {path}")
    return smiles, (targets if all_targets and len(targets) == len(smiles) else None)


def _candidate_config(baseline: bool) -> dict[str, Any]:
    """Return architecture/training hyperparameters (env-overridable)."""
    cfg: dict[str, Any] = {
        "preset": "tiny",
        "pos_encoding": "rope",
        "arch": "causal",
        "batch_size": 32,
        "lr": 3e-4,
        "max_seq_len": 256,
        "dropout": 0.1,
        "freeze_encoder": False,
        "tokenizer": "canonical_smiles",
        "seed": 0,
    }
    if baseline:
        return cfg
    # Candidate may explore via environment variables without editing this file's
    # CLI contract (the evaluator always invokes the same arguments).
    overrides = {
        "MOLWARP_CANDIDATE_PRESET": ("preset", str),
        "MOLWARP_CANDIDATE_POS": ("pos_encoding", str),
        "MOLWARP_CANDIDATE_ARCH": ("arch", str),
        "MOLWARP_CANDIDATE_BATCH": ("batch_size", int),
        "MOLWARP_CANDIDATE_LR": ("lr", float),
        "MOLWARP_CANDIDATE_MAX_SEQ_LEN": ("max_seq_len", int),
        "MOLWARP_CANDIDATE_DROPOUT": ("dropout", float),
        "MOLWARP_CANDIDATE_FREEZE": ("freeze_encoder", lambda v: str(v).lower() in ("1", "true", "yes")),
        "MOLWARP_CANDIDATE_TOKENIZER": ("tokenizer", str),
        "MOLWARP_CANDIDATE_SEED": ("seed", int),
    }
    for env_key, (field, cast) in overrides.items():
        if env_key in os.environ:
            try:
                cfg[field] = cast(os.environ[env_key])
            except Exception:
                pass
    return cfg


def _metrics_args(cfg: dict[str, Any], budget_sec: float, task: str) -> SimpleNamespace:
    return SimpleNamespace(
        task=task,
        tokenizer=cfg["tokenizer"],
        pos_encoding=cfg["pos_encoding"],
        arch=cfg["arch"],
        preset=cfg["preset"],
        max_seq_len=int(cfg["max_seq_len"]),
        batch_size=int(cfg["batch_size"]),
        lr=float(cfg["lr"]),
        dropout=float(cfg["dropout"]),
        freeze_encoder=bool(cfg["freeze_encoder"]),
        budget_sec=float(budget_sec),
        iso_flops=None,
        max_steps=None,
        smoke_test=False,
        seed=int(cfg["seed"]),
        output_dir=REPO_ROOT / "autoresearch" / "artifacts",
        data_path=None,
        val_frac=0.1,
        xgb_estimators=None,
    )


def _pick_device() -> Any:
    try:
        import torch
    except Exception:
        return None
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Track B fixed-budget training candidate.")
    parser.add_argument("--train-split", type=Path, required=True)
    parser.add_argument("--val-split", type=Path, required=True)
    parser.add_argument("--budget-sec", type=float, default=300.0)
    parser.add_argument("--metrics-out", type=Path, required=True)
    parser.add_argument("--baseline", action="store_true")
    args = parser.parse_args(argv)

    train_smiles, train_targets = _read_split(args.train_split)
    val_smiles, val_targets = _read_split(args.val_split)

    mode = os.environ.get("MOLWARP_TRACK_B_TASK", "").lower()
    if mode not in ("causal_lm", "qm9_intensive"):
        mode = "qm9_intensive" if (train_targets is not None and val_targets is not None) else "causal_lm"

    cfg = _candidate_config(args.baseline)
    device = _pick_device()
    if mode == "causal_lm":
        device = device if device is not None else "cpu"
        cfg["arch"] = "causal" if args.baseline else cfg["arch"]
        if args.baseline:
            cfg["pos_encoding"] = "rope"
    else:
        device = device if device is not None else "cpu"

    metric_args = _metrics_args(cfg, args.budget_sec, mode)

    # Deterministic dedupe by canonical SMILES within each split (no test access).
    def _dedupe(smiles: list[str], targets: list[list[float]] | None):
        seen: set[str] = set()
        out_s, out_t = [], []
        for i, smi in enumerate(smiles):
            key = tb._canonical(smi)
            if key in seen:
                continue
            seen.add(key)
            out_s.append(smi)
            if targets is not None:
                out_t.append(targets[i])
        return out_s, (out_t if targets is not None else None)

    train_smiles, train_targets = _dedupe(train_smiles, train_targets)
    val_smiles, val_targets = _dedupe(val_smiles, val_targets)

    codec = tb.TokenCodec(cfg["tokenizer"])
    codec.build_vocab(train_smiles)

    if mode == "qm9_intensive":
        if train_targets is None or val_targets is None:
            raise RuntimeError("qm9_intensive mode requires per-molecule targets in both splits")
        metrics = tb.train_qm9_regression(
            metric_args, codec, train_smiles, train_targets, val_smiles, val_targets, device
        )
    else:
        metrics = tb.train_language_model(
            metric_args, codec, train_smiles, val_smiles, device
        )

    val_metric = float(metrics.get("val_metric", float("inf")))
    total_flops = float(metrics.get("total_flops", 0.0))
    tokens_processed = int(metrics.get("tokens_processed", 0))
    param_count = int(metrics.get("param_count", 0))
    peak = float(metrics.get("peak_vram_mb", 0.0))

    # Fail closed rather than silently emitting non-finite accounting.
    if not math.isfinite(val_metric):
        val_metric = float("inf")

    payload = dict(metrics)
    payload.update(
        {
            "val_metric": val_metric,
            "total_flops": total_flops,
            "tokens_processed": tokens_processed,
            "param_count": param_count,
            "peak_vram_mb": peak,
            "mode": mode,
            "baseline": bool(args.baseline),
            "budget_sec": float(args.budget_sec),
            "train_split": str(args.train_split),
            "val_split": str(args.val_split),
        }
    )

    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_out.write_text(json.dumps(payload, indent=2, default=_json_default) + "\n", encoding="utf-8")
    print(json.dumps({k: payload[k] for k in ("val_metric", "total_flops", "tokens_processed", "param_count", "peak_vram_mb")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
