#!/usr/bin/env python3
"""Preflight checks for the molwarp Stage 1-2 GPU suite.

Verifies the Python version, required packages, CUDA/GPU VRAM, dataset
integrity and runs a 2-step worst-case VRAM stress test against a
``preset=10m`` :class:`molwarp.models.transformer.MolWarpTransformer`
(``batch_size=16``, ``max_seq_len=192``, ``--amp auto``).

Exits ``0`` on PASS and ``1`` on FAIL so shell/PowerShell wrappers can gate the
expensive training runs on it.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
EXPERIMENTS_DIR = REPO_ROOT / "experiments"
for _path in (SRC_DIR, EXPERIMENTS_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

REQUIRED_PACKAGES = (
    "torch",
    "pyarrow",
    "rdkit",
    "selfies",
    "xgboost",
    "scipy",
    "matplotlib",
    "pandas",
    "sklearn",
    "molwarp",
)


def _check(name: str, ok: bool, detail: str, *, required: bool = True) -> dict[str, Any]:
    status = "PASS" if ok else ("FAIL" if required else "WARN")
    return {"check": name, "status": status, "detail": detail}


def check_python() -> dict[str, Any]:
    ok = sys.version_info >= (3, 11)
    return _check(
        "python>=3.11",
        ok,
        f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
    )


def check_packages() -> list[dict[str, Any]]:
    results = []
    for package in REQUIRED_PACKAGES:
        spec = importlib.util.find_spec(package)
        results.append(_check(f"package:{package}", spec is not None, "importable" if spec else "MISSING"))
    return results


def check_cuda(device: str) -> list[dict[str, Any]]:
    import torch

    available = bool(torch.cuda.is_available())
    if device == "cuda":
        results = [_check("cuda_available", available, "torch.cuda.is_available()")]
    else:
        results = [_check("cuda_available", available, "optional for this device", required=False)]
    if not available:
        return results
    try:
        props = torch.cuda.get_device_properties(0)
        total_mb = float(props.total_memory) / (1024.0**2)
        results.append(_check("gpu_visible", True, f"{props.name} ({total_mb:.0f} MiB)"))
        results.append(
            _check(
                "gpu_vram_6gb",
                total_mb >= 5000.0,
                f"{total_mb:.0f} MiB total",
                required=False,
            )
        )
        if hasattr(torch.cuda, "is_bf16_supported"):
            results.append(
                _check(
                    "bf16_supported",
                    bool(torch.cuda.is_bf16_supported()),
                    "auto-AMP will use bf16" if torch.cuda.is_bf16_supported() else "auto-AMP will use fp16",
                    required=False,
                )
            )
    except Exception as exc:  # pragma: no cover - exotic driver failure
        results.append(_check("gpu_visible", False, str(exc)))
    return results


def _find_split(base: Path, stem: str) -> Path | None:
    for suffix in (".parquet", ".jsonl", ".csv", ".smi", ".txt"):
        candidate = base / f"{stem}{suffix}"
        if candidate.exists():
            return candidate
    return None


def check_dataset(data_dir: Path, dataset_name: str) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    if dataset_name in ("", "auto", "AUTO"):
        processed = data_dir / "processed"
        datasets = sorted(p.name for p in processed.glob("*") if p.is_dir()) if processed.exists() else []
        results.append(
            _check(
                "dataset:auto",
                bool(datasets),
                f"found processed datasets: {datasets or 'none'}",
            )
        )
        return results
    base = data_dir / "processed" / dataset_name
    if not base.exists():
        base = data_dir / dataset_name
    train = _find_split(base, "train")
    val = _find_split(base, "val")
    results.append(_check(f"dataset:{dataset_name}:train", train is not None, str(train or base)))
    results.append(_check(f"dataset:{dataset_name}:val", val is not None, str(val or base)))
    if train is not None and val is not None:
        try:
            import json as _json

            def _smiles(path: Path) -> set[str]:
                out: set[str] = set()
                if path.suffix == ".parquet":
                    import pandas as pd

                    frame = pd.read_parquet(path)
                    col = "canonical_smiles" if "canonical_smiles" in frame else "smiles"
                    out.update(str(s) for s in frame[col].dropna().tolist())
                elif path.suffix == ".jsonl":
                    for line in path.read_text(encoding="utf-8").splitlines():
                        line = line.strip()
                        if line:
                            rec = _json.loads(line)
                            smi = rec.get("canonical_smiles") or rec.get("smiles")
                            if smi:
                                out.add(str(smi))
                else:
                    for line in path.read_text(encoding="utf-8").splitlines():
                        line = line.strip()
                        if line and not line.startswith("#"):
                            out.add(line.split()[0])
                return out

            overlap = _smiles(train) & _smiles(val)
            results.append(
                _check(
                    f"dataset:{dataset_name}:no_leak",
                    not overlap,
                    f"{len(overlap)} canonical overlap",
                )
            )
        except Exception as exc:  # pragma: no cover - defensive
            results.append(_check(f"dataset:{dataset_name}:no_leak", False, str(exc), required=False))
    return results


def stress_test(
    device: str,
    preset: str,
    batch_size: int,
    max_seq_len: int,
    amp: str,
    vram_limit_mb: float,
    vocab_size: int = 256,
) -> dict[str, Any]:
    import torch
    from molwarp.flops import peak_vram_mb, reset_peak_vram
    from molwarp.models.transformer import MolWarpTransformer
    import train_baselines as tb

    resolved = tb._resolve_device(device)
    model = MolWarpTransformer.from_preset(
        preset,
        vocab_size=vocab_size,
        pos_encoding="rope",
        arch="causal",
        task="causal_lm",
        dropout=0.0,
    ).to(resolved)
    if model.max_seq_len < max_seq_len:
        model.max_seq_len = max_seq_len
    amp_dtype, amp_enabled, scaler = tb._resolve_amp(argparse.Namespace(amp=amp), resolved)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    input_ids = torch.randint(4, vocab_size, (batch_size, max_seq_len), device=resolved)
    attention = torch.ones_like(input_ids)
    reset_peak_vram(resolved)
    model.train()
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        with tb._autocast_context(amp_dtype, amp_enabled):
            logits = model(input_ids[:, :-1], attention_mask=attention[:, :-1])
            loss = torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                input_ids[:, 1:].reshape(-1),
            )
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
    peak = float(peak_vram_mb(resolved))
    del optimizer, model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if resolved.type == "cuda":
        ok = peak < float(vram_limit_mb)
        detail = f"peak_vram_mb={peak:.1f} < {vram_limit_mb:.0f} (preset={preset}, bs={batch_size}, seq={max_seq_len}, amp={amp_dtype})"
    else:
        ok = True
        detail = f"CPU stress step OK (amp={amp_dtype}); peak_vram_mb={peak:.1f} (no CUDA limit)"
    return _check("vram_stress_2step", ok, detail)


def run_preflight(args) -> tuple[int, list[dict[str, Any]]]:
    results: list[dict[str, Any]] = [check_python()]
    results.extend(check_packages())
    results.extend(check_cuda(args.device))
    if not args.skip_data_check:
        results.extend(check_dataset(Path(args.data_dir), args.dataset_name))
    try:
        results.append(
            stress_test(
                device=args.device,
                preset=args.preset,
                batch_size=args.batch_size,
                max_seq_len=args.max_seq_len,
                amp=args.amp,
                vram_limit_mb=args.vram_limit_mb,
            )
        )
    except Exception as exc:  # pragma: no cover - surfaced as FAIL
        results.append(_check("vram_stress_2step", False, f"{type(exc).__name__}: {exc}"))

    failed = [r for r in results if r["status"] == "FAIL"]
    return (1 if failed else 0), results


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="molwarp GPU preflight / 6 GB VRAM stress check")
    p.add_argument("--device", default="auto")
    p.add_argument("--preset", default="10m")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-seq-len", type=int, default=192)
    p.add_argument("--amp", choices=["auto", "bf16", "fp16", "none"], default="auto")
    p.add_argument("--vram-limit-mb", type=float, default=4500.0)
    p.add_argument("--skip-data-check", action="store_true")
    p.add_argument("--data-dir", default=str(REPO_ROOT / "data"))
    p.add_argument("--dataset-name", default="auto")
    p.add_argument("--json-out", type=Path, default=None)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    code, results = run_preflight(args)
    payload = {
        "status": "PASS" if code == 0 else "FAIL",
        "device": args.device,
        "preset": args.preset,
        "batch_size": args.batch_size,
        "max_seq_len": args.max_seq_len,
        "amp": args.amp,
        "checks": results,
    }
    for row in results:
        print(f"[{row['status']}] {row['check']}: {row['detail']}")
    print(f"[preflight] {payload['status']} ({len(results)} checks)")
    if args.json_out is not None:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
