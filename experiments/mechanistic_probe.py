#!/usr/bin/env python3
"""Mechanistic attention probe: positional encoding x causal mask -> graph distance.

Figure 3 (``fig3_mechanistic_pe_mask_heatmap``) needs an artifact no other stage
produces: how attention probability is distributed over *molecular graph
distance*. This script trains one arm per (positional encoding, mask) at a
matched iso-FLOPs budget, then probes the trained attention maps on the frozen
validation split and writes that matrix.

Metric (per arm, per graph-distance bin ``d``):

    share(d) = mean over token rows, molecules, layers and heads of
               [ attention mass on atom-tokens at graph distance d ]
               normalized within each row over the valid atom-token targets

So each row of the heatmap is a distribution over ``d`` that sums to 1: values
near ``d=1`` mean attention stays local in the molecular graph, values drifting
to ``>=5`` mean the linearization has stretched spatial locality. Only tokens
that map to a heavy atom are usable targets; structural glyphs (branches, ring
closures) are excluded from the normalization rather than counted as far away.

Outputs (default ``experiments/results/``):

* ``mechanistic_pe_mask.json``  -- rows/columns/values matrix read by Fig 3.
* ``mechanistic_pe_mask.csv``   -- same matrix as a labelled table.
* ``mechanistic_probe_runs.csv``-- per-arm training provenance (FLOPs, stop
  reason, val metric) so the heatmap is traceable to matched-compute arms.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
EXPERIMENTS_DIR = REPO_ROOT / "experiments"
for _path in (str(SRC_DIR), str(EXPERIMENTS_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

DEFAULT_OUT_DIR = REPO_ROOT / "experiments" / "results"

# Graph-distance bins: 1,2,3,4,>=5 bonds.
BIN_EDGES = (1, 2, 3, 4, 5)
BIN_LABELS = ("d=1", "d=2", "d=3", "d=4", "d>=5")


# ---------------------------------------------------------------------------
# Pure geometry helpers (unit-tested)
# ---------------------------------------------------------------------------


def bin_index(distances: np.ndarray) -> np.ndarray:
    """Map integer graph distances to 0..len(BIN_EDGES)-1 (``>=5`` in the last)."""
    d = np.asarray(distances, dtype=float)
    idx = np.clip(np.rint(np.nan_to_num(d, nan=1.0)).astype(int), 1, BIN_EDGES[-1])
    return idx - 1


def attention_mass_by_distance(
    attention: np.ndarray,
    distances: np.ndarray,
    bin_edges: Sequence[int] = BIN_EDGES,
) -> np.ndarray:
    """Row-normalized attention mass per graph-distance bin.

    ``attention`` and ``distances`` are ``[T, T]`` over the *token* positions
    (special tokens already stripped); ``distances`` is ``nan`` wherever a token
    does not map to a heavy atom. Returns a length-``len(bin_edges)`` vector
    summing to 1, or ``nan`` if no valid row exists.
    """
    attn = np.asarray(attention, dtype=float)
    dist = np.asarray(distances, dtype=float)
    if attn.shape != dist.shape or attn.ndim != 2:
        raise ValueError(f"Expected matching [T, T] inputs, got {attn.shape} and {dist.shape}")

    valid = np.isfinite(dist) & ~np.eye(attn.shape[0], dtype=bool)
    if not valid.any():
        return np.full(len(bin_edges), np.nan)

    idx_all = bin_index(np.where(valid, dist, 0.0))
    totals = np.zeros(len(bin_edges), dtype=float)
    used_rows = 0
    for row in range(attn.shape[0]):
        cols = valid[row]
        if not cols.any():
            continue
        weights = np.clip(attn[row][cols], 0.0, None)
        denom = weights.sum()
        if not np.isfinite(denom) or denom <= 0.0:
            continue
        weights = weights / denom
        totals += np.bincount(idx_all[row][cols], weights=weights, minlength=len(bin_edges))
        used_rows += 1
    if used_rows == 0 or totals.sum() <= 0.0:
        return np.full(len(bin_edges), np.nan)
    return totals / totals.sum()


def token_graph_distances(mol: Any, tokens: Sequence[str]) -> np.ndarray:
    """Token-token shortest-path distances in the heavy-atom graph (``nan`` if unmapped)."""
    from rdkit import Chem  # noqa: PLC0415

    from molwarp.measure import align_atoms_to_tokens  # noqa: PLC0415

    try:
        alignment = align_atoms_to_tokens(mol, list(tokens))
    except Exception:  # noqa: BLE001 - non-SMILES grammars / unparsable reconstructions
        return np.full((len(tokens), len(tokens)), np.nan)

    token_to_atom = np.full(len(tokens), -1, dtype=int)
    for atom_idx, token_pos in alignment["atom_to_token"].items():
        if 0 <= int(token_pos) < len(tokens):
            token_to_atom[int(token_pos)] = int(atom_idx)

    graph = Chem.GetDistanceMatrix(mol)  # heavy-atom topological distances
    dist = np.full((len(tokens), len(tokens)), np.nan, dtype=float)
    mapped = np.flatnonzero(token_to_atom >= 0)
    for i in mapped:
        for j in mapped:
            dist[i, j] = float(graph[token_to_atom[i], token_to_atom[j]])
    return dist


# ---------------------------------------------------------------------------
# Probing a trained arm
# ---------------------------------------------------------------------------


def probe_arm(model: Any, codec: Any, smiles: Sequence[str], device: Any, max_len: int) -> tuple[np.ndarray, int]:
    """Return (aggregated bin shares, number of molecules actually probed)."""
    import torch  # noqa: PLC0415
    from rdkit import Chem  # noqa: PLC0415

    model.eval()
    model.enable_attention_probe(True)
    totals = np.zeros(len(BIN_EDGES), dtype=float)
    used = 0

    with torch.no_grad():
        for smi in smiles:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue
            tokens = codec.tokens(smi)
            if not tokens or len(tokens) + 2 > max_len:
                continue
            dist = token_graph_distances(mol, tokens)
            if not np.isfinite(dist).any():
                continue

            ids = codec.encode_ids(smi, add_special_tokens=True)
            if len(ids) > max_len:
                continue
            input_ids = torch.tensor([ids], dtype=torch.long, device=device)
            mask = torch.ones_like(input_ids)
            model(input_ids, attention_mask=mask)
            layers = model.get_attention_probe()
            if not layers:
                continue

            # [L, 1, H, S, S] -> mean over layers & heads -> [S, S]
            attn = torch.stack(layers, dim=0).mean(dim=0)[0].mean(dim=0).cpu().numpy()
            # Strip <bos>/<eos> so indices match the token list.
            attn_tokens = attn[1 : len(tokens) + 1, 1 : len(tokens) + 1]
            shares = attention_mass_by_distance(attn_tokens, dist)
            if np.isfinite(shares).all():
                totals += shares
                used += 1

    model.enable_attention_probe(False)
    if used == 0:
        return np.full(len(BIN_EDGES), np.nan), 0
    return totals / totals.sum(), used


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def _row_label(pos_encoding: str, arch: str) -> str:
    pos = {"rope": "RoPE", "alibi": "ALiBi", "nope": "NoPE"}.get(pos_encoding, pos_encoding)
    mask = "causal" if arch == "causal" else "bidirectional"
    return f"{pos} + {mask}"


def _build_args(cli: argparse.Namespace) -> argparse.Namespace:
    """Reuse the trainer's parser so every attribute it expects exists."""
    import train_baselines as tb  # noqa: PLC0415

    argv = [
        "--task", "causal_lm",
        "--tokenizer", cli.tokenizer,
        "--preset", cli.preset,
        "--device", cli.device,
        "--budget-sec", str(cli.budget_sec),
        "--batch-size", str(cli.batch_size),
        "--max-seq-len", str(cli.max_seq_len),
        "--seed", str(cli.seed),
    ]
    if cli.iso_flops and cli.iso_flops > 0:
        argv += ["--iso-flops", str(cli.iso_flops)]
    if cli.smoke_test:
        argv.append("--smoke-test")
    return tb.build_parser().parse_args(argv)


def run(cli: argparse.Namespace) -> dict[str, Any]:
    import train_baselines as tb  # noqa: PLC0415
    from molwarp.models.transformer import MolWarpTransformer  # noqa: PLC0415

    out_dir = Path(cli.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_s, _, val_s, _, synth = tb.load_train_val(
        "causal_lm", Path(cli.train_split), Path(cli.val_split)
    )
    if synth:
        raise RuntimeError("Probe requires the frozen real split (data_is_synthetic=True)")
    if cli.max_val_molecules and cli.max_val_molecules > 0:
        val_s = val_s[: cli.max_val_molecules]
    print(f"[probe] train={len(train_s)} val={len(val_s)} tokenizer={cli.tokenizer}")

    codec = tb.TokenCodec(cli.tokenizer)
    codec.build_vocab(train_s)

    rows: list[str] = []
    values: list[list[float]] = []
    provenance: list[dict[str, Any]] = []

    for arch in cli.archs:
        for pos in cli.pos_encodings:
            args = _build_args(cli)
            args.arch = arch
            args.pos_encoding = pos
            args.tokenizer = cli.tokenizer
            args.preset = cli.preset
            if cli.iso_flops and cli.iso_flops > 0:
                args.iso_flops = float(cli.iso_flops)
            device = tb._resolve_device(cli.device)

            print(f"[probe] training {pos}/{arch} @ iso_flops={args.iso_flops}")
            metrics, model = tb.train_language_model(
                args, codec, train_s, val_s, device, capture_model=True
            )
            if not isinstance(model, MolWarpTransformer):  # pragma: no cover - defensive
                raise TypeError("trainer did not return a MolWarpTransformer")

            shares, n_probed = probe_arm(model, codec, val_s, device, int(args.max_seq_len))
            label = _row_label(pos, arch)
            print(
                f"[probe] {label}: d=1 {shares[0]:.4f} | d>=5 {shares[-1]:.4f} | "
                f"mols={n_probed} | flops={metrics['total_flops']:.3e} | "
                f"stop={metrics.get('stop_reason')}"
            )
            rows.append(label)
            values.append([float(v) for v in shares])
            provenance.append(
                {
                    "row": label,
                    "pos_encoding": pos,
                    "arch": arch,
                    "tokenizer": cli.tokenizer,
                    "preset": cli.preset,
                    "num_probed_molecules": n_probed,
                    "val_metric": metrics.get("val_metric"),
                    "total_flops": metrics.get("total_flops"),
                    "tokens_processed": metrics.get("tokens_processed"),
                    "num_steps": metrics.get("num_steps"),
                    "stop_reason": metrics.get("stop_reason"),
                    "peak_vram_mb": metrics.get("peak_vram_mb"),
                }
            )

    payload = {
        "rows": rows,
        "columns": list(BIN_LABELS),
        "values": values,
        "xlabel": "Graph-distance bin",
        "ylabel": "Positional encoding / mask",
        "cbar_label": "Attention mass share",
        "metric": "row-normalized attention mass over atom-tokens at graph distance d",
        "tokenizer": cli.tokenizer,
        "preset": cli.preset,
        "iso_flops": cli.iso_flops,
        "num_val_molecules": len(val_s),
    }
    json_path = out_dir / "mechanistic_pe_mask.json"
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    csv_path = out_dir / "mechanistic_pe_mask.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["", *BIN_LABELS])
        for label, row in zip(rows, values):
            writer.writerow([label, *[f"{v:.6f}" for v in row]])

    prov_path = out_dir / "mechanistic_probe_runs.csv"
    with prov_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(provenance[0]))
        writer.writeheader()
        writer.writerows(provenance)

    print(f"[probe] wrote {json_path}")
    print(f"[probe] wrote {csv_path}")
    print(f"[probe] wrote {prov_path}")
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Mechanistic PE x mask attention probe (Fig 3).")
    parser.add_argument("--train-split", type=Path,
                        default=REPO_ROOT / "autoresearch" / "splits" / "track_b_train.jsonl")
    parser.add_argument("--val-split", type=Path,
                        default=REPO_ROOT / "autoresearch" / "splits" / "track_b_val.jsonl")
    parser.add_argument("--tokenizer", default="canonical")
    parser.add_argument("--pos-encodings", nargs="+", default=["rope", "alibi", "nope"])
    parser.add_argument("--archs", nargs="+", default=["causal", "mlm"])
    parser.add_argument("--preset", default="10m")
    parser.add_argument("--iso-flops", type=float, default=5e12)
    parser.add_argument("--budget-sec", type=float, default=180.0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-seq-len", type=int, default=192)
    parser.add_argument("--max-val-molecules", type=int, default=0, help="0 = all")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    cli = build_parser().parse_args(argv)
    if cli.smoke_test:
        cli.budget_sec = min(float(cli.budget_sec), 20.0)
        cli.max_seq_len = min(int(cli.max_seq_len), 48)
        cli.batch_size = min(int(cli.batch_size), 4)
        cli.max_val_molecules = 8
        if cli.preset == "10m":
            cli.preset = "tiny"
    run(cli)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
