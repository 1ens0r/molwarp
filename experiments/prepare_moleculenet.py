"""Leak-free Bemis-Murcko 80/10/10 scaffold splitter for MoleculeNet benchmarks.

Downloads the 6 Tier-1 MoleculeNet datasets (BBBP, BACE, ClinTox, ESOL,
FreeSolv, Lipophilicity) and optional Tier-2 datasets (Tox21, SIDER, HIV) from
official DeepChem S3 mirrors, deduplicates strictly by canonical isomeric SMILES
AND full InChIKey prior to splitting, partitions using canonical DeepChem/OGB
deterministic largest-scaffold-first 80/10/10 Bemis-Murcko scaffold splits,
verifies 0 SMILES / 0 InChIKey / 0 non-empty scaffold leakage across train/val/test,
and writes SHA-256 hashes to ``data/processed/moleculenet/manifest.json``.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem import inchi
from rdkit.Chem.Scaffolds import MurckoScaffold

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = REPO_ROOT / "data" / "processed" / "moleculenet"

MOLECULENET_SPECS: Dict[str, Dict[str, Any]] = {
    "bbbp": {
        "tier": 1,
        "url": "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/BBBP.csv",
        "smiles_col": "smiles",
        "target_cols": ["p_np"],
        "task_type": "classification",
        "metric": "roc_auc",
    },
    "bace": {
        "tier": 1,
        "url": "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/bace.csv",
        "smiles_col": "mol",
        "target_cols": ["Class"],
        "task_type": "classification",
        "metric": "roc_auc",
    },
    "clintox": {
        "tier": 1,
        "url": "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/clintox.csv.gz",
        "smiles_col": "smiles",
        "target_cols": ["FDA_APPROVED", "CT_TOX"],
        "task_type": "classification",
        "metric": "roc_auc",
    },
    "esol": {
        "tier": 1,
        "url": "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/delaney-processed.csv",
        "smiles_col": "smiles",
        "target_cols": ["measured log solubility in mols per litre"],
        "task_type": "regression",
        "metric": "rmse",
    },
    "freesolv": {
        "tier": 1,
        "url": "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/SAMPL.csv",
        "smiles_col": "smiles",
        "target_cols": ["expt"],
        "task_type": "regression",
        "metric": "rmse",
    },
    "lipophilicity": {
        "tier": 1,
        "url": "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/Lipophilicity.csv",
        "smiles_col": "smiles",
        "target_cols": ["exp"],
        "task_type": "regression",
        "metric": "rmse",
    },
    "tox21": {
        "tier": 2,
        "url": "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/tox21.csv.gz",
        "smiles_col": "smiles",
        "target_cols": [
            "NR-AR", "NR-AR-LBD", "NR-AhR", "NR-Aromatase", "NR-ER", "NR-ER-LBD",
            "NR-PPAR-gamma", "SR-ARE", "SR-ATAD5", "SR-HSE", "SR-MMP", "SR-p53",
        ],
        "task_type": "classification",
        "metric": "roc_auc",
    },
    "sider": {
        "tier": 2,
        "url": "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/sider.csv.gz",
        "smiles_col": "smiles",
        "target_cols": None,  # all columns except smiles
        "task_type": "classification",
        "metric": "roc_auc",
    },
    "hiv": {
        "tier": 2,
        "url": "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/HIV.csv",
        "smiles_col": "smiles",
        "target_cols": ["HIV_active"],
        "task_type": "classification",
        "metric": "roc_auc",
    },
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_csv(url: str) -> pd.DataFrame:
    req = urllib.request.Request(url, headers={"User-Agent": "molwarp-moleculenet/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        raw = resp.read()
    if url.endswith(".gz"):
        raw = gzip.decompress(raw)
    return pd.read_csv(io.BytesIO(raw))


def _scaffold_split_80_10_10(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Canonical DeepChem/OGB deterministic largest-scaffold-first 80/10/10 split."""

    scaf_groups: Dict[str, List[int]] = defaultdict(list)
    for idx, scaf in enumerate(df["scaffold"].astype(str).tolist()):
        scaf_groups[scaf].append(idx)
    # Deterministic sort: largest scaffold clusters first, ties broken lexicographically.
    ordered_groups = [
        idxs for _sc, idxs in sorted(scaf_groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    ]
    n = len(df)
    train_cut = int(0.8 * n)
    val_cut = int(0.9 * n)

    train_idx: List[int] = []
    val_idx: List[int] = []
    test_idx: List[int] = []
    for grp in ordered_groups:
        if len(train_idx) + len(grp) <= train_cut:
            train_idx.extend(grp)
        elif len(train_idx) + len(val_idx) + len(grp) <= val_cut:
            val_idx.extend(grp)
        else:
            test_idx.extend(grp)
    # Edge safety: ensure val and test are non-empty.
    if not val_idx and len(test_idx) >= 2:
        mid = len(test_idx) // 2
        val_idx, test_idx = test_idx[:mid], test_idx[mid:]
    return (
        df.iloc[train_idx].reset_index(drop=True),
        df.iloc[val_idx].reset_index(drop=True),
        df.iloc[test_idx].reset_index(drop=True),
    )


def prepare_dataset(name: str, spec: Dict[str, Any]) -> Dict[str, Any]:
    rdBase.DisableLog("rdApp.*")
    raw_df = _download_csv(spec["url"])
    smiles_col = spec["smiles_col"]
    target_cols = spec["target_cols"]
    if target_cols is None:
        target_cols = [c for c in raw_df.columns if c != smiles_col]

    records: List[Dict[str, Any]] = []
    seen_smi: set[str] = set()
    seen_ik: set[str] = set()
    invalid = 0
    dups = 0

    for _, row in raw_df.iterrows():
        raw_smi = str(row[smiles_col]).strip()
        if not raw_smi or raw_smi == "nan":
            invalid += 1
            continue
        mol = Chem.MolFromSmiles(raw_smi)
        if mol is None or mol.GetNumHeavyAtoms() < 1:
            invalid += 1
            continue
        can = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        ik = inchi.MolToInchiKey(mol)
        if can in seen_smi or ik in seen_ik:
            dups += 1
            continue
        seen_smi.add(can)
        seen_ik.add(ik)
        scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False) or f"ACYCLIC::{can}"
        rec: Dict[str, Any] = {
            "canonical_smiles": can,
            "inchikey": ik,
            "scaffold": scaf,
            "n_heavy_atoms": int(mol.GetNumHeavyAtoms()),
        }
        for tc in target_cols:
            val = row[tc]
            rec[f"y_{tc}"] = float(val) if pd.notna(val) else float("nan")
        records.append(rec)

    clean_df = pd.DataFrame(records)
    tr_df, va_df, te_df = _scaffold_split_80_10_10(clean_df)

    # Zero-leakage assertions.
    for a_name, a_df, b_name, b_df in [
        ("train", tr_df, "val", va_df),
        ("train", tr_df, "test", te_df),
        ("val", va_df, "test", te_df),
    ]:
        assert set(a_df["canonical_smiles"]).isdisjoint(set(b_df["canonical_smiles"])), f"SMILES leak {name} {a_name}/{b_name}"
        assert set(a_df["inchikey"]).isdisjoint(set(b_df["inchikey"])), f"InChIKey leak {name} {a_name}/{b_name}"
        assert set(a_df["scaffold"]).isdisjoint(set(b_df["scaffold"])), f"Scaffold leak {name} {a_name}/{b_name}"

    ds_dir = OUT_ROOT / name
    ds_dir.mkdir(parents=True, exist_ok=True)

    tr_path = ds_dir / "train.parquet"
    va_path = ds_dir / "val.parquet"
    te_path = ds_dir / "test_locked.parquet"
    tr_df.to_parquet(tr_path, index=False)
    va_df.to_parquet(va_path, index=False)
    te_df.to_parquet(te_path, index=False)

    return {
        "tier": spec["tier"],
        "task_type": spec["task_type"],
        "metric": spec["metric"],
        "target_cols": [f"y_{tc}" for tc in target_cols],
        "counts": {
            "raw": int(len(raw_df)),
            "invalid": int(invalid),
            "duplicates_removed": int(dups),
            "train": int(len(tr_df)),
            "val": int(len(va_df)),
            "test": int(len(te_df)),
        },
        "sha256": {
            "train": _sha256_file(tr_path),
            "val": _sha256_file(va_path),
            "test_locked": _sha256_file(te_path),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tier", type=int, default=1, choices=[1, 2])
    args = parser.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    manifest: Dict[str, Any] = {"datasets": {}}
    for name, spec in MOLECULENET_SPECS.items():
        if spec["tier"] > args.tier:
            continue
        info = prepare_dataset(name, spec)
        manifest["datasets"][name] = info
        c = info["counts"]
        print(
            f"[moleculenet] {name:14s}: train={c['train']:5d} val={c['val']:4d} test={c['test']:4d} "
            f"(dups={c['duplicates_removed']}, invalid={c['invalid']}, leak=0)",
            flush=True,
        )
    (OUT_ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[moleculenet] Manifest written -> {OUT_ROOT / 'manifest.json'}", flush=True)


if __name__ == "__main__":
    main()
