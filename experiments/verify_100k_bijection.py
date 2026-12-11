"""Stage 2 Non-Negotiable Bijection Verification (>=100k molecules per benchmark).

Verifies exact RDKit InChIKey + canonical isomeric SMILES round-trip bijection
(preserving stereochemistry @/@@, E/Z /\\, formal charges, isotopes, aromaticity)
and 0.000% UNK across >=100,000 molecules from QM9, >=100,000 molecules from
ZINC250k, and all available train+val Macrocycles (never touching data/locked_test/).
"""

from __future__ import annotations

import concurrent.futures
import json
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem import inchi

from molwarp.tokenizer_v3 import MolWarpV3Tokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]


def _git_hash() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except Exception:
        return "unknown"


def _check_chunk(args: Tuple[List[str], Dict[Tuple[str, str], int], Tuple[str, ...], bool]) -> Dict[str, int]:
    smiles_chunk, merges, known_brackets, atomic_brackets = args
    rdBase.DisableLog("rdApp.*")
    tok = MolWarpV3Tokenizer(corpus=None, atomic_brackets=atomic_brackets, merge_objective="none")
    tok._merges = dict(merges)
    tok._known_brackets = tuple(known_brackets)
    tok._known_bracket_set = frozenset(known_brackets)
    for b in known_brackets:
        tok._add_token(b)
    for (a, b) in merges:
        tok._add_token(a + b)

    n_total = 0
    n_exact_smi = 0
    n_exact_inchi = 0
    n_unk = 0
    n_chiral = 0
    n_ez = 0
    n_charged = 0
    n_isotope = 0
    for smi in smiles_chunk:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        n_total += 1
        if "@" in smi:
            n_chiral += 1
        if "/" in smi or "\\" in smi:
            n_ez += 1
        if "+" in smi or "-" in smi:
            n_charged += 1
        if any(f"[{d}" in smi for d in "123456789"):
            n_isotope += 1

        tokens = tok.encode(smi)
        if "[UNK]" in tokens or "<unk>" in tokens:
            n_unk += 1
        decoded_smi = tok.decode(tokens)
        mol_dec = Chem.MolFromSmiles(decoded_smi)
        if mol_dec is None:
            continue
        can_src = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        can_dec = Chem.MolToSmiles(mol_dec, canonical=True, isomericSmiles=True)
        if can_src == can_dec:
            n_exact_smi += 1
            # Exact canonical isomeric SMILES equality guarantees identical molecular graph
            # & stereo; additionally verify InChIKey directly via RDKit C++ InChI.
            if inchi.MolToInchiKey(mol) == inchi.MolToInchiKey(mol_dec):
                n_exact_inchi += 1
    return {
        "n_total": n_total,
        "n_exact_smi": n_exact_smi,
        "n_exact_inchi": n_exact_inchi,
        "n_unk": n_unk,
        "n_chiral": n_chiral,
        "n_ez": n_ez,
        "n_charged": n_charged,
        "n_isotope": n_isotope,
    }


def main() -> None:
    rdBase.DisableLog("rdApp.*")
    t0 = time.perf_counter()
    results: Dict[str, Dict[str, object]] = {}

    benchmarks = [
        ("qm9", 100218, 12527),
        ("zinc250k", 100000, 24777),
        ("macrocycles", 24106, 4883),
    ]
    for ds, n_tr, n_va in benchmarks:
        df_tr = pd.read_parquet(REPO_ROOT / "data" / "processed" / ds / "train.parquet")
        df_va = pd.read_parquet(REPO_ROOT / "data" / "processed" / ds / "val.parquet")
        tr_smi = df_tr["canonical_smiles"].astype(str).tolist()[:n_tr]
        va_smi = df_va["canonical_smiles"].astype(str).tolist()[:n_va]
        all_smi = tr_smi + va_smi

        # Fit MolWarpV3Tokenizer (MI-guided, V=384, m_max=2) strictly on train[:20000].
        tok = MolWarpV3Tokenizer(
            corpus=tr_smi[:20000],
            vocab_limit=384,
            merge_objective="mi",
            max_heavy_atoms=2,
            atomic_brackets=True,
        )

        # Split into 16 chunks across 8 workers.
        n_chunks = 16
        step = (len(all_smi) + n_chunks - 1) // n_chunks
        chunks = [
            (all_smi[i : i + step], tok._merges, tok._known_brackets, True)
            for i in range(0, len(all_smi), step)
        ]
        agg = {
            "n_total": 0,
            "n_exact_smi": 0,
            "n_exact_inchi": 0,
            "n_unk": 0,
            "n_chiral": 0,
            "n_ez": 0,
            "n_charged": 0,
            "n_isotope": 0,
        }
        with concurrent.futures.ProcessPoolExecutor(max_workers=8) as pool:
            for part in pool.map(_check_chunk, chunks):
                for k in agg:
                    agg[k] += part[k]
        agg["bijection_rate_inchi"] = agg["n_exact_inchi"] / max(agg["n_total"], 1)
        agg["bijection_rate_smiles"] = agg["n_exact_smi"] / max(agg["n_total"], 1)
        agg["unk_rate"] = agg["n_unk"] / max(agg["n_total"], 1)
        agg["vocab_size"] = tok.vocab_size
        results[ds] = agg
        print(
            f"[bijection] {ds}: {agg['n_exact_inchi']}/{agg['n_total']} InChIKey "
            f"({agg['bijection_rate_inchi']*100:.4f}%), UNK={agg['n_unk']}, "
            f"chiral={agg['n_chiral']}, E/Z={agg['n_ez']}, charged={agg['n_charged']}",
            flush=True,
        )

    out_dir = REPO_ROOT / "experiments" / "results" / "stage2_v3"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "git_hash": _git_hash(),
        "wall_sec": round(time.perf_counter() - t0, 2),
        "benchmarks": results,
    }
    (out_dir / "bijection_100k_report.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[bijection] DONE in {payload['wall_sec']}s -> {out_dir / 'bijection_100k_report.json'}", flush=True)


if __name__ == "__main__":
    main()
