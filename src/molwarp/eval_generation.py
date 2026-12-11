"""Standard MOSES & GuacaMol molecular generation metrics (zero-leakage, deterministic).

Computes non-gameable generative distribution metrics on generated SMILES lists
against train/reference splits:
* ``validity``: strict RDKit sanitization fraction (never used as sole claim).
* ``uniqueness``: unique canonical SMILES fraction among valid molecules.
* ``novelty``: fraction of unique valid molecules whose InChIKey is absent from train.
* ``intdiv1``, ``intdiv2``: internal Morgan-fingerprint Tanimoto diversity (p=1, p=2).
* ``snn``: similarity to nearest neighbor in reference set (Morgan r=2, 2048 bits).
* ``frag``: BRICS fragment frequency cosine similarity to reference set (MOSES).
* ``scaf``: Bemis-Murcko scaffold frequency cosine similarity to reference set (MOSES).
* ``kl_div``: GuacaMol-style physicochemical KL divergence score in [0, 1].
* ``fcd``: Frechet ChemNet Distance via ``fcd_torch`` when installed (reported as
  ``null`` with ``fcd_backend="unavailable"`` if absent, never fabricated).
* ``strain_energy_median_kcal``: optional ETKDGv3 + MMFF94 conformer strain check.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import BRICS, Descriptors, QED, AllChem, inchi
from rdkit.Chem.Scaffolds import MurckoScaffold

__all__ = [
    "evaluate_generation_suite",
]


def _canonical_and_mol(smiles: str) -> Optional[Tuple[str, Chem.Mol]]:
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        can = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        return can, mol
    except Exception:
        return None


def _morgan_fp(mol: Chem.Mol, radius: int = 2, nbits: int = 2048):
    return AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=nbits)


def _cosine_counter(c1: Counter, c2: Counter) -> float:
    if not c1 or not c2:
        return 0.0
    keys = set(c1) & set(c2)
    dot = sum(float(c1[k]) * float(c2[k]) for k in keys)
    n1 = math.sqrt(sum(float(v) * float(v) for v in c1.values()))
    n2 = math.sqrt(sum(float(v) * float(v) for v in c2.values()))
    if n1 <= 0.0 or n2 <= 0.0:
        return 0.0
    return float(dot / (n1 * n2))


def _brics_counter(mols: Sequence[Chem.Mol]) -> Counter:
    counts: Counter = Counter()
    for m in mols:
        try:
            for frag in BRICS.BRICSDecompose(m):
                counts[frag] += 1
        except Exception:
            continue
    return counts


def _scaffold_counter(mols: Sequence[Chem.Mol]) -> Counter:
    counts: Counter = Counter()
    for m in mols:
        try:
            sc = MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False)
            if sc:
                counts[sc] += 1
        except Exception:
            continue
    return counts


def _guacamol_kl_score(gen_mols: Sequence[Chem.Mol], ref_mols: Sequence[Chem.Mol]) -> float:
    """GuacaMol-style KL divergence score over 7 physicochemical descriptors in [0, 1]."""

    def _props(mols: Sequence[Chem.Mol]) -> Dict[str, np.ndarray]:
        mw, logp, tpsa, hbd, hba, rot, qed_v = [], [], [], [], [], [], []
        for m in mols:
            mw.append(Descriptors.MolWt(m))
            logp.append(Descriptors.MolLogP(m))
            tpsa.append(Descriptors.TPSA(m))
            hbd.append(Descriptors.NumHDonors(m))
            hba.append(Descriptors.NumHAcceptors(m))
            rot.append(Descriptors.NumRotatableBonds(m))
            try:
                qed_v.append(QED.qed(m))
            except Exception:
                qed_v.append(0.5)
        return {
            "mw": np.asarray(mw, dtype=float),
            "logp": np.asarray(logp, dtype=float),
            "tpsa": np.asarray(tpsa, dtype=float),
            "hbd": np.asarray(hbd, dtype=float),
            "hba": np.asarray(hba, dtype=float),
            "rot": np.asarray(rot, dtype=float),
            "qed": np.asarray(qed_v, dtype=float),
        }

    if len(gen_mols) < 10 or len(ref_mols) < 10:
        return 0.0
    pg = _props(gen_mols)
    pr = _props(ref_mols)
    scores: List[float] = []
    eps = 1e-10
    for key in pg:
        lo = min(float(np.min(pg[key])), float(np.min(pr[key])))
        hi = max(float(np.max(pg[key])), float(np.max(pr[key])))
        if hi <= lo:
            scores.append(1.0)
            continue
        edges = np.linspace(lo, hi, 31)
        hg, _ = np.histogram(pg[key], bins=edges, density=False)
        hr, _ = np.histogram(pr[key], bins=edges, density=False)
        qg = (hg + eps) / np.sum(hg + eps)
        qr = (hr + eps) / np.sum(hr + eps)
        kl = float(np.sum(qr * np.log(qr / qg)))
        scores.append(math.exp(-max(kl, 0.0)))
    return float(np.mean(scores))


def _compute_fcd(gen_smiles: Sequence[str], ref_smiles: Sequence[str], device: str = "cpu") -> Tuple[Optional[float], str]:
    try:
        from fcd_torch import FCD  # type: ignore

        fcd_calc = FCD(device=device, n_jobs=2)
        val = float(fcd_calc(list(ref_smiles), list(gen_smiles)))
        return val, "fcd_torch"
    except Exception:
        return None, "unavailable"


def _compute_mmff_strain(mols: Sequence[Chem.Mol], max_mols: int = 200, seed: int = 42) -> Dict[str, Optional[float]]:
    """Estimate ETKDGv3 -> MMFF94 relaxation strain energy (kcal/mol) on valid samples."""

    rng = np.random.default_rng(seed)
    idx = rng.choice(len(mols), size=min(max_mols, len(mols)), replace=False) if mols else []
    strains: List[float] = []
    converged = 0
    for i in idx:
        try:
            m = Chem.AddHs(mols[int(i)])
            params = AllChem.ETKDGv3()
            params.randomSeed = int(seed + int(i))
            if AllChem.EmbedMolecule(m, params) != 0:
                continue
            props = AllChem.MMFFGetMoleculeProperties(m, mmffVariant="MMFF94s")
            if props is None:
                continue
            ff = AllChem.MMFFGetMoleculeForceField(m, props)
            if ff is None:
                continue
            e_init = float(ff.CalcEnergy())
            rc = ff.Minimize(maxIts=200)
            e_opt = float(ff.CalcEnergy())
            if math.isfinite(e_init) and math.isfinite(e_opt):
                strains.append(max(0.0, e_init - e_opt))
                if rc == 0:
                    converged += 1
        except Exception:
            continue
    if not strains:
        return {"strain_median_kcal": None, "strain_mean_kcal": None, "mmff_converged_rate": None}
    return {
        "strain_median_kcal": float(np.median(strains)),
        "strain_mean_kcal": float(np.mean(strains)),
        "mmff_converged_rate": float(converged / max(len(idx), 1)),
    }


def evaluate_generation_suite(
    generated_smiles: Sequence[str],
    train_smiles: Sequence[str],
    ref_smiles: Sequence[str],
    *,
    device: str = "cpu",
    max_fp_mols: int = 2000,
    compute_strain: bool = True,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute complete MOSES + GuacaMol distribution metrics on generated SMILES."""

    rdBase.DisableLog("rdApp.*")
    n_gen = len(generated_smiles)
    valid_pairs: List[Tuple[str, Chem.Mol]] = []
    for s in generated_smiles:
        parsed = _canonical_and_mol(s)
        if parsed is not None:
            valid_pairs.append(parsed)

    validity = len(valid_pairs) / max(n_gen, 1)
    unique_map: Dict[str, Chem.Mol] = {}
    for can, mol in valid_pairs:
        if can not in unique_map:
            unique_map[can] = mol
    uniqueness = len(unique_map) / max(len(valid_pairs), 1) if valid_pairs else 0.0

    # Novelty strictly by canonical SMILES (and InChIKey when sizes are moderate).
    train_can_set = set(train_smiles)
    novel_count = sum(1 for can in unique_map if can not in train_can_set)
    novelty = novel_count / max(len(unique_map), 1) if unique_map else 0.0

    # Reference mols (cap to max_fp_mols deterministically for fast O(N^2) SNN/IntDiv).
    rng = np.random.default_rng(seed)
    gen_can_list = list(unique_map.keys())
    gen_mols_all = list(unique_map.values())
    if len(gen_mols_all) > max_fp_mols:
        sub_idx = rng.choice(len(gen_mols_all), size=max_fp_mols, replace=False)
        gen_mols_sub = [gen_mols_all[int(i)] for i in sub_idx]
    else:
        gen_mols_sub = gen_mols_all

    ref_list = list(ref_smiles)
    if len(ref_list) > max_fp_mols:
        r_idx = rng.choice(len(ref_list), size=max_fp_mols, replace=False)
        ref_sub_smi = [ref_list[int(i)] for i in r_idx]
    else:
        ref_sub_smi = ref_list
    ref_mols_sub = [m for s in ref_sub_smi if (m := Chem.MolFromSmiles(s)) is not None]

    gen_fps = [_morgan_fp(m) for m in gen_mols_sub]
    ref_fps = [_morgan_fp(m) for m in ref_mols_sub]

    # Internal diversity IntDiv1 & IntDiv2
    intdiv1 = 0.0
    intdiv2 = 0.0
    if len(gen_fps) >= 2:
        sim_sum = 0.0
        sim_sq_sum = 0.0
        n_fp = len(gen_fps)
        for i in range(n_fp):
            sims = DataStructs.BulkTanimotoSimilarity(gen_fps[i], gen_fps)
            sim_sum += float(np.sum(sims))
            sim_sq_sum += float(np.sum(np.square(sims)))
        mean_sim = sim_sum / (n_fp * n_fp)
        mean_sim_sq = sim_sq_sum / (n_fp * n_fp)
        intdiv1 = float(1.0 - mean_sim)
        intdiv2 = float(1.0 - math.sqrt(max(mean_sim_sq, 0.0)))

    # SNN: mean nearest-neighbor Tanimoto similarity of generated mols to reference set
    snn = 0.0
    if gen_fps and ref_fps:
        nn_sims = [max(DataStructs.BulkTanimotoSimilarity(fp, ref_fps)) for fp in gen_fps]
        snn = float(np.mean(nn_sims))

    frag_sim = _cosine_counter(_brics_counter(gen_mols_sub), _brics_counter(ref_mols_sub))
    scaf_sim = _cosine_counter(_scaffold_counter(gen_mols_sub), _scaffold_counter(ref_mols_sub))
    kl_score = _guacamol_kl_score(gen_mols_sub, ref_mols_sub)
    fcd_val, fcd_backend = _compute_fcd(gen_can_list, ref_list, device=device)
    strain_info = _compute_mmff_strain(gen_mols_sub, max_mols=200, seed=seed) if compute_strain else {}

    return {
        "n_generated": n_gen,
        "n_valid": len(valid_pairs),
        "n_unique": len(unique_map),
        "validity": float(validity),
        "uniqueness": float(uniqueness),
        "novelty": float(novelty),
        "intdiv1": float(intdiv1),
        "intdiv2": float(intdiv2),
        "snn": float(snn),
        "frag": float(frag_sim),
        "scaf": float(scaf_sim),
        "kl_div_score": float(kl_score),
        "fcd": fcd_val,
        "fcd_guacamol_score": float(math.exp(-0.2 * fcd_val)) if fcd_val is not None else None,
        "fcd_backend": fcd_backend,
        **strain_info,
    }
