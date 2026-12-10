#!/usr/bin/env python3
"""Frozen, leakage-free molecular split generation for ``molwarp``.

This module builds the frozen validation / train splits consumed by the
autoresearch harness:

* ``autoresearch/splits/track_a_val.smi``   -- Track A validation SMILES
* ``autoresearch/splits/track_b_train.jsonl``-- Track B training records
* ``autoresearch/splits/track_b_val.jsonl``  -- Track B validation records
* ``autoresearch/splits/split_manifest.json``-- provenance + leakage audit

Scientific contract (see ``docs/MATH_SPEC.md`` §7):

1. Standardise every molecule to canonical isomeric SMILES and deduplicate by
   canonical SMILES **and** InChIKey before any splitting.
2. Split strictly by whole Bemis--Murcko scaffold groups (default) or by whole
   Butina Tanimoto clusters (``--method butina``), never by random molecule
   sampling.
3. Guarantee **zero** canonical-SMILES / InChIKey overlap between train and
   val.  The scaffold method additionally guarantees zero scaffold overlap and
   the Butina method guarantees zero cluster overlap.
4. **Never** read from, write to, or create a held-out test split.  Output
   file names referencing ``test`` are rejected, and input files whose
   basename looks like a test split are refused.

A rich curated corpus (drug-like small molecules, macrocycles, bridged / spiro
polycycles and stereo-rich natural products) is bundled so the splits can be
generated out of the box on CPU.  Raw datasets can be layered in on the GPU
machine via ``--input-smi``, ``--qm9-csv`` and ``--geom-sdf``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT_DIR = REPO_ROOT / "autoresearch" / "splits"

MACROCYCLE_RING_SIZE = 12

# ---------------------------------------------------------------------------
# Built-in curated corpus
# ---------------------------------------------------------------------------
# Drug-like small molecules (approved drugs, fragments, heteroaromatics).
_DRUG_LIKE: tuple[str, ...] = (
    "CC(=O)Oc1ccccc1C(=O)O",  # aspirin
    "Cn1cnc2c1c(=O)n(C)c(=O)n2C",  # caffeine
    "CC(=O)Nc1ccc(O)cc1",  # paracetamol
    "CC(C)Cc1ccc(cc1)C(C)C(=O)O",  # ibuprofen
    "COc1ccc2cc(ccc2c1)C(C)C(=O)O",  # naproxen
    "CC(=O)CC(c1ccccc1)c1c(O)c2ccccc2oc1=O",  # warfarin
    "CN1C(=O)CN=C(c2ccccc2)c2cc(Cl)ccc21",  # diazepam
    "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(n1)-c1cccnc1",  # imatinib
    "CC(C)c1c(C(=O)Nc2ccccc2)c(-c2ccccc2)c(-c2ccc(F)cc2)n1CCC(O)CC(O)CC(=O)O",  # atorvastatin
    "CN(C)C(=N)NC(=N)N",  # metformin
    "CCCc1nn(C)c2c1nc([nH]c2=O)-c1cc(ccc1OCC)S(=O)(=O)N1CCN(C)CC1",  # sildenafil
    "COc1ccc2[nH]c(S(=O)Cc3ncc(C)c(OC)c3C)nc2c1",  # omeprazole
    "O=C(O)c1cn(C2CC2)c2cc(N3CCNCC3)c(F)cc2c1=O",  # ciprofloxacin
    "CC1=NC=C(N1CCO)[N+](=O)[O-]",  # metronidazole
    "CNCCC(c1ccccc1)Oc1ccc(C(F)(F)F)cc1",  # fluoxetine
    "OC(=O)Cc1ccccc1Nc1c(Cl)cccc1Cl",  # diclofenac
    "COc1ccc2c(c1)c(CC(=O)O)c(C)n2C(=O)c1ccc(Cl)cc1",  # indomethacin
    "Cc1ccc(cc1)c1cc(nn1-c1ccc(cc1)S(N)(=O)=O)C(F)(F)F",  # celecoxib
    "CCOC(=O)C1=C(COCCN)NC(C)=C(C1c1ccccc1Cl)C(=O)OC",  # amlodipine
    "COC(=O)C1=C(C)NC(C)=C(C1c1ccccc1[N+](=O)[O-])C(=O)OC",  # nifedipine
    "CC(C)NCC(O)COc1cccc2ccccc12",  # propranolol
    "CC(C)NCC(O)COc1ccc(CC(N)=O)cc1",  # atenolol
    "CC(C)NCC(O)COc1ccc(CCOC)cc1",  # metoprolol
    "Cn1c(=O)c2[nH]cnc2n(C)c1=O",  # theophylline
    "Cn1cnc2c1c(=O)[nH]c(=O)n2C",  # theobromine
    "CN1CCC[C@H]1c1cccnc1",  # nicotine
    "NCCc1ccc(O)c(O)c1",  # dopamine
    "NCCc1c[nH]c2ccc(O)cc12",  # serotonin
    "NCCc1c[nH]cn1",  # histamine
    "CNCC(O)c1ccc(O)c(O)c1",  # adrenaline
    "COc1ccc2[nH]cc(CCNC(C)=O)c2c1",  # melatonin
    "NCCc1c[nH]c2ccccc12",  # tryptamine
    "COc1cc(CNC(=O)CCCC/C=C/C(C)C)ccc1O",  # capsaicin
    "COc1cc(C=O)ccc1O",  # vanillin
    "C=CCc1ccc(O)c(OC)c1",  # eugenol
    "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12",  # quercetin
    "Oc1ccc(/C=C/c2cc(O)cc(O)c2)cc1",  # resveratrol
    "COc1cc(/C=C/C(=O)CC(=O)/C=C/c2ccc(O)c(OC)c2)ccc1O",  # curcumin
    "CN(C)CCN1c2ccccc2Sc2ccccc21",  # chlorpromazine-like
    "O=C(O)c1ccccc1O",  # salicylic acid
    "CC(=O)Oc1ccccc1C(=O)O",  # aspirin (duplicate on purpose -> dedup test)
    "NC(=O)c1cccnc1",  # nicotinamide
    "OC(=O)c1cccnc1",  # nicotinic acid
    "Cn1ccc2ccccc21",  # N-methylindole
    "c1ccc2[nH]ccc2c1",  # indole
    "c1ccc2ncccc2c1",  # quinoline
    "c1ccc2[nH]cnc2c1",  # benzimidazole
    "c1ccc2c(c1)oc1ccccc12",  # dibenzofuran
    "c1ccc2c(c1)sc1ccccc12",  # dibenzothiophene
    "O=c1[nH]cccc1",  # 2-pyridone
    "O=c1cc[nH]c(=O)[nH]1",  # uracil
    "Cc1c[nH]c(=O)[nH]c1=O",  # thymine
    "Nc1cc[nH]c(=O)n1",  # cytosine
    "Nc1ncnc2[nH]cnc12",  # adenine
    "Nc1nc2[nH]cnc2c(=O)[nH]1",  # guanine
    "NC(=O)N",  # urea
    "c1ccccc1",  # benzene
    "Cc1ccccc1",  # toluene
    "Oc1ccccc1",  # phenol
    "Nc1ccccc1",  # aniline
    "Fc1ccccc1",  # fluorobenzene
    "Clc1ccccc1",  # chlorobenzene
    "Brc1ccccc1",  # bromobenzene
    "c1ccncc1",  # pyridine
    "c1cncnc1",  # pyrimidine
    "c1cncnc1",  # pyrimidine (dup)
    "c1c[nH]cn1",  # imidazole
    "c1ccoc1",  # furan
    "c1ccsc1",  # thiophene
    "c1cc[nH]c1",  # pyrrole
    "c1ccc2ccccc2c1",  # naphthalene
    "c1ccc2cc3ccccc3cc2c1",  # anthracene
    "c1ccc2c(c1)ccc1ccccc12",  # phenanthrene
    "c1ccc(cc1)-c1ccccc1",  # biphenyl
    "c1ccc(cc1)Oc1ccccc1",  # diphenyl ether
    "c1ccc(cc1)Cc1ccccc1",  # diphenylmethane
    "O=C(c1ccccc1)c1ccccc1",  # benzophenone
    "O=S(=O)(c1ccccc1)c1ccccc1",  # diphenyl sulfone
    "c1ccc2c(c1)CCC2",  # indane
    "c1ccc2c(c1)CCCC2",  # tetralin
    "CN1CCN(CC1)c1ccccc1",  # N-phenylpiperazine
    "C1CCNCC1",  # piperidine
    "C1CCOCC1",  # tetrahydropyran
    "C1COCCN1",  # morpholine
    "C1CNCCN1",  # piperazine
    "O=C1CCCCC1",  # cyclohexanone
    "OC1CCCCC1",  # cyclohexanol
    "C1CCCCC1",  # cyclohexane
    "C1CCCC1",  # cyclopentane
    "C1CCC1",  # cyclobutane
    "C1CC1",  # cyclopropane
    "CC(C)(C)c1ccccc1",  # tert-butylbenzene
    "CCc1ccccc1",  # ethylbenzene
    "COc1ccccc1",  # anisole
    "N#Cc1ccccc1",  # benzonitrile
    "O=C(O)c1ccccc1",  # benzoic acid
    "O=C(N)c1ccccc1",  # benzamide
    "CS(=O)(=O)c1ccccc1",  # methyl phenyl sulfone
    "c1ccc(cc1)N(=O)=O",  # nitrobenzene
    "c1ccc(cc1)[Si](C)(C)C",  # trimethylsilylbenzene
    "FC(F)(F)c1ccccc1",  # trifluoromethylbenzene
    "CC(C(=O)O)c1cccc(c1)C(=O)c1ccccc1",  # ketoprofen
    "CC(C(=O)O)c1ccc(c(c1)c1ccccc1)F",  # flurbiprofen
    "CC(C(=O)O)c1cccc(c1)Oc1ccccc1",  # fenoprofen
    "Cc1cccc(c1Nc1c(C)cccc1C)C(=O)O",  # mefenamic acid
    "CN(C)CCOC(c1ccccc1)c1ccccc1",  # diphenhydramine
    "CN(C)CCC(c1ccc(Cl)cc1)c1ccccn1",  # chlorpheniramine
    "CN(C)CCCN1c2ccccc2CCc2ccccc21",  # imipramine
    "CN(C)CCC=C1c2ccccc2CCc2ccccc21",  # amitriptyline
    "OC1(CCN(CCCC(=O)c2ccc(F)cc2)CC1)c1ccc(Cl)cc1",  # haloperidol
    "CCN(CC)CCCC(C)Nc1ccnc2cc(Cl)ccc12",  # chloroquine
    "Nc1ncnc2c1ncn2COCCO",  # acyclovir
    "CC1(C)S[C@@H]2[C@H](NC(=O)Cc3ccccc3)C(=O)N2[C@H]1C(=O)O",  # penicillin G
    "CC1(C)S[C@@H]2[C@H](NC(=O)[C@H](N)c3ccc(O)cc3)C(=O)N2[C@H]1C(=O)O",  # amoxicillin
    "c1ccc2c(c1)[nH]c1ccccc12",  # carbazole
    "c1ccc2nc3ccccc3cc2c1",  # acridine
    "c1ccc2c(c1)Cc1ccccc12",  # fluorene
    "c1cc2ccc3cccc4ccc(c1)c2c34",  # pyrene
    "c1ccc2c(c1)Cc1ccccc1O2",  # xanthene
    "c1cc[nH]n1",  # pyrazole
    "c1ncco1",  # oxazole
    "c1nccs1",  # thiazole
    "c1n[nH]cn1",  # triazole
    "c1nn[nH]n1",  # tetrazole
    "O=C1c2ccccc2C(=O)c2ccccc21",  # anthraquinone
    "O=C1NS(=O)(=O)c2ccccc21",  # saccharin
    "O=c1ccc2ccccc2o1",  # coumarin
    "O=c1ccoc2ccccc12",  # chromone
    "O=C1C=CC(=O)C=C1",  # benzoquinone
    "Oc1ccc(O)cc1",  # hydroquinone
    "Oc1ccccc1O",  # catechol
    "O=C(O)c1ccccc1C(=O)O",  # phthalic acid
    "O=C(O)c1ccc(cc1)C(=O)O",  # terephthalic acid
    "OC(=O)CN(CCN(CC(=O)O)CC(=O)O)CC(=O)O",  # EDTA
    "C[N+](C)(C)CC(=O)[O-]",  # glycine betaine
    "C[N+](C)(C)CCO",  # choline
    "NCCS(=O)(=O)O",  # taurine
    "CN(CC(=O)O)C(=N)N",  # creatine
    "CC12CCC3C(CCc4cc(O)ccc34)C1CCC2O",  # testosterone-like
    "CC(=O)C1CCC2C3CCC4=CC(=O)CCC4(C)C3CCC12C",  # progesterone-like
    "OC[C@H](O)[C@H]1OC(=O)C(O)=C1O",  # ascorbic acid
)

# Macrocycles, macrolides and large-ring scaffolds (curated).
_MACROCYCLES: tuple[str, ...] = (
    "C1CCCCCCCCCCC1",  # cyclododecane
    "C1CCCCCCCCCCCCC1",  # cyclotetradecane
    "C1CCCCCCCCCCCCCCCCC1",  # cyclooctadecane
    "O=C1CCCCCCCCCCCCCC1",  # cyclopentadecanone
    "O=C1CCCCCCCCCCC1",  # cyclododecanone
    "C1COCCOCCOCCO1",  # 12-crown-4
    "C1COCCOCCOCCOCCO1",  # 15-crown-5
    "C1COCCOCCOCCOCCOCCO1",  # 18-crown-6
    "O=C1CCCCCCCCO1",  # 11-membered lactone
    "O=C1CCCCCCCCCCCO1",  # 14-membered lactone
    "CC1OC(=O)CCCCCCCCCC(C)C1",  # macrolactone
    "O=C1CCCCCCCCCCCCN1",  # macrocyclic lactam
    "C1CCCCCCCCCCCCCCCCCC1",  # cycloeicosane
    "C1=CC=CC=CC=CC=CC=CC=CC=CC=C1",  # [18]annulene
    "O=C1CNC(=O)CNC(=O)CNC(=O)CN1",  # cyclic tetraglycine-like
    "O=C1CCCCCCCCCCCCCCCCC1",  # cyclononadecanone
    "C1CCCCCCCCCCCCCCCCCCCC1",  # cycloheneicosane
)

# Bridged / spiro / cage polycycles.
_BRIDGED_SPIRO: tuple[str, ...] = (
    "C1C2CC3CC1CC(C2)C3",  # adamantane
    "OC1C2CC3CC1CC(C2)C3",  # 1-adamantanol
    "CC1(C)C2CCC1(C)C(=O)C2",  # camphor
    "C1CC2CCC1C2",  # norbornane
    "C1=CC2CCC1C2",  # norbornene
    "C1CC2CCC1CC2",  # bicyclo[2.2.2]octane
    "C1CN2CCC1CC2",  # quinuclidine
    "OC1CN2CCC1CC2",  # quinuclidin-3-ol
    "C1CN2CCN1CC2",  # DABCO
    "CN1C2CCC1CC2",  # tropane
    "CN1C2CCC1CC(=O)C2",  # tropinone
    "CN1C2CCC1CC(OC(=O)C(CO)c1ccccc1)C2",  # atropine-like
    "C12C3C4C1C5C2C3C45",  # cubane
    "C1CC2(CC1)CCCC2",  # spiro[4.5]decane
    "C1CC2(C1)CCC2",  # spiro[3.4]heptane
    "C1CC2(C1)CO2",  # 2-oxaspiro[3.3]heptane
    "C1COC2(CCCCC2)O1",  # 1,4-dioxaspiro[4.5]decane
    "C1CC2(CCO1)CCNCC2",  # spiro oxa-aza
    "C1CCC2(CC1)CCNCC2",  # spiro piperidine
    "C1CC2(CC1)COC2",  # spiro oxetane
    "C1CC2(CC1)CNC2",  # spiro azetidine
    "C1CCC2CCCCC2C1",  # decalin
    "C1CC[C@H]2CCCC[C@@H]2C1",  # cis-decalin (stereo)
    "C1CC[C@@H]2CCCC[C@H]2C1",  # trans-decalin (stereo)
    "C1CCC2(CC1)CCCC2",  # spiro[5.5]undecane
    "C1CC2(CC1)CCC2",  # spiro[3.4]octane
    "C1CC2(CC1)CCCCCC2",  # spiro[5.7]tridecane
    "C1CC2(CC1)CCCCCCC2",  # larger spiro
    "C1C2CC3CC1CC3C2",  # noradamantane-like cage
    "C1CC2CC1C1CCCC21",  # fused bridged
    "O=C1C2CC3CC1CC(C2)C3",  # adamantanone
    "N#CC1C2CC3CC1CC(C2)C3",  # adamantane carbonitrile
    "C1CC2CC3CC1CC(C2)C3",  # homoadamantane-like
    "C1CC2(CC1)CC2",  # spiro[2.5]octane
    "C1CC2(CC1)CCC2",  # spiro[4.4]nonane
    "C1CC2CC1C2",  # bicyclo[3.1.1]heptane-like
    "C1C2CC1C2",  # bicyclo[1.1.1]pentane
    "OC1CC2CCC1C2",  # norbornan-2-ol
    "C1=CC2C=CC1C2",  # norbornadiene
    "C1CC2(C1)CCCC2",  # spiro[4.5]decane (alt)
    "C1CC2(CC1)CCCCCC2",  # spiro[5.7]tridecane (alt)
)

# Stereo-rich natural products: amino acids, sugars, steroids, terpenes.
_STEREO: tuple[str, ...] = (
    # alpha amino acids (L)
    "C[C@@H](N)C(=O)O",  # alanine
    "NCC(=O)O",  # glycine
    "CC(C)[C@@H](N)C(=O)O",  # valine
    "CC(C)C[C@@H](N)C(=O)O",  # leucine
    "CC[C@H](C)[C@@H](N)C(=O)O",  # isoleucine
    "OC[C@@H](N)C(=O)O",  # serine
    "C[C@@H](O)[C@@H](N)C(=O)O",  # threonine
    "SC[C@@H](N)C(=O)O",  # cysteine
    "CSCC[C@@H](N)C(=O)O",  # methionine
    "N[C@@H](Cc1ccccc1)C(=O)O",  # phenylalanine
    "N[C@@H](Cc1ccc(O)cc1)C(=O)O",  # tyrosine
    "N[C@@H](Cc1c[nH]c2ccccc12)C(=O)O",  # tryptophan
    "N[C@@H](Cc1c[nH]cn1)C(=O)O",  # histidine
    "NCCCC[C@@H](N)C(=O)O",  # lysine
    "NC(N)=NCCC[C@@H](N)C(=O)O",  # arginine
    "OC(=O)C[C@@H](N)C(=O)O",  # aspartic acid
    "OC(=O)CC[C@@H](N)C(=O)O",  # glutamic acid
    "OC(=O)[C@@H]1CCCN1",  # proline
    "NC(=O)C[C@@H](N)C(=O)O",  # asparagine
    "NC(=O)CC[C@@H](N)C(=O)O",  # glutamine
    # sugars
    "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O",  # glucose
    "OC[C@H]1OC(O)(CO)[C@@H](O)[C@@H]1O",  # fructose
    "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@H]1O",  # galactose
    "OC[C@H]1O[C@H](O)[C@H](O)[C@@H]1O",  # ribose
    "OC[C@H]1OC(O)C[C@H](O)[C@@H]1O",  # deoxyribose
    "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O",  # glucose (dup)
    "OC[C@H]1O[C@@H](O[C@H]2[C@H](O)[C@@H](O)[C@@H](O)[C@@H]2O)[C@H](O)[C@@H](O)[C@@H]1O",  # lactose-like
    # steroids / terpenes
    "CC(C)CCC[C@@H](C)[C@H]1CC[C@H]2[C@@H]3CC=C4C[C@@H](O)CC[C@]4(C)[C@H]3CC[C@]12C",  # cholesterol-like
    "CC12CCC3C(CCc4cc(O)ccc34)C1CC[C@]2(O)C#C",  # ethinyl estradiol-like
    "CC12CCC3C(CCc4cc(O)ccc34)C1CC[C@@H]2O",  # estradiol-like
    "CC(=O)[C@]1(CC[C@H]2[C@@H]3CCC4=CC(=O)CC[C@]4(C)[C@H]3CC[C@]12C)O",  # cortisol-like
    "CC(C)[C@@H]1CC[C@@H](C)C[C@H]1O",  # menthol
    "CC(=C)[C@@H]1CC[C@@H](C)C=C1",  # limonene
    "CC1(C)[C@@H]2CC[C@@]1(C)C=C2",  # pinene-like
    "CC1=CC[C@@H]2CC1(C)C2",  # alpha-pinene-like
    "CC12CCC(CC1)C(C)(C)O2",  # cineole-like
    "CC(C)=CCC/C(C)=C/CO",  # geraniol
    "CC(=CCC/C(=C/CO)C)C",  # geraniol (isomer)
    "CC(C)=CCC/C(C)=C/C=O",  # citral
    # cis/trans double bonds
    "C/C=C/C",  # trans-2-butene
    "C/C=C\\C",  # cis-2-butene
    "CC/C=C\\CC",  # cis-3-hexene
    "O=C(O)/C=C/C(=O)O",  # fumaric acid (trans)
    "O=C(O)/C=C\\C(=O)O",  # maleic acid (cis)
    "O=C(O)/C=C/c1ccccc1",  # trans-cinnamic acid
    "O=C(O)/C=C\\c1ccccc1",  # cis-cinnamic acid
    # chiral small molecules
    "C[C@H](O)[C@@H](O)C",  # 2,3-butanediol
    "C[C@@H](N)[C@H](O)c1ccccc1",  # ephedrine-like
    "C[C@@H](N)[C@@H](O)c1ccccc1",  # pseudoephedrine-like
    "O[C@H]1C[C@@H](O)C=C1",  # chiral cyclopentenediol
    "N[C@@H](Cc1ccc(O)c(O)c1)C(=O)O",  # DOPA-like
)

# Curated macrocycle / natural-product drugs with large rings.
_MACROCYCLE_DRUGS: tuple[str, ...] = (
    "CCC(=O)O[C@@H]1C[C@@H](C)C(=O)[C@@H]2C[C@@H](O)[C@@H](C)C(=O)[C@H](C)[C@@H](O)[C@@]1(C)O2",  # macrolide-like
    "CO[C@H]1[C@@H](C)C(=O)O[C@H]2[C@@H](O)C[C@@H](C)[C@H](O)[C@@H](C)C(=O)[C@@H](C)[C@@H](OC)[C@@H]12",  # macrolide-like
    "CC(C)[C@H]1C(=O)[C@@H](C)C(=O)N2CCCC[C@H]2C(=O)N(C)[C@H](C(=O)[C@@H](C)[C@@H](O)[C@H](C)C(=O)N1)C(C)C",  # cyclic peptide-like
    "CC[C@H]1OC(=O)[C@H](C)[C@@H](O)[C@H](C)[C@@H](O[C@@H]2O[C@H](C)C[C@@H](N(C)C)[C@H]2O)[C@]1(C)O",  # polyketide-like
)


def _generated_macrocycles() -> tuple[str, ...]:
    """Deterministic large-ring scaffolds to widen macrocycle coverage."""
    out: list[str] = []
    for n_carbons in range(8, 21):  # cyclo-C8..C20
        out.append("C1" + "C" * (n_carbons - 2) + "C1")
    for n_oxygens in range(3, 9):  # 9- to 24-crown ethers
        out.append("C1" + "CCO" * n_oxygens + "1")
    for chain in range(6, 17):  # macrocyclic lactones
        out.append("O=C1" + "C" * chain + "O1")
    return tuple(out)


def load_builtin_corpus() -> list[tuple[str, str]]:
    """Return ``(smiles, source)`` pairs for the bundled curated corpus."""
    entries: list[tuple[str, str]] = []
    entries.extend((s, "drug_like") for s in _DRUG_LIKE)
    entries.extend((s, "macrocycle") for s in _MACROCYCLES)
    entries.extend((s, "bridged_spiro") for s in _BRIDGED_SPIRO)
    entries.extend((s, "stereo") for s in _STEREO)
    entries.extend((s, "macrocycle_drug") for s in _MACROCYCLE_DRUGS)
    entries.extend((s, "macrocycle_generated") for s in _generated_macrocycles())
    return entries


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class SplitConfig:
    """Configuration for :func:`prepare_splits`."""

    out_dir: Path = field(default_factory=lambda: DEFAULT_OUT_DIR)
    inputs_smi: list[Path] = field(default_factory=list)
    qm9_csv: Path | None = None
    geom_sdf: Path | None = None
    use_builtin: bool = True
    method: str = "scaffold"  # "scaffold" | "butina"
    val_fraction: float = 0.2
    seed: int = 42
    butina_cutoff: float = 0.4
    fp_radius: int = 2
    fp_bits: int = 2048
    max_molecules: int | None = None


# ---------------------------------------------------------------------------
# Path guards (never touch a test split)
# ---------------------------------------------------------------------------


_TEST_DIR_NAMES = frozenset({"test", "tests", "testing", "test_data", "testdata", "locked_test"})


def _basename_tokens(path: Path) -> list[str]:
    return [t for t in re.split(r"[^a-z0-9]+", Path(path).name.lower()) if t]


def _assert_not_test_path(path: Path | str) -> None:
    """Reject any path whose directory or filename indicates a test split."""
    lowered = str(Path(path).resolve()).lower().replace("\\", "/")
    parts = [part for part in lowered.split("/") if part]
    blocked = bool(parts) and (
        any(part in _TEST_DIR_NAMES for part in parts[:-1])
        or "locked_test" in parts[-1]
        or any(token in _TEST_DIR_NAMES for token in _basename_tokens(Path(parts[-1])))
    )
    if blocked:
        raise RuntimeError(
            f"FORBIDDEN: refusing to read/write potential held-out test split: {path}. "
            "Autoresearch may only use frozen train/val splits."
        )


def assert_not_test_filename(path: Path) -> None:
    """Backward-compatible alias for :func:`_assert_not_test_path`."""
    _assert_not_test_path(path)


# ---------------------------------------------------------------------------
# Corpus loading
# ---------------------------------------------------------------------------


def _read_smi_file(path: Path) -> list[tuple[str, str]]:
    assert_not_test_filename(path)
    if not path.exists():
        raise FileNotFoundError(f"--input-smi file not found: {path}")
    entries: list[tuple[str, str]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            text = line.strip()
            if not text or text.startswith("#"):
                continue
            smiles = text.split()[0]
            entries.append((smiles, f"input_smi:{path.name}"))
    return entries


def _read_qm9_csv(path: Path) -> list[tuple[str, str]]:
    assert_not_test_filename(path)
    from rdkit import Chem

    if not path.exists():
        raise FileNotFoundError(f"--qm9-csv file not found: {path}")
    entries: list[tuple[str, str]] = []
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            return entries
        by_lower = {name.lower(): name for name in reader.fieldnames}
        col = None
        for candidate in ("smiles", "canonical_smiles", "smiles_gdb9", "smi"):
            if candidate in by_lower:
                col = by_lower[candidate]
                break
        if col is None:
            raise ValueError(
                f"Could not find a SMILES column in {path}; columns={reader.fieldnames}"
            )
        for row in reader:
            smiles = (row.get(col) or "").strip()
            if not smiles:
                continue
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                continue
            entries.append((smiles, f"qm9:{path.name}"))
    return entries


def _read_geom_sdf(path: Path) -> list[tuple[str, str]]:
    assert_not_test_filename(path)
    from rdkit import Chem

    if not path.exists():
        raise FileNotFoundError(f"--geom-sdf file not found: {path}")
    entries: list[tuple[str, str]] = []
    supplier = Chem.SDMolSupplier(str(path), removeHs=False)
    for mol in supplier:
        if mol is None:
            continue
        smiles = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
        if smiles:
            entries.append((smiles, f"geom:{path.name}"))
    return entries


def load_corpus(config: SplitConfig) -> list[tuple[str, str]]:
    entries: list[tuple[str, str]] = []
    if config.use_builtin:
        entries.extend(load_builtin_corpus())
    for smi_path in config.inputs_smi:
        entries.extend(_read_smi_file(Path(smi_path)))
    if config.qm9_csv is not None:
        entries.extend(_read_qm9_csv(Path(config.qm9_csv)))
    if config.geom_sdf is not None:
        entries.extend(_read_geom_sdf(Path(config.geom_sdf)))
    return entries


# ---------------------------------------------------------------------------
# Standardisation + deduplication
# ---------------------------------------------------------------------------


def _scaffold_of(mol) -> str:
    from rdkit.Chem.Scaffolds import MurckoScaffold

    try:
        return MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    except Exception:  # noqa: BLE001 - acyclic / odd inputs yield empty scaffold
        return ""


def _ring_stats(mol) -> tuple[int, int, bool]:
    ring_info = mol.GetRingInfo()
    rings = [tuple(r) for r in ring_info.AtomRings()]
    num_rings = len(rings)
    max_ring_size = max((len(r) for r in rings), default=0)
    return num_rings, max_ring_size, max_ring_size >= MACROCYCLE_RING_SIZE


def _is_bridged_or_spiro(mol) -> bool:
    """Structural bridged/spiro detector (not merely fused rings)."""
    ring_info = mol.GetRingInfo()
    rings = [set(r) for r in ring_info.AtomRings()]
    for a in range(len(rings)):
        for b in range(a + 1, len(rings)):
            shared = rings[a] & rings[b]
            if len(shared) == 1:  # spiro atom
                return True
            if len(shared) == 2:  # fused (shared bond) vs. bridged (bare bridgeheads)
                i, j = tuple(shared)
                if mol.GetBondBetweenAtoms(i, j) is None:
                    return True
            elif len(shared) >= 3:  # multiple shared atoms -> bridged
                return True
    return False


def standardize_and_dedup(
    entries: Sequence[tuple[str, str]],
) -> tuple[list[dict], dict]:
    """Canonicalise and deduplicate by canonical SMILES and InChIKey."""
    from rdkit import Chem
    from rdkit.Chem import inchi

    seen_keys: set[str] = set()
    seen_inchikeys: set[str] = set()
    records: list[dict] = []
    counts = {
        "total_input": len(entries),
        "invalid": 0,
        "duplicate": 0,
        "valid_unique": 0,
    }

    for smiles, source in entries:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            counts["invalid"] += 1
            continue
        canonical = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
        try:
            inchikey = inchi.MolToInchiKey(mol)
        except Exception:  # noqa: BLE001
            inchikey = ""
        key = inchikey or canonical
        if key in seen_keys or canonical in seen_keys or (inchikey and inchikey in seen_inchikeys):
            counts["duplicate"] += 1
            continue
        seen_keys.add(key)
        seen_keys.add(canonical)
        if inchikey:
            seen_inchikeys.add(inchikey)

        num_rings, max_ring_size, is_macro = _ring_stats(mol)
        records.append(
            {
                "smiles": smiles,
                "canonical_smiles": canonical,
                "inchikey": inchikey,
                "scaffold": _scaffold_of(mol),
                "source": source,
                "num_heavy_atoms": int(mol.GetNumHeavyAtoms()),
                "num_rings": num_rings,
                "max_ring_size": max_ring_size,
                "is_macrocycle": bool(is_macro),
                "is_bridged_spiro": bool(_is_bridged_or_spiro(mol)),
            }
        )

    records.sort(key=lambda r: (r["canonical_smiles"], r["inchikey"]))
    counts["valid_unique"] = len(records)
    return records, counts


# ---------------------------------------------------------------------------
# Splitting
# ---------------------------------------------------------------------------


def _has_stereo(smiles: str) -> bool:
    return ("@" in smiles) or ("/" in smiles) or ("\\" in smiles)


def _coverage_strata(records: list[dict]) -> dict[str, "callable"]:
    """Scientific strata that the validation split must represent."""
    return {
        "macrocycle": lambda r: bool(r.get("is_macrocycle")),
        "bridged_spiro": lambda r: bool(r.get("is_bridged_spiro")),
        "stereo": lambda r: _has_stereo(r.get("canonical_smiles", "")),
    }


def _greedy_group_assignment(
    records: list[dict],
    groups: dict[str, list[int]],
    val_target: int,
    val_fraction: float,
) -> tuple[set[int], set[int]]:
    """Assign whole groups to val, guaranteeing stratified coverage.

    Whole scaffold/cluster groups are never split (zero leakage).  Phase A
    seeds the validation set with a proportional share of scientifically
    important strata (macrocycles, bridged/spiro polycycles, stereochemistry)
    so the frozen Track A validation split is not depleted of hard cases;
    Phase B greedily fills the remaining validation budget with the largest
    groups.
    """
    ordered = sorted(
        groups.items(),
        key=lambda kv: (-len(kv[1]), min(records[i]["canonical_smiles"] for i in kv[1]), kv[0]),
    )
    val_idx: set[int] = set()
    strata = _coverage_strata(records)

    # Phase A: proportional stratified coverage, smallest groups first to limit
    # overshoot.
    for _name, predicate in strata.items():
        total = sum(1 for r in records if predicate(r))
        if total == 0:
            continue
        target = max(1, int(round(val_fraction * total)))
        covered = sum(1 for i in val_idx if predicate(records[i]))
        if covered >= target:
            continue
        candidates = [
            (key, idxs)
            for key, idxs in ordered
            if not set(idxs) <= val_idx
            and any(predicate(records[i]) and i not in val_idx for i in idxs)
        ]
        candidates.sort(key=lambda kv: (len(kv[1]), kv[0]))
        budget_cap = max(val_target * 2, target + val_target // 2)
        for _key, idxs in candidates:
            if covered >= target:
                break
            if len(val_idx) + len(set(idxs) - val_idx) > budget_cap:
                continue
            gain = sum(1 for i in idxs if predicate(records[i]) and i not in val_idx)
            val_idx.update(idxs)
            covered += gain

    # Phase B: fill the remaining validation budget with the largest groups.
    for _key, idxs in ordered:
        if len(val_idx) >= val_target:
            break
        val_idx.update(idxs)

    all_idx = set(range(len(records)))
    train_idx = all_idx - val_idx

    # Guarantee both sides non-empty for tiny corpora.
    if not val_idx and len(records) > 1:
        _, smallest = min(ordered, key=lambda kv: (len(kv[1]), kv[0]))
        val_idx.update(smallest)
        train_idx = all_idx - val_idx
    if not train_idx and len(ordered) > 1:
        _, largest = max(ordered, key=lambda kv: (len(kv[1]), kv[0]))
        val_idx -= set(largest)
        train_idx = all_idx - val_idx
    return train_idx, val_idx


def scaffold_split(records: list[dict], val_fraction: float) -> tuple[set[int], set[int]]:
    groups: dict[str, list[int]] = {}
    for idx, rec in enumerate(records):
        groups.setdefault(rec["scaffold"], []).append(idx)
    for idx, rec in enumerate(records):
        rec["group"] = "scaffold:" + (rec["scaffold"] or "<acyclic>")
    val_target = max(1, int(math.ceil(val_fraction * len(records))))
    return _greedy_group_assignment(records, groups, val_target, val_fraction)


def butina_split(
    records: list[dict],
    val_fraction: float,
    cutoff: float,
    radius: int,
    n_bits: int,
) -> tuple[set[int], set[int]]:
    from rdkit import Chem
    from rdkit.Chem import AllChem, DataStructs
    from rdkit.ML.Cluster import Butina

    if hasattr(AllChem, "GetMorganGenerator"):
        generator = AllChem.GetMorganGenerator(radius=radius, fpSize=n_bits)

        def _fp(mol):
            return generator.GetFingerprint(mol)

    else:  # pragma: no cover - legacy RDKit

        def _fp(mol):
            return AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)

    fps = []
    for rec in records:
        mol = Chem.MolFromSmiles(rec["canonical_smiles"])
        fps.append(_fp(mol))

    dists: list[float] = []
    for i in range(1, len(fps)):
        sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])
        dists.extend([1.0 - sim for sim in sims])

    if len(fps) <= 1:
        clusters = (tuple(range(len(fps))),)
    else:
        clusters = Butina.ClusterData(dists, len(fps), cutoff, isDistData=True)

    groups: dict[str, list[int]] = {}
    for cluster_id, cluster in enumerate(clusters):
        idxs = sorted(int(i) for i in cluster)
        groups[f"butina_{cluster_id:04d}"] = idxs
        for i in idxs:
            records[i]["group"] = f"butina_{cluster_id:04d}"

    val_target = max(1, int(math.ceil(val_fraction * len(records))))
    return _greedy_group_assignment(records, groups, val_target, val_fraction)


# ---------------------------------------------------------------------------
# Leakage audit + writers
# ---------------------------------------------------------------------------


def _overlap_stats(train: list[dict], val: list[dict]) -> dict:
    def _set(recs: list[dict], key: str) -> set[str]:
        return {str(r.get(key, "")) for r in recs if r.get(key, "") != ""}

    return {
        "canonical_smiles": len(_set(train, "canonical_smiles") & _set(val, "canonical_smiles")),
        "inchikey": len(_set(train, "inchikey") & _set(val, "inchikey")),
        "scaffold": len(_set(train, "scaffold") & _set(val, "scaffold")),
        "group": len(_set(train, "group") & _set(val, "group")),
    }


def _write_outputs(
    config: SplitConfig,
    records: list[dict],
    train_idx: set[int],
    val_idx: set[int],
    counts: dict,
) -> dict:
    out_dir = Path(config.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    outputs = {
        "track_a_val": out_dir / "track_a_val.smi",
        "track_b_train": out_dir / "track_b_train.jsonl",
        "track_b_val": out_dir / "track_b_val.jsonl",
    }
    for path in outputs.values():
        assert_not_test_filename(path)

    train = [records[i] for i in sorted(train_idx, key=lambda i: records[i]["canonical_smiles"])]
    val = [records[i] for i in sorted(val_idx, key=lambda i: records[i]["canonical_smiles"])]

    overlap = _overlap_stats(train, val)
    if overlap["canonical_smiles"] or overlap["inchikey"]:
        raise RuntimeError(f"LEAKAGE DETECTED between train and val: {overlap}")
    if overlap["group"]:
        raise RuntimeError(
            f"LEAKAGE DETECTED: group shared between train and val (method={config.method}): {overlap}"
        )
    if config.method == "scaffold" and overlap["scaffold"]:
        raise RuntimeError(f"LEAKAGE DETECTED: scaffold shared between train and val: {overlap}")

    header = (
        f"# molwarp track_a validation split | method={config.method} "
        f"| n_val={len(val)} | seed={config.seed} | canonical isomeric SMILES\n"
    )
    outputs["track_a_val"].write_text(
        header + "\n".join(r["canonical_smiles"] for r in val) + "\n", encoding="utf-8"
    )

    def _write_jsonl(path: Path, recs: list[dict], split: str) -> None:
        with path.open("w", encoding="utf-8") as fh:
            for rec in recs:
                payload = dict(rec)
                payload["split"] = split
                fh.write(json.dumps(payload, sort_keys=True) + "\n")

    _write_jsonl(outputs["track_b_train"], train, "train")
    _write_jsonl(outputs["track_b_val"], val, "val")

    def _stratum_counts(recs: list[dict]) -> dict:
        return {
            "macrocycle": sum(1 for r in recs if r["is_macrocycle"]),
            "bridged_spiro": sum(1 for r in recs if r.get("is_bridged_spiro")),
            "stereo": sum(1 for r in recs if _has_stereo(r["canonical_smiles"])),
        }

    manifest = {
        "method": config.method,
        "val_fraction": config.val_fraction,
        "seed": config.seed,
        "butina_cutoff": config.butina_cutoff,
        "fp_radius": config.fp_radius,
        "fp_bits": config.fp_bits,
        "counts": {
            **counts,
            "train": len(train),
            "val": len(val),
        },
        "overlap": overlap,
        "strata": {
            "all": _stratum_counts(records),
            "train": _stratum_counts(train),
            "val": _stratum_counts(val),
        },
        "macrocycle_total": sum(1 for r in records if r["is_macrocycle"]),
        "macrocycle_val": sum(1 for r in val if r["is_macrocycle"]),
        "macrocycle_train": sum(1 for r in train if r["is_macrocycle"]),
        "files": {name: str(path.relative_to(REPO_ROOT)) if path.is_relative_to(REPO_ROOT) else str(path)
                  for name, path in outputs.items()},
    }
    manifest_path = out_dir / "split_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    manifest["manifest_path"] = str(manifest_path)
    return manifest


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def prepare_splits(config: SplitConfig) -> dict:
    """Run the full dedup + split + write pipeline and return the manifest."""
    if config.method not in {"scaffold", "butina"}:
        raise ValueError(f"Unknown split method: {config.method!r} (use 'scaffold' or 'butina')")

    entries = load_corpus(config)
    if config.max_molecules is not None:
        entries = entries[: config.max_molecules]
    if not entries:
        raise RuntimeError(
            "No molecules loaded. Provide --input-smi/--qm9-csv/--geom-sdf or leave the built-in corpus enabled."
        )

    records, counts = standardize_and_dedup(entries)
    if len(records) < 2:
        raise RuntimeError(
            f"Need at least 2 unique valid molecules to split; got {len(records)}."
        )

    if config.method == "scaffold":
        train_idx, val_idx = scaffold_split(records, config.val_fraction)
    else:
        train_idx, val_idx = butina_split(
            records, config.val_fraction, config.butina_cutoff, config.fp_radius, config.fp_bits
        )

    return _write_outputs(config, records, train_idx, val_idx, counts)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate frozen leakage-free molwarp splits (Bemis-Murcko scaffold or Butina cluster)."
    )
    parser.add_argument("--input-smi", type=Path, nargs="+", default=[], help="Extra .smi files (appended to built-in corpus).")
    parser.add_argument("--qm9-csv", type=Path, default=None, help="QM9-style CSV with a smiles column.")
    parser.add_argument("--geom-sdf", type=Path, default=None, help="GEOM-Drugs style SDF file.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--method", choices=["scaffold", "butina"], default="scaffold")
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--butina-cutoff", type=float, default=0.4)
    parser.add_argument("--fp-radius", type=int, default=2)
    parser.add_argument("--fp-bits", type=int, default=2048)
    parser.add_argument("--max-molecules", type=int, default=None)
    parser.add_argument("--no-builtin", action="store_true", help="Disable the bundled curated corpus.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    config = SplitConfig(
        out_dir=args.out_dir,
        inputs_smi=list(args.input_smi or []),
        qm9_csv=args.qm9_csv,
        geom_sdf=args.geom_sdf,
        use_builtin=not args.no_builtin,
        method=args.method,
        val_fraction=args.val_fraction,
        seed=args.seed,
        butina_cutoff=args.butina_cutoff,
        fp_radius=args.fp_radius,
        fp_bits=args.fp_bits,
        max_molecules=args.max_molecules,
    )
    try:
        manifest = prepare_splits(config)
    except Exception as exc:  # noqa: BLE001
        sys.stderr.write(f"[prepare_splits] ERROR: {exc}\n")
        return 1
    counts = manifest["counts"]
    overlap = manifest["overlap"]
    print(
        f"[prepare_splits] method={manifest['method']} input={counts['total_input']} "
        f"invalid={counts['invalid']} dedup={counts['duplicate']} unique={counts['valid_unique']} "
        f"train={counts['train']} val={counts['val']} macrocycles={manifest['macrocycle_total']}"
    )
    print(
        f"[prepare_splits] leakage audit: canonical={overlap['canonical_smiles']} "
        f"inchikey={overlap['inchikey']} scaffold={overlap['scaffold']} group={overlap['group']} (all must be 0)"
    )
    print(f"[prepare_splits] wrote {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
