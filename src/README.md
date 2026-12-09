# `src/molwarp/` — Core Python Package

Installable package (`import molwarp`, configured in `pyproject.toml`).

## Module Map
- `__init__.py` — Public package exports (`measure`).
- `measure.py` — Exact 2D topological distortion, 3D Boltzmann-averaged conformational distortion (ETKDGv3 + MMFF94s/UFF at 298.15 K), and deterministic atom-to-token alignment (`compute_distortion`, `align_atoms_to_tokens`, `compute_boltzmann_3d_distances`).
- `opensmiles.py` — Deterministic, 0% `[UNK]` OpenSMILES glyph tokenizer (165-token base vocab + open-vocab fallback) and HuggingFace-compatible `BaseMolWarpTokenizer`.
- `baselines.py` — All Phase 1–2 baseline tokenizers:
  - **Fixed-Vocab Causal Controls (0% `[UNK]`):** `CanonicalSmilesTokenizer`, `RcmSmilesTokenizer`, `SpectralSmilesTokenizer`, `BfsSmilesTokenizer`, `RandomizedSmilesTokenizer`, `AdversarialSmilesTokenizer`.
  - **External Baselines:** `SmirkGpeTokenizer`, `SpeTokenizer`, `ApeTokenizer`, `AtomInSmilesTokenizer`, `SelfiesTokenizer`, `SafeTokenizer`.
- `candidate_tokenizer.py` — **Single mutable target for Track A CPU autoresearch** (`CandidateTokenizer`).
- `flops.py` — Exact iso-FLOPs accountant ($\text{FLOPs} = 6 P N_{\text{tok}} + 12 L d_{\text{model}} \sum_b B_b S_b^2$) logging tokens, sequence lengths, parameter count, FLOPs, and peak VRAM.
- `models/transformer.py` — `MolWarpTransformer` (`tiny`, `10m`, `30m` presets) supporting `pos_encoding` $\in \{\text{rope}, \text{alibi}, \text{nope}\}$, `arch` $\in \{\text{causal}, \text{mlm}\}$, `freeze_encoder=True` (random-encoder floor), `val_bp_atom` loss, and QM9 intensive 6-target regression head.
- `models/classical.py` — Mandatory classical floor: XGBoost on ECFP4 (2048-bit Morgan) + 217 RDKit 2D descriptors.

## Invariants
Every tokenizer must pass 100% `InChIKey` + canonical isomeric SMILES round-trip bijection (`@`/`@@`, `/`/`\`, charges, isotopes, aromaticity) and strict determinism.
