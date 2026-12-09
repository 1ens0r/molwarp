# molwarp

**Measuring and Mitigating Spatial Distortion in Molecular Tokenization for Language Models** (NeurIPS 2027)

`molwarp` is a Python package and research codebase providing:
1. `molwarp.measure` — exact 2D topological distortion and 3D Boltzmann-averaged conformational distortion metrics for molecular tokenizers.
2. `MolWarpTokenizer` — a 100% bijective, deterministic, HuggingFace-compatible low-distortion molecular tokenizer requiring zero custom Transformer attention kernels.

---

## Project Progress

*Updated automatically after every completed task wave.*

### Done
- [x] **Repository & Agent Workflow Setup:** Configured orchestrator rules (`GEMINI.md`), DeepSeek worker contract (`AGENTS.md`), and project skills (`spawn-deepseek-swarm`, `run-autoresearch`).
- [x] **Ground-Truth Literature & Math Spec:** Committed the verified literature review (`docs/literature/spatial_distortion_ground_truth.md`) and formal specification (`docs/MATH_SPEC.md`) covering 2D topological distortion, 3D Boltzmann contact distortion, atom-to-token alignment, bijection guarantees, and iso-FLOPs accounting.
- [x] **Autoresearch Harness:** Built two-track evaluation scripts (`autoresearch/eval_track_a.py`, `autoresearch/eval_track_b.py`), track specs (`program_track_a.md`, `program_track_b.md`), anti-reward-hacking auditor (`audit_branch.py`), and `.gitignore` ledger protection.
- [x] **Wave 1 + PR #2 GPU Baseline Suite Merged into `main` (105/105 `pytest` Passing):**
  - Full 31-arm RTX 4050 CUDA 10M iso-FLOPs sweep (`~5.0e12` FLOPs, `<0.5%` variance, `data_is_synthetic=False` on `causal_lm`) + `experiments/results/suite_summary.csv`, `causal_isolation.csv`, `pe_mask_ablation.csv`, `mechanistic_pe_mask.csv`.
  - Mechanistic attention-vs-graph-distance probe (`experiments/mechanistic_probe.py`) confirming RoPE/ALiBi/NoPE × Causal/Bidirectional locality interaction.
  - All 4 NeurIPS figures rendered in `experiments/figures/` (`fig1`–`fig4`).
  - **Key Finding:** Fixed-vocab 2D token-space distortion rank-orders downstream `val_bp_atom` at strict iso-FLOPs (`canonical` 3.505 < `adversarial` 3.650 < `bfs` 3.664 < `randomized` 3.922 < `spectral` 3.973 < `rcm` 4.063; `smirk_gpe` BPE degrades to 4.238; frozen random encoder 5.322).

- [x] **Stage 1 & Stage 2 Pipeline + RTX 4050 (6 GB VRAM) Turnkey Handoff Package Merged into `main` (144/144 `pytest` Passing):**
  - **Stage 1 Real Datasets (`experiments/download_datasets.py`):** Deterministic, resumable downloader & leakage-free Bemis-Murcko/Butina splitter for full QM9 (DFT 3D heavy-atom coords aligned to canonical RDKit indices, 3,054 uncharacterized filter, eV + Hartree targets, `qm9_scaffold` + `qm9_standard`), exact $\text{C}_7\text{H}_{10}\text{O}_2$ constitutional isomers (`data/processed/qm9_c7h10o2/`), ZINC250k, and high-distortion macrocycle/bridged-spiro stress benchmark (`data/processed/macrocycles/`), with `data/locked_test/` SHA256 isolation and `--smoke`/`--offline`/`--generate-conformers` support.
  - **Stage 2 Failure-Mode Diagnosis (`experiments/schemas.py`, `experiments/diagnose_failures.py`, `experiments/plot_results.py`):** Unified 20-column `preds_*.parquet` schema, confound-controlled partial correlations + residualized OLS $R^2$ + bootstrap 95% CIs (controlling for `seq_len`, `fertility`, `n_heavy_atoms`, `xgboost_abs_error`), topology/ring-span/QM9-intensive-vs-extensive/PE×mask/causal-isolation tables, `worst_failure_cases.{json,md}`, Stage 3 handoff matrix (`stage3_autoresearch_input.parquet`), and diagnostic figures `fig5`–`fig8`.
  - **RTX 4050 (6 GB VRAM) Bulletproof GPU Suite (`experiments/train_baselines.py`, `experiments/preflight_check.py`, `scripts/run_stage1_2_gpu.{sh,ps1}`, `docs/FRIEND_GPU_RUNBOOK.md`):** `bf16`/`fp16` AMP, gradient accumulation + `--effective-batch-size`, `MOLWARP_MICRO_BATCH` OOM override, >0.5% truncation fail-loud guard, `--require-real-data`, train-only QM9 z-score scaling, `DONE.json` + `preds_*.parquet` idempotent resume, and phased `--mode smoke | causal_priority | full_baselines` runners with `.tar.gz`/`.zip` result bundling.

- [x] **PR #3 Merged — RTX 4050 Stage 2 `causal_priority` Results (`b43768c`):**
  - 32 real `10m` Transformer arms (`qm9_c7h10o2` + `qm9_scaffold` × `canonical`/`rcm`/`randomized`/`adversarial` × `rope`/`nope` × `causal`/`mlm`, `~5.0e12` iso-FLOPs, `0.39%` spread, `0%` truncation, `peak_vram_mb <= 280.9 MB`, `data_is_synthetic=False`) + 3 `qm9_c7h10o2` XGBoost seeds (`844,718` prediction rows across `13,000` unique molecules).
  - Regenerated Stage 2 diagnostic artifacts (`experiments/results/stage2/*`, `stage3_autoresearch_input.parquet`) and figures (`fig2`, `fig5`–`fig8`).
  - Hardened `experiments/download_datasets.py` (`ndownloader.figshare.com` mirror + `MakeScaffoldGeneric` fallback).

### In Progress
- **Stage 2 Diagnosis Polish → Stage 3 Metric Autoresearch ($\mathcal{W}$):** Ready for quick CPU cleanup (strip 16 `*smoke__*` files from `experiments/results/`, fix XGBoost `excess_transformer_error` join & per-target z-standardized partial correlations in `diagnose_failures.py`), then launch Stage 3 Metric Autoresearch ($\mathcal{W}$).

### Research Roadmap (Locked 5-Stage Scientific Flow)
1. **Stage 1 — Standard Real Molecular Datasets:** Download and split standard high-signal benchmarks (QM9 stratified into intensive 3D electronic targets + 6,095 C₇H₁₀O₂ isomers, plus ZINC250k / GEOM-Drugs / Macrocycles) with zero-leakage Bemis-Murcko / Butina splits.
2. **Stage 2 — Baseline Failure-Mode Diagnosis:** Evaluate all current baselines (6 fixed-vocab causal controls + 6 external tokenizers × `RoPE`/`ALiBi`/`NoPE` × `Causal`/`MLM` + XGBoost floor) at strict iso-FLOPs to pinpoint *exact* per-molecule and structural failure regimes.
3. **Stage 3 — Metric Autoresearch (Novel MolWarp Metric $\mathcal{W}$):** Run mathematical autoresearch to derive a principled, theoretically grounded spatial distortion functional $\mathcal{W}(G, C_{3D}, T)$ that maximally predicts real Transformer iso-FLOPs degradation across architectures and molecules (replacing heuristic weights).
4. **Stage 4 — Tokenizer Autoresearch (Novel `MolWarpTokenizer` Minimizing $\mathcal{W}$):** Lock $\mathcal{W}$ into `docs/MATH_SPEC.md` and run Track A DeepSeek autoresearch + bounded-treewidth / cutwidth-optimal / 3D-contact-aware graph math to build a 100% bijective, 0% `[UNK]` drop-in HuggingFace tokenizer that directly minimizes $\mathcal{W}$.
5. **Stage 5 — Causal Scaling & Open-Source Release:** Validate $\mathcal{W}$-minimization on 10M–30M GPTs at strict iso-FLOPs, then train and open-source **`MolWarp-124M`** + `MolWarpTokenizer` + `molwarp` package for NeurIPS 2027.

### To Do
- [ ] **Lock Frozen Invariants:** Copy the staged invariant test into `tests/invariants/test_bijection_and_distortion_invariants.py` on `main`.
- [x] **Add Standard Dataset Downloader (`experiments/download_datasets.py`):** Fetch QM9 (with C₇H₁₀O₂ & 3,054 InChI-inconsistent filter) + ZINC250k / macrocycles and build leakage-free Bemis-Murcko/Butina splits.
- [ ] **Execute Stage 2 GPU Suite on RTX 4050 (`scripts/run_stage1_2_gpu.{ps1,sh}`):** Run `--mode smoke` -> `--mode causal_priority` -> `--mode full_baselines` and ingest bundled `results/stage2/` artifacts.
- [ ] **Run Metric Autoresearch (Stage 3):** Discover and freeze the novel MolWarp metric $\mathcal{W}$ in `docs/MATH_SPEC.md`.
- [ ] **Run Tokenizer Autoresearch (Stage 4) & Scale to 124M (Stage 5).**

---

## Repository Structure (For Humans & LLM Agents)

Every directory has its own `README.md` describing its files, contracts, and run commands:

```text
molwarp/
├── GEMINI.md                     # Orchestrator (PI) rules & review gates
├── AGENTS.md                     # DeepSeek worker & autoresearch contract
├── pyproject.toml / uv.lock      # Reproducible Python 3.11+ environment (uv)
├── docs/                         # README.md + MATH_SPEC.md + literature/spatial_distortion_ground_truth.md
├── src/molwarp/                  # Core package: measure, opensmiles, baselines, candidate_tokenizer, flops, models/
├── experiments/                  # Splits, CPU/GPU baseline runners, run_gpu_suite.sh, plot_results.py
│   ├── results/                  # Structured JSON/CSV metrics (commit GPU outputs here)
│   └── figures/                  # Rendered NeurIPS figures fig1–fig4 (commit plots here)
├── autoresearch/                 # Track A/B programs, immutable evaluators, audit_branch.py, frozen splits/
└── tests/                        # Unit tests (86 passing) + frozen tests/invariants/
```

## Quickstart (Clone & Run GPU Baselines)

```bash
git clone https://github.com/1ens0r/molwarp.git
cd molwarp
uv sync

# Verify environment (86 tests)
uv run pytest -q tests/

# Run full GPU Phase 1–2 baseline suite (writes metrics to experiments/results/ & plots to experiments/figures/)
bash experiments/run_gpu_suite.sh

# Push results and plots back for autoresearch
git add experiments/results/ experiments/figures/
git commit -m "results: add GPU Phase 1-2 baseline metrics and figures"
git push
```

See [experiments/README_GPU_RUN.md](experiments/README_GPU_RUN.md) for dataset scaling options (QM9 intensive, GEOM-Drugs, iso-FLOPs budgets, and single-run CLI flags).

## License

Released under the MIT License. See [LICENSE](LICENSE) for details.
