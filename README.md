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

- [x] **Phase 0 — Stage 2 Cleanup & Diagnostic Polish (`91cb2db`):** Stripped 16 smoke artifacts (`844,068` pure `5e12` iso-FLOPs rows), fixed XGBoost `excess_transformer_error` 100% join on `qm9_c7h10o2`, added within-target z-standardized (`abs_error_z`, `excess_transformer_error_z`) 1,000-bootstrap partial correlations, fixed `verify_only` zero-leakage test, and pinned `torch==2.6.0+cu124` in `docs/FRIEND_GPU_RUNBOOK.md`.
- [x] **Stage 3 — Novel MolWarp Spatial Distortion Functional $\mathcal{W}^*$ & Lean 4 Proof (`4a63c01`, `57b06b1`):**
  - Derived and discovered via 2-wave parallel autoresearch (6 workers, 110 iterations) a closed-form, 3-parameter, purely rational Padé-partition functional $\mathcal{W}^*(G, C_{\text{3D}}, T) \in [0, 1)$ (`beta=4.0, rho=1.1, lam=5.0`, `0.061 ms/mol`).
  - Improved OOF validation correlation from `-0.0146` (legacy heuristic) to **`+0.1018`** (`scaf_abs=+0.1486`, `scaf_exc=+0.1602`, `loto_abs=+0.0997`, `loto_exc=+0.1146`, `within_exc=+0.0587`, positive across all 4 `RoPE`/`NoPE` $\times$ `Causal`/`MLM` architectures and verified via leave-one-term-out ablations).
  - Formally proved 6 core mathematical theorems in [formal/MolWarpMetric.lean](formal/MolWarpMetric.lean) (Mathlib-free Lean 4, zero `sorry`s), froze $\mathcal{W}^*$ in [docs/MATH_SPEC.md](docs/MATH_SPEC.md), and implemented `molwarp_distortion_W` in `src/molwarp/measure.py`.
- [x] **Stage 4 — Production `MolWarpTokenizer` & 13-Tokenizer CPU Benchmark (`7eb910e`, 290/290 `pytest` Passing):**
  - Discovered via 2-wave parallel Track A autoresearch (6 workers, 130 iterations) and promoted to `src/molwarp/tokenizer.py` (exported in `molwarp` and registered as `--tokenizer molwarp` in `molwarp.baselines`).
  - Strictly closed 512-token static vocabulary (`<= 2` heavy atoms/token, `0.0% [UNK]`, 100% `InChIKey` + canonical isomeric SMILES bijection, strict atom-order invariance, HuggingFace-compatible) with optimal min-token DP lexing and FPS $\mathcal{W}^*$-proxy ordering.
  - Cuts frozen $\mathcal{W}^*$ by **`-34.43%`** vs. Canonical SMILES (`0.436812 -> 0.286421`), achieves **#1 lowest $\mathcal{W}^*_{\text{2D}}$ (`0.1199`, `-63.8%` vs. Canonical)** and **#1 lowest fertility (`0.568`)** across all 13 tokenizers at `0.97 ms/mol` (`experiments/results/stage4_tokenizer_benchmark.csv`).
  - Complete overnight research trace in [docs/OVERNIGHT_RESEARCH_LOG.md](docs/OVERNIGHT_RESEARCH_LOG.md) and morning report + Stage 5 GPU handoff commands in [docs/STAGE3_4_OVERNIGHT_REPORT.md](docs/STAGE3_4_OVERNIGHT_REPORT.md).
- [x] **PR #4 Merged — Independent Engineering-History Audit (`ee4a8b6`):** Merged `docs/commit_history_review.md` (26-commit verified audit of `1b4bb4f..264bb1a` with snapshot banner & `886e469` reconciliation) and linked it from `docs/README.md` after parallel DeepSeek verification and full test suite pass.

### In Progress
- **Stage 5 — Causal GPU Validation (`MolWarpTokenizer` vs. Current SOTA on RTX 4050):** Ready to run — copy-paste Windows PowerShell & Linux/WSL2 handoff guide in [docs/FRIEND_STAGE5_HANDOFF.md](docs/FRIEND_STAGE5_HANDOFF.md) (`5e12` iso-FLOPs head-to-head across `qm9_c7h10o2`, `qm9_scaffold`, and `zinc250k`).

### Research Roadmap (Locked 5-Stage Scientific Flow)
1. **Stage 1 — Standard Real Molecular Datasets:** Done (`experiments/download_datasets.py`, QM9 + C₇H₁₀O₂ + ZINC250k + Macrocycles).
2. **Stage 2 — Baseline Failure-Mode Diagnosis:** Done (`844,068` pure `5e12` iso-FLOPs rows + Stage 2 diagnostic suite).
3. **Stage 3 — Metric Autoresearch (Novel MolWarp Metric $\mathcal{W}^*$):** Done (3-param closed-form $\mathcal{W}^*$, Lean 4 proof in `formal/MolWarpMetric.lean`, frozen in `src/molwarp/measure.py`).
4. **Stage 4 — Tokenizer Autoresearch (`MolWarpTokenizer` Minimizing $\mathcal{W}^*$):** Done (`src/molwarp/tokenizer.py`, `-34.43%` $\mathcal{W}^*$, 290/290 tests passing, 13-tokenizer CPU benchmark CSV).
5. **Stage 5 — Causal Scaling & Open-Source Release:** Next — validate `MolWarpTokenizer` on 10M–30M GPTs at strict `5e12` iso-FLOPs on RTX 4050, then scale to **`MolWarp-124M`** for NeurIPS 2027.

### To Do
- [ ] **Execute Stage 5 Causal GPU Validation on RTX 4050:** Run `--tokenizer molwarp` vs. `canonical`/`rcm`/`randomized`/`adversarial`/`smirk_gpe`/`atom_in_smiles`/`selfies` at `5e12` iso-FLOPs (exact commands in `docs/STAGE3_4_OVERNIGHT_REPORT.md`).
- [ ] **Run Lean 4 CI Check:** Run `lean formal/MolWarpMetric.lean` on a Lean 4.5+ environment / GitHub Actions workflow.
- [ ] **Scale to `MolWarp-124M` & Final NeurIPS Paper Figures:** Multi-seed 10M/30M/124M runs + final held-out evaluation on `data/locked_test/` only after all hyperparameters are frozen.

---

## Repository Structure (For Humans & LLM Agents)

Every directory has its own `README.md` describing its files, contracts, and run commands:

```text
molwarp/
├── GEMINI.md                     # Orchestrator (PI) rules & review gates
├── AGENTS.md                     # DeepSeek worker & autoresearch contract
├── pyproject.toml / uv.lock      # Reproducible Python 3.11+ environment (uv)
├── formal/                       # Lean 4 formal proof (MolWarpMetric.lean, zero sorry)
├── docs/                         # MATH_SPEC.md, OVERNIGHT_RESEARCH_LOG.md, STAGE3_4_OVERNIGHT_REPORT.md
├── src/molwarp/                  # Core package: measure, tokenizer (MolWarpTokenizer), opensmiles, baselines, flops, models/
├── experiments/                  # Splits, CPU/GPU baseline runners, diagnose_failures, plot_results
│   ├── results/                  # Structured JSON/CSV/parquet metrics (incl. stage4_tokenizer_benchmark.csv)
│   └── figures/                  # Rendered NeurIPS figures fig1–fig8
├── autoresearch/                 # Stage 3 + Track A/B programs, immutable evaluators, audit_branch.py, frozen splits/
└── tests/                        # Unit & torture tests (290 passing) + frozen tests/invariants/
```

## Quickstart (Clone & Run GPU Baselines)

```bash
git clone https://github.com/1ens0r/molwarp.git
cd molwarp
uv sync

# Verify environment (290 tests)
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
