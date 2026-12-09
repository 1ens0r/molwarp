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
- [x] **Wave 1 Merged into `main` (86/86 `pytest` Passing):**
  - `src/molwarp/measure.py`: All 12 2D/3D Boltzmann distortion metrics + deterministic atom-to-token alignment.
  - `src/molwarp/opensmiles.py`, `baselines.py`, `candidate_tokenizer.py`: 0% `[UNK]` OpenSMILES glyph base, all 6 fixed-vocab causal controls, 6 external baselines, and Track A candidate scaffold.
  - `src/molwarp/models/` & `experiments/train_baselines.py` + `run_gpu_suite.sh`: PyTorch `MolWarpTransformer` (`RoPE`/`ALiBi`/`NoPE` × `Causal`/`MLM`), exact iso-FLOPs accounting (`flops.py`), XGBoost classical baseline, and Track B `train_candidate.py`.
  - `experiments/prepare_splits.py`, `run_cpu_distortion_baselines.py`, `plot_results.py`, `README_GPU_RUN.md`: Leakage-free Bemis-Murcko/Butina splits (`autoresearch/splits/`), CPU distortion baseline CSV/JSON (`experiments/results/`), and publication figures (`experiments/figures/`).

### In Progress
- **GPU Baseline Suite Run (Teammate):** Clone `main`, run `uv sync`, and execute `bash experiments/run_gpu_suite.sh` (see `experiments/README_GPU_RUN.md`), then commit & push `experiments/results/` and `experiments/figures/`.

### To Do
- [ ] **Lock Frozen Invariants:** Copy the staged invariant test into `tests/invariants/test_bijection_and_distortion_invariants.py` on `main`.
- [ ] **Review GPU Baseline Results & Plots:** Audit `fig2_causal_isolation_isoflops.png`, `fig3_mechanistic_pe_mask_heatmap.png`, and iso-FLOPs metrics from the GPU run.
- [ ] **Launch Autoresearch (Track A CPU + Track B GPU):** Run Mode 2 (`run-autoresearch`) parallel DeepSeek worker swarms against the locked baselines.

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
