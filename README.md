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
- [x] **Wave 1 Baselines & GPU-Ready Codebase (4 Branches Audited & Pushed — Ready to Merge):**
  - `worker/raghav/w1-env-measure` (`050cd69`): `pyproject.toml`, `src/molwarp/measure.py` (all 12 2D/3D distortion metrics + alignment), `tests/test_measure.py` (14/14 passing).
  - `worker/raghav/w2-tokenizers` (`2277796`): `opensmiles.py` (0% `[UNK]` OpenSMILES glyph base), `baselines.py` (all 6 fixed-vocab causal controls + 6 external baselines), `candidate_tokenizer.py`, `tests/test_tokenizers.py` (49/49 passing).
  - `worker/raghav/w3-models-train` (`731a1d3`): `flops.py`, `MolWarpTransformer` (`RoPE`/`ALiBi`/`NoPE` × `Causal`/`MLM`), XGBoost classical baseline, `experiments/train_baselines.py`, `experiments/run_gpu_suite.sh`, `autoresearch/train_candidate.py`, `tests/test_models.py` (15/15 passing).
  - `worker/raghav/w4-splits-eval-plots` (`ebca9f9`): `experiments/prepare_splits.py` (leakage-free Bemis-Murcko/Butina splits), `run_cpu_distortion_baselines.py`, `plot_results.py` (4 publication figures), `experiments/README_GPU_RUN.md`, `tests/test_splits_and_plots.py` (8/8 passing).

### In Progress
- **Wave 1 Integration:** 4 verified branches are pushed on GitHub and ready to merge into `main` (zero file overlap across branches).

### To Do
- [ ] **Merge Wave 1 Branches into `main`** so your teammate with a GPU can clone `main` and run `bash experiments/run_gpu_suite.sh` directly.
- [ ] **Lock Frozen Invariants:** Copy the staged invariant test file into `tests/invariants/test_bijection_and_distortion_invariants.py` and commit on `main`.
- [ ] **Run CPU Distortion Baselines & Plots:** Execute `experiments/prepare_splits.py`, `experiments/run_cpu_distortion_baselines.py`, and `experiments/plot_results.py` on CPU.
- [ ] **Launch Track A DeepSeek Autoresearch Swarm:** Run Mode 2 (`run-autoresearch`) parallel DeepSeek workers optimizing `src/molwarp/candidate_tokenizer.py` against the frozen baselines.
- [ ] **GPU Training & Track B Autoresearch:** Teammate runs `bash experiments/run_gpu_suite.sh` (Phase 1–2 iso-FLOPs baselines + plots) and Track B fixed-budget GPU autoresearch.

---

## Getting Started

```bash
git clone https://github.com/1ens0r/molwarp.git
cd molwarp
```

## License

Released under the MIT License. See [LICENSE](LICENSE) for details.
