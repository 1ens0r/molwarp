# molwarp

**Measuring and Mitigating Spatial Distortion in Molecular Tokenization for Language Models** (NeurIPS 2027)

`molwarp` is a Python package and research codebase providing:
1. `molwarp.measure` — exact 2D topological distortion and 3D Boltzmann-averaged conformational distortion metrics for molecular tokenizers.
2. `MolWarpTokenizer` — a 100% bijective, deterministic, HuggingFace-compatible low-distortion molecular tokenizer requiring zero custom Transformer attention kernels.

---

## Project Progress

*Updated automatically after every completed task wave.*

### Done
- [x] **Repository & Agent Workflow Setup:** Configured orchestrator rules (`GEMINI.md`), DeepSeek worker contract (`AGENTS.md`), and project skills (`spawn-deepseek-swarm`, `run-autoresearch`, `neurips-novelty-auditor`).
- [x] **Autoresearch Harness:** Built two-track evaluation scripts (`autoresearch/eval_track_a.py`, `autoresearch/eval_track_b.py`), track specs (`program_track_a.md`, `program_track_b.md`), anti-reward-hacking auditor (`audit_branch.py`), and `.gitignore` ledger protection.
- [x] **Minimal-Code Delegation Policy:** Locked orchestrator to review, spec, commit/push, and progress reporting while delegating all coding tasks to parallel OpenCode DeepSeek workers via `herdr`.

### In Progress
- *(No active worker branches yet — ready for Wave 1 dispatch.)*

### To Do
- [ ] **Python Environment Setup:** Initialize `pyproject.toml` / `uv` environment with `rdkit`, `pytest`, and core ML dependencies.
- [ ] **Math Spec & Invariants:** Write `docs/MATH_SPEC.md` (exact 2D + 3D distortion formulas and atom-to-token alignment) and frozen invariant tests in `tests/invariants/`.
- [ ] **Core Package (`src/molwarp/`):** Delegate `molwarp.measure`, baseline tokenizers (Canonical SMILES, SPE, SAFE, SELFIES), and `candidate_tokenizer.py` to parallel DeepSeek workers.
- [ ] **Frozen Validation Splits:** Generate Bemis-Murcko / Butina scaffold validation splits under `autoresearch/splits/` (zero canonical SMILES overlap).
- [ ] **Phase 1–2 Causal Controls & Autoresearch:** Run Track A CPU tokenizer search and Track B iso-FLOPs GPU model search via DeepSeek worker swarms.

---

## Getting Started

```bash
git clone https://github.com/1ens0r/molwarp.git
cd molwarp
```

## License

Released under the MIT License. See [LICENSE](LICENSE) for details.
