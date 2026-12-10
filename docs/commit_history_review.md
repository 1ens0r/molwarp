# molwarp — Engineering History Audit of `main`

> **Snapshot notice (added in review revision).** This document is a point-in-time audit of first-parent `main` from `1b4bb4f` through **`264bb1a`** (2026-12-09 21:45). `main` has since moved ahead — it was at `7f67b3d` when the review began, `ae19378` when this revision was drafted, and `886e469` when it was rebased — so every "at `HEAD`" or "current main" statement below means *at `264bb1a`*, not at today's tip.
>
> Items in this report that have since been addressed on `main`:
> - `7bac1c1` / `91cb2db` removed the committed `smoke__*` artifacts, fixed the XGBoost `excess_transformer_error` join, and added per-target z-standardised partial correlations.
> - `4a63c01` froze the learned W* functional in `docs/MATH_SPEC.md`; `677d7a4` implemented it in `src/molwarp/measure.py`, wired the `conformer_cache` argument through `compute_distortion`, and added a fallback in `autoresearch/eval_track_a.py` that runs `tests/test_measure.py` + `tests/test_tokenizers.py` when the frozen suite is absent (Track A no longer fails closed, although this fallback is *not* the immutable invariant suite); `57b06b1` merged that freeze.
> - `tests/invariants/` is still absent from `main`, so `autoresearch/eval_track_b.py` still fails closed.
>
> `main` has also advanced with Stage-4 work after `7f67b3d` (`23777d3`, `7eb910e`, `ae19378`) and Stage-5 handoff documentation (`886e469`), which are outside this audit's scope.
>
> See the Research Synthesis (§3) for which findings are historical versus still open.

> **Audit mode:** Strictly first-parent history of `main` (no side/worker/feature branches fetched or inspected).
> **Method:** Fresh `git clone --branch main --single-branch` into an isolated temp workspace; per-commit `git diff <prev> <cur>`; every claim below verified against the actual patch or the checked-out file contents at that commit. Commit messages are used only as titles.
> **Target folder:** No sub-folder was specified, so the audit target is the **repository root** at every commit. Per-commit "Resolved Folder Path" records the root plus the topic subtree that the commit actually changes.

---

## Executive Summary

| Field | Value |
|---|---|
| Repository | `https://github.com/1ens0r/molwarp.git` |
| Branch | `main` (first-parent only) |
| Commit range | `1b4bb4f` … `264bb1a` (26 first-parent commits, 11 of them merges) |
| Total commits audited | **26 / 26** |
| Date span | 2026-12-08 22:47:30 → 2026-12-09 21:45:32 (single ~23-hour burst) |
| Primary authors | `1ens0r` (24 commits), `Raghavapriyan Saravanapriyan` (2 PR merges: `c43d16a`, `b43768c`) |
| Codebase | Python ≥3.11, `hatchling` + `uv`; RDKit, NumPy/SciPy/NetworkX, PyTorch, XGBoost, pandas/pyarrow, matplotlib |
| Headline deliverable | `molwarp.measure` (12 2D/3D tokenization-distortion metrics), 13 tokenizers, a RoPE/ALiBi/NoPE × causal/MLM Transformer, iso-FLOPs harness, QM9/ZINC250k/macrocycle dataset builder, Stage-2 failure diagnostics, and GPU run automation |
| Audit output | `docs/commit_history_review.md` (in this repository) |
| Snapshot | `264bb1a` (audit scope). This revision is rebased onto `886e469`; `main` continues to advance. |

### Chronological Evolution Table

| # | Hash | Date (+0530) | Folder Path | Impact Level | 1-Line Summary |
|---|------|------------|-------------|--------------|----------------|
| 1 | `1b4bb4f` | 2026-12-08 | `/` | Refactor/Housekeeping | Initial README + MIT license; clone URL points to a different owner. |
| 2 | `78dfaba` | 2026-12-08 | `/` | Refactor/Housekeeping | Fix clone URL to `1ens0r/molwarp`. |
| 3 | `0b225b7` | 2026-12-09 | `/` (`autoresearch/`, `.agents/`, `docs/`) | Major Milestone | Adds agent contracts, two-track autoresearch evaluators/auditor, empty MATH_SPEC placeholder. |
| 4 | `5e55201` | 2026-12-09 | `/` (governance) | Refactor/Housekeeping | Mandates minimal-code delegation, regular pushes, README progress board. |
| 5 | `9664993` | 2026-12-09 | `/` (`.agents/`, `GEMINI.md`) | Refactor/Housekeeping | Migrates orchestration tooling from `herdr` TUI to `herdr-core` (`hc`). |
| 6 | `5a5beea` | 2026-12-09 | `docs/literature/` | Feature/Method Change | 920-line ground-truth literature review + novelty-collision audit. |
| 7 | `08c3400` | 2026-12-09 | `docs/` | Major Milestone | Freezes formal MATH_SPEC: alignment, 2D/3D distortion, bijection, iso-FLOPs. |
| 8 | `c7aca11` | 2026-12-09 | `/` | Refactor/Housekeeping | README progress board claims four Wave-1 worker branches before they merge. |
| 9 | `15d023c` | 2026-12-09 | `src/molwarp/`, `tests/`, `/` | Major Milestone | Merges `pyproject.toml` + `molwarp.measure` (936 lines) + 14 metric tests. |
| 10 | `40c9338` | 2026-12-09 | `src/molwarp/`, `tests/` | Major Milestone | Merges OpenSMILES glyph vocab, 12 baseline tokenizers + Track-A candidate. |
| 11 | `1bef184` | 2026-12-09 | `src/molwarp/models/`, `experiments/`, `autoresearch/` | Major Milestone | Merges Transformer, XGBoost, FLOPs accountant, trainer, GPU suite. |
| 12 | `b0e6f9e` | 2026-12-09 | `experiments/`, `tests/` | Feature/Method Change | Merges leakage-free split generator, CPU distortion runner, 4 figures. |
| 13 | `e0fc4d6` | 2026-12-09 | `autoresearch/splits/`, `experiments/results\|figures/` | Feature/Method Change | Commits 270-molecule frozen splits, 13-tokenizer CPU metrics, 2 figures. |
| 14 | `0a70479` | 2026-12-09 | `/`, all folders | Refactor/Housekeeping | Folder-level READMEs for humans/LLMs + committed `uv.lock`. |
| 15 | `b293702` | 2026-12-09 | `experiments/`, `tests/` | Optimization | RTX 4050 6 GB defaults, Windows PS1 suite, frozen-split wiring. |
| 16 | `8890006` | 2026-12-09 | `/` | Refactor/Housekeeping | Locks the 5-stage scientific roadmap in README. |
| 17 | `c43d16a` | 2026-12-09 | `experiments/`, `tests/` | Major Milestone | PR #2: hard iso-FLOPs cap, mechanistic attention probe, 30-run sweep + figs 1–4. |
| 18 | `0a40edd` | 2026-12-09 | `/` | Refactor/Housekeeping | README records 105/105 tests and the causal-isolation rank ordering. |
| 19 | `68fe520` | 2026-12-09 | `/` | Refactor/Housekeeping | Adds `pyarrow` for parquet Stage 1–2 artifacts. |
| 20 | `190d292` | 2026-12-09 | `experiments/`, `tests/`, `.gitignore` | Major Milestone | Stage-1 downloader/splitter for QM9, C7H10O2, ZINC250k, macrocycles. |
| 21 | `8f24514` | 2026-12-09 | `experiments/`, `tests/` | Major Milestone | Stage-2 unified schema + confound-controlled failure diagnosis + figs 5–8. |
| 22 | `3ec64dd` | 2026-12-09 | `experiments/`, `scripts/`, `docs/`, `tests/` | Optimization | 6 GB GPU pack: AMP, grad-accum, resume/DONE markers, preflight, runbook. |
| 23 | `48ebfb8` | 2026-12-09 | `experiments/`, `scripts/`, `tests/` | Bug Fix | Fixes QM9 variant split lookup and smoke-arm/postprocess integration. |
| 24 | `a7c49fa` | 2026-12-09 | `/` | Refactor/Housekeeping | README declares Stage 1–2 + RTX 4050 handoff complete (144/144 tests). |
| 25 | `b43768c` | 2026-12-09 | `experiments/` (results), `download_datasets.py` | Major Milestone | PR #3: 13,000-molecule / 32-arm real Stage-2 results; 9-line downloader fix. |
| 26 | `264bb1a` | 2026-12-09 | `/` | Refactor/Housekeeping | README logs PR #3 results and the Stage-3 cleanup TODO. |

---

## Commit-by-Commit Review

### Commit #1: `1b4bb4f` — Initial commit: add README and MIT license
- **Full Hash:** `1b4bb4ffdf2bd2b88ec868f5179fee78dd1c6545`
- **Date:** `2026-12-08 22:47:30`
- **Author:** `1ens0r`
- **Resolved Folder Path:** `/` (repo root)
- **Impact Level:** `Refactor/Housekeeping`

#### Files Changed
- `Added:` `LICENSE` (21 lines, MIT), `README.md` (16 lines)
- `Modified:` —
- `Deleted / Renamed:` —

#### Deep Technical Review
- **Core Changes:** Repository skeleton only. README contains a one-line description ("A new project"), a "Getting started" clone block, and a license section.
- **Parameters / Dependencies / Interfaces:** None. No build system, no package, no tests.
- **Code Review Observations:** The clone URL in `README.md` points at `https://github.com/RaghavapriyanSaravanapriyan/molwarp.git`, i.e. a different account than the eventual remote; fixed in the next commit. There is no scientific content yet, so no technical debt beyond the wrong URL.

#### Relevance to Research Paper
Useful only as the provenance anchor: the project starts as an empty MIT-licensed shell with no methodology, so every research artifact in the paper is introduced in commits 3–25.

---

### Commit #2: `78dfaba` — Fix clone URL in README
- **Full Hash:** `78dfaba0efef4001cd83f0c70ee2344aa71293c6`
- **Date:** `2026-12-08 22:47:45`
- **Author:** `1ens0r`
- **Resolved Folder Path:** `/`
- **Impact Level:** `Refactor/Housekeeping`

#### Files Changed
- `Added:` —
- `Modified:` `README.md` (+1/−1)
- `Deleted / Renamed:` —

#### Deep Technical Review
- **Core Changes:** Replaces the clone URL with `https://github.com/1ens0r/molwarp.git`.
- **Parameters / Dependencies / Interfaces:** None.
- **Code Review Observations:** Purely cosmetic, but required for reproducibility of the documented onboarding path.

#### Relevance to Research Paper
No methodological weight; it simply makes the public artifact fetchable at the URL cited in the paper.

---

### Commit #3: `0b225b7` — Add agent skills, engineering contracts, and two-track autoresearch harness
- **Full Hash:** `0b225b747683b8ad102a3f9e61e71b76ce86548a`
- **Date:** `2026-12-09 09:14:16`
- **Author:** `1ens0r`
- **Resolved Folder Path:** `/` — introduces `autoresearch/`, `.agents/skills/`, `docs/MATH_SPEC.md` (empty placeholder)
- **Impact Level:** `Major Milestone`

#### Files Changed
- `Added:` `.agents/skills/neurips-novelty-auditor/SKILL.md` (**0 bytes**), `.agents/skills/run-autoresearch/SKILL.md` (95), `.agents/skills/spawn-deepseek-swarm/SKILL.md` (70), `.gitignore` (18), `AGENTS.md` (30), `GEMINI.md` (50), `autoresearch/audit_branch.py` (178), `autoresearch/eval_track_a.py` (291), `autoresearch/eval_track_b.py` (268), `autoresearch/program_track_a.md` (45), `autoresearch/program_track_b.md` (46), `docs/MATH_SPEC.md` (0)
- `Modified:` —
- `Deleted / Renamed:` —

#### Deep Technical Review
- **Core Changes:**
  - **Governance layer.** `GEMINI.md` defines the PI/orchestrator persona, the four claimed novelty pillars (2D+3D distortion framework; pure causal isolation on a fixed atom-level vocabulary; mechanistic RoPE/ALiBi/NoPE × causal/MLM diagnosis; non-gameable evaluation), and a hard "never write `src/` or `experiments/` code yourself" rule. `AGENTS.md` defines worker invariants: `tests/invariants/` is immutable, 100% `InChIKey(decode(encode(mol))) == InChIKey(mol)`, zero leakage, iso-FLOPs logging.
  - **Track A evaluator** (`eval_track_a.py`): fail-closed CPU evaluator. Loads only a frozen Bemis–Murcko validation `.smi`, refuses paths containing `test`, runs `tests/invariants/` programmatically, checks deterministic encode and InChIKey round-trip, enforces a `<2.0 ms/mol` ceiling, and prints grep-able metrics. Composite objective is hard-coded `0.45·norm_edge_span + 0.25·norm_bandwidth + 0.30·boltzmann_3d_distortion`.
  - **Track B evaluator** (`eval_track_b.py`): verifies zero canonical-SMILES overlap between frozen train/val JSONL splits, runs `train_candidate.py` under `BUDGET_SEC=300` and a 2× hard kill (600 s), enforces `MAX_VRAM_MB=22000`, and requires finite `total_flops`, `tokens_processed`, `param_count`.
  - **Anti-reward-hacking auditor** (`audit_branch.py`): per-commit `diff-tree` scope check (single allowed file), protected-prefix check (`tests/invariants/`, `eval_track_*.py`, `splits/`), fresh re-evaluation, and ledger reproducibility within `1e-4`.
  - `.gitignore` deliberately leaves the autoresearch ledger (`results_*.tsv`, `run.log`) untracked so `git reset --hard` cannot lose it.
- **Parameters / Dependencies / Interfaces:** Python standard library only inside `autoresearch/` (subprocess/git); evaluators assume `src/` on `sys.path`, `molwarp.measure.compute_distortion(mol, tokens)`, `molwarp.baselines.CanonicalSmilesTokenizer`, and `tests/invariants/` existing.
- **Code Review Observations:**
  - `docs/MATH_SPEC.md` is added **empty**, so the evaluators at this commit reference a contract that does not yet exist.
  - `tests/invariants/` is *required* by both evaluators (they fail closed) but is **never created in any commit on `main`** — see Synthesis.
  - The novelty-auditor skill file is empty (0 bytes), so that advertised workflow is a no-op.
  - `audit_branch.py::_check_commit_scope` uses `git diff-tree --no-commit-id --name-only -r <sha>`; for merge commits this prints nothing without `-m`, so a merge could bypass the single-file scope gate. (The final `git diff base..HEAD -- <protected>` check still catches protected paths, but not generic out-of-scope files.)
  - `_assert_not_test_path` is substring-based (`"test" in filename`, `"_test"`, `"test_"`), which will also reject innocuous names (e.g. `latest_val.smi`) — over-strict but safe.
  - The Track-A candidate path is hard-coded to `src/molwarp/candidate_tokenizer.py`, which is only created in commit 10; until then Track A cannot run.

#### Relevance to Research Paper
This is the methodological constitution of the project: it fixes the causal-isolation protocol, the composite distortion objective, the bijection invariant, and the iso-FLOPs requirement *before* any model code exists. The paper's claims about falsification-first evaluation and anti-reward-hacking should cite this commit, but also disclose that the invariant test suite it depends on was never landed.

---

### Commit #4: `5e55201` — Enforce minimal-code orchestrator delegation, regular GitHub pushes, and README progress board
- **Full Hash:** `5e55201963a5db3d0d6489e36da9d8657f374db5`
- **Date:** `2026-12-09 09:38:11`
- **Author:** `1ens0r`
- **Resolved Folder Path:** `/` (`.agents/skills/spawn-deepseek-swarm/SKILL.md`, `GEMINI.md`, `README.md`)
- **Impact Level:** `Refactor/Housekeeping`

#### Files Changed
- `Added:` —
- `Modified:` `.agents/skills/spawn-deepseek-swarm/SKILL.md` (+2), `GEMINI.md` (+12/−5), `README.md` (+29/−4)
- `Deleted / Renamed:` —

#### Deep Technical Review
- **Core Changes:** `README.md` is transformed from a placeholder into the project's living status board (Done / In Progress / To Do) and declares the package mission and the two public APIs (`molwarp.measure`, `MolWarpTokenizer`). `GEMINI.md` adds the "zero/minimal code policy" (all coding delegated), the regular-push rule, and a mandatory end-of-task README update. The swarm skill gains step 5 (update the progress board after each review wave).
- **Parameters / Dependencies / Interfaces:** None (documentation/process only).
- **Code Review Observations:** The progress board is prose maintained by an LLM orchestrator; it is not generated from `git`/CI state, which later produces inconsistencies (see #8, #13, #18, #24). The README claims `MolWarpTokenizer` as a deliverable, but only `candidate_tokenizer.py` exists later and is an RCM passthrough — naming in the paper should not imply a shipped `MolWarpTokenizer` class.

#### Relevance to Research Paper
Documents the intended development methodology (parallel workers + immutable evaluators). For the paper's "reproducibility" section, this is evidence of process design but not an implementation artifact.

---

### Commit #5: `9664993` — chore: migrate orchestration and autoresearch skills from herdr tui to herdr-core (hc)
- **Full Hash:** `9664993a309a984ee45649a4807c84e0f1ffcaad`
- **Date:** `2026-12-09 09:58:28`
- **Author:** `1ens0r`
- **Resolved Folder Path:** `/` (`.agents/skills/`, `GEMINI.md`, `autoresearch/program_track_{a,b}.md`)
- **Impact Level:** `Refactor/Housekeeping`

#### Files Changed
- `Added:` —
- `Modified:` `.agents/skills/run-autoresearch/SKILL.md` (+8/−10), `.agents/skills/spawn-deepseek-swarm/SKILL.md` (+36/−60), `GEMINI.md` (+6/−5), `autoresearch/program_track_a.md` (1/1), `autoresearch/program_track_b.md` (1/1)
- `Deleted / Renamed:` —

#### Deep Technical Review
- **Core Changes:** Replaces pane-based `herdr worktree create` / `herdr agent start` with plain `git worktree add ../molwarp-wt-<name> -b worker/<user>/<name> main` plus `hc run --bg --cwd <wt> opencode --prompt ...`. Adds `hc ls/get/wait/read/send/keys` monitoring, cleanup (`hc kill` + `hc rm` + `git worktree remove`), and an "Executive Autonomy (Zero Clarifying Questions)" clause.
- **Parameters / Dependencies / Interfaces:** `MAX_ITERS=12` (direct) / `20` (worker), branch naming `worker/${USER}/${NAME}`, cwd `../molwarp-wt-${NAME}`.
- **Code Review Observations:** Removes the `jq` dependency and the TUI coupling, which is good for headless reproducibility. New risk: the spawn snippet is a shell **function definition only** — no invocation is shown, so copy-paste use silently does nothing without the caller. The `hc` CLI is external and unpublished, so the workflow is not reproducible for third parties.

#### Relevance to Research Paper
No bearing on the science; relevant only if the paper describes the agentic orchestration stack. The external `hc` dependency should be omitted from any reproducibility claim.

---

### Commit #6: `5a5beea` — docs: add ground-truth literature review under docs/literature/
- **Full Hash:** `5a5beea368e3e8aff31934bcbc78eab62ac51bc9`
- **Date:** `2026-12-09 10:19:29`
- **Author:** `1ens0r`
- **Resolved Folder Path:** `docs/literature/` (new)
- **Impact Level:** `Feature/Method Change`

#### Files Changed
- `Added:` `docs/literature/spatial_distortion_ground_truth.md` (920 lines)
- `Modified:` —
- `Deleted / Renamed:` —

#### Deep Technical Review
- **Core Changes:** A single large Markdown review organised into 11 sections: executive synthesis and derived invariants; four taxonomy tables (1988–2026 string representations, tokenizers, 1D LMs/graph Transformers, benchmarks); linear-representation history and 3D serializations; tokenizer/fertility confound audit; graph-linearization and bandwidth theory (MinLA, cutwidth, RCM, spectral ordering, SMILES enumeration); a novelty-collision hunt with a differentiation matrix; molecular LM scaling and iso-FLOPs; mechanistic RoPE/ALiBi/NoPE and causal-mask evidence; benchmark/split metric hygiene (QM9 intensive vs extensive, PCQM4Mv2, MoleculeACE, PoseBusters); and a hostile-reviewer red-team plus reference registry.
- **Parameters / Dependencies / Interfaces:** None executable.
- **Code Review Observations:** This is the intellectual basis for the metric design and for the choice of controls. It is prose-only: no BibTeX, no DOIs in a machine-readable form, and the "verified 1988–December 2026" scope cannot be independently checked from the repository. Because the file is one 920-line table-heavy document, it is hard to diff and review; subsequent changes to it would be error-prone.

#### Relevance to Research Paper
Directly supplies the related-work taxonomy and the pre-registered expected-signal map. The paper must still re-verify every citation independently; the commit itself provides no citation metadata or validation script.

---

### Commit #7: `08c3400` — docs: write formal MATH_SPEC for 2D/3D distortion and bijection contracts
- **Full Hash:** `08c3400a4280cda24865e04d95810d77acdd11db`
- **Date:** `2026-12-09 10:25:18`
- **Author:** `1ens0r`
- **Resolved Folder Path:** `docs/MATH_SPEC.md`
- **Impact Level:** `Major Milestone`

#### Files Changed
- `Added:` —
- `Modified:` `docs/MATH_SPEC.md` (0 → 155 lines)
- `Deleted / Renamed:` —

#### Deep Technical Review
- **Core Changes:** Freezes the mathematical contract that all later code implements:
  - **Alignment (§2):** every heavy atom maps to exactly one emitting token; multi-atom subwords collapse to one position (`|p(u)−p(v)| = 0`); zero-atom syntax glyphs occupy real indices and therefore inflate distances; dual-space reporting in token-index and atom-index space; alignment algorithm = reconstruct SMILES from tokens → `MolFromSmiles` → deterministic `GetSubstructMatch(useChirality=True)` with chirality-off fallback.
  - **2D metrics (§3):** normalized mean edge span (`norm_edge_span`), normalized graph bandwidth, atom-space MinLA/bandwidth, ring-closure stretch, normalized cutwidth, and Spearman rank correlation between token span and graph hop distance.
  - **3D metric (§4):** Boltzmann average over up to `M=5` ETKDGv3 conformers (`randomSeed=42`), MMFF94s minimisation (UFF fallback), `k_BT = 0.592485 kcal/mol` at 298.15 K, log-sum-exp weights, contact set `{(u,v): d_G≥4, r̄<4.5 Å}`, inverse-distance weighted token-span distortion with a `d_G≥2` fallback.
  - **Objective (§5):** `val_metric = 0.45·D_span + 0.25·D_bw + 0.30·D_3D` and the exact 12-key return schema.
  - **Tokenizer contract (§6):** InChIKey **and** canonical isomeric SMILES round-trip, stereo/charge/isotope preservation, determinism, atom-order invariance, 0% `[UNK]` for fixed-vocab controls, and the HF-style interface.
  - **Splits & compute (§7):** canonical-SMILES/InChIKey dedup before Bemis–Murcko/Butina splitting, no `test` access during autoresearch, and `FLOPs = 6PN_tok + 12·L·d_model·Σ_b B_b S_b²`.
- **Parameters / Dependencies / Interfaces:** Fixes `W_SPAN=0.45`, `W_BW=0.25`, `W_3D=0.30`; `n_confs=5`, `seed=42`, `T=298.15 K`, 4.5 Å contact cutoff, `d_G≥4`.
- **Code Review Observations:**
  - The spec permits a caller-supplied `conformer_cache`, but the implementation in #9 explicitly discards it (`del conformer_cache`), so the documented interface and the code diverge from day one.
  - The 3D distortion is claimed to be in `[0,1]`; the fallback branch (`|C_3D|=0 and n≥3`) still normalises by `L−1`, so the bound holds, but the *meaning* changes silently on small/rigid molecules.
  - "Never silently dropping atoms" is stated, yet the implementation's SELFIES fallback distributes atoms uniformly when counts mismatch — a silent approximation that is not in the spec.
  - The formula `6PN` counts embedding parameters in `P` while a tied-embedding option exists later; the paper must state which `P` was used per arm.

#### Relevance to Research Paper
This is the single most citable method document: it defines the distortion functional, the alignment convention, and the bijection/iso-FLOPs contracts. Any equation in the paper should be checked against this file and against `src/molwarp/measure.py` (which differs in two places noted above).

---

### Commit #8: `c7aca11` — docs: update README project progress after Wave 1 completion
- **Full Hash:** `c7aca111430e2d245cd3647ac2210ef3700978ab`
- **Date:** `2026-12-09 10:50:37`
- **Author:** `1ens0r`
- **Resolved Folder Path:** `/`
- **Impact Level:** `Refactor/Housekeeping`

#### Files Changed
- `Added:` —
- `Modified:` `README.md` (+13/−8)
- `Deleted / Renamed:` —

#### Deep Technical Review
- **Core Changes:** Marks Wave 1 "audited & pushed, ready to merge" and lists four worker branches with commit hashes (`050cd69`, `2277796`, `731a1d3`, `ebca9f9`) and per-branch test counts (14/14, 49/49, 15/15, 8/8). Adds the literature/MATH_SPEC items to Done. "To Do" now includes merging Wave 1, locking `tests/invariants/`, running CPU baselines, and launching Track A/B.
- **Parameters / Dependencies / Interfaces:** None.
- **Code Review Observations:** The README declares branches "ready to merge" at 10:50:37, while the four merge commits land at 10:57:01 — i.e. the status board is written **before** the integration it claims is complete. The referenced worker hashes do not exist on `main` (correct, they are side-branch commits), so a reader auditing `main` cannot verify the test counts. `tests/invariants/` is still listed as pending, which becomes a permanent gap.

#### Relevance to Research Paper
Illustrates the project's process claims (parallel branch review with per-branch test counts). Because the branch commits are not on `main`, the paper should cite the merge hashes, not these worker hashes.

---

### Commit #9: `15d023c` — merge: w1-env-measure (pyproject + molwarp.measure)
- **Full Hash:** `15d023cfc6d503fd9dd34a116d9c9f51eb65713f`
- **Date:** `2026-12-09 10:57:01`
- **Author:** `1ens0r`
- **Resolved Folder Path:** `/` — adds `pyproject.toml`, `src/molwarp/`, `tests/`
- **Impact Level:** `Major Milestone`

#### Files Changed
- `Added:` `pyproject.toml` (49), `src/molwarp/__init__.py` (19), `src/molwarp/measure.py` (936), `tests/test_measure.py` (280)
- `Modified:` —
- `Deleted / Renamed:` —

#### Deep Technical Review
- **Core Changes:**
  - Build/package: Hatchling, `requires-python >=3.11`, wheel package `src/molwarp`, pytest `pythonpath=["src"]`, dependencies `rdkit`, `numpy`, `scipy`, `networkx`, `selfies`, `matplotlib`, `pandas`, `scikit-learn`, `xgboost`, `torch`, `pytest`.
  - `measure.py` implements the spec with three public functions: `align_atoms_to_tokens`, `compute_boltzmann_3d_distances`, `compute_distortion`.
  - Alignment: `_scan_smiles_atom_offsets` scans reconstructed SMILES (bracket atoms, `Cl`/`Br`, aromatic atoms, `*`, skips bonds/branches/ring digits/dots); `_build_token_spans` concatenates non-special tokens and records `(char_start, char_end, token_index)`; `_token_indices_from_char_offsets` maps via `bisect`; `_parse_reconstructed_smiles` falls back to the `selfies` decoder for non-SMILES grammars; `_match_parsed_to_input` tries `GetSubstructMatch(useChirality=True/False)`, then the inverse match, then a `CanonicalRankAtoms(breakTies=True)` isomorphism with `_verify_isomorphism` (element, charge, aromaticity, radicals, bond order).
  - Conformers: module-level `_CONFORMER_CACHE` keyed by `(canonical isomeric SMILES, n_confs, seed)`; `_generate_ensemble` embeds with ETKDGv3 (`numThreads=1`, random-coordinate fallback), minimises with MMFF94s and falls back to UFF, then Boltzmann-weights with log-sum-exp; `_reorder_cached` remaps cached distances onto a caller's atom order via canonical ranks; `_distances_from_existing` consumes pre-existing 3D conformers.
  - Metrics: edge span, bandwidth, cutwidth (prefix-cut crossing count), atom-space MinLA/bandwidth, ring-closure stretch, Spearman via SciPy with degenerate cases returning 0, and the 3D contact distortion with `d_G≥4` / `r̄<4.5 Å` and a `d_G≥2` fallback.
- **Parameters / Dependencies / Interfaces:** `KB_T_KCAL = 0.00198720425864083 * 298.15`; defaults `n_confs=5`, `seed=42`; every bounded metric is `_clip01`-clamped; `spearman_2d` clamped to `[−1,1]`; all 12 required keys always returned.
- **Code Review Observations:**
  - **API divergence:** `compute_distortion(..., conformer_cache=None)` immediately does `del conformer_cache`; callers (later `diagnose_failures.py`) pass a cache that is silently ignored. The module-level cache makes results stable but prevents per-run isolation.
  - **Failure masking:** any 3D exception is swallowed and `boltzmann_3d_distortion` becomes `0.0`. Since the objective *minimises* distortion, a broken conformer pipeline scores perfectly on 30% of the objective. This is a reward-hacking surface for Track A.
  - **Silent approximation:** `_selfies_token_indices` distributes atoms uniformly when the emitting-token count does not match the atom count, instead of failing. That violates the MATH_SPEC "never silently drop atoms" principle.
  - **Chirality fallback:** `_match_parsed_to_input` accepts a chirality-free match; for stereo-rich molecules with symmetric graphs this can map a `@` atom onto its mirror partner, distorting atom positions without warning.
  - **Cache correctness:** `_reorder_cached` returns `None` on `KeyError`, and `compute_boltzmann_3d_distances` then recomputes directly; behaviour is correct but silently loses the cache benefit.
  - `_clip01` maps non-finite to `0.0`, which again converts errors into best-possible scores.
  - Test suite (14 tests) covers required keys/bounds, single-atom zeros, exact propane/ethane values, multi-atom subwords, zero-atom syntax tokens, ring closure/cutwidth, macrocycle 3D contacts, disconnected molecules, determinism, cache invariance, and atom-order invariance. It does **not** test the error paths above.
- **Research Paper Relevance:** This is the operational definition of the paper's dependent variable. The paper must report normalisation conventions (`L−1`), the 4.5 Å/`d_G≥4` contact rule, the conformer protocol, and the fact that non-finite values are clamped to zero; otherwise distortion numbers are not interpretable or comparable.

---

### Commit #10: `40c9338` — merge: w2-tokenizers (OpenSMILES + fixed-vocab & external baselines)
- **Full Hash:** `40c9338fa8cf77cfeeabebf42a5be0aca24deb61`
- **Date:** `2026-12-09 10:57:01`
- **Author:** `1ens0r`
- **Resolved Folder Path:** `src/molwarp/` (`opensmiles.py`, `baselines.py`, `candidate_tokenizer.py`), `tests/`
- **Impact Level:** `Major Milestone`

#### Files Changed
- `Added:` `src/molwarp/baselines.py` (396), `src/molwarp/candidate_tokenizer.py` (17), `src/molwarp/opensmiles.py` (409), `tests/test_tokenizers.py` (284)
- `Modified:` —
- `Deleted / Renamed:` —

#### Deep Technical Review
- **Core Changes:**
  - **Vocabulary (`opensmiles.py`):** exactly 165 base glyphs (118 elements, aromatic `b c n o p s`, `se as te`, syntax glyphs `* [ ] - = # $ : / \ ( ) . % @ @@ +` and digits 0–9, plus `@TH1…@TB4` stereo tokens), with `assert len(BASE_GLYPHS)==165` and a unique-set assertion. `_lex_glyphs` decomposes bracket atoms (`[C@@H]` → `[`, `C`, `@@`, `H`, `]`) so the fixed vocabulary is open and 0% `[UNK]`. `decode` is `"".join`, making round-trip exact for RDKit-produced SMILES.
  - **Ordering families:** `rcm_order` (SciPy `reverse_cuthill_mckee`, symmetric), `spectral_order` (per-connected-component Fiedler vector of the combinatorial Laplacian with deterministic sign fixing), `bfs_order` (peripheral root = max degree, tie by index), `adversarial_order` (BFS order with extremes interleaved), `random_order` (seed = `sha256(canonical SMILES) ^ (seed<<16) ^ fold·0x9E3779B1`). All are realised as `canonical_mol → RenumberAtoms(order) → MolToSmiles(canonical=False, isomericSmiles=True)`, which is the spec-approved safe construction.
  - **Baselines (`baselines.py`):** six fixed-vocab controls (`CanonicalSmilesTokenizer`, `RcmSmilesTokenizer`, `SpectralSmilesTokenizer`, `BfsSmilesTokenizer`, `RandomizedSmilesTokenizer`, `AdversarialSmilesTokenizer`) sharing one glyph vocabulary; six "external" baselines: `SmirkGpeTokenizer`, `SpeTokenizer`, `ApeTokenizer` (all three are glyph-initialised BPE trained on a hard-coded 31-molecule corpus, `vocab_limit=2048`, with `[UNK]` tracking only for SPE/APE), `AtomInSmilesTokenizer` (whole bracket atoms kept), `SelfiesTokenizer` (SELFIES codec with a `<smiles>` fallback marker), `SafeTokenizer` (dot-split, otherwise glyph tokens).
  - `get_tokenizer(name)` resolves case/space/hyphen variants and falls back to class-name comparison.
  - `CandidateTokenizer(RcmSmilesTokenizer)` is a pure passthrough — the Track-A starting point.
- **Parameters / Dependencies / Interfaces:** 165 base glyphs; BPE vocab 2048; Butina/ECFP4 parameters are not here; `encode(mol_or_smiles)->list[str]`, `decode(tokens)->str`, `tokenize`, `convert_tokens_to_ids`, `convert_ids_to_tokens`, `vocab_size`, plus `unk_rate` / `last_unk_rate` instrumentation.
- **Code Review Observations:**
  - **Baseline fidelity is the biggest issue for the paper.** `SPE`, `APE` and `Smirk-GPE` are *not* the published algorithms: they are a shared glyph-BPE reimplementation trained on 31 hand-picked molecules (the corpus is a tuple `_DEFAULT_BPE_CORPUS` inside the module). `SafeTokenizer` is not SAFE (no fragment vocabulary/attachment-point grammar); it is dot-splitting plus glyph lexing, which is why its metrics are byte-identical to canonical SMILES in commit #13. `SelfiesTokenizer` is a genuine SELFIES codec, but the `<smiles>` fallback silently changes the representation for molecules SELFIES cannot round-trip.
  - The 0% `[UNK]` guarantee is achieved by an **open** vocabulary (`_add_token` on demand), so vocabulary size differs per corpus and is not controlled across arms; for the fixed-vocab controls the *base* size is 165 but the effective size grows with data. The paper must report effective vocab per run.
  - `_BPETokenizer._train_bpe` iterates `max(limit*4, 64)` merges, which is sufficient but ad-hoc; merges are stored as a rank dict, and `_apply_bpe` always applies the globally lowest-rank pair first — a correct greedy BPE, but not the HuggingFace `tokenizers` implementation, so cross-paper BPE comparisons are invalid.
  - `RandomizedSmilesTokenizer.encode(..., fold=...)` overrides `encode` and bypasses `_finalize_tokens`? It does call `self._finalize_tokens(...)`, but it skips the base-class `_ordered_smiles` path, so the two code paths could drift.
  - The `SelfiesTokenizer` alignment in `measure.py` depends on `selfies.decoder`; tokens include `[Branch1]`-style controls, which are counted as zero-atom tokens (consistent with the spec) but are not filtered by `_SPECIAL_TOKENS`.
- **Research Paper Relevance:** Defines the causal-isolation arms and the tokenizer taxonomy. Any claim of "outperforming SPE/SAFE/APE/Smirk" must be softened to "outperforming our reimplementations", or the official packages must be swapped in before publication.

---

### Commit #11: `1bef184` — merge: w3-models-train (Transformer + XGBoost + iso-FLOPs + GPU suite)
- **Full Hash:** `1bef184c125321b51f5daf5d880f204bd087480c`
- **Date:** `2026-12-09 10:57:01`
- **Author:** `1ens0r`
- **Resolved Folder Path:** `src/molwarp/models/`, `src/molwarp/flops.py`, `experiments/`, `autoresearch/`, `tests/`
- **Impact Level:** `Major Milestone`

#### Files Changed
- `Added:` `autoresearch/train_candidate.py` (236), `experiments/run_gpu_suite.sh` (97), `experiments/train_baselines.py` (890), `src/molwarp/flops.py` (286), `src/molwarp/models/__init__.py` (43), `src/molwarp/models/classical.py` (272), `src/molwarp/models/transformer.py` (515), `tests/test_models.py` (224)
- `Modified:` —
- `Deleted / Renamed:` —

#### Deep Technical Review
- **Core Changes:**
  - **`MolWarpTransformer`:** pre-norm blocks with `qkv`/`proj` linear layers, GELU FFN, learned embedding (no absolute PE); `RoPE` (`RotaryEmbedding` on Q/K with cached cos/sin), `ALiBi` (geometric slopes `2^(-8/n_heads)^(i+1)`, additive `-slope·|i−j|` bias), `NoPE`; causal mask via `triu(1)`; optional key-padding mask; attention probe hooks (`enable_attention_probe`, `register_attention_probe_hook`); `lm_head` for LM tasks or a 6-target MLP regression head; `freeze_encoder` freezes embedding+blocks+final norm. Presets: `tiny` (64/2/4/256), `10m` (320/8/8/1280), `30m` (512/10/8/2048), max length 512.
  - **Loss/probes:** `cross_entropy_bits`, `bits_per_heavy_atom` (vocabulary-independent `val_bp_atom`), `attention_distance_correlation` (per-head Pearson between attention and graph/token distance).
  - **`flops.py`:** `FLOPsAccountant` accumulates exact tokens, `Σ B·S²`, sequence-length distribution (`mean`/`p95`/`max`), linear and attention FLOPs, and peak VRAM; aliases for discoverability. Formula `6PN + 12·L·d_model·ΣBS²`.
  - **`classical.py`:** ECFP4-equivalent 2048-bit Morgan fingerprint (radius 2) concatenated with the full RDKit 2D descriptor block; `MultiOutputRegressor(XGBRegressor(...))`, 400 trees, depth 6, lr 0.1, subsample/colsample 0.9, `tree_method="hist"`.
  - **`train_baselines.py`:** `TokenCodec` normalises any molwarp tokenizer to ids with specials `<pad> <bos> <eos> <mask> <unk>`; data loading from smi/csv/tsv/jsonl; Murcko scaffold split; causal-LM and MLM training loops; QM9 regression with train-only z-scoring; `--iso-flops` budget checked **after** each step (soft stop); `--budget-sec` wall clock; per-run JSON metrics.
  - **`train_candidate.py`:** Track-B CLI (`--train-split`, `--val-split`, `--budget-sec`, `--metrics-out`, `--baseline`) with env-var overrides for preset/PE/arch/batch/lr/seq len/dropout/freeze/tokenizer/seed; dedupes by canonical SMILES; delegates training to `train_baselines`.
  - **`run_gpu_suite.sh`:** loops tokenizers × PE × arch for `causal_lm` and `qm9_intensive`, then XGBoost, then plots.
- **Parameters / Dependencies / Interfaces:** tiny preset is the LLM default (`train_candidate`), `10m` for the GPU suite; AdamW lr 3e-4, weight decay 0.01, grad clip 1.0, dropout 0.1, batch 32, seq 256 (initial); MLM masks 15% with 80/10/10 replacement.
- **Code Review Observations:**
  - The iso-FLOPs stop is **post-hoc** (`if accountant.total_flops >= iso_flops: break`), so every arm overshoots by up to one step; fixed in `c43d16a`.
  - `train_language_model` increments `step` **once per batch** even if gradient accumulation were later introduced; the later GPU pack adds `accum`, and this commit's loop cannot express effective batch > micro-batch.
  - `_mask_mlm` skips ids `0,1,2`, assuming those are pad/bos/eos; this is true for the `TokenCodec` special ordering but is a hard-coded coupling.
  - `TokenCodec` falls back to a local `GlyphTokenizer` whenever `molwarp.baselines` import/instantiation fails; runs still complete and only set `tokenizer_is_fallback` in the JSON. Silent degradation is possible if the package is broken.
  - `train_qm9_regression` averages raw MAE over six targets with wildly different scales (`alpha` ≈ tens, `gap` ≈ 0.5), so `val_metric` is dominated by `alpha`. This is a methodological problem for the regression ablation.
  - The attention probe stores per-layer `[B,H,S,S]` tensors for every forward pass when enabled; memory scales with layers and is only used by the later mechanistic probe.
- **Research Paper Relevance:** Provides the entire model/ablation infrastructure (architecture, PE, masking, FLOPs, classical floor). The paper's ablation table is generated by these files; the raw-MAE target averaging and soft FLOPs cap are limitations that must be corrected or disclosed.

---

### Commit #12: `b0e6f9e` — merge: w4-splits-eval-plots (splits + CPU runner + figures)
- **Full Hash:** `b0e6f9e53369d3c8de8d48d48e51280c0983bede`
- **Date:** `2026-12-09 10:57:01`
- **Author:** `1ens0r`
- **Resolved Folder Path:** `experiments/`, `tests/`
- **Impact Level:** `Feature/Method Change`

#### Files Changed
- `Added:` `experiments/README_GPU_RUN.md` (122), `experiments/plot_results.py` (465), `experiments/prepare_splits.py` (916), `experiments/run_cpu_distortion_baselines.py` (476), `tests/test_splits_and_plots.py` (359)
- `Modified:` —
- `Deleted / Renamed:` —

#### Deep Technical Review
- **Core Changes:**
  - **Split generation (`prepare_splits.py`):** built-in curated corpus plus deterministic generated macrocycles; standardise to canonical isomeric SMILES; dedupe by canonical SMILES **and** InChIKey; annotate `scaffold` (Bemis–Murcko), ring stats, `is_macrocycle` (≥12-membered ring), `is_bridged_spiro`; assign **whole groups** (scaffold or Butina cluster) to validation with a two-phase greedy allocator: Phase A guarantees proportional coverage of macrocycle / bridged-spiro / stereo strata, Phase B fills to `val_fraction=0.2` with the largest remaining groups; emits `.smi`/`.jsonl` + `split_manifest.json` with an overlap audit for canonical SMILES, InChIKey, scaffold and group.
  - **CPU runner (`run_cpu_distortion_baselines.py`):** dynamically discovers tokenizer classes from `molwarp.baselines`, encodes/decodes each molecule, checks InChIKey and canonical SMILES round-trip, measures latency, aggregates all 12 distortion metrics, and writes CSV/JSON/per-molecule CSV with a composite `val_metric`.
  - **Figures (`plot_results.py`):** `fig1` distortion per tokenizer, `fig2` iso-FLOPs causal isolation, `fig3` PE×mask attention-distance heatmap, `fig4` ring-closure stretch vs ring size; each figure is skipped cleanly when its input artifact is absent.
- **Parameters / Dependencies / Interfaces:** `val_fraction=0.2`; Butina ECFP4 radius 2, 2048 bits, cutoff 0.4; macrocycle threshold 12; composite weights duplicated as `W_SPAN/W_BW/W_3D = 0.45/0.25/0.30`.
- **Code Review Observations:**
  - **Tokenizer discovery bug:** the discovery helper inspects every class-like attribute of `molwarp.baselines`; in commit #13's committed results a row named `BaseMolWarpTokenizer` appears, i.e. the abstract base class was instantiated and scored. This produces a spurious extra arm (harmless numerically, but sloppy).
  - Weights are hard-coded in the runner *and* in `eval_track_a.py` *and* documented in MATH_SPEC — three sources of truth.
  - `prepare_splits` sorts records before grouping, which makes splits deterministic but ties the split to corpus composition: adding molecules reshuffles which scaffolds land in validation. The manifest has no content hash of the corpus, so "frozen" is only true if nobody regenerates.
  - `_greedy_group_assignment` can overshoot the validation target (Phase A budget cap `max(val_target*2, …)`); acceptable for a small curated corpus, not for QM9 scale.
  - `prepare_splits.py` refuses filenames containing `test` — good, but it also has a `_generated_macrocycles` path, so some training data is synthetic, which later requires the `data_is_synthetic` provenance flag.
- **Research Paper Relevance:** Establishes the leakage-free evaluation protocol (scaffold-group splits with macrocycle/stereo coverage). The paper's "zero overlap" claim is supported by `split_manifest.json` overlap counters, but only for the 270-molecule curated corpus, not for QM9/ZINC.

---

### Commit #13: `e0fc4d6` — results: add frozen Bemis-Murcko splits, CPU distortion baselines, initial figures, and README update
- **Full Hash:** `e0fc4d6d75da992a24dc496aae777a1d7f614dfd`
- **Date:** `2026-12-09 11:00:26`
- **Author:** `1ens0r`
- **Resolved Folder Path:** `autoresearch/splits/`, `experiments/results/`, `experiments/figures/`
- **Impact Level:** `Feature/Method Change`

#### Files Changed
- `Added:` `autoresearch/splits/split_manifest.json` (47), `track_a_val.smi` (67 lines), `track_b_train.jsonl` (204), `track_b_val.jsonl` (66); `experiments/figures/fig1_distortion_vs_tokenizer.png`, `fig4_macrocycle_ring_span.png`; `experiments/results/cpu_distortion_baselines.csv` (14 rows), `.json` (326), `_per_molecule.csv` (859)
- `Modified:` `README.md` (+9/−11)
- `Deleted / Renamed:` —

#### Deep Technical Review
- **Core Changes:** Commits the first frozen artifacts and the first empirical result table.
  - Manifest: `total_input=284`, `valid_unique=270`, `duplicate=14`, `train=204`, `val=66`, `val_fraction=0.2`, `method="scaffold"`, `macrocycle_total=33` (25 train / 8 val), `bridged_spiro=38` (29/9), `stereo=58` (38/20), overlap `{canonical_smiles:0, inchikey:0, scaffold:0, group:0}`.
  - CPU table (66 molecules, all 13 arms at `bijection_rate=1.0`, `unk_rate=0.0`): best `SelfiesTokenizer 0.38625`, then `AtomInSmiles 0.39799`, `Safe/Canonical/BaseMolWarp 0.40305`, `Adversarial 0.40392`, `SPE/Smirk/APE 0.42109`, `BFS 0.42140`, `Randomized 0.43707`, `Spectral 0.43752`, `RCM 0.43821`.
- **Parameters / Dependencies / Interfaces:** Frozen split files are the only data source for Track A/B; `track_a_val.smi` has 66 molecules (plus a header/comment line).
- **Code Review Observations:**
  - **The proposed low-distortion orderings do not lower the proposed distortion metric.** Canonical DFS is *lower* distortion than RCM/Spectral/BFS, the opposite of the design intent. This is either (a) an artefact of how `RenumberAtoms` + `MolToSmiles(canonical=False)` realises traversal order, or (b) a genuine property of SMILES ring-closure syntax dominating the metric. Either way it is the single most important caveat for the paper's method claim.
  - `boltzmann_3d_distortion` is identical for `Canonical`, `Safe` and `BaseMolWarp` because their token sequences are byte-identical (Safe = glyph tokens; Base = canonical glyphs), confirming the SAFE baseline is not a distinct representation.
  - `BaseMolWarpTokenizer` in the results table is the abstract base class discovered by the runner (see #12).
  - The corpus is a curated 270-molecule set, not QM9: "frozen Bemis–Murcko splits" in the commit message overstates the scale.
  - Latency is reported per tokenizer: 0.048 ms/mol (AtomInSmiles) up to 0.547 ms/mol (SELFIES); among the fixed-vocab SMILES arms the range is 0.048–0.370 (Spectral 0.3695, RCM 0.3594). The `<2.0 ms/mol` ceiling is not binding yet.
- **Research Paper Relevance:** This commit contains the first quantitative answer to the paper's core question, and the answer is *negative for the reordering family*: canonical SMILES already has the lowest measured distortion among SMILES-based layouts. Fig. 1 and this CSV are directly usable as evidence, provided the narrative distinguishes "distortion predicts error" from "RCM reduces distortion".

---

### Commit #14: `0a70479` — docs: add folder-level READMEs for LLM/human navigation and uv.lock for reproducible GPU sync
- **Full Hash:** `0a704797e1bf1d70a25a50129ca459636df5322d`
- **Date:** `2026-12-09 11:02:13`
- **Author:** `1ens0r`
- **Resolved Folder Path:** `/` (root README + one README per folder)
- **Impact Level:** `Refactor/Housekeeping`

#### Files Changed
- `Added:` `autoresearch/README.md` (17), `docs/README.md` (10), `experiments/README.md` (31), `experiments/figures/README.md` (14), `experiments/results/README.md` (14), `src/README.md` (18), `tests/README.md` (13), `uv.lock` (1808)
- `Modified:` `README.md` (+33/−1)
- `Deleted / Renamed:` —

#### Deep Technical Review
- **Core Changes:** Adds a repository map (tree with one-line descriptions), a quickstart (`uv sync`, `uv run pytest -q tests/`, `bash experiments/run_gpu_suite.sh`), and per-directory contracts. Locks the environment with `uv.lock`.
- **Parameters / Dependencies / Interfaces:** `uv.lock` pins the default (CPU) PyTorch wheel; the later GPU README explicitly instructs users to install the CUDA wheel *after* `uv sync` and to run with `uv run --no-sync`, because a plain `uv run` would re-sync and replace the CUDA build.
- **Code Review Observations:** The locked environment and the GPU instructions are in tension: the lock file cannot express the cu124 wheel, so "reproducible GPU sync" in the commit title is only half true. `README.md` claims "86 passing" tests at this point. The folder READMEs are genuinely useful for navigation and are among the better artifacts in the repo.

#### Relevance to Research Paper
Supports the reproducibility appendix (pinned lock, per-folder run commands) but exposes a GPU/CUDA pinning gap that the paper's compute description should acknowledge.

---

### Commit #15: `b293702` — merge: w5-gpu-suite-fix (RTX 4050 6GB iso-FLOPs suite + Windows ps1 + frozen split wiring)
- **Full Hash:** `b2937020d6f460a3145aa33ca53f23be18fb2c4a`
- **Date:** `2026-12-09 11:45:46`
- **Author:** `1ens0r`
- **Resolved Folder Path:** `experiments/`, `tests/`
- **Impact Level:** `Optimization`

#### Files Changed
- `Added:` `experiments/run_gpu_suite.ps1` (180)
- `Modified:` `experiments/README_GPU_RUN.md` (+125/−55), `experiments/run_gpu_suite.sh` (+98/−45), `experiments/train_baselines.py` (+87/−29), `tests/test_models.py` (+61)
- `Deleted / Renamed:` —

#### Deep Technical Review
- **Core Changes:**
  - Retunes the suite for a **6 GB RTX 4050 laptop**: preset `10m`, `BATCH_SIZE=16`, `MAX_SEQ_LEN=192`, `ISO_FLOPS=5e12`, `BUDGET_SEC=180`, CUDA 12.4 wheel instructions, `torch.cuda.is_available()` verification.
  - Wires the **frozen splits directly** (`--data-path autoresearch/splits/track_b_train.jsonl`, `--val-path .../track_b_val.jsonl`), eliminating random re-splitting in the GPU path.
  - Phase 1 runs six fixed-vocab tokenizers + `smirk_gpe`, `selfies`, `atom_in_smiles` for both `causal_lm` and `qm9_intensive`; Phase 2 runs `rope/alibi/nope × causal/mlm` on `canonical` and `rcm`; adds XGBoost and a `--freeze-encoder` random-encoder control.
  - Adds a mirrored PowerShell driver (same env-var interface), with `uv run --no-sync python` to preserve the manual CUDA wheel.
  - `train_baselines.py` gains `--data-path/--val-path/--data-dir/--dataset-name`, parquet support, QM9 target parsing, and a `data_is_synthetic` provenance flag.
- **Parameters / Dependencies / Interfaces:** New env vars `DATA_PATH`, `VAL_PATH`, `ISO_FLOPS`, `BATCH_SIZE`, `MAX_SEQ_LEN`, `TOKENIZERS`, `POS_ENCODINGS`, `ARCHS`, `CONTROL_*`; run name `<task>__<tokenizer>__<pe>__<arch>__<preset>`.
- **Code Review Observations:**
  - Correctly removes the biggest confound (random splits) from GPU runs and documents leakage-free loading.
  - The iso-FLOPs stop is still post-hoc; `train_baselines` only checks after the step (`>=`), so the suite's "matched compute" claim is approximate until #17.
  - `run_gpu_suite.ps1` uses `& $PythonExe @PythonLeadArgs @allArgs 2>&1 | Out-File`, which can mask the native exit code unless `$LASTEXITCODE` is checked immediately (it is checked next line — acceptable but fragile).
  - `MAX_SEQ_LEN=192` with preset `max_seq_len=512` means RoPE is evaluated well inside its trained range; the paper must report the effective length distribution, not just the cap.
- **Relevance to Research Paper:** Defines the exact compute/hardware protocol used for the first full ablation. All "iso-FLOPs" claims in the paper should reference the later hard-cap commit (#17), not this one.

---

### Commit #16: `8890006` — docs: lock 5-stage scientific roadmap (real datasets -> failure diagnosis -> metric autoresearch -> tokenizer autoresearch -> 124M OSS)
- **Full Hash:** `8890006af08eb0921f15da48428fb67a7a0f8ba5`
- **Date:** `2026-12-09 11:56:42`
- **Author:** `1ens0r`
- **Resolved Folder Path:** `/`
- **Impact Level:** `Refactor/Housekeeping`

#### Files Changed
- `Added:` —
- `Modified:` `README.md` (+12/−3)
- `Deleted / Renamed:` —

#### Deep Technical Review
- **Core Changes:** Adds a five-stage roadmap: (1) standard real datasets with zero-leakage splits; (2) baseline failure-mode diagnosis at strict iso-FLOPs; (3) metric autoresearch to derive a principled functional 𝒲 replacing the heuristic weights; (4) tokenizer autoresearch minimising 𝒲; (5) causal scaling and open-sourcing `MolWarp-124M`. Updates To Do accordingly.
- **Parameters / Dependencies / Interfaces:** None.
- **Code Review Observations:** This is an explicit admission that the 0.45/0.25/0.30 composite is heuristic and is intended to be replaced (Stage 3). The final commits never replace it; the repo ends before Stage 3. The roadmap is therefore a plan, not a result, and the paper must not describe 𝒲 as discovered.

#### Relevance to Research Paper
Provides the project's own framing of contribution order (datasets → diagnosis → metric → tokenizer → scale). It is useful for a "future work" section and shows that the heuristic objective was known to be provisional.

---

### Commit #17: `c43d16a` — Merge pull request #2 from visshalb2007/fix/iso-flops-cap-and-gpu-suite
- **Full Hash:** `c43d16aabc7f1662c777406e62b49fd5f9626b0a`
- **Date:** `2026-12-09 14:22:07`
- **Author:** `Raghavapriyan Saravanapriyan`
- **Resolved Folder Path:** `experiments/`, `tests/`, `.gitignore`, `experiments/results/`, `experiments/figures/`
- **Impact Level:** `Major Milestone`

#### Files Changed
- `Added:` `experiments/aggregate_results.py` (160), `experiments/mechanistic_probe.py` (354); 20 `causal_lm__*` JSON metrics, 9 `qm9_intensive__*` JSON metrics, 1 `classical_xgb.json`, `suite_summary.csv`, `causal_isolation.csv`, `pe_mask_ablation.csv`, `mechanistic_pe_mask.{json,csv}`, `mechanistic_probe_runs.csv`; figures `fig2`, `fig3`; `tests` additions (+203)
- `Modified:` `.gitignore` (+5), `experiments/README.md`, `experiments/README_GPU_RUN.md`, `experiments/plot_results.py` (+9/−4), `experiments/run_gpu_suite.{ps1,sh}` (+79/−8, +60/−3), `experiments/train_baselines.py` (+71/−5)
- `Deleted / Renamed:` Regenerated `fig1`/`fig4` binaries

#### Deep Technical Review
- **Core Changes:**
  - **Hard iso-FLOPs cap:** new `_batch_flops(accountant, B, S, mask)` constructs a probe accountant and computes exactly what `record_step` would add (respecting the attention mask). Both LM and QM9 loops now *refuse to start* a step whose addition would exceed `--iso-flops`, set `stop_reason="iso_flops"`, and report `max_steps|wall_clock` otherwise. This is the fix that makes "matched compute" true.
  - **Aggregation (`aggregate_results.py`):** folds per-arm JSONs into `suite_summary.csv` (all runs), `causal_isolation.csv` (only `causal_lm`/`causal`/`rope`, non-frozen), and `pe_mask_ablation.csv` (all non-frozen `causal_lm`). Without this, Fig. 2 was silently skipped.
  - **Mechanistic probe (`mechanistic_probe.py`):** retrains each PE×mask arm at the same budget, enables attention probes, maps token positions to heavy-atom graph distances via `align_atoms_to_tokens` + `Chem.GetDistanceMatrix`, bins distances into `d=1,2,3,4,≥5`, excludes self-attention and unmapped (syntax) tokens, row-normalises attention mass, then averages over molecules/layers/heads. Outputs the `mechanistic_pe_mask.{json,csv}` heatmap and a provenance CSV.
  - Suite drivers now set `FIGURES_DIR`, validate `PYTHON` is executable (warn + fall back to `uv run --no-sync python`), run the probe (`RUN_MECHANISTIC_PROBE=1`), aggregate, then plot.
- **Parameters / Dependencies / Interfaces:** `ISO_FLOPS=5e12`, `PRESET=10m`, `BATCH_SIZE=16`, `MAX_SEQ_LEN=192`, `BUDGET_SEC=180`; probe bins `(1,2,3,4,5)`; `total_flops` now always ≤ budget.
- **Code Review Observations:**
  - The hard cap is correct and is the strongest engineering contribution in the repo. `_batch_flops` creates a fresh `FLOPsAccountant` per step — O(1) memory but some allocation churn; irrelevant at this scale.
  - The cap still allows one *partial* first step only if `num_steps > 0` is required; the first batch is always taken even if it alone exceeds the budget. For 5e12 budgets this never triggers.
  - `mechanistic_probe.probe_arm` averages **all layers and heads** into one attention map, which destroys the layer/head structure the paper's "mechanistic" claim would need. The output is a single PE×mask → distance-bin heatmap, not a per-head analysis.
  - `attention_mass_by_distance` renormalises per row over valid atom targets, so rows with only far targets contribute equally to rows with many near targets — a defensible but undocumented choice.
  - `train_baselines._evaluate_lm` now returns per-molecule rows for the prediction parquet, but the MLM/causal `val_bp_atom` are still reported side by side even though MLM loss is computed only over 15% masked positions (different denominators) — cross-arch comparisons remain invalid.
  - Committed suite shows `canonical` MLM `val_metric=0.654` vs causal `3.505`; this is a task-difficulty artefact, not evidence that MLM is 5× better.
  - `aggregate_results._load_runs` silently skips JSONs lacking `config.task`; if a metrics file is malformed it disappears from the summary without an error.
- **Research Paper Relevance:** Produces the first publishable ablation (30 runs: 29 neural arms + 1 XGBoost, matched `~5e12` FLOPs) and the mechanistic Fig. 3. The reported ordering — `canonical 3.505 < adversarial 3.650 < bfs 3.664 < randomized 3.922 < spectral 3.973 < rcm 4.063`, `smirk_gpe 4.238`, frozen encoder 5.322 — is the empirical core of the paper's causal-isolation story, and it simultaneously shows that the "low-distortion" reorderings are *worse* in both distortion and downstream BPB.

---

### Commit #18: `0a40edd` — docs: update README progress after merging PR #2 (31-arm CUDA iso-FLOPs suite)
- **Full Hash:** `0a40edd8edf13f20fa18490f52ef0974bda30d75`
- **Date:** `2026-12-09 14:22:42`
- **Author:** `1ens0r`
- **Resolved Folder Path:** `/`
- **Impact Level:** `Refactor/Housekeeping`

#### Files Changed
- `Added:` —
- `Modified:` `README.md` (+6/−6)
- `Deleted / Renamed:` —

#### Deep Technical Review
- **Core Changes:** Rewrites the Done block to "Wave 1 + PR #2 … (105/105 `pytest` Passing)", lists the 30-run `~5.0e12` FLOPs sweep, `suite_summary.csv` / `causal_isolation.csv` / `pe_mask_ablation.csv` / `mechanistic_pe_mask.csv`, the mechanistic probe, all four figures, and the causal-isolation rank ordering. In Progress moves to Stage 1–3.
- **Parameters / Dependencies / Interfaces:** None.
- **Code Review Observations:** The committed `suite_summary.csv` has **30 data rows** — 20 `causal_lm`, 9 `qm9_intensive`, and 1 `classical_xgb` — not 31 rows with 4 XGBoost runs. Calling it a "31-arm iso-FLOPs sweep" conflates neural and XGBoost runs (XGBoost has `total_flops=0`) and miscounts the QM9 arms. Test count 105/105 is plausible but unverifiable from `main` alone (no CI log committed).

#### Relevance to Research Paper
Freezes the paper-facing summary of the first ablation. The arm-count wording and the XGBoost/FLOPs conflation should be corrected in the manuscript.

---

### Commit #19: `68fe520` — build: add pyarrow dependency for Stage 1-2 parquet datasets and prediction schemas
- **Full Hash:** `68fe5204e710e9da0529412da10d8c25e0b74f79`
- **Date:** `2026-12-09 14:48:21`
- **Author:** `1ens0r`
- **Resolved Folder Path:** `/` (`pyproject.toml`, `uv.lock`)
- **Impact Level:** `Refactor/Housekeeping`

#### Files Changed
- `Added:` —
- `Modified:` `pyproject.toml` (+1), `uv.lock` (+59)
- `Deleted / Renamed:` —

#### Deep Technical Review
- **Core Changes:** Adds `pyarrow` to runtime dependencies, enabling the parquet train/val splits and the 20-column prediction artifacts introduced in the next two commits.
- **Parameters / Dependencies / Interfaces:** `pyarrow` (unpinned in `pyproject.toml`, resolved in `uv.lock`).
- **Code Review Observations:** Correctly lands *before* the code that needs it (#20/#21), preserving `git bisect`-ability. `pandas` was already present, so parquet I/O would otherwise fail only at runtime.

#### Relevance to Research Paper
Minor but necessary for the reproducibility chain: every Stage-1/2 artifact is parquet, so this pins the I/O backend version.

---

### Commit #20: `190d292` — merge: w-datasets (Stage 1 QM9/C7H10O2/ZINC250k/macrocycles downloader & zero-leakage splits)
- **Full Hash:** `190d292a12efe61271303139916555eeaf90a163`
- **Date:** `2026-12-09 15:14:49`
- **Author:** `1ens0r`
- **Resolved Folder Path:** `experiments/`, `tests/`, `.gitignore` (new `data/` tree is generated, not committed)
- **Impact Level:** `Major Milestone`

#### Files Changed
- `Added:` `experiments/download_datasets.py` (1929), `tests/test_download_datasets.py` (399)
- `Modified:` `.gitignore` (+3)
- `Deleted / Renamed:` —

#### Deep Technical Review
- **Core Changes:**
  - **Sources:** QM9 `gdb9.tar.gz` (DeepChem mirror), the 3,054 "uncharacterized" exclusion list, ZINC250k CSV (aspuru-guzik chemical_vae), and a bundled offline organic-molecule corpus for deterministic/offline builds.
  - **Standardisation:** canonical isomeric SMILES; dedup by canonical SMILES, full InChIKey **and** the 14-character InChIKey connectivity block; structural tags (`num_rings`, `max_ring_size`, `is_macrocycle` at ≥12, `is_bridged_or_spiro`); canonical-DFS bond-span statistic used to select the top distortion decile.
  - **3D:** QM9 DFT heavy-atom coordinates are canonicalised with `canonicalize_mol_with_coords` and verified 1-to-1 against RDKit canonical atom order (`_verify_alignment`, atomic numbers and counts); optional ETKDGv3 + MMFF94s conformer ensembles (`--generate-conformers`, 10 conformers, `randomSeed=42`), written to deterministic `.npz` (`_write_npz_deterministic`).
  - **Splitting:** whole-group Bemis–Murcko scaffold splits; acyclic molecules fall back to per-molecule groups; the C7H10O2 family (all constitutional isomers share a scaffold) falls back to Murcko *generic* scaffolds / Butina clusters (ECFP4 r2 2048 cutoff 0.4); `assert_zero_leakage` checks canonical SMILES, InChIKey, connectivity block, scaffold and group; held-out test rows go only to `data/locked_test/` with SHA256 digests recorded in `manifest.json`.
  - **Outputs:** `data/processed/{qm9,qm9_c7h10o2,zinc250k,macrocycles}/{train,val,all}.parquet` plus `qm9/{train_standard,val_standard}.parquet` (stratified random split for standard-comparison baselines), macrocycle subsets derived from parent splits, and optional autorresearch split materialisation (`--overwrite-autoresearch-splits` protects the frozen directory by default).
  - **Modes:** `--offline` (no network, synthetic-but-schema-valid targets for CI), `--smoke` (cap 500), `--verify-only` (SHA256 + leakage re-check), retrying HTTP downloads with timeout.
- **Parameters / Dependencies / Interfaces:** `HARTREE_TO_EV=27.211386245988`, `MACROCYCLE_RING_SIZE=12`, `DEFAULT_SEED=42`, `butina_cutoff=0.4`, `fp_radius=2`, `fp_bits=2048`, `smoke_limit=500`, `conformers=10`, `network_timeout=60 s`, `max_retries=3`.
- **Code Review Observations:**
  - Strong provenance design: locked test isolation + SHA manifest + verify-only mode is exactly what a leakage-sensitive paper needs.
  - **Broken URL:** `QM9_UNCHARACTERIZED_URL = "https://springernature.figshare.com/ndownloader/files/3195404"` is not a valid download endpoint; fixed in #25 to `https://ndownloader.figshare.com/files/3195404`. Until then the 3,054-molecule exclusion filter could not be fetched online.
  - `_synthetic_targets` generates QM9-shaped targets deterministically for offline mode; if a user mistakes an offline build for real data, every downstream metric is meaningless. The `data_is_synthetic` provenance flag already existed at #11 (`1bef184`), so runs were labelled; what #22 added was the `--require-real-data` enforcement guard that *fails* a run instead of merely annotating it.
  - `MurckoScaffold.MakeScaffoldGeneric` was called without a `try/except`; RDKit can raise on unusual scaffolds, which aborted the C7H10O2 split. Fixed in #25.
  - The C7H10O2 invariant is enforced with `assert_formula(..., "C7H10O2")`, a good hard check, but it is only exercised in the test suite / dataset build, not at training time.
  - `random_train_val_test` exists for "standard QM9 comparisons", which is explicitly permitted by the project invariants; the paper must label which runs use it (`qm9_standard`) versus the scaffold split (`qm9_scaffold`).
- **Research Paper Relevance:** This is the data section of the paper. It provides QM9 (with DFT coordinates), the 6,095-member C7H10O2 isomer family, ZINC250k, and a macrocycle stress set with auditable leakage and SHA-locked test data. The offline/synthetic path and the standard-vs-scaffold split distinction must be disclosed.

---

### Commit #21: `8f24514` — merge: w-diagnose (Stage 2 unified schema, confound-controlled failure diagnosis, fig5-fig8)
- **Full Hash:** `8f245144dba829aae80138dff6396d4695924796`
- **Date:** `2026-12-09 15:14:49`
- **Author:** `1ens0r`
- **Resolved Folder Path:** `experiments/`, `tests/`
- **Impact Level:** `Major Milestone`

#### Files Changed
- `Added:` `experiments/diagnose_failures.py` (1634), `experiments/schemas.py` (238), `tests/test_diagnose_failures.py` (471)
- `Modified:` `experiments/plot_results.py` (+336/−1)
- `Deleted / Renamed:` —

#### Deep Technical Review
- **Core Changes:**
  - **Schema (`schemas.py`):** strict 20-column per-molecule prediction contract — `mol_id`, `canonical_smiles`, `dataset`, `split`, `seed`, `tokenizer`, `traversal`, `arch_pos_enc`, `arch_mode`, `target_name`, `y_true`, `y_pred`, `abs_error`, `sq_error`, `nll_total`, `bits_per_heavy_atom`, `seq_len`, `n_heavy_atoms`, `fertility`, `total_train_flops` — with `validate_predictions_df` and parquet readers/writers. Enumerations constrain `arch_pos_enc ∈ {rope, alibi, nope, none}` and `arch_mode ∈ {causal, mlm, xgb, none}`.
  - **Diagnosis (`diagnose_failures.py`):** loads `preds_*.parquet` + `metrics_*.json`, joins exact distortion features recomputed per `(molecule, tokenizer, traversal)` via `measure.compute_distortion`; adds `_ring_closure_jump_{mean,max,p95}` (raw token-index ring-bond spans, not length-normalised), graph topology features, ring-span bins; attaches a matched XGBoost baseline to define `excess_transformer_error = abs_error − xgboost_abs_error`; computes raw Spearman/Pearson and **partial** correlations by residualising both variables against controls (`seq_len`, `fertility`, `n_heavy_atoms`, `xgboost_abs_error`) with OLS, plus bootstrap 95% CIs (1000 resamples); emits topology-stratified, ring-span-bin, QM9-intensive-vs-extensive, C7H10O2 isomer, mechanistic-slope, and causal-isolation tables; writes `worst_failure_cases.{json,md}` and a `stage3_autoresearch_input.parquet` handoff.
  - **Figures:** `plot_fig5` error vs ring span by PE, `fig6` partial-correlation heatmap, `fig7` QM9 intensive vs extensive, `fig8` C7H10O2 isomer breakdown.
- **Parameters / Dependencies / Interfaces:** `DEFAULT_N_BOOTSTRAP=1000`, `DEFAULT_N_CONFS=5`, `DEFAULT_MAX_MOLS_DISTORTION=5000`, `DEFAULT_TOP_K_WORST=25`; intensive targets `{gap, mu, homo, lumo, alpha, r2}`, extensive `{u0, u298, h298, g298, cv, zpve}`; fixed-vocab set and XGB name aliases.
- **Code Review Observations:**
  - The confound-control design is the right idea, but the implementation pools rows across targets with different units (a `gap` error of 0.02 and an `alpha` error of 50 are treated as comparable `abs_error`). This is why the committed `abs_error` means are ~50 and why per-target z-standardisation is called out as a TODO in #26.
  - The XGBoost join **failed in the committed run**: `mean_excess_transformer_error` is empty in `causal_isolation_report.csv`, all `excess_transformer_error` partials have `n=0`, and `xgboost_abs_error` is dropped as a constant/all-NaN control (the Stage-2 summary lists only three controls). So the transformer-specific claim is not supported by the shipped artifacts.
  - `DISTORTION_METRICS` mixes normalised `[0,1]` metrics with raw token-index jumps, so the correlation table compares quantities on incomparable scales.
  - `_ring_closure_jump_stats` silently returns NaN when alignment fails, and 0.0 when there are no ring bonds — two different meanings in one column.
  - `compute_distortion_features` swallows exceptions from `compute_distortion` and fills NaNs, which is auditable (unlike the `0.0` clamp inside `measure.py`) but yields a different failure convention than the core library.
  - `schemas.validate_predictions_df` is strict about columns but does not enforce that `abs_error == |y_true − y_pred|`; inconsistent rows would pass.
- **Research Paper Relevance:** Defines the per-molecule dataset the paper's failure analysis uses and introduces the confound-controlled statistics. Critically, the shipped Stage-2 result is a **near-null**: the largest partial correlation with `abs_error` is `norm_edge_span` at ρ=+0.022 (95% CI [0.016, 0.027], partial R²≈0.0005), and `boltzmann_3d_distortion` is *negative* (−0.018). This materially weakens the hypothesis that distortion drives error once length/fertility/size are controlled.

---

### Commit #22: `3ec64dd` — merge: w-gpu-pack (RTX 4050 6GB AMP/resume GPU suite, preflight check, Friend GPU Runbook)
- **Full Hash:** `3ec64ddc46c96768e47de6839b18769f9932fbab`
- **Date:** `2026-12-09 15:14:49`
- **Author:** `1ens0r`
- **Resolved Folder Path:** `experiments/`, `scripts/`, `docs/`, `tests/`
- **Impact Level:** `Optimization`

#### Files Changed
- `Added:` `docs/FRIEND_GPU_RUNBOOK.md` (254), `experiments/preflight_check.py` (289), `scripts/run_stage1_2_gpu.ps1` (283), `scripts/run_stage1_2_gpu.sh` (258), `tests/test_gpu_pack.py` (310)
- `Modified:` `experiments/README_GPU_RUN.md` (+137/−150), `experiments/aggregate_results.py` (+34/−5), `experiments/train_baselines.py` (+746/−107)
- `Deleted / Renamed:` —

#### Deep Technical Review
- **Core Changes:**
  - **AMP:** `_resolve_amp` chooses bf16 when supported, else fp16 + `torch.amp.GradScaler("cuda")`; CPU/`--amp none` disables autocast. `_autocast_context` wraps the forward/loss.
  - **Memory control:** `--grad-accum-steps` / `--effective-batch-size` (`ceil(effective/micro)`), pinned host memory for CUDA, `MOLWARP_MICRO_BATCH` OOM override, OOM detection (`_looks_like_cuda_oom`), `empty_cache()` between arms.
  - **Data guards:** `--require-real-data` fails on synthetic data; `check_truncation` fails when >`--max-truncation-frac` (default 0.5%) is truncated; train-only QM9 z-scoring (`_normalize_targets`); parquet/lockbox-aware split location (`_dataset_split_layout`, `_locate_data_path`).
  - **Artifacts & resume:** per-arm metrics JSON, optional `preds_<run>.parquet` (20-column schema), and `<run>.DONE.json` markers; drivers skip an arm when both DONE and preds exist unless `FORCE=1`; `.tar.gz`/`.zip` result bundling.
  - **Preflight:** checks Python ≥3.11, required packages, CUDA visibility, dataset presence, and runs a synthetic-shape VRAM stress test that must stay under 4,500 MiB; writes a JSON report and aborts the suite on failure.
  - **Drivers:** `scripts/run_stage1_2_gpu.{sh,ps1}` orchestrate `--mode smoke | causal_priority | full_baselines`, `--targets gap,mu,r2,u0` for the priority arm, 3 XGBoost seeds, dataset prep, preflight, postprocessing (aggregate → diagnose → plot), and bundling.
  - **Runbook:** operator-grade instructions for a 6 GB RTX 4050 (env setup, CUDA wheel, smoke → priority → full, expected VRAM/runtime, resume, result transfer, troubleshooting).
- **Parameters / Dependencies / Interfaces:** new flags `--amp auto|bf16|fp16|none`, `--grad-accum-steps`, `--effective-batch-size`, `--max-truncation-frac`, `--allow-truncation`, `--require-real-data`, `--save-predictions`, `--run-name`, `--targets`; `DONE_SUFFIX=".DONE.json"`; preflight VRAM threshold 4,500 MiB.
- **Code Review Observations:**
  - This is the commit that makes the suite survive a 6 GB card: AMP + grad-accum + resume + fail-loud truncation are all necessary and correctly wired.
  - `train_baselines.py` grows to ~1,700 lines and now mixes data locating, tokenisation, model construction, two training loops, prediction export, and driver concerns. It is the main maintainability liability.
  - `_resolve_amp` uses `_use_pinned_memory(device)` as its CUDA test; the helper name is misleading (it really means "is CUDA"), but the logic is correct.
  - `preflight_check` measures `max_memory_allocated` under a synthetic batch, not the real peak of the 10M model at the configured sequence length; it is a smoke test, not a guarantee.
  - `DONE.json` resume trusts the marker's presence, not a content hash of the config/data; changing `--targets` or the dataset in place would silently reuse stale predictions unless `FORCE=1`.
  - `check_truncation` has a legacy-permissive branch for "ad-hoc iso-FLOPs smoke invocations", so some runs still permit heavy truncation.
- **Research Paper Relevance:** This is the compute-protocol appendix: AMP dtype, effective batch, truncation guard, resume semantics, preflight. The paper should report `peak_vram_mb`, `stop_reason`, `truncated_frac`, and `amp_dtype` per arm, all of which are now logged.

---

### Commit #23: `48ebfb8` — merge: w-integrate-fix (Stage 1-2 integration fixes & end-to-end pipeline test)
- **Full Hash:** `48ebfb88be99a48034b4c45811c0adcf6d7ae256`
- **Date:** `2026-12-09 15:31:32`
- **Author:** `1ens0r`
- **Resolved Folder Path:** `experiments/`, `scripts/`, `tests/`
- **Impact Level:** `Bug Fix`

#### Files Changed
- `Added:` `tests/test_stage1_2_pipeline.py` (434)
- `Modified:` `experiments/train_baselines.py` (+35/−3), `scripts/run_stage1_2_gpu.ps1` (+44/−19), `scripts/run_stage1_2_gpu.sh` (+48/−19)
- `Deleted / Renamed:` —

#### Deep Technical Review
- **Core Changes:**
  - **Split-resolution bug fix:** introduces `QM9_VARIANT_SPLITS = {"qm9": ("train","val"), "qm9_scaffold": ("train","val"), "qm9_standard": ("train_standard","val_standard")}` and `_dataset_split_layout()`; both `_locate_data_path` and `_resolve_input_paths` now look in `data/processed/qm9/` with the correct stems. Previously `qm9_standard` resolved to `data/processed/qm9_standard/{train,val}`, which does not exist, so the loader fell back to other candidates (potentially the wrong split or `auto`).
  - **Driver fixes:** mode-aware defaults (`smoke`: `ISO_FLOPS=2e10`, `BUDGET_SEC=45`, `N_BOOTSTRAP=200`; otherwise `5e12`/`180`/`1000`), `STAGE2_DIR` support, aggregate step before diagnose, `--out-dir`/`--n-bootstrap`/`--stage2-dir` plumbing, bundle of all three output trees, and corrected smoke arm names (`smoke__qm9_c7h10o2__qm9_intensive__...`, `...__classical_xgb__...`, `smoke__zinc250k__causal_lm__...`). The previous smoke arm used the invalid task string `regression` and mislabelled `zinc250k__xgb` as XGBoost while passing `classical_xgb` only later.
  - **End-to-end test:** exercises prepare-datasets → train one arm → predictions parquet → diagnose → plot, asserting the schema and the DONE marker.
- **Parameters / Dependencies / Interfaces:** `QM9_VARIANT_SPLITS`; `STAGE2_DIR` default `$OUT_DIR/stage2`; smoke budget 45 s + 2e10 FLOPs.
- **Code Review Observations:**
  - Fixes a real silent-data bug: a missing split previously raised only if every candidate failed; with other candidate paths present, a run could train on a different file than intended.
  - The fallback in `_resolve_input_paths` (`if not base.exists(): base = data_root/processed/<dataset>; stems = train/val`) still allows a silent wrong layout; a hard error naming the expected paths would be safer.
  - Smoke defaults are tuned so the whole pipeline finishes on CPU/6 GB in minutes, which is good for CI and reviewer reproduction.
  - The suite still writes smoke artifacts into the same `experiments/results/` directory as real runs (`smoke__*`), which later contaminates Stage-2 aggregation (fix listed as TODO in #26).

#### Relevance to Research Paper
This is the reproducibility fix that makes the documented `--mode smoke` path actually run and ensures `qm9_standard` vs `qm9_scaffold` are distinct datasets. Without it, the paper's QM9 comparison could have silently used the wrong split.

---

### Commit #24: `a7c49fa` — docs: update README progress after completing Stage 1-2 & RTX 4050 handoff package
- **Full Hash:** `a7c49faf6efe93f9ab262156ed39b2e29d32ff11`
- **Date:** `2026-12-09 15:32:51`
- **Author:** `1ens0r`
- **Resolved Folder Path:** `/`
- **Impact Level:** `Refactor/Housekeeping`

#### Files Changed
- `Added:` —
- `Modified:` `README.md` (+8/−3)
- `Deleted / Renamed:` —

#### Deep Technical Review
- **Core Changes:** Declares Stage 1 + Stage 2 pipeline and the RTX 4050 handoff package merged ("144/144 pytest passing"), summarises the dataset downloader, the 20-column schema + confound-controlled diagnosis + fig5–8, and the GPU pack (AMP, grad accumulation, truncation guard, resume, phased drivers, bundling). Repeats the causal-isolation rank ordering from #18.
- **Parameters / Dependencies / Interfaces:** None.
- **Code Review Observations:** The README again reports a test count (144/144) that is not CI-verified on `main`. The repeated "Key Finding" is directionally supported by `suite_summary.csv`, but at this point it is based on the *curated 270-molecule* splits, not the real QM9/ZINC data that the same commit declares "done". PR #3 (#25) is what actually produces real-data numbers.

#### Relevance to Research Paper
Useful as the project's own milestone statement, but the paper must not treat the pre-#25 "key finding" as a real-dataset result.

---

### Commit #25: `b43768c` — Merge pull request #3 from visshalb2007/fix/dataset-build-and-rtx4050-stage2
- **Full Hash:** `b43768c72da31cb952b33834c3f1e32c58fcb5ff`
- **Date:** `2026-12-09 21:45:15`
- **Author:** `Raghavapriyan Saravanapriyan`
- **Resolved Folder Path:** `experiments/` (results + one code file)
- **Impact Level:** `Major Milestone`

#### Files Changed
- `Added:` 32 real Stage-2 `metrics_*__s0.json` arms, 3 `qm9_c7h10o2__classical_xgb__s{0,1,2}.json`, **39** `preds_*.parquet` files (35 real + 4 smoke; 41 parquet files in total including the two Stage-2 feature matrices), `*.DONE.json` markers, `experiments/results/stage2/*` (`metrics_manifest.csv`, `partial_correlations.csv`, `topology_stratified.csv`, `ring_span_bins.csv`, `qm9_intensive_vs_extensive.csv`, `c7h10o2_isomer_breakdown.csv`, `mechanistic_slopes.csv`, `causal_isolation_report.csv`, `worst_failure_cases.{json,md}`, `stage2_predictions_with_features.parquet`, `stage3_autoresearch_input.parquet`, `stage2_summary.md`), figures `fig2`, `fig5`–`fig8`
- `Modified:` `experiments/download_datasets.py` (+9/−4), `experiments/results/causal_isolation.csv` (11/10), `pe_mask_ablation.csv` (21/20), `suite_summary.csv` (70/31)
- `Deleted / Renamed:` —

#### Deep Technical Review
- **Core Changes:**
  - **Code fix (only 9 net lines):** `QM9_UNCHARACTERIZED_URL` corrected to `https://ndownloader.figshare.com/files/3195404`; `murcko_scaffold(generic=True)` now wraps `MakeScaffoldGeneric` in `try/except` and falls back to the non-generic scaffold.
  - **Real-data results:** 32 `10m` Transformer arms on `qm9_c7h10o2` + `qm9_scaffold` × `{canonical, rcm, randomized, adversarial}` × `{rope, nope}` × `{causal, mlm}` at `~5.0e12` iso-FLOPs, plus 3 XGBoost seeds. Reported properties: `0%` truncation, `peak_vram_mb ≤ 280.9 MB`, `data_is_synthetic=False`, 844,718 prediction rows over 13,000 unique molecules. The README states a `0.39%` FLOPs spread; recomputing from the 32 committed neural `metrics_*__s0.json` files gives a min–max range of **0.561%** (CV **0.175%**), so the README figure should be treated as rounded/approximate rather than exact.
  - **Stage-2 artifacts regenerated** from those predictions, including the handoff matrix for Stage-3 metric search.
- **Parameters / Dependencies / Interfaces:** `s0` seed for neural arms, seeds `0/1/2` for XGBoost; prediction schema unchanged (20 columns); Stage-2 controls in the shipped report = `seq_len|fertility|n_heavy_atoms` (XGBoost control still missing).
- **Code Review Observations:**
  - **Shipped Stage-2 statistics are near-null:** top partial correlation with `abs_error` is `norm_edge_span` ρ=0.022 (CI [0.016, 0.027], partial R²≈4.7e-4); `boltzmann_3d_distortion` ρ=−0.018; `ring_closure_stretch` ρ=−0.003; `norm_bandwidth` ρ=−0.001. `mean_excess_transformer_error` is empty in `causal_isolation_report.csv`, confirming the XGBoost join failure noted in #21.
  - **Pooling confound:** `abs_error` pools targets (`gap` ~0.02, `alpha` ~50) and datasets; `causal_isolation_report.csv` reports mean `abs_error` 47–57, dominated by target scale rather than tokenizer. Per-target z-standardisation is still a TODO.
  - **Inconsistent NLL coverage:** in `causal_isolation_report.csv`, `mean_bits_per_heavy_atom` is populated only for `canonical` (7.77); the other tokenizers are blank. This should be audited before using that table as evidence.
  - **Artifact hygiene:** the PR commits 16 `smoke__*` metrics/preds/DONE files into `experiments/results/`, which pollute `suite_summary.csv` and any future aggregation; the next commit explicitly lists "strip 16 smoke files" as cleanup.
  - **Message/impact mismatch:** the commit title says "fix/dataset-build-and-rtx4050-stage2" and reads like a small fix; in reality it is the largest data drop in the repository (178 files) and the only real-dataset Stage-2 result set. A paper citing this must cite the merge hash, not the branch name.
  - **No test changes** accompany the data drop, so the 13,000-molecule artifacts are not regression-tested against the schema in CI.
- **Research Paper Relevance:** This is the paper's real-data evidence base and also its most important negative result: with 13,000 molecules and 844k predictions, the proposed distortion metrics explain essentially none of the residual error after controls, and the RCM/"low-distortion" ordering is *worse* than canonical. The paper must foreground this, not the curated-corpus rank ordering.

---

### Commit #26: `264bb1a` — docs: update README progress after merging PR #3 (RTX 4050 Stage 2 causal_priority results)
- **Full Hash:** `264bb1a84c9b6b734992d411efce6e22422229d6`
- **Date:** `2026-12-09 21:45:32`
- **Author:** `1ens0r`
- **Resolved Folder Path:** `/`
- **Impact Level:** `Refactor/Housekeeping`

#### Files Changed
- `Added:` —
- `Modified:` `README.md` (+6/−1)
- `Deleted / Renamed:` —

#### Deep Technical Review
- **Core Changes:** Records PR #3: 32 real `10m` arms + 3 XGBoost seeds, `~5.0e12` iso-FLOPs, `0%` truncation, `peak_vram_mb ≤ 280.9 MB`, `data_is_synthetic=False`, 844,718 prediction rows over 13,000 molecules; regenerated Stage-2 artifacts and figs 2/5–8; downloader hardening. The README's `0.39%` spread is approximate: the 32 committed neural arms span 0.561% (CV 0.175%). Moves "In Progress" to "Stage 2 Diagnosis Polish → Stage 3 Metric Autoresearch", explicitly listing: remove 16 `*smoke__*` files, fix the XGBoost `excess_transformer_error` join, and compute per-target z-standardised partial correlations.
- **Parameters / Dependencies / Interfaces:** None.
- **Code Review Observations:** This is the most honest status entry in the repository: it names three concrete defects in its own analysis pipeline. Those defects are exactly the ones that undermine the paper's causal claims *in the audited snapshot*; they were subsequently addressed by `7bac1c1` / `91cb2db` after this audit, so any manuscript must re-run the analysis rather than cite the `264bb1a` tables.

#### Relevance to Research Paper
Read this commit as the project's own limitations section: the Stage-3 metric search has not started, the confounds are known, and the excess-error comparison is broken. The manuscript must not present the Stage-2 correlations as confirmatory until these three items are resolved.

---

## Research Synthesis

### 1. Developmental phases on `main`

**Phase A — Bootstrap and governance (`1b4bb4f` → `c7aca11`).**
The repo starts as a README + license, then within 90 minutes gains an agent-orchestration constitution (`GEMINI.md`, `AGENTS.md`), a two-track autoresearch harness with immutable evaluators and an anti-reward-hacking auditor (`0b225b7`), a 920-line literature review (`5a5beea`), and a frozen mathematical contract (`08c3400`). The scientific frame — 2D/3D distortion, bijection, iso-FLOPs, zero leakage — is fixed *before* any implementation exists. The weakness of this phase is that its central robustness artifact, `tests/invariants/`, is only ever cited as immutable and is never created.

**Phase B — Wave-1 core package (`15d023c` → `0a70479`).**
Four merge commits land the package in one minute: `molwarp.measure` (12 metrics + alignment + conformer ensembles), the 165-glyph OpenSMILES vocabulary with 13 tokenizers, the Transformer/XGBoost/FLOPs/trainer stack, and the split/CPU-runner/plot stack. This is followed by the first frozen splits and first empirical table (`e0fc4d6`) and folder-level documentation plus a lockfile (`0a70479`). At the end of this phase the project can, on CPU, measure distortion and train small models; it cannot yet guarantee matched compute or run on a 6 GB GPU.

**Phase C — Compute hardening and first full ablation (`b293702` → `68fe520`).**
The suite is retuned for an RTX 4050 laptop, a Windows driver is added, frozen splits are wired directly into training, and the iso-FLOPs stop is converted from a post-hoc threshold to a hard pre-step cap (`c43d16a`, PR #2). The same PR adds the mechanistic attention-vs-graph-distance probe, the aggregation step that makes Fig. 2 possible, and the first 30-run CUDA result set with figs 1–4. This is the engineering high point of the repository.

**Phase D — Real data, diagnosis, and negative results (`190d292` → `264bb1a`).**
Stage 1 adds a deterministic, resumable, SHA-locked dataset builder for QM9 / C7H10O2 / ZINC250k / macrocycles (`190d292`); Stage 2 adds the 20-column prediction schema and confound-controlled diagnostics (`8f24514`); a GPU pack adds AMP, gradient accumulation, resume, preflight, and an operator runbook (`3ec64dd`); integration fixes correct QM9 split resolution and the smoke path (`48ebfb8`). PR #3 then lands 13,000-molecule, 844k-row results (`b43768c`) whose diagnosis is, at best, null and, at worst, contrary to the hypothesis for 3D distortion. The final commit (`264bb1a`) openly lists the three fixes needed before Stage 3.

### 2. Key design decisions and pivots (with hashes)

1. **Falsification-first governance before code** — `0b225b7`. Immutable evaluators, single mutable target file, branch auditor, untracked ledger, fail-closed on missing invariants. This is a genuine methodological contribution for LLM-driven research, independent of the chemistry result.
2. **Fixed-vocabulary causal isolation** — `40c9338` (165 glyphs) + `08c3400` §6. All six ordering controls share one vocabulary and one tokenizer family, which is the right way to isolate linearization from vocabulary/fertility confounds.
3. **Bijection as a hard invariant** — `08c3400` + `40c9338` tests. The repo consistently enforces InChIKey **and** canonical isomeric SMILES equality, including stereo, charges, isotopes, and high ring indices.
4. **Ordering via RDKit renumbering, not hand-built SMILES** — `40c9338`/`08c3400` §6. Safe for stereochemistry, but empirically it fails to reduce the measured distortion (see §3).
5. **Hard iso-FLOPs cap** — `c43d16a`. Pivot from "stop after overshoot" to "never start an overshooting step", with `stop_reason` reporting. This is the difference between a plausible and a credible compute-matched ablation.
6. **Mechanistic probe as a first-class artifact** — `c43d16a`. Attention mass by molecular graph-distance bin, produced by retraining each PE×mask arm at matched compute. It is a real ablation, though it collapses layers/heads.
7. **Real datasets with locked test isolation** — `190d292`. SHA-256 manifest, `data/locked_test/`, verify-only mode, canonical + InChIKey + connectivity-block dedup, scaffold-group splits.
8. **Per-molecule prediction contract** — `8f24514`. The 20-column schema is the right interface between training, diagnosis, and autoresearch; it enables the 844k-row analysis in PR #3.
9. **6 GB robustness** — `3ec64dd`. AMP, effective batch, truncation guard, DONE/resume, preflight. Necessary for the actual hardware and honestly documented.
10. **Metric-objective pivot deferred, not executed** — `8890006`/`264bb1a`. The project explicitly plans to replace the heuristic 0.45/0.25/0.30 objective with a learned functional 𝒲. At the audited snapshot `main` still used the heuristic; `4a63c01` / `677d7a4` / `57b06b1` later froze a learned W* functional. In the audited range this must be presented as future work.

### 3. Recurring issues, unresolved limitations, and message/code discrepancies

1. **`tests/invariants/` is still absent from `main`.** It is referenced by `AGENTS.md`, `GEMINI.md`, both `autoresearch/eval_track_*.py`, `audit_branch.py`, the Track-A/B programs, and the README To Do — but even at the tip used for this revision (`886e469`) `git ls-tree main` shows no such directory. At the audited snapshot (`264bb1a`) **both** evaluators failed closed (`FAIL-CLOSED: No test_*.py files found`), making the advertised Track A/B loops non-functional. Since `677d7a4` (merged in `57b06b1`), `eval_track_a.py` falls back to the **mutable** `tests/test_measure.py` + `tests/test_tokenizers.py` pair when the frozen suite is missing, so Track A can run but its gate is no longer the immutable invariant suite; `eval_track_b.py` still fails closed, so Track B remains non-runnable until the invariant directory lands.
2. **The "low-distortion ordering" hypothesis is not supported by the project's own metric.** In `experiments/results/cpu_distortion_baselines.csv`, canonical DFS has `val_metric=0.40305` while RCM (the Track-A starting point) is `0.43821`, Spectral `0.43752`, BFS `0.42140`, Randomized `0.43707`. In the 30-run GPU sweep, canonical also has the best causal-LM BPB (3.505) and RCM the worst among fixed-vocab arms (4.063). So "lower distortion ⇒ lower BPB" is internally consistent, but the *proposed intervention* (RCM/Spectral/MinLA reordering) increases the very distortion it is meant to reduce. Possible causes: `RenumberAtoms` + `MolToSmiles(canonical=False)` does not realise the intended traversal order in the emitted string; ring-closure digits dominate the span; or the metric rewards canonical DFS by construction. This needs a dedicated ablation (measure realised atom order vs requested order) before any method claim.
3. **Baseline fidelity.** `SPE`, `APE`, `Smirk-GPE`, and `SAFE` are glyph-BPE / dot-split reimplementations trained on a 31-molecule hard-coded corpus, not the published algorithms. `SafeTokenizer` produces byte-identical tokens to canonical SMILES on the test set (confirmed by identical metrics). The paper must either swap in official implementations or relabel these arms.
4. **Stage-2 evidence is near-null and confounded *in the audited snapshot*.** At `264bb1a` the largest partial correlation was 0.022 with partial R²≈0.0005; `boltzmann_3d_distortion` was negative; the XGBoost control join failed (empty `excess_transformer_error`, only three controls); `abs_error` pooled heterogeneous target scales; and only `canonical` had `mean_bits_per_heavy_atom` populated in `causal_isolation_report.csv`. PR #3's own follow-up commit names exactly these defects, and `7bac1c1` / `91cb2db` subsequently fixed the join, added per-target z-standardisation, and removed the smoke artifacts. The near-null result must therefore be re-derived from current `main` before citation, but it remains the correct description of the audited evidence.
5. **Silent-failure patterns that can reward-hack the objective.** `measure._clip01` maps non-finite values to `0.0` (best possible distortion); `compute_distortion` swallows 3D failures and returns `boltzmann_3d_distortion=0.0`; `_selfies_token_indices` uniformly distributes atoms on a count mismatch; `TokenCodec` falls back to a local glyph tokenizer if the package import fails. None of these are surfaced as run-level invalidity flags in the metrics JSON.
6. **Metric/interface drift (partly historical).** At the snapshot, `compute_distortion` documented and accepted `conformer_cache` but discarded it; this was fixed after the audit by `677d7a4` (the cache is now threaded through). The legacy composite weights `0.45/0.25/0.30` are still duplicated in `eval_track_a.py`, `run_cpu_distortion_baselines.py`, and `docs/MATH_SPEC.md`, where the newer W* functional was added alongside them rather than replacing them. `ring_closure_jump_*` exists only in `diagnose_failures.py` and is unnormalised, while `ring_closure_stretch` in `measure.py` is normalised.
7. **Metric comparability across architectures.** `val_bp_atom` for MLM is computed over 15% masked positions while causal LM scores every next token; the suite reports them side by side (e.g. MLM 0.654 vs causal 3.505). Cross-arch BPB comparisons are invalid without a common denominator.
8. **Process/status inconsistencies.** `c7aca11` declares four branches merged at 10:50 while the merges occur at 10:57. README test counts (86 → 105 → 144) are not CI-verified; there is no CI configuration in the repo. The progress board is LLM-authored prose, so it is not a reliable audit source.
9. **Artifact hygiene.** Smoke runs wrote `smoke__*` metrics, predictions, and DONE markers into the same `experiments/results/` directory as real runs; 16 such files were committed at the snapshot and flagged for removal in `264bb1a` (they were subsequently removed by `7bac1c1`). `DONE.json` resume keys on filename, not config/data hash, so changing `--targets` can silently reuse stale outputs.
10. **Message vs. code discrepancies.**
    - `c7aca11` claims merged work before the merges exist.
    - `e0fc4d6` says "frozen Bemis-Murcko splits" but only 270 curated molecules (204/66), not QM9.
    - `c43d16a`'s title is only a PR merge; its actual content is the iso-FLOPs cap + mechanistic probe + 30-run sweep.
    - `b43768c`'s title suggests a dataset-build fix; it is a 178-file real-results drop.
    - `3ec64dd`'s "preflight" is a synthetic stress test, not a real-config VRAM guarantee.
11. **Configuration/documentation gaps.** `uv.lock` pins the default CPU Torch wheel; GPU users must override with cu124 and run `--no-sync`, which is easy to get wrong. The runbook documents this, but the lockfile cannot reproduce the GPU environment by itself.

### 4. Audit confidence and verification notes

- **Verified directly from repository state:** all 26 first-parent commits, file lists, line counts, merge status, authors and timestamps; `src/molwarp/measure.py`, `opensmiles.py`, `baselines.py`, `flops.py`, `models/transformer.py`, `models/classical.py`; `experiments/{train_baselines,prepare_splits,run_cpu_distortion_baselines,plot_results,aggregate_results,mechanistic_probe,download_datasets,diagnose_failures,schemas,preflight_check}.py`; `scripts/run_stage1_2_gpu.{sh,ps1}`; committed metrics (`suite_summary.csv`, `cpu_distortion_baselines.csv`, `stage2_summary.md`, `partial_correlations.csv`, `causal_isolation_report.csv`, `split_manifest.json`).
- **Not verified dynamically:** tests were **not executed** because neither `rdkit` nor `uv` is installed in the audit environment (`python -c "import rdkit"` → `ModuleNotFoundError`; `uv --version` → command not found). All statements about test counts, numerical reproduction, and runtime behaviour are based on committed artifacts and source reading, not on re-execution.
- **Not inspected:** side/worker branches, PR branch commits, and GitHub issue/CI metadata — per the strict `main`-only rule.
- **Cleanup:** the fresh single-branch audit clone and the temporary per-commit patch dumps were removed after the report was assembled; only this Markdown file is retained.
- **Revision 2 (review response):** escaped the table pipe in row 13, switched the output path to the in-repo `docs/commit_history_review.md`, added the snapshot banner and current-`main` reconciliation, corrected the latency range (0.048–0.547 overall; 0.048–0.370 fixed-vocab), the 30-row `suite_summary.csv` counts (20 causal / 9 QM9 / 1 XGBoost), the `data_is_synthetic` provenance date, the 39 `preds_*.parquet` count, and the measured 32-arm FLOPs spread (0.561% range, 0.175% CV), and re-qualified the "at `HEAD`" statements as snapshot-scoped.
- **Revision 3 (post-review merge check):** refreshed the `main` references to the review tip (`7f67b3d`), the draft tip (`ae19378`), and the final rebase tip (`886e469`), noted the Stage-4/Stage-5 work outside the audit range, described the `eval_track_a.py` fallback precisely (mutable `tests/test_measure.py` + `tests/test_tokenizers.py`, not the frozen invariant suite), corrected the #10 table summary from "13 baseline tokenizers" to "12 baseline tokenizers + Track-A candidate", and turned the `docs/README.md` mention into an actual relative link.
