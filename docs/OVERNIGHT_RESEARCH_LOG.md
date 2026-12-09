# `molwarp` Overnight Frontier Research Log (NeurIPS 2027)

- **Start Timestamp:** 2026-12-09 21:54 IST
- **PI / Orchestrator:** Gemini 4 Neon (XHigh) — First-principles mathematical derivation, Lean 4 formal verification, scientific audit & synthesis
- **Implementation & Autoresearch Swarms:** Parallel OpenCode DeepSeek workers via `herdr-core` (`hc`) in isolated git worktrees
- **Starting `main` Commit:** `264bb1a` (`docs: update README progress after merging PR #3`)
- **Non-Negotiable Invariants:**
  - `tests/invariants/` strictly untouched
  - `data/locked_test/` strictly untouched / never read
  - 100% `InChIKey` + canonical isomeric SMILES bijection
  - Strict Bemis-Murcko scaffold CV and leave-one-tokenizer-out CV (zero leakage)
  - Strict iso-FLOPs accounting

---

## Initial Repository & Environment Audit (2026-12-09 21:54 IST)

- **Tools Available:** `hc` (`/home/raghav/.local/bin/hc`), `uv` (`/home/raghav/.local/bin/uv`), `/home/raghav/.opencode/bin/opencode`, Python 3.14 virtualenv at `/home/raghav/molwarp/.venv` (`rdkit`, `torch`, `pandas`, `scipy`, `pyarrow` verified).
- **Lean 4 Local Toolchain:** Neither `lean` nor `lake` (`~/.elan`) is installed on this machine. Plan for Step 1.5: write a self-contained, Mathlib-free Lean 4 formalization (`formal/MolWarpMetric.lean`) using core Lean 4 (`Init` / standard `Nat`/`Int`/`Rat` or scaled integer arithmetic so every theorem compiles cleanly with zero external dependencies and zero `sorry`s), verify all proof steps line-by-line with extreme care (and check whether `elan`/`lean` or a standalone check is needed; document exact verification command `lean formal/MolWarpMetric.lean`).
- **Existing Test Suite on `main` (`264bb1a`):** `144 passed in 14.69s`.
- **Critical Pre-Phase-0 Audit Findings (Stage 2 Data Hygiene Bugs Identified):**
  1. **16 Smoke Files Contaminating `experiments/results/`:** `experiments/results/*smoke__*` (`zinc250k` 50-row smoke run + 3 smoke `qm9_c7h10o2` runs) were merged in PR #3 and leaked into `stage3_autoresearch_input.parquet` (`datasets['zinc250k'] = 50`).
  2. **Root Cause of Blank `excess_transformer_error` (`n = 0`) Bug:**
     - `preds_qm9_c7h10o2__classical_xgb__s{0,1,2}.parquet` records `tokenizer="canonical_smiles"`, `arch_pos_enc="rope"`, `arch_mode="causal"`, with XGBoost identity only present in `source_file` (`preds_qm9_c7h10o2__classical_xgb__s*.parquet`).
     - `_is_xgb_row(df)` in `experiments/diagnose_failures.py` checked only `arch_mode == "xgb"` or `tokenizer in {"xgb", "xgboost", "classical_xgb", "classical"}`.
     - **Double consequence:** (a) `is_xgboost_baseline` was `False` for all 844,718 rows -> `excess_transformer_error` had `0` non-null entries; (b) the 7,148 XGBoost prediction rows polluted Transformer `abs_error` correlations as a spurious 5th tokenizer (`canonical_smiles`), and `seed=1`/`seed=2` rows in `partial_correlations.csv` (`n=2316`) were purely XGBoost rows misclassified as Transformers!
     - **Verified exact join key:** All `579 / 579` `qm9_c7h10o2` validation molecules match identically on `["mol_id", "dataset", "target_name"]` (and `canonical_smiles`) between `classical_xgb` and every Transformer arm.
  3. **Target-Scale Dominance Bug in Pooled Partial Correlations:**
     - Raw `abs_error` spans 5 orders of magnitude across QM9 targets: `gap` ~ `0.004` Ha, `u0` ~ `0.02` Ha, `mu` ~ `0.33` D, `r2` ~ `409` Bohr$^2$.
     - Pooling raw `abs_error` without within-`(dataset, target_name)` z-standardization caused `r2` to drown out `gap`, `mu`, and `u0`, producing misleading near-zero/inverted pooled partial correlations (`norm_edge_span` $\rho = +0.022$, `boltzmann_3d_distortion` $\rho = -0.018$).
  4. **Distortion Coverage Ordering:** `DEFAULT_MAX_MOLS_DISTORTION = 5000` covers 5,000 unique molecules out of ~13,000 (`qm9_c7h10o2` has 579 val molecules, `qm9_scaffold` has ~12,421). Prioritizing all `qm9_c7h10o2` molecules first ensures 100% coverage of the isomer benchmark alongside ~4,421 `qm9_scaffold` molecules.
  5. **Worktree Python Import Isolation:** `.venv` has an editable install pointing to `/home/raghav/molwarp/src`. Every worker running in `../molwarp-wt-<name>` MUST set `PYTHONPATH="$PWD/src:$PWD"` when invoking `/home/raghav/molwarp/.venv/bin/python` so edits in the worktree are tested rather than `main`.

---

## Phase 0 — Stage 2 CPU Cleanup & Data Hygiene (Started: 2026-12-09 22:00 IST)

- **Worker:** `w-s2-clean` on branch `worker/raghav/w-s2-clean` (worktree `../molwarp-wt-w-s2-clean`)
- **Scope:**
  1. Remove the 16 `experiments/results/*smoke__*` files so `experiments/results/` contains only pure `5e12` iso-FLOPs `causal_priority` runs + Stage 0 runs.
  2. Fix `_is_xgb_row` & `attach_xgboost_baseline` in `experiments/diagnose_failures.py` to detect `classical_xgb` via `source_file` / `task` as well as `tokenizer` / `arch_mode`, ensuring matched `excess_transformer_error` (`n > 0`) on `qm9_c7h10o2` and excluding XGBoost rows from Transformer regressions.
  3. Add within-`(dataset, target_name)` z-standardized columns (`abs_error_z`, `excess_transformer_error_z`) and per-target (`gap`, `mu`, `r2`, `u0`) + per-dataset/arch partial correlations (controlling for `seq_len`, `fertility`, `n_heavy_atoms`) in `experiments/diagnose_failures.py` (and preserve compatibility with `plot_results.py` and `test_diagnose_failures.py`). Prioritize `qm9_c7h10o2` molecules first when capping `max_mols_distortion` so 100% of `qm9_c7h10o2` molecules have distortion features.
  4. Audit `test_verify_only_reports_zero_leakage` in `tests/test_download_datasets.py` (and `verify_only` in `experiments/download_datasets.py`) for cross-platform POSIX path normalization & fixture isolation so it cannot fail on Windows or Linux; document the `torch-2.6.0+cu124` wheel note in `docs/FRIEND_GPU_RUNBOOK.md`.
  5. Re-run `aggregate_results.py`, `diagnose_failures.py --results-dir experiments/results --out-dir experiments/results/stage2 --n-bootstrap 1000`, and `plot_results.py` on CPU, update/add tests in `tests/test_diagnose_failures.py`, verify 100% `pytest` pass.

---

## Phase 1, Step 1.1 — First-Principles Mathematical Derivation of 4 Candidate Distortion Families (2026-12-09 22:05 IST, PI Direct)

### Preliminary Empirical & Mathematical Diagnosis of Legacy Metrics
Before postulating functional forms, auditing the Stage 2 `topology_stratified.csv` and `qm9_intensive_vs_extensive.csv` data revealed three structural defects in the legacy heuristic $0.45\,\bar{D}_{\text{2D,span}} + 0.25\,\bar{D}_{\text{2D,bw}} + 0.30\,\bar{D}_{\text{3D,Boltzmann}}$:
1. **The $1/(L-1)$ Size Artifact:** On an undistorted linear alkane $P_n$ tokenized atom-by-atom ($L = n$, $|p(u)-p(v)| = 1\ \forall e \in E$), $\bar{D}_{\text{2D,span}} = 1/(n-1)$ assigns $0.50$ to propane ($n=3$) and $0.111$ to decane ($n=10$), conflating molecule size with spatial distortion. Using **excess non-adjacent separation** $\delta_T(u, v) = \max(0, |p(u) - p(v)| - 1)$ ensures **exact zero distortion** on any undistorted linear path of arbitrary length $n \ge 2$.
2. **Simpson's Paradox Across Topology Regimes on Unstandardized `r2`:** Acyclic chains have `ring_closure_jump_max = 0` yet large electronic spatial extent $\langle R^2 \rangle$ (raw MAE ~84 Bohr$^2$), whereas compact bridged/spiro cages have large ring jumps (22–26 tokens) yet small $\langle R^2 \rangle$ (raw MAE ~31–50 Bohr$^2$). Within `bridged_or_spiro`, however, causal masking doubles error on high-distortion orderings (`adversarial` `nope/causal` 59.94 vs `mlm` 31.70, +89%; `rcm` `nope/causal` 50.22 vs `mlm` 33.93, +48%), proving that **open-bond working-memory load and non-tree causal closures** drive real failure modes.
3. **Discontinuous 3D Fallback:** Legacy $\bar{D}_{\text{3D,Boltzmann}}$ switches abruptly to $d_G \ge 2$ when $\mathcal{C}_{\text{3D}} = \emptyset$, conflating rigid covalent bond-angle geometry with non-bonded through-space folding.

### Common Notation
Let $G = (V, E)$ be the heavy-atom molecular graph ($n = |V|$, $m = |E|$), $d_G(u, v)$ shortest-path hop distance, $\bar{r}_{uv}$ Boltzmann-averaged 3D Euclidean distance ($T = 298.15\text{ K}$), and $p : V \to \{0, \dots, L-1\}$ the deterministic atom-to-token alignment of $T = (t_0, \dots, t_{L-1})$. Define:
- Token separation $\Delta_T(u, v) = |p(u) - p(v)|$, excess stretch $\delta_T(u, v) = \max(0, \Delta_T(u, v) - 1)$.
- 3D non-bonded contact set $\mathcal{C}_{\text{3D}} = \{ (u, v) : u < v,\ d_G(u,v) \ge 4,\ \bar{r}_{uv} < 4.5\text{ \AA} \}$ with inverse-distance weights $w_{uv}^{\text{3D}} = \bar{r}_{uv}^{-1}$ (dimension $\text{\AA}^{-1}$).
- Prefix cut load $\text{cut}_E(k) = |\{ (u,v) \in E : \min(p(u),p(v)) \le k < \max(p(u),p(v)) \}|$ for $k \in \{0, \dots, L-2\}$.

---

### Candidate Family A — Attention-Decay Information Loss ($\mathcal{W}_A$)
- **Theoretical Origin:** Relative-distance attention attenuation in RoPE / ALiBi Transformers. For relative excess token distance $\delta = \delta_T(u,v)$, single-layer relative attention capacity decays via a monotonic kernel $K_\tau(\delta) \in (0, 1]$ (exponential $e^{-\delta/\tau}$ for ALiBi or power-law $(1 + \delta/\tau)^{-\alpha}$ for RoPE envelope), yielding expected per-interaction attention-capacity deficit $1 - K_\tau(\delta) \in [0, 1)$.
- **Closed Form ($\le 3$ parameters: decay scale $\tau > 0$, ring-criticality $\beta \ge 0$, 3D weight $\gamma \in [0,1]$):**
  $$\mathcal{W}_A(G, C_{\text{3D}}, p) = (1 - \gamma)\,\frac{\sum_{e\in E} c_e \big(1 - K_\tau(\delta_T(e))\big)}{\sum_{e\in E} c_e} + \gamma\,\frac{\sum_{c\in \mathcal{C}_{\text{3D}}} w_c^{\text{3D}} \big(1 - K_\tau(\delta_T(c))\big)}{\sum_{c\in \mathcal{C}_{\text{3D}}} w_c^{\text{3D}}}$$
  where $c_e = 1 + \beta\,\mathbf{1}[e \in E_{\text{ring}}]$ (and $\mathcal{L}_{\text{3D}}^{(A)} = 0$ if $\mathcal{C}_{\text{3D}} = \emptyset$, or normalized over active terms).
- **Exact Invariants:** $0 \le \mathcal{W}_A < 1$; $\mathcal{W}_A = 0$ on edgeless graphs and $\mathcal{L}_{\text{2D}}^{(A)} = 0$ on all undistorted paths; isomorphism-invariant; strictly monotone in $\delta_T$; exact convex 2D+3D decomposition.
- **Falsifiable Prediction:** Strongest partial $\rho$ on **RoPE** architectures and local-to-medium-range electronic targets (`gap`, `mu`); weaker differential on `NoPE + MLM`.

---

### Candidate Family B — Causal Information-Bottleneck / Cutwidth-Entropy Functional ($\mathcal{W}_B$)
- **Theoretical Origin:** Finite-width residual-stream working-memory contention across sequential prefix cuts $k \in \{0, \dots, L-2\}$. By the **Cut-Span Duality Identity**, $\sum_{k=0}^{L-2} \text{cut}_E(k) = \sum_{e\in E} \Delta_T(e)$. On an unbranched backbone, $\text{cut}_E(k) = 1$; excess open bonds $\text{cut}_E^+(k) = \max(0, \text{cut}_E(k) - 1)$ contend superlinearly in superposition inside the residual stream while causal masking blocks forward access to ring closures and non-bonded 3D contacts until the second partner arrives.
- **Closed Form ($\le 3$ parameters: congestion exponent $q \ge 1$, peak-vs-mean blend $\alpha \in [0,1]$, chord/3D causal weight $\eta \in [0,1]$):**
  $$\mathcal{B}_{\text{cut}}(G, p) = (1-\alpha)\,\frac{\left(\frac{1}{L-1}\sum_{k=0}^{L-2} \text{cut}_E^+(k)^q\right)^{1/q}}{\max(1, |E|-1)} + \alpha\,\frac{\max_k \text{cut}_E^+(k)}{\max(1, |E|-1)}$$
  $$\mathcal{W}_B(G, C_{\text{3D}}, p) = (1 - \eta)\,\mathcal{B}_{\text{cut}}(G, p) + \eta\,\mathcal{B}_{\text{chord+3D}}(G, C_{\text{3D}}, p)$$
  (Also explore exact quadratic pairwise open-bond contention $\frac{\sum_k \text{cut}_E(k)(\text{cut}_E(k)-1)}{|E|(|E|-1)(L-1)}$ and cut-entropy $\frac{1}{L-1}\sum_k \frac{\log_2(1+\text{cut}_E^+(k))}{\log_2(1+|E|)}$.)
- **Exact Invariants:** Cut-Span Duality $\sum_k \text{cut}_E(k) = \sum_e \Delta_T(e)$; $0 \le \mathcal{W}_B \le 1$; zero on edgeless graphs and undistorted paths; isomorphism-invariant; monotone under interval expansion of any edge.
- **Falsifiable Prediction:** Strongest predictive separation on **Causal vs. MLM** (especially `NoPE + Causal`) and **bridged/spiro polycycles** plus **branched acyclic trees** where pure ring metrics vanish.

---

### Candidate Family C — Spectral Graph-Resistance & Metric-Embedding Distortion ($\mathcal{W}_C$)
- **Theoretical Origin:** Normalized graph-Laplacian Rayleigh quotient and effective-resistance metric stress of the 1D embedding $p : V \to \mathbb{R}$. Letting $\bar{p}_d = \frac{\sum_v \deg(v) p(v)}{\sum_v \deg(v)}$, the normalized Laplacian energy is:
  $$\mathcal{R}_{\text{spec}}(G, p) = \frac{\sum_{(u,v)\in E} w_{uv}\,(p(u) - p(v))^2}{2 \sum_{v \in V} d_w(v)\,(p(v) - \bar{p}_d)^2} \in [0, 1]$$
  where $w_{uv} = R_{\text{eff}}(u,v)^\kappa$ ($\kappa \in \{-1, 0, 1\}$, $R_{\text{eff}}$ is graph effective resistance) and $d_w(v) = \sum_{u \sim v} w_{uv}$. Bound $\le 1$ follows from $(y_u - y_v)^2 \le 2y_u^2 + 2y_v^2$ (elementary 3-line proof, zero spectral assumptions).
- **Closed Form ($\le 3$ parameters: resistance exponent $\kappa$, 3D stress weight $\mu \in [0,1]$, optional syntax-density coupling $\sigma \in [0,1]$):**
  $$\mathcal{W}_C(G, C_{\text{3D}}, p) = (1 - \mu)\,\mathcal{R}_{\text{spec}}(G, p) + \mu\,\mathcal{S}_{\text{3D}}(G, C_{\text{3D}}, p)$$
  where $\mathcal{S}_{\text{3D}}$ is the analogously normalized 3D contact Rayleigh energy (or Kruskal/Sammon stress between $\hat{\Delta}_T$ and $\bar{r}_{uv}$).
- **Exact Invariants:** $0 \le \mathcal{W}_C \le 1$; strictly invariant under affine rescaling $p \mapsto a p + b$ ($a > 0$) and vertex relabeling; achieves upper bound $1$ on adversarial bipartite interleaving; zero on edgeless/constant graphs.
- **Falsifiable Prediction:** Cleanest within-molecule ordering discrimination across tokenizers and strong correlation with global delocalized targets (`r2`, `gap`). Falsifiable weakness: pure affine invariance ignores uniform syntax-token inflation unless coupled with a syntax-density term.

---

### Candidate Family D — Unified Free-Energy / Variational Rational Stretch Functional ($\mathcal{W}_D$)
- **Theoretical Origin:** Single interaction-graph variational free energy unifying covalent bonds $E$ and Boltzmann 3D contacts $\mathcal{C}_{\text{3D}}$ through the **rational Michaelis-Menten / Padé stretch potential**:
  $$\psi_\rho(\delta) = \frac{\delta}{\delta + \rho} \in [0, 1), \qquad \delta = \max(0, |p(u) - p(v)| - 1), \qquad \rho > 0$$
  Key mathematical properties: (i) linear Hookean stretch $\psi_\rho(\delta) \approx \delta/\rho$ for $\delta \ll \rho$, saturating smoothly to $1$ beyond the Transformer's receptive horizon $\rho$; (ii) **subadditive metric transform** ($\psi_\rho(a+b) \le \psi_\rho(a) + \psi_\rho(b)$); (iii) **purely rational**, enabling a self-contained, Mathlib-free Lean 4 proof over $\mathbb{Q}$ / $\mathbb{N}$; (iv) **dimensionless physical coupling** $\lambda / \bar{r}_{uv}$ ($\lambda$ in $\text{\AA}$) yielding continuous scale-separated 2D+3D weighting with zero discontinuity when $\mathcal{C}_{\text{3D}} = \emptyset$.
- **Closed Form ($\le 3$ parameters: horizon scale $\rho > 0$, ring criticality $\beta \ge 0$, physical 3D coupling $\lambda \ge 0$ in $\text{\AA}$):**
  $$\mathcal{W}_D(G, C_{\text{3D}}, p) = \frac{\sum_{e\in E} c_e\,\psi_\rho(\delta_T(e)) + \lambda \sum_{c\in \mathcal{C}_{\text{3D}}} \bar{r}_c^{-1}\,\psi_\rho(\delta_T(c))}{\sum_{e\in E} c_e + \lambda \sum_{c\in \mathcal{C}_{\text{3D}}} \bar{r}_c^{-1}} = (1 - \alpha_{\text{3D}})\,\mathcal{W}_{\text{2D}} + \alpha_{\text{3D}}\,\mathcal{W}_{\text{3D}}$$
  where $c_e = 1 + \beta\,\mathbf{1}[e \in E_{\text{ring}}]$ and $\alpha_{\text{3D}} = \frac{\lambda \sum_{c\in \mathcal{C}_{\text{3D}}} \bar{r}_c^{-1}}{\sum_{e\in E} c_e + \lambda \sum_{c\in \mathcal{C}_{\text{3D}}} \bar{r}_c^{-1}} \in [0, 1)$ (also testing fixed additive $\mathcal{W}_{\text{2D}} + \lambda_0\,\mathcal{W}_{\text{3D}}$ and syntax-covariant variants).
- **Exact Invariants:** $0 \le \mathcal{W}_D < 1$; zero on edgeless graphs and undistorted paths; isomorphism-invariant; strictly monotone in $\delta_T(e)$ and $\delta_T(c)$; exact convex 2D+3D decomposition; smooth zero-discontinuity limit as $\mathcal{C}_{\text{3D}} \to \emptyset$.
- **Falsifiable Prediction:** Highest combined **5-fold Bemis-Murcko scaffold CV** AND **leave-one-tokenizer-out CV** across both `qm9_scaffold` and `qm9_c7h10o2`, eliminating the negative-sign `boltzmann_3d_distortion` artifact on rigid small molecules while retaining full sensitivity on folded/bridged/macrocyclic geometries.

---

## Phase 0 Completion & Clean Stage 2 Baseline Diagnostics (2026-12-09 22:53 IST)

- **Worker Branch:** `worker/raghav/w-s2-clean` (commit `7bac1c1`, pushed & merged into `main`, worktree removed).
- **Test Verification:** `149 passed, 0 failed` (`tests/invariants/` strictly untouched).
- **Verified Fixes:**
  1. Deleted all 16 `*smoke__*` artifacts; `stage3_autoresearch_input.parquet` now contains `844,068` pure `5e12` iso-FLOPs rows (`0` smoke rows, `0` zinc rows) across `12,925` unique molecules (`qm9_c7h10o2` + `qm9_scaffold`).
  2. Fixed `_is_xgb_row` & `attach_xgboost_baseline` in `experiments/diagnose_failures.py`: all `6,948` XGBoost rows detected and cleanly joined to **100% (`37,056 / 37,056`)** of `qm9_c7h10o2` Transformer rows (`excess_transformer_error` populated, excluded from Transformer regressions).
  3. Added within-`(dataset, target_name)` z-standardized targets (`abs_error_z`, `excess_transformer_error_z`), per-target (`gap`, `mu`, `r2`, `u0`), per-dataset, and per-architecture partial correlations (1,000 bootstrap resamples, controlling for `seq_len`, `fertility`, `n_heavy_atoms`).
  4. Hardened `experiments/download_datasets.py` (`_normalize_leakage_value` guarding `NaN`/`None` false-positive leakage + POSIX path normalization in `verify_only`) and pinned `torch==2.6.0+cu124` in `docs/FRIEND_GPU_RUNBOOK.md`.
  5. Re-ran `aggregate_results.py`, `diagnose_failures.py --n-bootstrap 1000`, and `plot_results.py` (all 8 figures `fig1`–`fig8` regenerated cleanly).
- **Crucial Scientific Finding from Clean Stage 2 Baseline (`stage2_summary.md`):**
  - **Simpson's Paradox & Sign-Flip on Electronic Targets:**
    - `gap` raw `abs_error` vs `ring_closure_stretch`: partial $\rho = -0.109\ [-0.123, -0.096]$ (confounded by acyclic vs cyclic intrinsic difficulty).
    - `gap` **`excess_transformer_error`** (subtracting XGBoost floor) vs `ring_closure_stretch`: **sign flips to $+0.048\ [+0.027, +0.072]$** ($n = 9,264$)!
    - `mu` **`excess_transformer_error`** vs `norm_bandwidth`: **sign flips to $+0.026\ [+0.005, +0.047]$** ($n = 9,264$)!
  - **All Legacy Pooled Metrics Are Negatively Confounded Across Topologies:** Pooled `abs_error_z` shows negative partial $\rho$ for `norm_edge_span` ($-0.041$), `norm_bandwidth` ($-0.076$), `ring_closure_stretch` ($-0.080$), and `boltzmann_3d_distortion` ($-0.028$) when pooling across acyclic vs cyclic molecules on `r2`/`u0` (where acyclic linear chains have large $\langle R^2 \rangle$ variance and zero ring closures).
  - **Implication for Stage 3 Evaluator Design:** Evaluating candidate functionals $\mathcal{W}$ MUST jointly measure:
    1. Out-of-fold **5-fold Bemis-Murcko scaffold CV** confound-controlled partial Spearman $\rho$ & partial $R^2$ (controlling for `seq_len`, `fertility`, `n_heavy_atoms`, AND evaluating both `abs_error_z` and `excess_transformer_error_z`),
    2. Out-of-fold **Leave-One-Tokenizer-Out (LOTO) CV**,
    3. **Within-molecule cross-tokenizer causal partial $\rho$** (holding molecule identity $G, C_{3D}$ fixed while varying ONLY the 1D tokenization across `canonical`, `rcm`, `randomized`, `adversarial`), which isolates pure causal spatial distortion free of cross-molecule property-scale confounding!
- **Roadblock Noted & Mitigated:** Unvectorized 243-scope × 1,000-bootstrap Spearman in `diagnose_failures.py` took ~20 min CPU. For Stage 3 autoresearch, `eval_stage3_metric.py` will precompute a read-only structural graph + 3D contact cache ONCE (`autoresearch/artifacts/stage3_graph_cache.pkl`) and use fast vectorized/rank-based partial correlations so each candidate evaluation runs in `< 10 seconds`!
