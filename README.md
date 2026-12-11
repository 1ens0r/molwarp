# molwarp

**Measuring and Mitigating Spatial Distortion in Molecular Tokenization for Language Models** (NeurIPS 2027)

`molwarp` is a Python package and research codebase providing:
1. `molwarp.measure` — exact 2D topological distortion, 3D Boltzmann-averaged conformational distortion, and the frozen Stage 3 MolWarp Spatial Distortion Functional $`\mathcal{W}^*`$ for molecular tokenizers.
2. `MolWarpTokenizer` — a $`100\%`$ bijective, deterministic, HuggingFace-compatible low-distortion molecular tokenizer requiring zero custom Transformer attention kernels.

---

## Final Mathematical Formula ($`\mathcal{W}^*`$)

The primary distortion metric actually implemented and frozen across `src/molwarp/measure.py` (`molwarp_distortion_W` / `_molwarp_w_from_arrays` / `compute_distortion`) and `autoresearch/candidate_metric.py` (`compute_w`) is the **3-parameter rational Spectral-Conformational Padé Distortion Functional** $`\mathcal{W}^*(G, C_{\text{3D}}, p)`$ with frozen constants $`(\beta, \rho, \lambda) = (4.0,\, 1.1,\, 5.0)`$.

### Complete Equations

Let $`G = (V, E)`$ be the **heavy-atom molecular graph** (implicit/explicit hydrogens excluded from $`V`$), with $`n = \lvert V \rvert`$ heavy atoms, ring-bond subset $`E_{\text{ring}} \subseteq E`$, shortest-path hop matrix $`d_G(u, v)`$, token sequence $`T = (t_0, \dots, t_{L-1})`$ of length $`L = \lvert T \rvert`$ (including all syntax tokens), and deterministic atom-to-token index map $`p : V \to \{0, \dots, L-1\}`$ produced by `align_atoms_to_tokens`.

**(1) Excess Non-Adjacent Token Stretch**

```math
\delta_T(u, v) = \max\!\big(0,\ \lvert p(u) - p(v) \rvert - 1\big) \tag{1}
```

**(2) Rational Padé Stretch Potentials**

```math
\psi_\rho^{(1)}(\delta) = \frac{\delta}{\delta + \rho}, \qquad \psi_\rho^{(2)}(\delta) = \frac{\delta^2}{\delta^2 + \rho^2} \tag{2}
```

**(3) 2D Covalent Channel**

```math
c_e = \big(1 + \beta\,\mathbf{1}[e \in E_{\text{ring}}]\big)\cdot\max\!\big(\operatorname{bo}(e),\, 1\big) \tag{3a}
```

```math
\phi_e(\delta_e) = \begin{cases}
\psi_\rho^{(1)}(\delta_e) & \text{if } e \in E_{\text{ring}} \\[6pt]
\psi_\rho^{(2)}(\delta_e) + \lambda\,\psi_\rho^{(1)}(\delta_e) & \text{if } e \notin E_{\text{ring}}
\end{cases} \tag{3b}
```

```math
\mathcal{N}_{\text{2D}} = \sum_{e=(u,v) \in E} c_e\,\phi_e\!\big(\delta_T(u, v)\big), \qquad \mathcal{D}_{\text{2D}} = \sum_{e \in E} c_e \tag{3c}
```

**(4) Boltzmann-Averaged 3D Interatomic Distances ($`T = 298.15\text{ K}`$)**

Over conformer ensemble $`\{C_m\}_{m=1}^{M}`$ with force-field energies $`\{E_m\}_{m=1}^{M}`$ ($`\text{kcal/mol}`$) and $`E_{\min} = \min_{1 \le j \le M} E_j`$:

```math
w_m = \frac{\exp\!\big(-(E_m - E_{\min})/(k_B T)\big)}{\sum_{j=1}^{M} \exp\!\big(-(E_j - E_{\min})/(k_B T)\big)}, \qquad \bar{r}_{uv} = \sum_{m=1}^{M} w_m\,\big\lVert \mathbf{x}_u^{(m)} - \mathbf{x}_v^{(m)} \big\rVert_2 \tag{4}
```

**(5) 3D Conformational Folding Channel**

Over all connected non-bonded heavy-atom pairs $`P_{\ge 2} = \big\{(u, v) : u < v,\ d_G(u, v) \ge 2,\ \bar{r}_{uv} > 10^{-6}\text{ Å},\ \bar{r}_{uv}\text{ finite}\big\}`$:

```math
w_{uv}^{\text{3D}} = \lambda \left(\frac{d_G(u, v)}{\bar{r}_{uv}}\right)^{4} \tag{5a}
```

```math
\mathcal{N}_{\text{3D}} = \sum_{(u,v) \in P_{\ge 2}} w_{uv}^{\text{3D}}\,\psi_\rho^{(2)}\!\big(\delta_T(u, v)\big), \qquad \mathcal{D}_{\text{3D}} = \sum_{(u,v) \in P_{\ge 2}} w_{uv}^{\text{3D}} \tag{5b}
```

**(6) Unified Padé Partition Functional (Final $`\mathcal{W}^*`$)**

```math
\mathcal{N} = \mathcal{N}_{\text{2D}} + \mathcal{N}_{\text{3D}}, \qquad \mathcal{D} = \mathcal{D}_{\text{2D}} + \mathcal{D}_{\text{3D}} \tag{6a}
```

```math
\mathcal{W}^*(G, C_{\text{3D}}, p) = \begin{cases}
\dfrac{\mathcal{N}}{\mathcal{N} + \mathcal{D}} & \text{if } n \ge 2,\ L \ge 2,\ \mathcal{D} > 0,\ \mathcal{N} \ge 0\text{ finite} \\[8pt]
0 & \text{otherwise}
\end{cases} \tag{6b}
```

**(7) Normalized Energy Decomposition & Reported Sub-Scores**

For $`\mathcal{D}_{\text{2D}} > 0`$ and $`\mathcal{D}_{\text{3D}} > 0`$, define $`\bar{\mathcal{E}} = \mathcal{N}/\mathcal{D}`$, $`\bar{\mathcal{E}}_{\text{2D}} = \mathcal{N}_{\text{2D}}/\mathcal{D}_{\text{2D}}`$, $`\bar{\mathcal{E}}_{\text{3D}} = \mathcal{N}_{\text{3D}}/\mathcal{D}_{\text{3D}}`$, and $`\alpha_{\text{3D}} = \mathcal{D}_{\text{3D}}/(\mathcal{D}_{\text{2D}} + \mathcal{D}_{\text{3D}})`$:

```math
\bar{\mathcal{E}} = (1 - \alpha_{\text{3D}})\,\bar{\mathcal{E}}_{\text{2D}} + \alpha_{\text{3D}}\,\bar{\mathcal{E}}_{\text{3D}}, \qquad \mathcal{W}^* = \frac{\bar{\mathcal{E}}}{1 + \bar{\mathcal{E}}} \tag{7a}
```

```math
\mathcal{W}^*_{\text{2D}} = \frac{\bar{\mathcal{E}}_{\text{2D}}}{1 + \bar{\mathcal{E}}_{\text{2D}}} \in \left[0,\ \tfrac{6}{7}\right), \qquad \mathcal{W}^*_{\text{3D}} = \frac{\bar{\mathcal{E}}_{\text{3D}}}{1 + \bar{\mathcal{E}}_{\text{3D}}} \in \left[0,\ \tfrac{1}{2}\right), \qquad \mathcal{W}^* \in \left[0,\ \tfrac{6}{7}\right) \tag{7b}
```

### Complete Parameter, Variable & Constant Reference

| Symbol | Code Identifier / Value | Meaning & Project Role | Units | Domain / Range / Constraints | How Obtained / Calculated | Key Assumptions |
|---|---|---|---|---|---|---|
| $`G = (V, E)`$ | `_heavy_local_graph(mol)` | Heavy-atom covalent molecular graph; $`E_{\text{ring}} \subseteq E`$ are ring bonds | Discrete graph | $`n = \lvert V \rvert \in \mathbb{Z}_{\ge 0}`$; $`E \subseteq \binom{V}{2}`$ | Extracted from RDKit `mol` excluding `AtomicNum == 1` (`_heavy_indices`); ring flag via `bond.IsInRing()` | Implicit/explicit hydrogens are excluded from $`V`$; disconnected components are allowed |
| $`T, L`$ | `tokens`, `seq_len` | Linearized 1D token sequence and its full length including syntax tokens | Tokens | $`L \in \mathbb{Z}_{\ge 0}`$; $`n \le 1`$ or $`L \le 1 \Rightarrow \mathcal{W}^* = 0`$ | Returned by tokenizer `encode(mol)` (`_normalise_tokens`) | Zero-atom syntax tokens `(`, `)`, digits, bonds, stereo glyphs inflate $`\lvert p(u) - p(v) \rvert`$ |
| $`p(v)`$ | `token_index[atom]` (`token_pos`) | Index of the token emitting heavy atom $`v`$ | Token index | $`\{0, \dots, L-1\}`$ (stored as `float64` in kernel) | `align_atoms_to_tokens(mol, tokens)` via RDKit subgraph isomorphism (`useChirality=True` with symmetry fallback) | Multi-atom tokens assign identical $`p(u) = p(v) = k`$ to all atoms inside token $`k`$ (zero intra-token stretch) |
| $`\delta_T(u, v)`$ | `delta` / `pair_delta` | Excess non-adjacent token separation beyond immediate adjacency (offset $`= 1`$) | Tokens | $`[0, \max(0, L-2)]`$; integer for standard alignments | $`\max(0,\, \lvert p(u) - p(v) \rvert - 1)`$ | Immediate neighbors ($`\lvert p(u) - p(v) \rvert \le 1`$) incur zero distortion penalty |
| $`\rho`$ | `MOLWARP_W_RHO = 1.1` | Characteristic Padé stretch half-saturation horizon | Tokens | $`\rho > 0`$ (guarded: $`\rho \le 0`$ or non-finite $`\Rightarrow \mathcal{W}^* = 0`$) | Frozen Stage 3 autoresearch hyperparameter (`measure.py:50`) | Controls saturation scale of both $`\psi_\rho^{(1)}`$ (at $`\delta = \rho`$, $`\psi = 0.5`$) and $`\psi_\rho^{(2)}`$ |
| $`\psi_\rho^{(1)}, \psi_\rho^{(2)}`$ | `linear`, `quadratic` | Linear ($`p = 1`$) and quadratic ($`p = 2`$) rational Padé stretch kernels | Dimensionless | $`[0, 1)`$ for all $`\delta \ge 0,\ \rho > 0`$ | $`\delta / (\delta + \rho)`$ and $`\delta^2 / (\delta^2 + \rho^2)`$ | Smooth, strictly increasing, bounded saturating distortion penalties without transcendental functions |
| $`\beta`$ | `MOLWARP_W_BETA = 4.0` | Topological ring-bond importance premium | Dimensionless | $`\beta \ge 0`$ (frozen at $`4.0`$) | Frozen Stage 3 hyperparameter (`measure.py:49`) | Every bond with `bond.IsInRing() == True` receives a $`1 + \beta = 5\times`$ weight multiplier (not restricted to closure edges) |
| $`\operatorname{bo}(e)`$ | `bond.GetBondTypeAsDouble()` | Covalent bond order entering $`c_e = (1 + \beta\mathbf{1}_{\text{ring}})\max(\operatorname{bo}(e), 1)`$ | Dimensionless | Typically $`\{1.0, 1.5, 2.0, 3.0\}`$; floored at $`1.0`$ | RDKit `GetBondTypeAsDouble()` (aromatic bonds return $`1.5`$) | Floor $`\max(\operatorname{bo}(e), 1)`$ guarantees $`c_e \ge 1 > 0`$ even for dative/zero-order bonds |
| $`c_e`$ | `edge_weight` | Per-bond topological weight in $`\mathcal{N}_{\text{2D}}, \mathcal{D}_{\text{2D}}`$ | Dimensionless | $`c_e \ge 1`$ ($`c_e \in [1, 15]`$ for standard organic bonds) | Eq. (3a) from `ring` and `order` | Strictly positive for every heavy-atom covalent edge |
| $`\lambda`$ | `MOLWARP_W_LAM = 5.0` | Unified coupling constant: dual-scale non-ring linear weight ($`\eta = \lambda`$) AND 3D channel weight | Dimensionless in $`\phi_e`$; implicitly $`\text{Å}^4`$ in $`w_{uv}^{\text{3D}}`$ | $`\lambda \ge 0`$ (frozen at $`5.0`$) | Frozen Stage 3 hyperparameter (`measure.py:51`; ties $`\eta = \lambda`$) | **Scale assumption:** because $`(d_G/\bar{r}_{uv})^4`$ has units $`\text{Å}^{-4}`$, $`\lambda = 5.0`$ assumes $`\bar{r}_{uv}`$ is measured in Ångströms |
| $`\phi_e(\delta_e)`$ | `phi` | Per-bond stretch potential distinguishing ring vs. non-ring covalent bonds | Dimensionless | Ring: $`[0, 1)`$; non-ring: $`[0, 1 + \lambda) = [0, 6)`$ | Eq. (3b): $`\psi_\rho^{(1)}`$ for ring bonds, $`\psi_\rho^{(2)} + \lambda\psi_\rho^{(1)}`$ for non-ring bonds | Ring bonds saturate linearly while stretched acyclic/linker bonds receive combined linear + quadratic penalty |
| $`M, \text{seed}`$ | `n_confs = 5`, `seed = 42` | Number of 3D conformers and ETKDGv3 PRNG seed | Count / integer | $`M \ge 1`$ (`measure.py` / Track A default $`M = 5`$; Stage 3 eval default $`M = 3`$) | Uses pre-existing conformers if present, else RDKit `ETKDGv3` (`useRandomCoords=True` fallback) + MMFF94s/UFF (`maxIts=200`) | Conformer coordinates vary slightly ($`\sim 10^{-4}`$ in $`\mathcal{W}^*`$) across RDKit builds; pre-existing conformers evaluate distance on input coords vs. energy on an `AddHs` minimized copy |
| $`k_B T`$ | `KB_T_KCAL = 0.5924849497` | Thermal energy at $`T = 298.15\text{ K}`$ ($`R \cdot T`$) for Boltzmann weights $`w_m`$ | $`\text{kcal/mol}`$ | Positive physical constant | $`298.15 \times 0.00198720425864083`$ (`measure.py:42`) | Assumes canonical Boltzmann ensemble at $`298.15\text{ K}`$ with MMFF94s/UFF energies $`E_m`$ in $`\text{kcal/mol}`$ |
| $`\bar{r}_{uv}`$ | `r_bar` (`mean_distances`) | Boltzmann-averaged 3D Euclidean interatomic distance between heavy atoms $`u, v`$ | Ångströms ($`\text{Å}`$) | $`\bar{r}_{uv} > 10^{-6}\text{ Å}`$, finite | Eq. (4) via `compute_boltzmann_3d_distances`; cast `float32 -> float64` to match Stage 3 cache | Pairs with $`\bar{r}_{uv} \le 10^{-6}\text{ Å}`$, non-finite $`\bar{r}_{uv}`$, or conformer generation failure are excluded (3D channel degrades to $`0`$) |
| $`d_G(u, v)`$ | `dist_2d` | Shortest-path hop distance between heavy atoms $`u, v`$ on $`G`$ | Graph hops (dimensionless) | $`\mathbb{Z}_{\ge 0}`$ if connected; $`-1`$ if disconnected | All-pairs BFS on heavy-atom adjacency (`_bfs_distances`) | Only connected non-bonded pairs ($`d_G \ge 2`$) enter $`P_{\ge 2}`$; inter-fragment pairs ($`d_G = -1`$) are excluded |
| $`w_{uv}^{\text{3D}}`$ | `pair_weight` | 3D folding importance weight for pair $`(u, v) \in P_{\ge 2}`$ (exponent $`q = 4`$) | $`\text{Å}^{-4} \times \text{units}(\lambda)`$ | $`(0, \infty)`$ (no upper cap beyond $`\bar{r}_{uv} > 10^{-6}\text{ Å}`$) | Eq. (5a): $`\lambda \left(d_G(u,v) / \bar{r}_{uv}\right)^4`$ | Emphasizes pairs that are topologically distant ($`d_G`$ large) yet spatially close ($`\bar{r}_{uv}`$ small), unifying 1,3-angles, 1,4-torsions, and through-space contacts |
| $`\mathcal{N}, \mathcal{D}, \bar{\mathcal{E}}, \alpha_{\text{3D}}`$ | `numerator`, `denominator`, `energy_*` | Combined numerator, denominator, normalized distortion energy $`\mathcal{N}/\mathcal{D}`$, and 3D weight fraction | Dimensionless (under $`\text{Å}`$ convention) | $`\mathcal{N} \ge 0`$, $`\mathcal{D} \ge 0`$, $`\bar{\mathcal{E}} \in [0, 6)`$, $`\alpha_{\text{3D}} \in [0, 1]`$ | Eqs. (3c), (5b), (6a), (7a) | $`\bar{\mathcal{E}}`$ is a normalized rational score (metaphorically termed "free energy" in code), not a thermodynamic free energy |
| $`\mathcal{W}^*, \mathcal{W}^*_{\text{2D}}, \mathcal{W}^*_{\text{3D}}`$ | `molwarp_distortion_W`, `molwarp_w_2d`, `molwarp_w_3d` | Final unified distortion score and its 2D / 3D channel Padé transforms | Dimensionless | $`\mathcal{W}^*, \mathcal{W}^*_{\text{2D}} \in [0, 6/7)`$; $`\mathcal{W}^*_{\text{3D}} \in [0, 1/2)`$ | Eqs. (6b) & (7b); `molwarp_distortion_W` additionally clamped via `min(1.0, max(0.0, w))` (`w_2d`/`w_3d` are inherently bounded) | Lower is less distorted; by concavity of $`x/(1+x)`$, $`\mathcal{W}^* \ge (1-\alpha_{\text{3D}})\mathcal{W}^*_{\text{2D}} + \alpha_{\text{3D}}\mathcal{W}^*_{\text{3D}}`$ (sub-scores are **not** additive components of $`\mathcal{W}^*`$) |

### Component Contributions & Code Usage

- **2D Covalent Channel ($`\mathcal{N}_{\text{2D}}, \mathcal{D}_{\text{2D}}`$):** Penalizes splitting covalently bonded atoms across non-adjacent tokens ($`\delta_T > 0`$). Ring bonds carry a $`5\times`$ weight premium ($`1 + \beta = 5`$) with linear saturation $`\psi_\rho^{(1)}`$, while non-ring bonds use $`\psi_\rho^{(2)} + 5\psi_\rho^{(1)}`$ so severe branch/linker stretch increases $`\bar{\mathcal{E}}_{\text{2D}}`$ up to $`6`$.
- **3D Conformational Channel ($`\mathcal{N}_{\text{3D}}, \mathcal{D}_{\text{3D}}`$):** Weights every connected non-bonded heavy-atom pair ($`d_G \ge 2`$) continuously by $`\lambda (d_G/\bar{r}_{uv})^4`$ without a discontinuous distance cutoff, penalizing through-space separation via $`\psi_\rho^{(2)}`$.
- **Padé Partition Fusion ($`\mathcal{N}/(\mathcal{N}+\mathcal{D})`$):** Maps $`\bar{\mathcal{E}} \in [0, 6)`$ monotonically onto $`[0, 6/7) \subset [0, 1)`$ with exact zero distortion on single-atom/edgeless graphs and on undistorted 2D linear paths with empty 3D contacts (for 3D-populated linear paths, $`\mathcal{W}^*_{\text{2D}} = 0`$ while $`\mathcal{W}^*_{\text{3D}}`$ may remain positive).
- **Implementation Entry Points:**
  - `molwarp.measure.molwarp_distortion_W(mol, tokens, ...)` (`src/molwarp/measure.py:910`) computes `{"molwarp_distortion_W", "molwarp_w_2d", "molwarp_w_3d"}` via `_molwarp_w_from_arrays` (`src/molwarp/measure.py:822`), verified to agree to $`0.0`$ with `autoresearch/candidate_metric.py::compute_w`.
  - `molwarp.measure.compute_distortion(mol, tokens, ...)` (`src/molwarp/measure.py:1070`) returns $`\mathcal{W}^*`$, $`\mathcal{W}^*_{\text{2D}}`$, $`\mathcal{W}^*_{\text{3D}}`$ alongside all $`12`$ legacy 2D/3D diagnostic metrics.
  - `MolWarpTokenizer` (`src/molwarp/tokenizer.py`) scores candidate atom-traversal orderings with a fast vectorized proxy of $`\mathcal{W}^*`$ and applies optimal min-token DP lexing over its $`512`$-token closed static vocabulary ($`\le 2`$ heavy atoms/token).

### Lean 4 Formal Verification

- **Toolchain:** Pinned at `leanprover/lean4:v4.36.0` in [formal/lean-toolchain](formal/lean-toolchain) (pure `Init`, zero Mathlib dependencies).
- **Exact Verification Command:**
  ```bash
  lean formal/MolWarpMetric.lean
  ```
- **Verified Result:** `lean formal/MolWarpMetric.lean` exits with code `0` (**0 errors, 0 warnings**). A separate kernel axiom audit appending `#print axioms` for all $`11`$ headline theorems exits with code `0` and confirms **0 `sorryAx`**, **0 `Classical.choice`**, and **0 custom axioms** (only standard Lean kernel axioms `[propext]` / `[propext, Quot.sound]`).
- **Proved Theorems in [formal/MolWarpMetric.lean](formal/MolWarpMetric.lean):**
  1. `molwarpW_nonneg`: $`0 \le \mathcal{W}^*`$
  2. `molwarpW_lt_one` / `molwarpW_le_one`: $`\mathcal{W}^* < 1`$ when $`\mathcal{D} > 0`$, and $`\mathcal{W}^* \le 1`$ unconditionally
  3. `molwarpW_edgeless_zero` / `molwarpW_path_2d_zero`: $`\mathcal{W}^* = 0`$ on empty `(edges=[], contacts=[])` graphs and on undistorted 2D paths with empty contacts
  4. `molwarpW_relabel_invariant`: exact definitional invariance under vertex relabeling $`\sigma : V \to W`$ with $`p' \circ \sigma = p`$
  5. `molwarpW_mono_stretch`, `molwarpW_strict_mono_edge_stretch`, `molwarpW_strict_mono_contact_stretch`: weak monotonicity under span expansion, and strict increase when any positively weighted covalent bond or positively weighted 3D contact strictly stretches
  6. `freeEnergy_convex_decomp` / `molwarpW_eq_pade_freeEnergy`: exact convex decomposition of $`\bar{\mathcal{E}}`$ and identity $`\mathcal{W}^* = \bar{\mathcal{E}}/(1+\bar{\mathcal{E}})`$
- **Formalization Boundary (What Lean Does *Not* Verify):** `formal/MolWarpMetric.lean` verifies the exact `NNRat` Padé/stretch algebra over `Nat`-valued token indices $`p : V \to \mathbb{N}`$ and abstract `NNRat` weights (`CovEdge.weight > 0`, `Contact3D.weight >= 0`). It does **not** formalize floating-point rounding (`float32`/`float64`), RDKit conformer/Boltzmann generation, the specific $`c_e = (1 + \beta\mathbf{1}_{\text{ring}})\max(\operatorname{bo}, 1)`$ or $`w_{uv}^{\text{3D}} = \lambda (d_G/\bar{r}_{uv})^4`$ weight constructions, or tokenizer bijection/anti-degeneracy rules.

### Limitations & Open Verification Notes

1. **Unit-Scale Dependence of $`\mathcal{W}^*`$:** Because $`(d_G/\bar{r}_{uv})^4`$ carries units of $`\text{Å}^{-4}`$ while $`c_e`$ is dimensionless, $`\lambda = 5.0`$ implicitly carries units of $`\text{Å}^4`$. Rescaling coordinates (e.g., $`\text{Å} \to \text{nm}`$) leaves $`\mathcal{W}^*_{\text{3D}}`$ invariant but shifts the 2D/3D mixing ratio and $`\mathcal{W}^*`$.
2. **Fertility Coupling & Anti-Degeneracy Guard:** Across the $`13`$-tokenizer benchmark, $`\mathcal{W}^*`$ correlates strongly with fertility ($`r = 0.986`$), and a degenerate whole-molecule single token yields $`\mathcal{W}^* = 0`$ because $`\delta_T = 0`$ for all pairs. `MolWarpTokenizer` and `autoresearch/eval_track_a.py` now both programmatically enforce the external anti-degeneracy contract ($`\le 2`$ heavy atoms/token, closed $`512`$-token vocabulary, fail-closed), rather than embedding a penalty inside $`\mathcal{W}^*`$.
3. **2D-Only Degradation on 3D Failure (Now Audited):** If conformer generation fails in `compute_distortion` / `molwarp_distortion_W`, $`\bar{r}_{uv}`$ defaults to zero so $`P_{\ge 2} = \emptyset`$ and $`\mathcal{W}^*`$ falls back to $`\mathcal{W}^*_{\text{2D}}`$. `compute_distortion` now explicitly surfaces `conformer_3d_valid` ($`0.0`$/$`1.0`$) and `conformer_n_confs` audit keys so 2D-only fallbacks are never silent, and pre-existing conformers evaluate single-point energies (`minimize=False`) on exact input coordinates.
4. **Stage 3 vs. Track A Conformer Count:** Stage 3 hyperparameter selection defaulted to `n_confs = 3` (`eval_stage3_metric.py`, now recorded as `conformer_n_confs` in graph cache metadata), whereas `measure.py` and `eval_track_a.py` default to `n_confs = 5`.
5. **Untested Causal Claim for `MolWarpTokenizer` & Baseline Fidelity:** Downstream iso-FLOPs LM validation currently covers fixed-vocab orderings and earlier baselines (Stage 5 GPU runs for `MolWarpTokenizer` are ready to execute via [docs/FRIEND_STAGE5_HANDOFF.md](docs/FRIEND_STAGE5_HANDOFF.md)). `src/molwarp/baselines.py` now implements real SAFE dot-separated fragment encoding (`SafeTokenizer`) and distinct zero-leakage merge policies for `spe`, `ape`, and `smirk_gpe` (note that the previously committed `stage4_tokenizer_benchmark.csv` predates this baseline upgrade).
6. **Remaining Governance Action (`tests/invariants/`):** GitHub Actions CI (`.github/workflows/ci.yml`: `pytest` + pinned Lean 4.36.0 zero-`sorryAx` verification) is now active on `main`. The frozen `tests/invariants/` suite still needs to be committed directly by a human maintainer (agent write access to `tests/invariants/` is intentionally blocked by the local deny rule) to unblock `autoresearch/eval_track_b.py`.

---

## Project Progress

*Updated after every completed wave. All numbers are generated by version-controlled scripts from raw JSON/CSV artifacts (zero hand-edited numbers).*

### Done
- [x] **Stage 0 — Literature Review, SOTA Separation & Gate 0 (`docs/SOTA_AND_NOVELTY.md`):** Cataloged 21 molecular tokenization/serialization/foundation-LM families through 2026, strictly separated literature-reported benchmarks (Table A) from protocol-matched reproductions (Table B), and dropped cosmetic deltas (pure graph reordering and standalone atomic brackets) as novelty claims.
- [x] **Forensic Audit of Prior Versions (`docs/PRE_RUN_AUDIT.md`, `experiments/results/phase4/`):** Confirmed frozen $W^*$ v1 correlates `+0.965` with fertility with negative partial correlation (`-0.091` to `-0.332`), frozen `MolWarpTokenizer` v1 fails bijection on `9/2,000` ZINC250k and `14/2,000` Macrocycles (`Cl -> C[UNK]`), and Act II heuristic $W_{\text{v2}}$ **failed KC3** (`LOTO R^2 = -0.486`) while violating relabeling invariance via hardcoded ring constants. Frozen v1 files, `tests/invariants/`, and `data/locked_test/` remain strictly untouched.
- [x] **Stage 1 — First-Principles Serialization Distortion Theory & Gate 1 (`docs/THEORY.md`, `src/molwarp/measure_v3.py`, `src/molwarp/baselines_v3.py`):** Derived parameter-free Level 1 Structural Causal Working Memory ($\mathcal{M}_{\text{mem}}, \mathcal{M}_{\text{cut}}$ with pathwidth/cutwidth/MinLA bounds) and Level 2 Atom-Horizon Causal Serialization Complexity ($\mathcal{S}_w$, exact Witten-Bell atom-step backoff, proven relabeling/unit/asymptotic-syntax invariance). Logged initial `S_2` Gate 1 **FAIL** (`experiments/results/stage1_v3/`, caused by scaffold-sorted QM9 head-slicing + $w=2$ scaffold-prefix overfitting), redesigned strictly on a train-carved selection split to 1-bond horizon $\mathcal{S}_1$, and **PASSED Gate 1 (6/6 criteria)** across `22` tokenizers × `3` datasets × `3` seeds (`198` runs, `experiments/results/stage1_v3_clean/`): tokenizer-clustered partial Spearman controlling `fertility + seq_len` = `+0.796 [0.464, 0.895]` (dataset-controlled `+0.696 [0.366, 0.858]`), 22-fold solo LOTO $R^2 = +0.708$ (`+0.782` with controls), positive LODO on ZINC250k (`+0.446`) and Macrocycles (`+0.409`).
- [x] **Stage 2 — `MolWarpV3Tokenizer`, 266k Bijection Verification & 10-Seed 1.23M CPU Pilot (`src/molwarp/tokenizer_v3.py`, `experiments/results/stage2_v3/`):** Derived `MolWarpV3Tokenizer` (canonical DFS + LIFO ring-stack `<RO>/<RC:k>` + atomic brackets with OpenSMILES fallback + zero-constant Mutual-Information `C*PMI` glyph-safe merging). Verified **`266,511/266,511` (`100.0000%`)** exact InChIKey bijection and `0` UNK across QM9 (`112,745`), ZINC250k (`124,777`), and Macrocycles (`28,989`), guarding against RDKit `2026.09.3`'s period-2 non-idempotent canonicalization bug on 26 bridged QM9 cages. Ran 555 train-carved selection-split runs (full vocab sweeps $V \in \{256..4096\}$ + fair LR/batch-tokens grid across all 22 arms including DeepSMILES and true Ucak Atom-in-SMILES), then executed the frozen **990-run 10-seed `1.23M`-body-param CPU pilot** (`iso-FLOPs` + `iso-data`): **Gate 2 PASS (`3/3` datasets)** with `molwarp_v3_mi_uncap` improving over the single best-tuned external baseline by `+0.3838 bpa` (`+8.22` seed-std, Holm $p=3.68\times 10^{-8}$) on QM9, `+0.2490 bpa` (`+5.00` seed-std, $p=1.04\times 10^{-5}$) on ZINC250k, and `+0.4733 bpa` (`+10.85` seed-std, $p=6.28\times 10^{-9}$) on Macrocycles, alongside unconfounded 2×2 ring×bracket gains of `-0.38` to `-0.55 bpa` from pure LIFO alone. Power analysis fixed primary Colab seed count at `6` seeds.
- [x] **Stages 3 & 4 — Frozen Colab Protocol, One-Shot Manifest & Self-Contained Runner (`docs/PROTOCOL.md`, `docs/PRERUN_PLAN.md`, `experiments/manifest.json`, `scripts/colab_oneshot.py`, `notebooks/molwarp_oneshot.ipynb`):** Hash-pinned 6 leak-free Bemis-Murcko MoleculeNet scaffold splits (`data/processed/moleculenet/manifest.json`), built MOSES/GuacaMol evaluation (`src/molwarp/eval_generation.py`), generated `410`-run priority-ordered Colab manifest (`~8.74 h` A100 / `~17.47 h` L4 / `135`-run `~7.83 h` T4 fallback), and unit-tested Drive checkpoint/resume, Gate 3 smoke-test budget guard, and single-shot locked-test quarantine.

### In Progress
- **Google Colab One-Shot GPU Execution (`notebooks/molwarp_oneshot.ipynb`, `experiments/manifest.json`):** Ready to execute on Colab GPU (local host is CPU-only): Gate 3 5-minute smoke test -> priority-ordered `10M`/`30M` dual-parity matrix (ZINC250k + 10k MOSES/FCD, Macrocycles OOD, QM9 scaffold + `C7H10O2`, 6 MoleculeNet scaffold splits, PE probes) -> deterministic Table B generation -> single-shot `data/locked_test/` evaluation.

### To Do
- [ ] **Execute Gate 3 Smoke Test & One-Shot Colab Run:** Open `notebooks/molwarp_oneshot.ipynb` in Colab, verify `GATE3_SMOKE_SUMMARY.json` passes within GPU budget, and run the priority-ordered queue with automatic Drive checkpointing.
- [ ] **Single-Shot Locked Test & Final Table B:** Tag the final frozen commit, run `--mode locked_test_final --confirm-frozen-tag` once, and regenerate camera-ready Table B via `scripts/generate_paper_tables.py --colab-dir <DRIVE_DIR>`.
- [ ] **Commit Frozen `tests/invariants/` Suite (Human Maintainer Action):** Review and commit proposed invariant tests (agents are prohibited from writing to `tests/invariants/`).

---

## Repository Structure (For Humans & LLM Agents)

Core directories include a local `README.md` describing their files, contracts, and run commands:

```text
molwarp/
├── GEMINI.md                     # Orchestrator (PI) rules & review gates
├── AGENTS.md                     # Worker & scientific invariant contract
├── HANDOFF.md                    # Concise status & Colab execution runbook
├── pyproject.toml / uv.lock      # Reproducible Python 3.11+ environment (uv)
├── notebooks/
│   └── molwarp_oneshot.ipynb     # Single-entrypoint Google Colab launcher (Drive checkpoint/resume)
├── scripts/
│   ├── colab_oneshot.py          # Self-contained priority-ordered one-shot runner (Gate 3 smoke + full + fallback_t4 + locked_test)
│   └── generate_paper_tables.py  # Deterministic Markdown tables & figures from raw JSON/CSV logs
├── formal/                       # Lean 4 proofs (MolWarpMetric.lean, V2CausalMemory.lean, lean-toolchain v4.36.0)
├── docs/                         # SOTA_AND_NOVELTY.md, THEORY.md, PROTOCOL.md, PRERUN_PLAN.md, PRE_RUN_AUDIT.md
├── src/molwarp/                  # Core package: measure_v3, tokenizer_v3, baselines_v3, eval_generation, flops, models/ (plus frozen v1)
├── experiments/
│   ├── manifest.json             # Frozen 410-run Tier 1 Colab execution manifest (+ 135-run T4 fallback)
│   ├── build_colab_manifest.py   # Deterministic manifest generator from selection freeze & power analysis
│   ├── prepare_moleculenet.py    # Zero-leakage 80/10/10 Bemis-Murcko MoleculeNet splitter
│   ├── results/                  # Raw Stage 1 (stage1_v3_clean/), Stage 2 (stage2_v3/), paper_tables_v3/
│   └── figures_v3/               # Deterministic Stage 1 & Stage 2 figures
└── tests/                        # 676 unit & axiom tests (tests/invariants/ frozen)
```

---

## Google Colab Setup & One-Shot Training Guide

The entire pre-registered GPU benchmark (`410` Tier 1 runs across ZINC250k + 10k MOSES/FCD, Macrocycles OOD, QM9 scaffold + `C7H10O2`, 6 MoleculeNet scaffold splits, `30M` scaling check, and RoPE/ALiBi/NoPE probes) is packaged into a **single idempotent Colab notebook** with automatic Google Drive checkpointing.

### Option A — Launch Directly in Google Colab (Recommended)

1. **Open the notebook in Colab:**
   - Direct link (branch `research/rigorous-v3`):
     `https://colab.research.google.com/github/1ens0r/molwarp/blob/research/rigorous-v3/notebooks/molwarp_oneshot.ipynb`
   - Or in Google Colab: **File -> Open notebook -> GitHub** -> paste `1ens0r/molwarp` -> select branch **`research/rigorous-v3`** -> open `notebooks/molwarp_oneshot.ipynb`.
2. **Select your GPU runtime:**
   - Go to **Runtime -> Change runtime type -> Hardware accelerator -> GPU**.
   - **Recommended:** **A100 40 GB** (`RUN_MODE = 'full'`, `BUDGET_HOURS = 12.0` — full `410`-run Tier 1 matrix takes `~8.7 h` in one session).
   - **L4 24 GB:** `RUN_MODE = 'full'`, `BUDGET_HOURS = 20.0` (`~17.5 h`, spans 2 sessions with automatic Drive resume) OR `RUN_MODE = 'fallback_t4'` (`~4.5 h`).
   - **T4 16 GB (Free / low quota):** `RUN_MODE = 'fallback_t4'`, `BUDGET_HOURS = 8.5` (`135` highest-priority runs in `~7.8 h`).
3. **Run Cell 1 (Mount Drive & Configure):**
   - Authorize Google Drive when prompted. All checkpoints, JSONL logs, generated SMILES, and `DONE.json` artifacts are written directly to `DRIVE_OUT_DIR` (`/content/drive/MyDrive/molwarp_oneshot_v3/<git_hash>_<manifest_sha>/`).
4. **Run Cell 2 (Clone, Install & Verify Data):**
   - Clones `1ens0r/molwarp` at `research/rigorous-v3`, installs `rdkit`, `selfies`, `pyarrow`, `scipy`, `scikit-learn`, `fcd_torch`, downloads/verifies all datasets (`download_datasets.py --verify-only` confirms `leakage=0`), and prepares the 6 zero-leakage MoleculeNet scaffold splits (`prepare_moleculenet.py --tier 1`).
5. **Run Cell 3 — Mandatory Gate 3 Smoke Test (~5 minutes):**
   - Runs 10 steps of **every** arm in `experiments/manifest.json` to measure real peak VRAM, tokens/s, and projected total GPU hours on your exact Colab GPU, writing `GATE3_SMOKE_SUMMARY.json` to Drive.
   - **Hard budget guard:** Exits with code `2` if any arm fails or if projected wall-clock hours exceed `BUDGET_HOURS`. If it halts on budget, switch `RUN_MODE = 'fallback_t4'` in Cell 1 before proceeding.
6. **Run Cell 4 — Execute the One-Shot Queue (Disconnect-Safe):**
   - Runs arms in strict priority order (`ZINC250k` -> `Macrocycles` -> `Iso-Data` -> `QM9` -> `MoleculeNet` -> `30M` scaling -> `PE probes`).
   - **If Colab disconnects or times out:** simply reconnect, re-run Cells 1–2 (to remount Drive and restore `/content/molwarp`), skip Cell 3, and re-run **Cell 4**. Completed `run_id`s are automatically skipped and any interrupted run resumes from `checkpoint_latest.pt` on Drive with exact optimizer, dataloader, RNG, and FLOPs state.
7. **Run Cell 5 — Regenerate Table B Deterministically:**
   - Runs `scripts/generate_paper_tables.py --colab-dir <DRIVE_OUT_DIR>` to produce `tableB_colab_reproduced.md` and `colab_oneshot_raw_results.csv` directly from raw `DONE.json` files.
8. **Run Cell 6 — Single-Shot Locked Test (EXACTLY ONCE at the End):**
   - Only after all validation runs finish and the final commit is tagged, uncomment Cell 6 (`--mode locked_test_final --confirm-frozen-tag`). It writes a write-once `LOCKED_TEST_COMPLETE.json` lockfile so `data/locked_test/` can never be evaluated twice.

### Option B — Run Manually from a Colab Terminal or Any CUDA Box

```bash
git clone -b research/rigorous-v3 https://github.com/1ens0r/molwarp.git
cd molwarp
pip install -q rdkit selfies pandas pyarrow scipy scikit-learn fcd_torch

# 1. Download & verify zero-leakage datasets
python3 experiments/download_datasets.py
python3 experiments/download_datasets.py --verify-only
python3 experiments/prepare_moleculenet.py --tier 1

# 2. Gate 3 mandatory 5-minute smoke test (halts with exit 2 if projected hours > budget)
python3 scripts/colab_oneshot.py \
  --manifest experiments/manifest.json \
  --out-dir /content/drive/MyDrive/molwarp_oneshot_v3 \
  --mode smoke --smoke-steps 10 --budget-hours 12.0

# 3. Run full Tier 1 matrix (A100/L4) OR T4 fallback (~7.8h on T4 16GB)
python3 scripts/colab_oneshot.py \
  --manifest experiments/manifest.json \
  --out-dir /content/drive/MyDrive/molwarp_oneshot_v3 \
  --mode full --checkpoint-interval 250
# (For T4 16GB, replace `--mode full` with `--mode fallback_t4`)

# 4. Regenerate deterministic paper tables from raw Drive JSONs
python3 scripts/generate_paper_tables.py --colab-dir /content/drive/MyDrive/molwarp_oneshot_v3
```

---

## Local CPU Setup & Verification

```bash
git clone -b research/rigorous-v3 https://github.com/1ens0r/molwarp.git
cd molwarp
uv sync

# Run full unit & axiom test suite (676 tests)
uv run --no-sync pytest -q tests/

# Verify dataset integrity & zero leakage
uv run --no-sync python experiments/download_datasets.py --verify-only

# Regenerate local Stage 1 & Stage 2 tables and figures
uv run --no-sync python scripts/generate_paper_tables.py
```

See [docs/PROTOCOL.md](docs/PROTOCOL.md), [docs/PRERUN_PLAN.md](docs/PRERUN_PLAN.md), and [HANDOFF.md](HANDOFF.md) for the complete pre-registered statistical protocol, manifest table, and scientific assessment.

## License

Released under the MIT License. See [LICENSE](LICENSE) for details.
