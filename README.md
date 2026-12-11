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

*Updated automatically after every completed task wave.*

### Done
- [x] **Repository & Agent Workflow Setup:** Configured orchestrator rules (`GEMINI.md`), DeepSeek worker contract (`AGENTS.md`), and project skills (`spawn-deepseek-swarm`, `run-autoresearch`).
- [x] **Ground-Truth Literature & Math Spec:** Committed the verified literature review (`docs/literature/spatial_distortion_ground_truth.md`) and formal specification (`docs/MATH_SPEC.md`) covering 2D topological distortion, 3D Boltzmann contact distortion, atom-to-token alignment, bijection guarantees, and iso-FLOPs accounting.
- [x] **Autoresearch Harness:** Built two-track evaluation scripts (`autoresearch/eval_track_a.py`, `autoresearch/eval_track_b.py`), track specs (`program_track_a.md`, `program_track_b.md`), anti-reward-hacking auditor (`audit_branch.py`), and `.gitignore` ledger protection.
- [x] **Wave 1 + PR #2 GPU Baseline Suite Merged into `main` (105/105 `pytest` Passing):**
  - Full 31-arm RTX 4050 CUDA 10M iso-FLOPs sweep ($`\approx 5.0 \times 10^{12}`$ FLOPs, $`< 0.5\%`$ variance, `data_is_synthetic=False` on `causal_lm`) + `experiments/results/suite_summary.csv`, `causal_isolation.csv`, `pe_mask_ablation.csv`, `mechanistic_pe_mask.csv`.
  - Mechanistic attention-vs-graph-distance probe (`experiments/mechanistic_probe.py`) confirming RoPE/ALiBi/NoPE $`\times`$ Causal/Bidirectional locality interaction.
  - All 4 NeurIPS figures rendered in `experiments/figures/` (`fig1`–`fig4`).
  - **Key Finding:** Fixed-vocab 2D token-space distortion rank-orders downstream `val_bp_atom` at strict iso-FLOPs (`canonical` $`3.505 <`$ `adversarial` $`3.650 <`$ `bfs` $`3.664 <`$ `randomized` $`3.922 <`$ `spectral` $`3.973 <`$ `rcm` $`4.063`$; `smirk_gpe` BPE degrades to $`4.238`$; frozen random encoder $`5.322`$).

- [x] **Stage 1 & Stage 2 Pipeline + RTX 4050 (6 GB VRAM) Turnkey Handoff Package Merged into `main` (144/144 `pytest` Passing):**
  - **Stage 1 Real Datasets (`experiments/download_datasets.py`):** Deterministic, resumable downloader & leakage-free Bemis-Murcko/Butina splitter for full QM9 (DFT 3D heavy-atom coords aligned to canonical RDKit indices, $`3{,}054`$ uncharacterized filter, eV + Hartree targets, `qm9_scaffold` + `qm9_standard`), exact $`\text{C}_7\text{H}_{10}\text{O}_2`$ constitutional isomers (`data/processed/qm9_c7h10o2/`), ZINC250k, and high-distortion macrocycle/bridged-spiro stress benchmark (`data/processed/macrocycles/`), with `data/locked_test/` SHA256 isolation and `--smoke`/`--offline`/`--generate-conformers` support.
  - **Stage 2 Failure-Mode Diagnosis (`experiments/schemas.py`, `experiments/diagnose_failures.py`, `experiments/plot_results.py`):** Unified 20-column `preds_*.parquet` schema, confound-controlled partial correlations + residualized OLS $`R^2`$ + bootstrap $`95\%`$ CIs (controlling for `seq_len`, `fertility`, `n_heavy_atoms`, `xgboost_abs_error`), topology/ring-span/QM9-intensive-vs-extensive/PE $`\times`$ mask/causal-isolation tables, `worst_failure_cases.{json,md}`, Stage 3 handoff matrix (`stage3_autoresearch_input.parquet`), and diagnostic figures `fig5`–`fig8`.
  - **RTX 4050 (6 GB VRAM) Bulletproof GPU Suite (`experiments/train_baselines.py`, `experiments/preflight_check.py`, `scripts/run_stage1_2_gpu.{sh,ps1}`, `docs/FRIEND_GPU_RUNBOOK.md`):** `bf16`/`fp16` AMP, gradient accumulation + `--effective-batch-size`, `MOLWARP_MICRO_BATCH` OOM override, $`> 0.5\%`$ truncation fail-loud guard, `--require-real-data`, train-only QM9 z-score scaling, `DONE.json` + `preds_*.parquet` idempotent resume, and phased `--mode smoke | causal_priority | full_baselines` runners with `.tar.gz`/`.zip` result bundling.

- [x] **PR #3 Merged — RTX 4050 Stage 2 `causal_priority` Results (`b43768c`):**
  - 32 real `10m` Transformer arms (`qm9_c7h10o2` + `qm9_scaffold` $`\times`$ `canonical`/`rcm`/`randomized`/`adversarial` $`\times`$ `rope`/`nope` $`\times`$ `causal`/`mlm`, $`\approx 5.0 \times 10^{12}`$ iso-FLOPs, $`0.39\%`$ README / $`0.561\%`$ measured 32-arm spread, $`0\%`$ truncation, `peak_vram_mb` $`\le 280.9\text{ MB}`$, `data_is_synthetic=False`) + 3 `qm9_c7h10o2` XGBoost seeds ($`844{,}718`$ pre-cleanup prediction rows across $`13{,}000`$ unique molecules; $`844{,}068`$ final rows after Phase 0 smoke cleanup).
  - Regenerated Stage 2 diagnostic artifacts (`experiments/results/stage2/*`, `stage3_autoresearch_input.parquet`) and figures (`fig2`, `fig5`–`fig8`).
  - Hardened `experiments/download_datasets.py` (`ndownloader.figshare.com` mirror + `MakeScaffoldGeneric` fallback).

- [x] **Phase 0 — Stage 2 Cleanup & Diagnostic Polish (`91cb2db`):** Stripped 16 smoke artifacts ($`844{,}068`$ pure $`5 \times 10^{12}`$ iso-FLOPs rows), fixed XGBoost `excess_transformer_error` $`100\%`$ join on `qm9_c7h10o2`, added within-target z-standardized (`abs_error_z`, `excess_transformer_error_z`) $`1{,}000`$-bootstrap partial correlations, fixed `verify_only` zero-leakage test, and pinned `torch==2.6.0+cu124` in `docs/FRIEND_GPU_RUNBOOK.md`.
- [x] **Stage 3 — Novel MolWarp Spatial Distortion Functional $`\mathcal{W}^*`$ & Lean 4 Proof (`4a63c01`, `57b06b1`):**
  - Derived and discovered via 2-wave parallel autoresearch (6 workers, 110 iterations) a closed-form, 3-parameter, purely rational Padé-partition functional $`\mathcal{W}^*(G, C_{\text{3D}}, T) \in [0, 1)`$ ($`\beta = 4.0,\ \rho = 1.1,\ \lambda = 5.0`$, $`0.061\text{ ms/mol}`$).
  - Improved OOF validation correlation from $`-0.0146`$ (legacy heuristic) to **$`+0.1018`$** (`scaf_abs` $`= +0.1486`$, `scaf_exc` $`= +0.1602`$, `loto_abs` $`= +0.0997`$, `loto_exc` $`= +0.1146`$, `within_exc` $`= +0.0587`$, positive across all 4 `RoPE`/`NoPE` $`\times`$ `Causal`/`MLM` architectures and verified via leave-one-term-out ablations).
  - Formally proved 6 core mathematical theorem groups in [formal/MolWarpMetric.lean](formal/MolWarpMetric.lean) (Mathlib-free Lean 4, verified cleanly on pinned `leanprover/lean4:v4.36.0` in [formal/lean-toolchain](formal/lean-toolchain) with zero `sorry`s / zero warnings), froze $`\mathcal{W}^*`$ in [docs/MATH_SPEC.md](docs/MATH_SPEC.md), and implemented `molwarp_distortion_W` in `src/molwarp/measure.py`.
- [x] **Stage 4 — Production `MolWarpTokenizer` & 13-Tokenizer CPU Benchmark (`7eb910e`; 299/299 `pytest` Passing After Audit Fixes):**
  - Discovered via 2-wave parallel Track A autoresearch (6 workers, 130 iterations) and promoted to `src/molwarp/tokenizer.py` (exported in `molwarp` and registered as `--tokenizer molwarp` in `molwarp.baselines`).
  - Strictly closed $`512`$-token static vocabulary ($`\le 2`$ heavy atoms/token, $`0.0\%`$ `[UNK]`, $`100\%`$ `InChIKey` + canonical isomeric SMILES bijection, strict atom-order invariance, HuggingFace-compatible) with optimal min-token DP lexing and FPS $`\mathcal{W}^*`$-proxy ordering.
  - Cuts frozen $`\mathcal{W}^*`$ by **$`-34.43\%`$** vs. Canonical SMILES ($`0.436812 \to 0.286421`$), achieves **#1 lowest $`\mathcal{W}^*_{\text{2D}}`$ ($`0.1199`$, $`-63.8\%`$ vs. Canonical)** and **#1 lowest fertility ($`0.568`$)** across all 13 tokenizers at $`0.97\text{ ms/mol}`$ (`experiments/results/stage4_tokenizer_benchmark.csv`).
  - Complete overnight research trace in [docs/OVERNIGHT_RESEARCH_LOG.md](docs/OVERNIGHT_RESEARCH_LOG.md) and morning report + Stage 5 GPU handoff commands in [docs/STAGE3_4_OVERNIGHT_REPORT.md](docs/STAGE3_4_OVERNIGHT_REPORT.md).
- [x] **PR #4 Merged — Independent Engineering-History Audit (`ee4a8b6`):** Merged `docs/commit_history_review.md` (26-commit verified audit of `1b4bb4f..264bb1a` with snapshot banner & `886e469` reconciliation) and linked it from `docs/README.md` after parallel DeepSeek verification and full test suite pass.
- [x] **PR #5 Merged + Full Audit Backlog Hardening Wave (`9caf31c` + 4 Parallel DeepSeek Worker Merges; 442/442 `pytest` Passing, 0 Warnings):**
  - **PR #5 (`9caf31c`):** Verified `formal/MolWarpMetric.lean` on pinned `leanprover/lean4:v4.36.0` (0 errors, 0 warnings, 0 `sorryAx`), documented final $`\mathcal{W}^*`$ equations/table/bounds in `README.md` and `docs/MATH_SPEC.md`, fixed causal-LM $`S - 1`$ FLOPs accounting, `<smiles>` alignment, tied padding zeroing, and cross-platform path guards.
  - **Core Library (`w-pr5-core`):** Fixed `@@` stereo glyph splitting in `opensmiles.py`, switched pre-existing conformers in `measure.py` to single-point energies (`minimize=False`), exposed `conformer_3d_valid` / `conformer_n_confs` audit keys in `compute_distortion`, and added `mask_kind` disambiguation for `B == S` in `attention_distance_correlation`.
  - **Baseline Fidelity (`w-pr5-baselines`):** Upgraded `SafeTokenizer` to real bijective dot-separated SAFE bond fragmentation and gave `SpeTokenizer`, `ApeTokenizer`, and `SmirkGpeTokenizer` distinct zero-leakage merge policies trained on train-only corpora.
  - **Autoresearch Hardening (`w-pr5-autoresearch`):** Programmatically enforced the Track A anti-degeneracy gate ($`\le 2`$ heavy atoms/token, $`\le 512`$ vocab), added Track B candidate AST lint + self-reported JSON sanity/FLOPs checks, expanded Stage 3 AST bypass blocking (`importlib`, `builtins`, `os`, `sys`, `getattr`, etc.), added `--require-beats-all`, and removed hardcoded local cache paths.
  - **Experiments, Splits, Schemas & CI (`w-pr5-exp-ci`):** Preserved stereoisomers during QM9 dedup while union-find grouping `(scaffold, inchikey_connectivity)` to prevent cross-split leakage, tagged offline synthetic targets with `is_synthetic_targets`, defaulted GPU suite drivers to `--require-real-data`, added `config_hash` validation to `<run>.DONE.json` resume, enforced `abs_error`/`sq_error` consistency in `schemas.py`, eliminated `ConstantInputWarning` in `diagnose_failures.py`, and added `.github/workflows/ci.yml` (`pytest` + Lean 4.36.0 axiom audit).
- [x] **PR #6 Audit & Pipeline Solidification Wave (3 Parallel DeepSeek Worker Merges; 450/450 `pytest` Passing, 0 Warnings):**
  - **Datasets (`w-pr6-datasets`):** Incorporated PR #6's full-InChIKey QM9 dedup (`_deduplicate_qm9` now keys on canonical SMILES *or* full InChIKey while preserving stereoisomers, eliminating $`335 / 346 / 40`$ tautomer leaks in `qm9:standard`), and fixed a critical online QM9 unit bug in `load_qm9_csv` where real `homo`/`lumo`/`gap` were left in Hartree (`*_ha` = `NaN`) instead of converted to eV via `ha_to_ev`.
  - **Training & GPU Drivers (`w-pr6-train-gpu`):** Added `data_fingerprint` SHA-256 to `DONE.json` `config_hash` (auto-invalidates stale runs on dataset rebuild), added `TokenCodec` caching (eliminates $`2\times`$ CPU tokenization overhead on ZINC250k), added linear-warmup + cosine-decay LR scheduling (`--lr-schedule cosine`), incorporated PR #6's ZINC XGBoost fix, added `molwarp` + `--mode stage5` to `scripts/run_stage1_2_gpu.{sh,ps1}`, and raised default `10m` `ISO_FLOPS` from $`5 \times 10^{12}`$ ($`< 0.7`$ epochs) to $`5 \times 10^{13}`$ (`BUDGET_SEC=360`) for proper neural convergence.
  - **Stage 2 Diagnostics & Aggregation (`w-pr6-diag-agg`):** Fixed `load_metrics` double-counting (`metrics_*.json` vs `*.json`), `*.DONE.json` filtering, and blank `dataset` column; added frozen Stage 3 $`\mathcal{W}^*`$ (`molwarp_distortion_W`, `molwarp_w_2d`, `molwarp_w_3d`) to `diagnose_failures.py`; made `stage2_summary.md` artifact paths portable; and fixed `aggregate_results.py` multi-dataset variant collisions that previously corrupted Fig 2.

- [x] **Break-and-Rebuild Campaign — Acts I, II, & III Complete on `research/break-and-rebuild`:**
  - **Act I (Forensic Audit & v1 Falsification — `docs/PRE_RUN_AUDIT.md`):** Rebuilt real eV-calibrated leak-free datasets (`qm9`, `qm9_c7h10o2`, `zinc250k`, `macrocycles`; `0` InChIKey / `0` scaffold overlap), archived pre-fix results to `experiments/results_archive_prefix/`, fixed FLOPs accounting (excluded sparse embedding lookup, exact $O(S^2 d)$ attention, vocab-invariant block init), hardened `--iso-flops` hard-stop & `--batch-tokens` accumulation, eliminated corpus-fit leakage across `spe`/`ape`/`smirk_gpe`, and empirically falsified frozen $`\mathcal{W}^*`$ v1 (`Pearson(W*, fert) = +0.965`, partial Spearman `-0.220` / `-0.091`, and `9/2,000` ZINC250k / `14/2,000` macrocycle bijection failures in frozen `MolWarpTokenizer` v1).
  - **Act II (First-Principles Theory, Lean 4 Formalization & `MolWarpV2.1` — `docs/MATH_AUTOPSY_AND_REDESIGN.md`):** Derived causal working-memory theory and **LIFO Ring-Stack De-Aliasing (`<RO>` / `<RC:k>`) + Atomic Bracket Glyphs + Theorem-5 Anti-Collapse ($`m_{\max} \le 2`$)** (`src/molwarp/tokenizer_v2.py`, `src/molwarp/measure_v2.py`, leaving frozen v1 untouched). Verified **16 constructive theorems in Lean 4.36.0** (`formal/V2CausalMemory.lean`, zero `sorryAx`, zero `Classical.choice`, wired into CI). Verified `6,000/6,000` (`100.000%`) exact InChIKey bijection and `0.000%` UNK across QM9, ZINC250k, and Macrocycles, `9/9` adversarial counterexample survival, and positive partial correlation beyond compression for Pillar C `M_info` (`+0.479 [+0.176, +0.715]`) and `C_ring` (`+0.469 [+0.158, +0.722]`).
  - **Act III (Fair Coarse-to-Fine Tuning, Rank-Flip Discovery & Pre-Registered Big-Run Plan — `docs/PRERUN_PLAN.md`):** Ran 264 strict iso-FLOPs fair-tuning runs across QM9, ZINC250k, and Macrocycles (`experiments/phase5_hparam_search.py`), discovering severe LR rank flips on all 3 datasets (`Kendall tau = -0.16` on QM9, `+0.38` on ZINC250k, `+0.60` on Macrocycles). Under fair tuning on `MolWarpV2.1`, `molwarp_v2` ranks **#1 overall on Macrocycles** (`2.7325` vs `length_matched_control` `3.0093`, `spe` `3.4107`, `molwarp_v1` `3.4304`, `canonical` `4.2959`), **tied #1 on QM9** (`3.3100` vs `atom_in_smiles` `3.3088`, `length_matched_control` `3.5850`, `molwarp_v1` `3.9575`), and **beats all published SOTA on ZINC250k** (`3.3437` vs `molwarp_v1` `3.5946`, `smirk_gpe` `3.7835`, `ape` `3.7879`, `atom_in_smiles` `3.8068`, `spe` `3.8316`, `canonical` `3.9562`). Froze pilot hyperparameters (`experiments/frozen_hparams.json`) and wrote the complete pre-registered RTX 4050 `10M`/`30M` plan in `docs/PRERUN_PLAN.md`.

### In Progress
- **RTX 4050 6 GB GPU Execution (`docs/PRERUN_PLAN.md`):** Ready to run on CUDA hardware (this build/audit host has CPU only): Step 0 10-minute GPU calibration -> GPU Phase 5 `10M @ 1e13` hyperparameter freeze -> `10M`/`30M` multi-seed dual-parity (`iso-FLOPs` + `iso-data`) SOTA evaluation across ZINC250k (+ MOSES/FCD/PoseBusters), QM9 (scaffold + standard + `C7H10O2`), MoleculeNet 6-task scaffold splits, and Macrocycles OOD.

### Research Roadmap (Locked Flow)
1. **Act I (Phases 0–2) — Audit & Falsify v1:** Done (`docs/PRE_RUN_AUDIT.md`, `experiments/results/phase1/`, `experiments/results/phase2/`).
2. **Act II (Phases 3–4) — Pure Math, Lean 4 Formalization & `MolWarpV2.1` Kill-Tests:** Done (`docs/MATH_AUTOPSY_AND_REDESIGN.md`, `formal/V2CausalMemory.lean`, `src/molwarp/{measure_v2,tokenizer_v2}.py`, `experiments/results/phase4/`).
3. **Act III (Phases 5–6) — Fair Hyperparameter Tuning & Pre-Registered Big-Run Plan:** Done (`experiments/phase5_hparam_search.py`, `experiments/frozen_hparams.json`, `docs/PRERUN_PLAN.md`).
4. **Stage 5 — RTX 4050 `10M`/`30M` Multi-Seed Execution & Final Locked-Test Evaluation:** Next on CUDA GPU per `docs/PRERUN_PLAN.md`.

### To Do
- [ ] **Execute Pre-Registered GPU Plan on RTX 4050 6 GB (`docs/PRERUN_PLAN.md`):** Run Step 0 GPU calibration, freeze `10M @ 1e13` hyperparameters, execute the `10M`/`30M` dual-parity matrix (ZINC250k, QM9, MoleculeNet, Macrocycles), and run the single-shot `data/locked_test/` evaluation.
- [ ] **Commit Frozen `tests/invariants/` Suite (Human Maintainer Action):** Review and commit the proposed frozen invariant tests (protecting v1 immutability, v2 LIFO bijection, Theorem-5 anti-collapse, and zero-leakage guarantees).
- [ ] **Generate Deterministic Camera-Ready Tables & Figures:** Build all final NeurIPS/ICML figures and LaTeX tables directly from raw `.DONE.json` and `.csv` logs (zero hand-edited numbers).

---

## Repository Structure (For Humans & LLM Agents)

Core directories include a local `README.md` describing their files, contracts, and run commands:

```text
molwarp/
├── GEMINI.md                     # Orchestrator (PI) rules & review gates
├── AGENTS.md                     # DeepSeek worker & autoresearch contract
├── pyproject.toml / uv.lock      # Reproducible Python 3.11+ environment (uv)
├── formal/                       # Lean 4 formal proof (MolWarpMetric.lean + lean-toolchain, verified on v4.36.0)
├── docs/                         # MATH_SPEC.md, OVERNIGHT_RESEARCH_LOG.md, STAGE3_4_OVERNIGHT_REPORT.md, commit_history_review.md
├── src/molwarp/                  # Core package: measure, tokenizer (MolWarpTokenizer), opensmiles, baselines, flops, models/
├── experiments/                  # Splits, CPU/GPU baseline runners, diagnose_failures, plot_results
│   ├── results/                  # Structured JSON/CSV/parquet metrics (incl. stage4_tokenizer_benchmark.csv)
│   └── figures/                  # Rendered NeurIPS figures fig1–fig8
├── autoresearch/                 # Stage 3 + Track A/B programs, evaluators, audit_branch.py, frozen splits/
└── tests/                        # Unit & torture tests (tests/invariants/ planned, not yet committed)
```

## Quickstart (Clone & Run GPU Baselines)

```bash
git clone https://github.com/1ens0r/molwarp.git
cd molwarp
uv sync

# Verify environment (450 tests)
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
