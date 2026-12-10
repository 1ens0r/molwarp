# `molwarp` Mathematical Specification & Engineering Contract

> **Ground Truth Source:** [spatial_distortion_ground_truth.md](literature/spatial_distortion_ground_truth.md)
> **Status:** Stage 3 $\mathcal{W}^*$ Frozen & Lean 4 Verified (`formal/MolWarpMetric.lean`, pinned `formal/lean-toolchain` = `leanprover/lean4:v4.36.0`); Stage 4 `MolWarpTokenizer` Promoted
> **Scope:** Exact definitions of atom-to-token alignment, 2D topological distortion, 3D Boltzmann-averaged conformational distortion, the frozen MolWarp Spectral-Conformational Padé Distortion Functional $\mathcal{W}^*$, bijective serialization contracts, and iso-FLOPs compute accounting.

---

## 1. Molecular Graph & Linearization Notation

Let $G = (V, E)$ be the heavy-atom molecular graph of an RDKit molecule `mol` with $n = |V|$ heavy atoms indexed $0, \dots, n-1$ (implicit hydrogens excluded from $V$; explicit isotopic or stereogenic hydrogens preserved in syntax and InChIKey).

- Let $d_G(u, v) \in \mathbb{Z}_{\ge 0}$ denote the shortest-path hop distance between atoms $u, v \in V$ on $G$ (computed per connected component; disconnected pairs are excluded from intra-component 2D sums and handled cleanly if $n \le 1$ by returning `0.0`).
- Let $T = (t_0, t_1, \dots, t_{L-1})$ be the 1D token sequence of length $L = |T|$ produced by a tokenizer `encode(mol)`.

---

## 2. Deterministic Atom-to-Token Alignment (`molwarp.measure.align_atoms_to_tokens`)

Every distortion calculation requires a deterministic, bijective-consistent mapping from heavy atoms $v \in V$ to token positions $p(v) \in \{0, \dots, L-1\}$ and atom-index positions $\pi(v) \in \{0, \dots, n-1\}$.

### 2.1 Alignment Rules
1. **Atom-Emitting Tokens:** Each heavy atom $v \in V$ is emitted by exactly one token index $p(v) \in \{0, \dots, L-1\}$.
2. **Multi-Atom Subwords (e.g., BPE, SPE, APE, Smirk-GPE):** If token $t_k$ merges multiple heavy atoms $u, v \in V$, both atoms map to $p(u) = p(v) = k$, so their token-space distance is $|p(u) - p(v)| = 0$ (formalizing functional-bond locality). For any external atom $w$ in token $k' \ne k$, $|p(u) - p(w)| = |k - k'|$.
3. **Zero-Atom Syntax Tokens:** Branch delimiters `(`, `)`, bond symbols `-`, `=`, `#`, `:`, `$`, `/`, `\`, ring digits `0`–`9`, `%10`–`%99`, bracket punctuation `[`, `]`, stereo markers `@`, `@@`, charge/isotope modifiers, and grammar control tokens emit zero atoms. They occupy real indices in $T$ and **strictly inflate** $|p(u) - p(v)|$ seen by Transformer positional encodings.
4. **Dual-Space Reporting:** `molwarp.measure` computes distances in both:
   - **Token-index space:** $\Delta_T(u, v) = |p(u) - p(v)|$ (primary metric; captures syntax inflation).
   - **Atom-index space:** $\Delta_A(u, v) = |\pi(u) - \pi(v)|$, where $\pi: V \to \{0, \dots, n-1\}$ is the order of first emission of heavy atoms in $T$ (ties within a multi-atom token broken left-to-right by character offset in the decoded SMILES).
5. **Alignment Algorithm for SMILES-Based Token Sequences:**
   - Reconstruct the SMILES string $S$ by concatenating token strings (or decoding via tokenizer).
   - Parse $S$ with RDKit (`Chem.MolFromSmiles(S)`) preserving atom emission order (`mol_parsed` atom index $i$ corresponds directly to the $i$-th heavy atom token/character emitted in $S$).
   - Match `mol_parsed` to input `mol` via deterministic subgraph isomorphism (`mol.GetSubstructMatch(mol_parsed, useChirality=True)` with fallback `useChirality=False` only if symmetry-equivalent, never silently dropping atoms) so every atom $v \in V$ receives its exact emission token index $p(v)$.
   - For non-SMILES grammars (SELFIES, SAFE), decode to SMILES via the codec's deterministic decoder, track emitting token indices during decoding (or align decoded SMILES atoms to token spans), and verify $|p| = n$.

---

## 3. 2D Topological Distortion Metrics (`molwarp.measure`)

For a molecule with $n \ge 2$ heavy atoms, $|E| \ge 1$ bonds, and token length $L \ge 2$:

1. **Mean Covalent Edge Span (Token-Space MinLA):**
   $$D_{\text{2D,span}}^{\text{raw}} = \frac{1}{|E|} \sum_{(u, v) \in E} |p(u) - p(v)|$$
   **Normalized 2D Edge Span** (`norm_edge_span`, used in Track A):
   $$\bar{D}_{\text{2D,span}} = \frac{1}{|E| \cdot (L - 1)} \sum_{(u, v) \in E} |p(u) - p(v)| \in [0, 1]$$
   *(For $n < 2$ or $|E| = 0$ or $L \le 1$, $\bar{D}_{\text{2D,span}} = 0.0$.)*

2. **Graph Bandwidth (Worst-Case Edge Stretch):**
   $$B_T = \max_{(u, v) \in E} |p(u) - p(v)|$$
   **Normalized Graph Bandwidth** (`norm_bandwidth`, used in Track A):
   $$\bar{D}_{\text{2D,bw}} = \frac{B_T}{L - 1} \in [0, 1]$$

3. **Atom-Space MinLA & Bandwidth (Syntax-Free Layout Diagnostic):**
   $$\bar{D}_{\text{atom,span}} = \frac{1}{|E| \cdot (n - 1)} \sum_{(u, v) \in E} |\pi(u) - \pi(v)|, \qquad \bar{D}_{\text{atom,bw}} = \frac{\max_{(u,v)\in E} |\pi(u) - \pi(v)|}{n - 1}$$

4. **Ring-Closure Stretch (`ring_closure_stretch`):**
   Let $E_{\text{ring}} \subseteq E$ be edges that are in at least one ring (`bond.IsInRing()`).
   $$D_{\text{ring}} = \begin{cases} \frac{1}{|E_{\text{ring}}| \cdot (L - 1)} \sum_{(u,v) \in E_{\text{ring}}} |p(u) - p(v)| & \text{if } |E_{\text{ring}}| > 0 \\ 0.0 & \text{otherwise} \end{cases}$$

5. **Cutwidth (`norm_cutwidth`):**
   Maximum number of covalent edges crossing any prefix cut $k \in \{0, \dots, L-2\}$:
   $$\text{CW}_T = \max_{0 \le k < L-1} \left| \{ (u, v) \in E : \min(p(u), p(v)) \le k < \max(p(u), p(v)) \} \right|, \qquad \bar{D}_{\text{cw}} = \frac{\text{CW}_T}{|E|}$$

6. **2D Metric Rank Correlation (`spearman_2d`):**
   Spearman rank correlation $\rho$ between $\{ |p(u) - p(v)| \}$ and $\{ d_G(u, v) \}$ over all unordered connected heavy-atom pairs $u < v$ (`0.0` if constant or fewer than 3 pairs).

---

## 4. 3D Boltzmann-Averaged Conformational Distortion (`boltzmann_3d_distortion`)

Single-conformer 3D distances are physically ill-posed for flexible molecules. `molwarp.measure` computes Boltzmann-averaged interatomic distances over a conformer ensemble $\{ C_m \}_{m=1}^M$ with energies $\{ E_m \}_{m=1}^M$ (in kcal/mol) at $T = 298.15\text{ K}$ ($k_B T = R T = 0.592485\text{ kcal/mol}$):

### 4.1 Conformer Ensemble Generation (Deterministic)
- If `mol` already contains 3D conformers (e.g., GEOM-Drugs ensembles with energy properties), use them directly.
- Otherwise, deterministically generate up to $M = 5$ conformers using RDKit `ETKDGv3` with fixed `randomSeed = 42` (`useRandomCoords=True` fallback if standard embedding fails), optimize with MMFF94s (fallback to UFF if MMFF parameters are missing), and record MMFF/UFF energies $E_m$ in kcal/mol.
- Compute Boltzmann weights with log-sum-exp numerical stability:
  $$w_m = \frac{\exp\!\left(-\frac{E_m - E_{\min}}{k_B T}\right)}{\sum_{j=1}^{M} \exp\!\left(-\frac{E_j - E_{\min}}{k_B T}\right)}, \qquad E_{\min} = \min_j E_j$$
- Compute Boltzmann-averaged Euclidean distance and variance for every heavy-atom pair $(u, v)$:
  $$\bar{r}_{uv} = \sum_{m=1}^{M} w_m \| \mathbf{x}_u^{(m)} - \mathbf{x}_v^{(m)} \|_2, \qquad \sigma_{uv}^2 = \sum_{m=1}^{M} w_m \left( \| \mathbf{x}_u^{(m)} - \mathbf{x}_v^{(m)} \|_2 - \bar{r}_{uv} \right)^2$$

### 4.2 Non-Bonded Through-Space Contact Distortion
Define the **non-bonded through-space 3D contact set**:
$$\mathcal{C}_{\text{3D}} = \left\{ (u, v) : u < v,\ d_G(u, v) \ge 4,\ \bar{r}_{uv} < 4.5\text{ \AA} \right\}$$
Compute the Boltzmann-weighted inverse-distance contact distortion (`boltzmann_3d_distortion`):
$$\bar{D}_{\text{3D,Boltzmann}} = \begin{cases} \dfrac{\sum_{(u,v) \in \mathcal{C}_{\text{3D}}} \bar{r}_{uv}^{-1} \cdot \dfrac{|p(u) - p(v)|}{L - 1}}{\sum_{(u,v) \in \mathcal{C}_{\text{3D}}} \bar{r}_{uv}^{-1}} & \text{if } |\mathcal{C}_{\text{3D}}| > 0 \\[10pt] \dfrac{\sum_{u < v,\ d_G(u,v) \ge 2} \bar{r}_{uv}^{-1} \cdot \dfrac{|p(u) - p(v)|}{L - 1}}{\sum_{u < v,\ d_G(u,v) \ge 2} \bar{r}_{uv}^{-1}} & \text{if } |\mathcal{C}_{\text{3D}}| = 0 \text{ and } n \ge 3 \\[10pt] 0.0 & \text{otherwise} \end{cases}$$

This ensures $\bar{D}_{\text{3D,Boltzmann}} \in [0, 1]$, strictly rewards placing close through-space 3D contacts (intramolecular H-bonds, $\pi$-stacked rings, transannular macrocycle contacts) near each other in 1D token space, and degrades smoothly on small rigid molecules without $d_G \ge 4$ contacts.

*(Note: For Track A fast CPU throughput `< 2.0 ms/mol`, `compute_distortion(mol, tokens, conformer_cache=...)` may cache deterministic ETKDGv3 distance matrices keyed by canonical isomeric SMILES so repeated evaluations across tokenizers on the same molecule do not recompute identical physics, while always computing exact token distances fresh for every call.)*

---

## 5. Frozen MolWarp Spatial Distortion Functional $\mathcal{W}^*$ (Stage 3 Winner & Track A Objective)

Replacing the heuristic Stage 0–2 composite ($0.45\,\bar{D}_{\text{2D,span}} + 0.25\,\bar{D}_{\text{2D,bw}} + 0.30\,\bar{D}_{\text{3D,Boltzmann}}$, which yielded negative out-of-fold predictive correlation `val_metric = -0.0146` due to the $1/(L-1)$ size artifact and discontinuous 3D fallback), Stage 3 frontier derivation + 110 autonomous experiments established the **3-parameter, purely rational Spectral-Conformational Padé Distortion Functional** $\mathcal{W}^*(G, C_{\text{3D}}, p)$ (`molwarp_distortion_W`):

### 5.1 Closed-Form Definition (`beta = 4.0`, `rho = 1.1`, `lam = 5.0`)

For a heavy-atom molecular graph $G = (V, E)$ with $n = |V| \ge 2$ heavy atoms, token length $L \ge 2$, deterministic atom-to-token alignment $p : V \to \{0, \dots, L-1\}$, shortest-path hop distances $d_G(u,v)$, and Boltzmann-averaged 3D distances $\bar{r}_{uv}$ ($T = 298.15\text{ K}$):

Define the clamped **excess non-adjacent token stretch**:
$$\delta_T(u, v) = \max\!\big(0,\ |p(u) - p(v)| - 1\big) \ge 0$$
and the two **rational Padé stretch potentials** at characteristic token horizon $\rho = 1.1$:
$$\psi_\rho^{(1)}(\delta) = \frac{\delta}{\delta + \rho} \in [0, 1), \qquad \psi_\rho^{(2)}(\delta) = \frac{\delta^2}{\delta^2 + \rho^2} \in [0, 1)$$

1. **2D Covalent Channel ($\mathcal{N}_{\text{2D}}, \mathcal{D}_{\text{2D}}$):**
   Every covalent bond $e = (u, v) \in E$ carries strictly positive topological criticality weight $c_e = (1 + \beta\,\mathbf{1}_{e \in E_{\text{ring}}}) \cdot \max(\text{bo}(e), 1) \ge 1$ ($\beta = 4.0$, $\text{bo}(e) \in \{1.0, 1.5, 2.0, 3.0\}$):
   $$\phi_e(\delta_e) = \begin{cases} \psi_\rho^{(1)}(\delta_e) & \text{if } e \in E_{\text{ring}} \\[6pt] \psi_\rho^{(2)}(\delta_e) + \lambda\,\psi_\rho^{(1)}(\delta_e) & \text{if } e \notin E_{\text{ring}} \end{cases}$$
   $$\mathcal{N}_{\text{2D}} = \sum_{e \in E} c_e\,\phi_e(\delta_T(e)), \qquad \mathcal{D}_{\text{2D}} = \sum_{e \in E} c_e$$

2. **3D Conformational Folding Channel ($\mathcal{N}_{\text{3D}}, \mathcal{D}_{\text{3D}}$):**
   Over all connected non-bonded heavy-atom pairs $P_{\ge 2} = \{ (u, v) : u < v,\ d_G(u, v) \ge 2,\ \bar{r}_{uv} > 10^{-6}\text{ \AA},\ \bar{r}_{uv}\text{ finite} \}$ (unifying MMFF/AMBER 1,3-angles $d_G=2$, 1,4-torsions $d_G=3$, and long-range through-space contacts $d_G \ge 4$ with zero arbitrary cutoff $r_c$; disconnected pairs with $d_G = -1$ are excluded):
   $$w_{uv}^{\text{3D}} = \lambda \left(\frac{d_G(u, v)}{\bar{r}_{uv}}\right)^4, \qquad \mathcal{N}_{\text{3D}} = \sum_{(u,v) \in P_{\ge 2}} w_{uv}^{\text{3D}}\,\psi_\rho^{(2)}(\delta_T(u, v)), \qquad \mathcal{D}_{\text{3D}} = \sum_{(u,v) \in P_{\ge 2}} w_{uv}^{\text{3D}}$$
   with unified coupling constant $\lambda = 5.0$ (dimensionless in the 2D non-ring linear term $\eta = \lambda$, and implicitly carrying $\text{\AA}^4$ units in $w_{uv}^{\text{3D}}$ so $\mathcal{N}_{\text{3D}}, \mathcal{D}_{\text{3D}}$ combine with dimensionless $\mathcal{N}_{\text{2D}}, \mathcal{D}_{\text{2D}}$ under RDKit's Ångström coordinate convention).

3. **Unified Padé Partition Functional ($\mathcal{W}^*$, `molwarp_distortion_W`):**
   $$\mathcal{N} = \mathcal{N}_{\text{2D}} + \mathcal{N}_{\text{3D}}, \qquad \mathcal{D} = \mathcal{D}_{\text{2D}} + \mathcal{D}_{\text{3D}}, \qquad \mathcal{W}^*(G, C_{\text{3D}}, p) = \begin{cases} \dfrac{\mathcal{N}}{\mathcal{N} + \mathcal{D}} & \text{if } n \ge 2,\ L \ge 2,\ \mathcal{D} > 0 \\[8pt] 0.0 & \text{otherwise} \end{cases}$$
   Equivalently, $\mathcal{W}^* = \frac{\bar{\mathcal{E}}}{1 + \bar{\mathcal{E}}}$, where the normalized rational score $\bar{\mathcal{E}} = \mathcal{N}/\mathcal{D}$ satisfies the exact convex decomposition $\bar{\mathcal{E}} = (1 - \alpha_{\text{3D}})\,\bar{\mathcal{E}}_{\text{2D}} + \alpha_{\text{3D}}\,\bar{\mathcal{E}}_{\text{3D}}$ with $\alpha_{\text{3D}} = \mathcal{D}_{\text{3D}} / (\mathcal{D}_{\text{2D}} + \mathcal{D}_{\text{3D}})$. Because $\psi_\rho^{(1)}, \psi_\rho^{(2)} < 1$ and $\phi_{\text{non-ring}} < 1 + \lambda = 6$, the sharp upper bounds are $\mathcal{W}^*_{\text{2D}} \in [0, 6/7)$, $\mathcal{W}^*_{\text{3D}} \in [0, 1/2)$, and $\mathcal{W}^* \in [0, 6/7) \subset [0, 1)$. By concavity of $x/(1+x)$, $\mathcal{W}^* \ge (1-\alpha_{\text{3D}})\,\mathcal{W}^*_{\text{2D}} + \alpha_{\text{3D}}\,\mathcal{W}^*_{\text{3D}}$.

### 5.2 Formal Lean 4 Theorems (`formal/MolWarpMetric.lean`, Zero `sorry`s)

All six foundational properties are formally proved as theorems in pure, Mathlib-free Lean 4 (`formal/MolWarpMetric.lean`, pinned toolchain `formal/lean-toolchain` = `leanprover/lean4:v4.36.0`; verify with `lean formal/MolWarpMetric.lean`):
1. **Non-negativity** (`molwarpW_nonneg`): $0 \le \mathcal{W}^*(G, C_{\text{3D}}, p)$.
2. **Strict Upper Boundedness** (`molwarpW_lt_one`, `molwarpW_le_one`): $\mathcal{W}^* < 1$ whenever $\mathcal{D} > 0$, and $\mathcal{W}^* \le 1$ unconditionally.
3. **Zero-Distortion Trivial & Linear-Path Identities** (`molwarpW_edgeless_zero`, `molwarpW_path_2d_zero`): $\mathcal{W}^* = 0$ on empty graphs with no edges and no contacts, and $\mathcal{W}^*_{\text{2D}} = 0$ identically on any undistorted 2D linear path ($|p(u) - p(v)| \le 1\ \forall e \in E$) with empty 3D contacts regardless of chain length $n$.
4. **Vertex-Relabeling Invariance** (`molwarpW_relabel_invariant`): $\mathcal{W}^*(\sigma(G), \sigma(C_{\text{3D}}), p') = \mathcal{W}^*(G, C_{\text{3D}}, p)$ for any vertex map $\sigma : V \to W$ satisfying $p' \circ \sigma = p$ (in particular every graph isomorphism / bijection).
5. **Monotonicity & Strict Stretch Monotonicity** (`molwarpW_mono_stretch`, `molwarpW_strict_mono_edge_stretch`, `molwarpW_strict_mono_contact_stretch`): Non-decreasing under pointwise span expansion, and **strictly increasing** whenever any positively weighted covalent bond or positively weighted 3D contact increases its excess stretch $\delta_T$.
6. **Exact 2D + 3D Convex Decomposition & Padé Representation** (`freeEnergy_convex_decomp`, `molwarpW_eq_pade_freeEnergy`): $\bar{\mathcal{E}} = (1 - \alpha_{\text{3D}})\,\bar{\mathcal{E}}_{\text{2D}} + \alpha_{\text{3D}}\,\bar{\mathcal{E}}_{\text{3D}}$ and $\mathcal{W}^* = \bar{\mathcal{E}} / (1 + \bar{\mathcal{E}})$.

*(Formalization boundary: `formal/MolWarpMetric.lean` verifies the exact `NNRat` Padé/stretch algebra over `Nat`-valued placements $p : V \to \mathbb{N}$ and abstract positive/non-negative `NNRat` weights; it does not formalize RDKit conformer generation, floating-point rounding, the specific $c_e = (1+\beta\mathbf{1}_{\text{ring}})\max(\operatorname{bo}, 1)$ / $w_{uv}^{\text{3D}} = \lambda(d_G/\bar{r}_{uv})^4$ weight formulas, or the external $\le 2$ heavy-atoms/token tokenizer contract.)*

### 5.3 Stage 3 Empirical Dominance & Leave-One-Term-Out Ablation (500-Bootstrap OOF CV)

Evaluated strictly out-of-fold on `stage3_autoresearch_input.parquet` (`329,920` annotated RTX 4050 Transformer rows across `qm9_scaffold` + `qm9_c7h10o2`, `RoPE`/`NoPE` × `Causal`/`MLM`, controlling for `seq_len`, `fertility`, `n_heavy_atoms`):

| Metric / Ablation | Params | `val_metric` | `scaf_abs` [95% CI] | `scaf_exc` [95% CI] | `loto_abs` | `loto_exc` | `within_abs` | `within_exc` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Legacy `0.45/0.25/0.30` | 3 | -0.01460 | -0.0851 | -0.0311 | -0.0358 | +0.0025 | +0.0259 | +0.0361 |
| Best Single Legacy (`spearman_2d`, inverted within-mol) | 0 | +0.01436 | +0.0714 | +0.0242 | +0.0285 | -0.0071 | -0.0059 | -0.0249 |
| **Frozen $\mathcal{W}^*$ (Full)** | **3** | **+0.10183** | **+0.1486** [+.084,+.166] | **+0.1602** [+.060,+.192] | **+0.0997** | **+0.1146** | **+0.0291** | **+0.0587** |
| Ablation: Drop Ring 2D (`-ring_2d`) | 2 | +0.07410 | — | — | — | — | — | — |
| Ablation: Drop Dual-Scale $\eta$ (`-eta`) | 3 | +0.09000 | — | — | — | — | — | — |
| Ablation: Drop Non-Ring 2D (`-nonring_2d`) | 3 | +0.09370 | — | — | — | — | — | — |
| Ablation: Drop 3D Folding (`-3d`) | 3 | +0.09440 | — | — | — | — | — | — |

### 5.4 Track A Validation Objective (`eval_track_a.py`) & Required `compute_distortion` Schema

Track A (`autoresearch/eval_track_a.py`) optimizes the mean frozen **`molwarp_distortion_W`** ($\mathcal{W}^*$) over `autoresearch/splits/track_a_val.smi` while continuing to log the legacy composite ($0.45\,\bar{D}_{\text{2D,span}} + 0.25\,\bar{D}_{\text{2D,bw}} + 0.30\,\bar{D}_{\text{3D,Boltzmann}}$) and all sub-metrics.

### Required Return Schema of `molwarp.measure.compute_distortion(mol, tokens)`
Must return a `dict[str, float]` containing at least:
- `"molwarp_distortion_W"`: frozen $\mathcal{W}^* \in [0, 6/7) \subset [0, 1)$ (primary Stage 4 optimization metric)
- `"molwarp_w_2d"`: 2D covalent free-energy component $\bar{\mathcal{E}}_{\text{2D}} / (1 + \bar{\mathcal{E}}_{\text{2D}}) \in [0, 6/7) \subset [0, 1)$
- `"molwarp_w_3d"`: 3D conformational free-energy component $\bar{\mathcal{E}}_{\text{3D}} / (1 + \bar{\mathcal{E}}_{\text{3D}}) \in [0, 1/2) \subset [0, 1)$
- `"norm_edge_span"`: $\bar{D}_{\text{2D,span}} \in [0, 1]$
- `"norm_bandwidth"`: $\bar{D}_{\text{2D,bw}} \in [0, 1]$
- `"boltzmann_3d_distortion"`: $\bar{D}_{\text{3D,Boltzmann}} \in [0, 1]$
- `"atom_norm_edge_span"`: $\bar{D}_{\text{atom,span}} \in [0, 1]$
- `"atom_norm_bandwidth"`: $\bar{D}_{\text{atom,bw}} \in [0, 1]$
- `"ring_closure_stretch"`: $D_{\text{ring}} \in [0, 1]$
- `"norm_cutwidth"`: $\bar{D}_{\text{cw}} \in [0, 1]$
- `"spearman_2d"`: $\rho \in [-1, 1]$
- `"num_tokens"`: float($L$)
- `"num_heavy_atoms"`: float($n$)
- `"fertility"`: $L / \max(n, 1)$
- `"num_3d_contacts"`: float($|\mathcal{C}_{\text{3D}}|$)

---

## 6. Tokenizer & Bijection Contract

Every tokenizer in `molwarp.baselines` and `molwarp.candidate_tokenizer` MUST satisfy:

1. **100% Bijective Losslessness:**
   $$\text{InChIKey}(\text{MolFromSmiles}(\text{decode}(\text{encode}(mol)))) == \text{InChIKey}(mol)$$
   and canonical isomeric SMILES equality (`Chem.MolToSmiles(dec, isomericSmiles=True, canonical=True) == Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)`), strictly preserving:
   - Tetrahedral stereochemistry (`@` / `@@`)
   - Cis/trans double-bond geometry (`/` / `\`)
   - Formal charges, radicals, isotopes, explicit hydrogens, aromaticity, and high ring indices (`%10+`)
2. **Determinism (for all deterministic tokenizers):**
   - Repeated `encode(mol)` calls return identical token lists.
   - Input atom-order invariance: permuting RDKit atom indices of `mol` (`Chem.RenumberAtoms`) produces identical `encode(mol)` output for canonical deterministic tokenizers (`CanonicalSmilesTokenizer`, `RcmSmilesTokenizer`, `SpectralSmilesTokenizer`, `BfsSmilesTokenizer`, `AdversarialSmilesTokenizer`, `CandidateTokenizer`).
3. **Zero-`[UNK]` Open-Vocabulary Guarantee (Fixed-Vocab Causal Control Arm):**
   - All fixed-vocabulary causal control tokenizers MUST use the exact same OpenSMILES glyph tokenizer (atom symbols, bracketed atoms decomposed into open-vocabulary OpenSMILES glyphs or exact OpenSMILES glyph alphabet, bonds, branches, ring digits, stereochemical markers) with **0% `[UNK]`** on arbitrary valid OpenSMILES.
   - Closed-vocabulary external baselines (`SPE`, `APE`) MUST explicitly report their `[UNK]` rate rather than silently dropping tokens; their `decode` must remain faithful for all in-vocabulary molecules.
4. **Interface:**
   - `encode(mol_or_smiles) -> list[str]` (returns token strings; accepts `rdkit.Chem.Mol` or `str`)
   - `decode(tokens: list[str]) -> str` (returns valid SMILES string)
   - HuggingFace-compatible helpers: `tokenize(smiles: str) -> list[str]`, `convert_tokens_to_ids(tokens: list[str]) -> list[int]`, `convert_ids_to_tokens(ids: list[int]) -> list[str]`, `vocab_size: int`.

### Safe Stereochemistry-Preserving Reordered SMILES Construction
When reordering atoms via a permutation $\pi$ (RCM, Spectral/Fiedler, BFS, Adversarial, or `CandidateTokenizer`), NEVER hand-assemble raw SMILES strings without recomputing chirality parities and E/Z directional bond slashes. Instead, use RDKit's verified renumbering + `rootedAtAtom` / `Chem.RenumberAtoms(mol, order)` with `Chem.MolToSmiles(renumbered, canonical=False, isomericSmiles=True)` (or verified RDKit `MolToSmiles` traversal orderings) followed by exact round-trip verification.

---

## 7. Data Splitting & Iso-FLOPs Compute Accounting

1. **Zero Leakage Splits (`autoresearch/splits/`):**
   - Standardize and deduplicate all molecules by canonical isomeric SMILES **and** InChIKey prior to splitting.
   - Split strictly by **Bemis-Murcko scaffold** (`MurckoScaffoldSmiles`) or **Butina Tanimoto clustering** (ECFP4, radius 2, 2048 bits, cutoff 0.4).
   - Zero overlap in canonical SMILES, InChIKey, or Bemis-Murcko scaffold between train and val splits.
   - Never create, touch, or read any `test` split during autoresearch.
2. **Iso-FLOPs Accounting (Track B):**
   Every training run MUST log:
   - `tokens_processed` ($N_{\text{tok}}$)
   - `param_count` ($P$, non-embedding + embedding parameters)
   - Sequence length distribution (`mean_seq_len`, `p95_seq_len`, `max_seq_len`)
   - Exact FLOPs combining dense matmuls and quadratic attention:
     $$\text{FLOPs} = 6 P N_{\text{tok}} + 12 L_{\text{layers}} d_{\text{model}} \sum_{b} B_b S_b^2$$
     where $B_b, S_b$ are batch size and sequence length at step $b$.
   - Vocabulary-independent validation metric `val_bp_atom` (validation NLL in bits divided by total heavy atoms in validation set) or per-target native-unit QM9 intensive MAE.
