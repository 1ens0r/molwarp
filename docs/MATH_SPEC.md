# `molwarp` Mathematical Specification & Engineering Contract

> **Ground Truth Source:** [spatial_distortion_ground_truth.md](literature/spatial_distortion_ground_truth.md)  
> **Status:** Frozen for Wave 1 Implementation & Track A/B Autoresearch  
> **Scope:** Exact definitions of atom-to-token alignment, 2D topological distortion, 3D Boltzmann-averaged conformational distortion, bijective serialization contracts, and iso-FLOPs compute accounting.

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

## 5. Track A Composite Validation Objective (`eval_track_a.py`)

Matching `autoresearch/eval_track_a.py` exactly:
$$\text{val\_metric} = 0.45 \cdot \bar{D}_{\text{2D,span}} + 0.25 \cdot \bar{D}_{\text{2D,bw}} + 0.30 \cdot \bar{D}_{\text{3D,Boltzmann}}$$

### Required Return Schema of `molwarp.measure.compute_distortion(mol, tokens)`
Must return a `dict[str, float]` containing at least:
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
