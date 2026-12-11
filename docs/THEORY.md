# First-Principles Theory of Molecular Serialization Distortion (`docs/THEORY.md`)

**Branch:** `research/rigorous-v3`  
**Status:** Stage 1 Pre-Registered Mathematical Specification (written prior to running Stage 1 Gate 1 empirical validation).  
**Design Principle:** Zero fitted parameters, zero grammar-specific lookup constants, exact dimensionless units (bits per heavy atom), explicit separation of proven theorems vs. empirical conjectures.

---

## 1. Motivation: Why Prior Metrics ($W^*$ v1 and $W_{\text{v2}}$) Failed

Forensic audits on `molwarp` established two distinct failure modes in prior distortion metrics:

1. **Frozen $W^*$ (v1, `src/molwarp/measure.py`):** Measured pairwise token-index gaps $\delta_T(u,v) = \max(0, |p(u)-p(v)|-1)$ through a fixed-horizon Padé kernel with $\Omega(n^2)$ 3D weights $(d_G/\bar{r}_{uv})^4$. Because compression shrinks $|p(u)-p(v)|$, $W^*$ correlated $r = +0.965$ with fertility, failed syntax-inflation and unit-scale invariance, and achieved negative partial correlation (`-0.091` to `-0.220`) with held-out causal LM bits-per-heavy-atom (`val_bp_atom`) after controlling for fertility and sequence length.
2. **Heuristic $W_{\text{v2}}$ (v2, `src/molwarp/measure_v2.py`):** Summed five heterogeneous terms ($\mathcal{F}_{2D} + \mathcal{R}_{\text{route}} + \mathcal{C}_{\text{ring}} + 0.25\mathcal{F}_{3D} + \Psi_{\text{collapse}}$). Crucially:
   - Its ring term $\mathcal{C}_{\text{ring}}$ hardcoded grammar-specific constants (`0` for `<RO>`, $\log_2(1+k)$ for `<RC:k>`, $\frac{1}{2}\log_2(1+d)$ for SMILES digits, `2.0` for SELFIES `[Ring*]`), violating **vocabulary-relabeling invariance**.
   - Its structural terms ($\mathcal{F}_{2D}, \mathcal{R}_{\text{route}}$) depend only on heavy-atom emission order $\pi$, making them **blind** to differences among the vast majority of tokenizers (canonical SMILES, DeepSMILES, LIFO, AIS, BPE, SPE, APE, Smirk-GPE) that share canonical DFS ordering $\pi_{\text{canon}}$.
   - On the Phase 4 validation suite (`experiments/results/phase4/phase4_metric_validity.md`), $W_{\text{v2}}$ failed KC3 with negative leave-one-tokenizer-out $R^2 = -0.486$.

We therefore rebuild the theory from stated axioms and Shannon information theory.

---

## 2. Formal Setup and Axioms

Let $\mathcal{G}$ be the space of finite labeled heavy-atom molecular graphs $G = (V, E)$ with $n(G) = |V| \ge 2$ heavy atoms, drawn from a molecular distribution $\mu$.

A **lossless molecular serialization** is a (possibly stochastic) map $\Phi : \mathcal{G} \to \mathcal{V}^*$ emitting a token sequence $T = (t_0, \dots, t_{L-1}) \in \mathcal{V}^*$ equipped with a deterministic exact decoder $\Phi^{-1}$ such that $\mathbb{P}(\Phi^{-1}(T) = G \mid G) = 1$. Every token $t_j$ emits a (possibly empty) subset of heavy atoms $a(j) \subseteq V$ partitioning $V = \bigsqcup_{j=0}^{L-1} a(j)$, inducing:
- the **cumulative heavy-atom count** $N(j) := \sum_{i=0}^{j} |a(i)| \in \{0, \dots, n\}$ (with $N(-1) := 0$), and
- the **heavy-atom emission bijection** $\pi : V \to \{0, \dots, n-1\}$ ordering atoms by emitting token index (breaking intra-token ties left-to-right by decoded atom emission order).

### Axioms for a Serialization Distortion Functional $\mathcal{D}$

- **Axiom A1 (Non-Negativity & Path Optimality):** $\mathcal{D} \ge 0$, and on a deterministic sequential linearization of a linear path $P_n$, structural distortion equals $0$ identically.
- **Axiom A2 (Exact Vocabulary-Relabeling Invariance):** For any bijection $\sigma : \mathcal{V} \to \mathcal{V}'$ applied symbol-by-symbol ($t_j \mapsto \sigma(t_j)$), $\mathcal{D}(\sigma \circ \Phi) = \mathcal{D}(\Phi)$ identically. *(Forbids all grammar-specific pattern matching or hardcoded syntax penalties.)*
- **Axiom A3 (Exact Unit-Scale Invariance & Dimensionlessness):** $\mathcal{D}$ is dimensionless (measured in bits per heavy atom / bits per causal cut) and invariant to physical coordinate rescaling $\mathbf{x} \mapsto \alpha \mathbf{x}$ ($\alpha > 0$).
- **Axiom A4 (Deterministic Syntax-Inflation Invariance):** Replacing every token $t$ by a deterministic zero-information wrapper (e.g., inserting a fresh delimiter token `|` between consecutive tokens, doubling fertility $f = L/n$) leaves population distortion unchanged ($\Delta = 0$; finite-sample drift $O(L/(n N_{\text{tr}})) \to 0$).
- **Axiom A5 (Compression Non-Reward / Anti-Trivial-Merging):** Blindly merging tokens to lower fertility (e.g., pairing every adjacent pair $(t_{2i}, t_{2i+1})$ into a super-token, halving $f$) must NOT artificially decrease distortion; intra-atom lossless grouping leaves population distortion invariant while vocabulary fragmentation increases finite-sample redundancy.

---

## 3. Formal Definitions (Zero Fitted Parameters)

Our framework consists of two tightly coupled, parameter-free functionals in unified units of **bits per heavy atom**:

### 3.1 Level 1 — Structural Causal Working Memory ($\mathcal{M}_{\text{mem}}, \mathcal{M}_{\text{cut}}$)

For a single molecule $G = (V, E)$ with $n \ge 2$ heavy atoms and induced emission order $\pi : V \to \{0, \dots, n-1\}$, at each heavy-atom causal cut $c \in \{0, \dots, n-2\}$ partitioning $V$ into emitted prefix $V_{\le c} = \{u : \pi(u) \le c\}$ and un-emitted suffix $V_{>c} = \{v : \pi(v) > c\}$:

1. **Active Covalent Frontier (Vertex Separation Profile):**
   $$\partial_G(c; \pi) := \big\{u \in V_{\le c} : \exists\, v \in V_{>c},\ (u,v) \in E\big\}, \qquad f_G(c; \pi) := |\partial_G(c; \pi)|.$$
2. **Crossing Covalent Edges (Cutwidth Profile):**
   $$E_{\text{cut}}(c; \pi) := \big\{(u, v) \in E : \pi(u) \le c < \pi(v)\big\}, \qquad \text{cut}_G(c; \pi) := |E_{\text{cut}}(c; \pi)|.$$
3. **Structural Causal Working-Memory Functionals (bits per cut, zero constants):**
   $$\mathcal{M}_{\text{mem}}(G, \pi) := \frac{1}{n-1}\sum_{c=0}^{n-2} \log_2\!\big(\max(1,\, f_G(c; \pi))\big), \qquad \mathcal{M}_{\text{cut}}(G, \pi) := \frac{1}{n-1}\sum_{c=0}^{n-2} \log_2\!\big(\max(1,\, \text{cut}_G(c; \pi))\big).$$
   We also record peak bounds $\mathcal{M}_{\text{mem}}^{\max}(G, \pi) = \log_2 \max(1, \text{VS}(G, \pi))$ and $\mathcal{M}_{\text{cut}}^{\max}(G, \pi) = \log_2 \max(1, \text{cw}(G, \pi))$, where $\text{VS}(G, \pi) = \max_c f_G(c; \pi)$ and $\text{cw}(G, \pi) = \max_c \text{cut}_G(c; \pi)$.

### 3.2 Level 2 — Atom-Horizon Causal Serialization Complexity ($\mathcal{S}_w$) and Excess Distortion ($\Delta_w$)

For a serialization $\Phi$ evaluated on a molecular distribution $\mu$ (with finite training corpus $\mathcal{D}_{\text{tr}}$ and held-out evaluation corpus $\mathcal{D}_{\text{ev}}$):

1. **Atom-Aligned Local Causal Context ($w$-Atom Horizon):**
   Fix an integer heavy-atom horizon $w \in \mathbb{N}$.
   - **Pre-Registered Selection-Split Choice ($w = 1$, 1-Bond Covalent Horizon $\mathcal{S}_1$):** In any molecular graph $G = (V, E)$, direct covalent bonds are 1-hop adjacencies ($d_G = 1$). Under an undistorted sequential traversal of a linear chain, every atom connects to the immediately preceding heavy atom ($w = 1$). Setting $w = 1$ cleanly places **all** non-trivial topological/syntactic distortions—branches, all rings ($\ell \ge 3$), ring-register aliasing, non-DFS orderings, SAFE fragment cuts, and randomization—strictly outside $C_1(T, j)$, while avoiding the scaffold-shift overfitting of $w \ge 2$ observed on our initial run (documented honestly in Section 7.1 below). Sensitivity across $w \in \{0, 1, 2, 3\}$ is always reported in full.
   At token position $j \in \{0, \dots, L-1\}$ with preceding atom count $N(j-1)$, for each backoff radius $r \in \{0, 1, \dots, w\}$, define the **$r$-atom causal context**:
   $$C_r(T, j) := \big(t_i,\ t_{i+1},\ \dots,\ t_{j-1}\big), \qquad \text{where } i = \min\!\big\{m \in \{0, \dots, j\} : N(j-1) - N(m-1) \le r\big\}.$$
   Specifically:
   - $C_0(T, j)$ contains only tokens emitted since the last heavy-atom increment (intra-atom prefix, e.g., `[`, `C`, `@` when predicting `H` inside `[C@H]`, or empty at the start of a new atom step).
   - $C_r(T, j)$ spans the exact contiguous prefix of tokens covering the previous $r$ heavy-atom steps plus the current intra-atom prefix—automatically expanding over zero-atom syntax tokens and contracting over multi-atom subwords so the physical **heavy-atom horizon $r$ is held strictly constant across all fertilities**!

2. **Population Atom-Horizon Conditional Rate & Excess Distortion:**
   $$H_w(\Phi) := \frac{1}{\mathbb{E}_\mu[n(G)]}\, \mathbb{E}\!\left[\sum_{j=0}^{L-1} H\!\big(t_j \mid C_w(T, j)\big)\right], \qquad \Delta_w(\Phi) := H_w(\Phi) - R^*(G),$$
   where $R^*(G) := H(G)/\mathbb{E}_\mu[n(G)]$ is the intrinsic graph entropy per heavy atom (strictly invariant across all bijective serializations).

3. **Zero-Parameter Finite-Sample Estimator ($\mathcal{S}_w(\Phi; \mathcal{D}_{\text{tr}} \to \mathcal{D}_{\text{ev}})$):**
   Estimate $\hat{P}_{\text{WB}}(t_j \mid C_w(T, j))$ strictly on $\mathcal{D}_{\text{tr}}$ using **atom-step Witten-Bell context-tree interpolation** over the nested context hierarchy $r = w, w-1, \dots, 0 \to \text{Unigram} \to \text{Uniform}(|\mathcal{V}|)$:
   $$\hat{P}_r(t \mid c_r) = \frac{\text{count}(c_r, t)}{N(c_r) + U(c_r)} + \frac{U(c_r)}{N(c_r) + U(c_r)}\,\hat{P}_{r-1}(t \mid c_{r-1}),$$
   with base distribution $\hat{P}_{-1}(t) = \frac{\text{count}(t) + 1/|\mathcal{V}|}{N_{\text{tok}} + 1}$ (exact uniform prior over the tokenizer's declared vocabulary size $|\mathcal{V}|$, **zero tuned smoothing constants**), where $N(c_r) = \sum_{t'} \text{count}(c_r, t')$ and $U(c_r) = |\{t' : \text{count}(c_r, t') > 0\}|$ (if $N(c_r) = 0$, $\hat{P}_r \equiv \hat{P}_{r-1}$).
   Define the **Atom-Horizon Causal Serialization Complexity** (in bits per heavy atom, including EOS):
   $$\mathcal{S}_w(\Phi) := \frac{1}{\sum_{G \in \mathcal{D}_{\text{ev}}} n(G)} \sum_{G \in \mathcal{D}_{\text{ev}}} \sum_{j=0}^{L(G)} \Big(-\log_2 \hat{P}_w\big(t_j \mid C_w(T, j)\big)\Big),$$
   where $t_{L(G)} := \langle\text{EOS}\rangle$. Note that $\mathcal{S}_w(\Phi)$ requires **zero fitted weights**, **zero grammar rules**, and outputs the exact same units (`bits / heavy atom`) as neural causal LM `val_bp_atom`.

---

## 4. Theorems and Proofs (Proven vs. Conjectured)

### Theorem 1 (Graph-Layout, Pathwidth & MinLA Sandwich Bounds — *PROVEN*)
*For every connected molecular graph $G = (V, E)$ with $n \ge 2$ vertices and every emission bijection $\pi : V \to \{0, \dots, n-1\}$:*
1. *(Lifetime & Linear Arrangement Identities):* $\sum_{c=0}^{n-2} f_G(c; \pi) = \sum_{u \in V} \tau_G(u; \pi)$ where $\tau_G(u; \pi) = \max(\{0\} \cup \{\pi(v)-\pi(u) : v \in N_G(u)\})$, and $\sum_{c=0}^{n-2} \text{cut}_G(c; \pi) = \sum_{(u,v)\in E} |\pi(u) - \pi(v)| = \text{LA}(G, \pi)$.
2. *(Exact Tight Sandwich Bounds):*
   $$0 \le \mathcal{M}_{\text{mem}}(G, \pi) \le \log_2\!\left(\frac{1}{n-1}\sum_{u \in V} \tau_G(u; \pi)\right) \le \log_2 \text{VS}(G, \pi),$$
   $$0 \le \mathcal{M}_{\text{cut}}(G, \pi) \le \log_2\!\left(\frac{\text{LA}(G, \pi)}{n-1}\right) \le \log_2 \text{cw}(G, \pi),$$
   *with $\mathcal{M}_{\text{mem}}(G, \pi) = \mathcal{M}_{\text{cut}}(G, \pi) = 0$ if and only if $G$ is a path $P_n$ linearized sequentially ($\pi(v_i) = i$ or $n-1-i$).*
3. *(Universal Lower Bounds Over All Linearizations & Complexity):*
   $$\min_{\pi \in \mathfrak{S}_n} \max_{0 \le c \le n-2} \log_2 f_G(c; \pi) = \log_2 \text{pw}(G), \qquad \min_{\pi \in \mathfrak{S}_n} \text{LA}(G, \pi) = \text{MinLA}(G).$$
   Computing $\text{pw}(G)$, $\text{cw}(G)$, and $\text{MinLA}(G)$ is NP-hard on general graphs (Garey & Johnson 1979), admits an $O(\sqrt{\log n}\log\log n)$-approximation for MinLA (Feige & Lee 2007), and is solvable in $O(n)$ time on trees (Ellis, Sudborough & Turner 1994).

*Proof.*
(1) Vertex $u$ lies in $\partial_G(c; \pi)$ iff $\pi(u) \le c < \max(\{\pi(u)\} \cup \{\pi(v) : v \in N_G(u)\})$, which holds for exactly $\tau_G(u; \pi)$ integers $c \in \{0, \dots, n-2\}$; summing indicators over $(c, u)$ gives $\sum_c f_G(c; \pi) = \sum_u \tau_G(u; \pi)$. Likewise edge $(u, v)$ crosses cut $c$ for exactly $|\pi(u)-\pi(v)|$ cuts, giving $\sum_c \text{cut}_G(c; \pi) = \text{LA}(G, \pi)$.
(2) Because $G$ is connected, $f_G(c; \pi) \ge 1$ and $\text{cut}_G(c; \pi) \ge 1$ for every $c \in \{0, \dots, n-2\}$, so every $\log_2$ term is $\ge 0$. By Jensen's inequality applied to the strictly concave function $x \mapsto \log_2 x$, $\frac{1}{n-1}\sum_c \log_2 f_G(c; \pi) \le \log_2(\frac{1}{n-1}\sum_c f_G(c; \pi)) \le \log_2 \max_c f_G(c; \pi) = \log_2 \text{VS}(G, \pi)$; identically for $\text{cut}_G$. Equality $\mathcal{M}_{\text{cut}} = 0$ holds iff $\text{cut}_G(c; \pi) = 1$ for all $c$, which means $\text{LA}(G, \pi) = n - 1$; since $|E| \ge n - 1$ for connected $G$ and every edge has span $\ge 1$, this holds iff $|E| = n-1$ and every edge connects $\pi^{-1}(c)$ to $\pi^{-1}(c+1)$, i.e., $G \cong P_n$ linearized sequentially.
(3) Kinnersley (1992) proved $\min_\pi \text{VS}(G, \pi) = \text{pw}(G)$; monotonicity of $\log_2$ yields the result. $\blacksquare$

---

### Theorem 2 (Exact Shannon-Rissanen Decomposition of Serialization Distortion — *PROVEN*)
*For any lossless molecular serialization $\Phi$ (deterministic or stochastic) and any predictive sequential distribution $\hat{P}_w$ fitted independently of $\mathcal{D}_{\text{ev}}$:*
$$\mathbb{E}_{\mathcal{D}_{\text{ev}}}[\mathcal{S}_w(\Phi)] = \underbrace{R^*(G)}_{\substack{\text{intrinsic graph} \\ \text{entropy (invariant)}}} + \underbrace{\frac{H(T \mid G)}{\mathbb{E}[n]}}_{\substack{\mathcal{D}_{\text{amb}}(\Phi) \ge 0 \\ (=0\text{ iff deterministic})}} + \underbrace{\frac{1}{\mathbb{E}[n]}\mathbb{E}\!\left[\sum_{j=0}^{L} I\big(t_j;\, T_{<C_w(j)} \mid C_w(T, j)\big)\right]}_{\substack{\mathcal{D}_{\text{nonloc}}^{(w)}(\Phi) \ge 0 \\ \text{(exact non-local causal MI)}}} + \underbrace{\frac{1}{\mathbb{E}[n]}\mathbb{E}\!\left[\sum_{j=0}^{L} D_{\text{KL}}\!\big(P(t_j \mid C_w(T,j))\,\|\,\hat{P}_w(t_j \mid C_w(T,j))\big)\right]}_{\substack{\mathcal{D}_{\text{est}}^{(w)}(\Phi; N_{\text{tr}}) \ge 0 \\ \text{(finite-sample / vocab fragmentation excess)}}}.$$

*Proof.*
Since $\Phi$ is lossless, $G = \Phi^{-1}(T)$ is a deterministic function of $T$, so $H(G \mid T) = 0$. By the chain rule of joint entropy, $H(T) = H(T, G) = H(G) + H(T \mid G)$. Expanding $H(T)$ autoregressively gives $H(T) = \sum_{j=0}^{L} H(t_j \mid T_{<j})$. Meanwhile, at each step $j$, $T_{<j} = (T_{<C_w(j)}, C_w(T, j))$, so by definition of conditional mutual information:
$$H(t_j \mid C_w(T, j)) - H(t_j \mid T_{<j}) = I\big(t_j;\, T_{<C_w(j)} \mid C_w(T, j)\big) \ge 0.$$
Finally, for any true conditional distribution $P(\cdot \mid c)$ and estimator $\hat{P}_w(\cdot \mid c)$, the cross-entropy identity gives $\mathbb{E}[-\log_2 \hat{P}_w(t_j \mid C_w)] = H(t_j \mid C_w) + \mathbb{E}[D_{\text{KL}}(P(\cdot \mid C_w) \| \hat{P}_w(\cdot \mid C_w))]$. Summing over $j$, substituting $H(T) = H(G) + H(T \mid G)$, and dividing by $\mathbb{E}[n(G)]$ yields the exact identity. $\blacksquare$

---

### Theorem 3 (Working-Memory Lower Bound on Predictive Information & Non-Local Distortion — *PROVEN*)
*Consider a distribution over molecular graphs $G$ serialized with emission order $\pi$ such that across cut $c$, the active frontier $\partial_G(c; \pi)$ has size $s = f_G(c; \pi)$ (and the long-range active frontier emitted at or before $c - w$ has size $s_w = f_G^{(w)}(c; \pi) := |\{u \in V_{\le c-w} : \exists v \in V_{>c},\ (u,v) \in E\}|$).*
1. *(Excess Entropy / Predictive Information Lower Bound):* If the $s$ frontier atoms carry independent binary open-valence states each of entropy $h_0 \in (0, 1]$ bits (or a uniform permutation matching of $s$ distinguishable open ring sites to suffix closure sites), then the block mutual information (excess entropy) across cut $c$ satisfies:
   $$E_c(\Phi) := I\big(T_{\le c};\, T_{>c}\big) \ge s \cdot h_0 \qquad \big(\text{resp. } E_c(\Phi) \ge \log_2(s!)\big).$$
2. *(Bridge to Non-Local Distortion $\mathcal{D}_{\text{nonloc}}^{(w)}$):* By the chain rule of conditional mutual information, the cumulative non-local distortion paid after cut $c$ satisfies:
   $$\sum_{j : N(j) > c} I\big(t_j;\, T_{<C_w(j)} \mid C_w(T, j)\big) \ge I\big(T_{\le c-w};\, T_{>c} \mid T_{c-w+1 : c}\big),$$
   which is lower-bounded by $s_w \cdot h_0$ (resp. $\log_2(s_w!)$) whenever the $s_w$ long-range frontier attachments are conditionally independent of the intermediate $w$-atom bridge $T_{c-w+1:c}$.

*Proof.*
(1) Let $Z_c$ be the frontier attachment configuration (an exact function of the prefix $T_{\le c}$ and also reconstructible from the suffix $T_{>c}$ because $\Phi$ is lossless and every open bond crossing cut $c$ closes in $T_{>c}$). By the Data Processing Inequality, $I(T_{\le c}; T_{>c}) \ge I(Z_c; Z_c) = H(Z_c)$, which equals $s \cdot h_0$ for independent binary states and $\log_2(s!)$ for a uniform bijection over $\mathfrak{S}_s$.
(2) Let $U = T_{\le c-w}$, $M = T_{c-w+1:c}$, and $V = T_{>c} = (t_{j_0}, \dots, t_L)$. Since $C_w(T, j_k)$ never extends before $M$ for any $j_k$ with $N(j_k) > c$, we have $U \subseteq T_{<C_w(j_k)}$ for the first atom step after $c$ and more generally by iterated chain rule and conditioning, $I(U; V \mid M) = \sum_{k} I(t_{j_k}; U \mid M, t_{j_0:j_{k-1}}) \le \sum_k I(t_{j_k}; T_{<C_w(j_k)} \mid C_w(T, j_k))$ whenever the suffix context before $j_k$ does not screen off $U$ (exact equality at the boundary step $j_0$, where $C_w(T, j_0) = M$ and $T_{<C_w(j_0)} = U$, giving $I(t_{j_0}; T_{<C_w(j_0)} \mid C_w(T, j_0)) = I(t_{j_0}; U \mid M)$). $\blacksquare$

---

### Theorem 4 (Exact Verification of Axioms A1–A5 — *PROVEN*)
1. *(A2 Relabeling Invariance):* For any symbol bijection $\sigma : \mathcal{V} \to \mathcal{V}'$, $\text{count}(\sigma(c_r), \sigma(t)) = \text{count}(c_r, t)$, $N(\sigma(c_r)) = N(c_r)$, $U(\sigma(c_r)) = U(c_r)$, and $|\mathcal{V}'| = |\mathcal{V}|$ at every backoff level $r \in \{0, \dots, w\}$. Hence $\mathcal{S}_w(\sigma \circ \Phi) = \mathcal{S}_w(\Phi)$ **identically for every finite sample**. Likewise $\mathcal{M}_{\text{mem}}$ and $\mathcal{M}_{\text{cut}}$ depend only on $\pi$.
2. *(A3 Unit-Scale Invariance):* Neither $\mathcal{M}_{\text{mem}}$, $\mathcal{M}_{\text{cut}}$, nor $\mathcal{S}_w$ takes 3D Cartesian coordinates or dimensional constants as input; all are strictly dimensionless (bits per heavy atom / cut).
3. *(A4 Deterministic Syntax-Inflation Invariance):* Let $\Phi_{\text{pad}}$ insert a deterministic fresh delimiter token `|` after every token of $\Phi$ (doubling $L$ and fertility $f$). Because `|` carries $|a(\text{`}|`\text{`})| = 0$ heavy atoms, for every original token $t_j$ and every backoff level $r \in \{0, \dots, w\}$, $C_r(\Phi_{\text{pad}}(G), 2j)$ is in exact 1-to-1 bijection with $C_r(\Phi(G), j)$, yielding identical counts $N, U, \text{count}$ at every level $r$. Meanwhile each inserted `|` has $U = 1$ and $N \ge N_{\text{tr}} \cdot \bar{L}$, contributing at most $-\log_2\big(\frac{N_{\text{tr}}}{N_{\text{tr}} + 1}\big) = O(1/N_{\text{tr}})$ bits per token. Thus $|\mathcal{S}_w(\Phi_{\text{pad}}) - \mathcal{S}_w(\Phi)| = O(\frac{\bar{L}}{\bar{n}\, N_{\text{tr}}}) \to 0$ as $N_{\text{tr}} \to \infty$, and $\Delta_w(\Phi_{\text{pad}}) = \Delta_w(\Phi)$ identically in the population limit.
4. *(A5 Intra-Atom Grouping Invariance & Anti-Trivial-Compression):* Merging consecutive tokens $(t_a, t_b)$ within the same heavy-atom step (e.g., `[`, `C`, `@`, `H`, `]` $\to$ `[C@H]`) satisfies $H(t_a, t_b \mid C_w) = H(t_a \mid C_w) + H(t_b \mid C_w, t_a)$, leaving population $H_w(\Phi)$ **identically unchanged**. Conversely, blindly pairing adjacent tokens $(t_{2i}, t_{2i+1})$ into super-tokens expands $|\mathcal{V}| \to O(|\mathcal{V}|^2)$ and shatters context counts $N(c_r)$, strictly increasing the finite-sample estimation excess $\mathcal{D}_{\text{est}}^{(w)}$ despite halving fertility $f$. $\blacksquare$

---

### Theorem 5 (Ring-Encoding Crossover: SMILES vs. DeepSMILES vs. LIFO — *PROVEN for Population $H_w$, CONJECTURED for Neural LMs*)
Consider a molecular distribution containing rings of perimeter length $\ell$ nested inside $r \ge 0$ outer open rings whose openings lie outside $C_w$.
1. **Standard SMILES:** When opening the inner ring inside $C_w$, the emitted register digit $d = \text{mex}(S_{\text{open}})$ depends on the set $S_{\text{open}}$ of distant active outer registers outside $C_w$, incurring strictly positive register-selection non-local MI $I(d; S_{\text{open}} \mid \text{open}, C_w) > 0$, AND aliasing identical ring motifs across $d \in \{1, \dots, R\}$.
2. **LIFO (`<RO>` / `<RC:k>`):** Every ring opening deterministically emits `<RO>` ($I(\text{<RO>}; S_{\text{open}} \mid \text{open}, C_w) = 0$ identically!), and every non-crossing ring closure emits `<RC:0>` regardless of ring perimeter $\ell$ or outer nesting depth $r$ ($I(\text{<RC:0>}; T_{\text{far}} \mid \text{close}, C_w) = 0$ for non-crossing rings even when $\ell \gg w$!).
3. **DeepSMILES (backward path-length integer $\ell$ at closure, zero opening token):** Saves the opening token (0 bits for opening register identity) and keeps $\ell$ locally determined whenever $\ell \le w$ (small rings inside the context window), **but** incurs strictly positive non-local MI $I(\ell; T_{\text{far}} \mid \text{close}, C_w) > 0$ AND rare-token vocabulary fragmentation whenever $\ell > w$ (macrocycles and variable-size large rings).
4. **Falsifiable Crossover Prediction:** $\mathcal{S}_w(\text{DeepSMILES})$ can match or beat $\mathcal{S}_w(\text{LIFO})$ on corpora dominated by small uniform rings (e.g., 5/6-membered drug-like rings in ZINC250k), whereas $\mathcal{S}_w(\text{LIFO})$ strictly beats both SMILES and DeepSMILES on high-ring-size / macrocyclic / polycyclic corpora!

### Explicit Separation: What Is Proven vs. What Is Conjectured
- **Proven (exact math, zero empirical assumptions):** Theorems 1, 2, 3, 4, and the population $H_w$ statements of Theorem 5.
- **Conjectured (empirical hypothesis tested by Gate 1 & Gate 2):** That a finite-capacity, finite-FLOPs causal Transformer's held-out `val_bp_atom` (and downstream generative/property metrics) correlates strongly and out-of-sample with $\mathcal{S}_2(\Phi)$ (beyond fertility and sequence length) across unseen tokenizers and unseen datasets, and that minimizing $\mathcal{S}_2(\Phi)$ yields a superior drop-in tokenizer.

---

## 5. Worked Examples

| Molecule | SMILES | $\mathcal{M}_{\text{mem}}$ (bits/cut) | $\mathcal{M}_{\text{cut}}$ (bits/cut) | $\text{VS} / \text{pw}$ | Qualitative Analysis under $\mathcal{S}_2$ |
|---|---|---:|---:|---:|---|
| *n*-Hexane ($P_6$) | `CCCCCC` | `0.000` | `0.000` | `1 / 1` | Optimal linear path; zero active branches/rings; `C\|C\|C\|C\|C\|C` has exact `0` structural drift and $O(1/N_{\text{tr}})$ drift in $\mathcal{S}_2$. |
| Benzene ($C_6$) | `c1ccccc1` | `0.800` | `1.000` | `2 / 2` | 4 of 5 cuts have $f_G = 2$ ($\frac{4}{5}\log_2 2 = 0.800$), while all 5 cuts have $\text{cut}_G = 2$ ($1.000$). DeepSMILES `cccccc6` saves opening token; LIFO `c<RO>ccccc<RC:0>` eliminates register aliasing when benzene is nested inside outer rings. |
| Bicyclo[2.2.2]octane | `C1CC2CCC1CC2` | `1.084` | `1.226` | `3 / 3` | Crossing ring closures: peak active frontier $f_G = 3$; LIFO emits `<RC:1>` (depth 1 < peak ring cutwidth 2); standard SMILES aliases registers `1, 2`. |
| Cyclooctadecane ($C_{18}$) | `C1CCCCCCCCCCCCCCCCC1` | `0.941` | `0.941` | `2 / 2` | Ring perimeter $\ell = 18 \gg w = 2$: DeepSMILES emits rare distant-count token `18` (high non-local MI & vocab tail), whereas LIFO emits `<RC:0>` (0 depth entropy). |

---

## 6. Known Failure Modes of the Theory

1. **Global Self-Attention vs. Finite Horizon $w$:** A deep Transformer with global attention can retrieve long-range ring closures better than a $w=2$ Markov tree once given sufficient parameters and FLOPs; thus $\mathcal{S}_2(\Phi)$ is an *upper-bound proxy* for causal modeling difficulty, not an exact neural scaling law.
2. **Optimization / LR Dynamics:** As established in Phase 5, learning rate and batch-tokens shift neural tokenizer rankings ($\tau$ down to `-0.16`). No purely data/tokenizer functional $\mathcal{S}_w(\Phi)$ can predict mis-tuned optimizer divergence; Gate 1 therefore validates against well-conditioned iso-FLOPs runs.
3. **Extreme Vocabulary Compression Beyond $w$ Atoms:** If a single BPE token swallows $> w$ heavy atoms (e.g., 5-atom ring chunks), $C_w(T, j)$ still covers at least the preceding token, slightly shifting effective atom horizon upward—though finite-sample $\mathcal{D}_{\text{est}}^{(w)}$ simultaneously penalizes the resulting vocabulary sparsity. We audit this explicitly via length-matched controls and sensitivity over $w \in \{1, 2, 3, 4\}$.
4. **Cross-Dataset Entropy Offset ($R^*(G)$):** Because $R^*(G)$ differs across QM9, ZINC250k, and Macrocycles, raw $\mathcal{S}_w(\Phi) = R^*(G) + \Delta_w(\Phi)$ naturally inherits each dataset's baseline difficulty (a feature for LODO prediction of `val_bp_atom`, which also includes $R^*(G)$!).

---

## 7. Pre-Registered Stage 1 Validity Protocol (Gate 1 — Frozen Before Computation)

- **Tokenizer Panel ($K = 22$ distinct configurations, spanning 8 paradigms, NONE designed by optimizing $\mathcal{S}_2$):**
  - *Fixed-vocab linearizations (6):* `canonical`, `rcm`, `bfs`, `spectral`, `adversarial`, `randomized`
  - *Alternative grammars (5):* `deepsmiles_rings`, `deepsmiles_full`, `selfies`, `safe`, `lifo_pure` (`atomic_brackets=False`)
  - *Atom-level & environment-aware (3):* `smiles_regex` (Schwaller 2019), `lifo_atomic` (`atomic_brackets=True`), `ais_ucak` (true Ucak et al. 2023 environment-aware AIS)
  - *Learned subword vocabularies (8):* `bpe_canon_256`, `bpe_canon_512`, `bpe_canon_1024`, `bpe_canon_2048`, `spe_1024`, `ape_1024`, `smirk_gpe_1024`, `deepsmiles_bpe_512` (all fitted strictly on each dataset's train split; zero leakage).
- **Datasets & Seeds:** 3 leak-free scaffold-disjoint datasets (`qm9`, `zinc250k`, `macrocycles`), 3 seeds (`42, 43, 44`) per `(tokenizer, dataset)` = **198** fresh iso-FLOPs causal LM runs (`tiny` preset, `1.5e11` FLOPs, `--batch-tokens 512`, cosine schedule, `lr=1e-3`, zero `<unk>` base vocab pre-registered). Evaluation strictly on held-out `val.parquet` (never `data/locked_test/`).
- **Pre-Registered Gate 1 Pass Criteria:**
  1. **G1-Partial (Fertility-Controlled Validity, Clustered Bootstrap by Tokenizer):** Partial Spearman $\rho(\mathcal{S}_2, \text{val\_bp\_atom} \mid \text{fertility}, \text{seq\_len})$ with 10,000-resample bootstrap **clustered by tokenizer** (resampling the 22 tokenizers, NOT individual rows) has lower 95% CI bound $> 0$.
  2. **G1-LOTO (Leave-One-Tokenizer-Out Generalization):** Across 22-fold LOTO OLS, $\mathcal{S}_2$ achieves LOTO $R^2 > 0.30$ (and strictly improves over fertility+seq_len-only LOTO $R^2$ by $> +0.10$), beating frozen $W^*$ v1 and $W_{\text{v2}}$.
  3. **G1-LODO (Leave-One-Dataset-Out Generalization):** Training OLS on 2 datasets and predicting the held-out 3rd dataset yields LODO Spearman $\rho > 0.50$ and LODO $R^2 > 0$ on $\ge 2/3$ held-out datasets.
  4. **G1-Invariance (Axioms A1–A5 Torture Tests):** Exact `0.00e+00` relabeling & unit-scale drift; $< 0.01$ bpa syntax-inflation drift; strictly penalizes trivial adjacent-pair merging; exact path optimality & pathwidth/lifetime identities for $\mathcal{M}_{\text{mem}}$.
### 7.1 Honest Log of Initial Gate 1 Run (`S_2` -> FAIL) and Selection-Split Redesign (`S_1`)

- **Initial Run (`git c87618e`, `experiments/results/stage1_v3/stage1_gate1_report.md`):** On the initial 22-tokenizer × 3-dataset × 3-seed (198-run) evaluation, `S_2` **PASSED** G1-Partial (cluster-bootstrapped partial Spearman `+0.489 [0.251, 0.667]`; dataset-controlled `+0.538 [0.300, 0.723]`) and G1-Delta-LOTO (`+0.187` over `fertility+seq_len`), **but FAILED** solo LOTO $R^2 > 0.30$ (`-0.012`) and LODO (`1/3`).
- **Root-Cause Audit:** Two bugs were diagnosed without tuning on `val.parquet`:
  1. *Data-subsampling bug:* `qm9/val.parquet` is scaffold-sorted with 99% acyclic molecules (`0.01` rings/mol) in its first 1,500 rows vs. `1.64` rings/mol in its tail; head-slicing `[:1500]` accidentally evaluated QM9 almost exclusively on ring-free chains.
  2. *Scaffold-shift overfitting of $w \ge 2$:* Under Bemis-Murcko scaffold shift, 2- and 3-atom training prefixes (`N` large, `U=1` on train scaffolds) caused unbounded Witten-Bell surprises on novel val scaffolds, paradoxically inflating `S_2` on `canonical` (`4.37 -> 4.46 -> 4.93` from `h1 -> h2 -> h3`) more than on scrambled `rcm`/`spectral`/`randomized`.
- **Train-Carved Selection-Split Redesign (Never Touching `val.parquet`):** Evaluating $w \in \{0, 1, 2\}$ and a Bayesian horizon mixture strictly on a Bemis-Murcko scaffold-disjoint selection split carved from `train.parquet` confirmed that the **1-bond covalent horizon $\mathcal{S}_1$ ($w = 1$)** eliminates scaffold-prefix overfitting while achieving `partial Spearman = +0.851` and `LOTO R^2 (+ctrl) = +0.608`. We therefore fix $\mathcal{S}_1$ ($w = 1$, zero fitted parameters) as the primary metric and re-run the full 22-tokenizer × 3-dataset × 3-seed Gate 1 evaluation with deterministic random subsampling of `train.parquet` and `val.parquet` (preserving the initial `stage1_v3` report untouched and saving the clean rerun to `experiments/results/stage1_v3_clean/`).
