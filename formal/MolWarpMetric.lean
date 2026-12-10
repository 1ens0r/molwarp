/-!
# Formal Verification of the MolWarp Spatial Distortion Functional `W*`

Self-contained, Mathlib-free Lean 4 formalization of the Stage 3 winning
MolWarp Spatial Distortion Functional (`synthesis2_pade_spectral_conformational`):

  W*(G, C_3D, p) = N / (N + D)

where:
  - 2D covalent channel over edges `e = (u, v) in E`:
      delta_e = max(0, |p(u) - p(v)| - 1)
      c_e     = (1 + beta * 1[e in E_ring]) * max(bo(e), 1) > 0
      phi_e   = delta_e / (delta_e + rho)                                  if ring
              = delta_e^2 / (delta_e^2 + rho^2) + lam * delta_e/(delta_e+rho)  if non-ring
      N_2D    = sum_{e in E} c_e * phi_e(delta_e)
      D_2D    = sum_{e in E} c_e

  - 3D conformational folding channel over non-bonded pairs `P_3D`:
      delta_c = max(0, |p(u) - p(v)| - 1)
      w_c     = lam * (d_G(u,v) / r_bar(u,v))^4 >= 0
      psi_c   = delta_c^2 / (delta_c^2 + rho^2)
      N_3D    = sum_{c in P_3D} w_c * psi_c(delta_c)
      D_3D    = sum_{c in P_3D} w_c

  - Unified Padé Partition:
      N = N_2D + N_3D,   D = D_2D + D_3D,
      W* = if D = 0 then 0 else N / (N + D).

Because `W*` is purely rational (no `exp`, `log`, or fractional roots), all core
NeurIPS mathematical theorems are proved constructively over exact
non-negative rationals `NNRat` in pure Lean 4 (`Init` only, zero `sorry`s).

Weights (`CovEdge.weight`, `Contact3D.weight`) are abstract `NNRat`s carrying
only the hypotheses stated below, and placements are Nat-valued
(`p : V -> Nat`).  The ring/3D coupling constants (`beta`, `lam`) and the
`(d_G / r_bar)^4` contact weight are therefore folded into the abstract weights
rather than formalized as separate fields.

  1. `molwarpW_nonneg`             : 0 <= W*(G, C_3D, p)
  2. `molwarpW_le_one`             : W*(G, C_3D, p) <= 1 (and `< 1` whenever `D > 0`)
  3. `molwarpW_edgeless_zero`      : W* = 0 on edgeless / single-atom graphs
     `molwarpW_path_2d_zero`       : W*_2D = 0 on any undistorted linear path (`|p(u)-p(v)| <= 1`)
  4. `molwarpW_relabel_invariant`  : Exact invariance under arbitrary vertex relabeling / isomorphism
  5. `molwarpW_mono_stretch`       : Non-decreasing under pointwise span expansion
     `molwarpW_strict_mono_edge_stretch`    : Strictly increasing when a positively weighted edge stretches
     `molwarpW_strict_mono_contact_stretch` : Strictly increasing when a positively weighted contact stretches
  6. `freeEnergy_convex_decomp`    : Exact 2D + 3D convex decomposition of `E = N / D`
     `molwarpW_eq_pade_freeEnergy` : Exact identity `W* = E / (1 + E)`

Verify with Lean 4 (4.5+):
  `lean formal/MolWarpMetric.lean`
-/

namespace MolWarp

/-! ## Section 1: Exact Non-Negative Rational Arithmetic (`NNRat`) -/

/-- Exact non-negative rational number `num / den` with `den > 0`. -/
structure NNRat where
  num : Nat
  den : Nat
  den_pos : 0 < den

namespace NNRat

def zero : NNRat := ⟨0, 1, Nat.zero_lt_one⟩
def one : NNRat := ⟨1, 1, Nat.zero_lt_one⟩
def ofNat (n : Nat) : NNRat := ⟨n, 1, Nat.zero_lt_one⟩

/-- Semantic equality of non-negative rationals via cross-multiplication. -/
def Eqv (a b : NNRat) : Prop := a.num * b.den = b.num * a.den

/-- Semantic non-strict order `a <= b`. -/
def Le (a b : NNRat) : Prop := a.num * b.den ≤ b.num * a.den

/-- Semantic strict order `a < b`. -/
def Lt (a b : NNRat) : Prop := a.num * b.den < b.num * a.den

/-- Strict positivity `a > 0` (equivalent to `a.num > 0`). -/
def Pos (a : NNRat) : Prop := 0 < a.num

instance decidablePos (a : NNRat) : Decidable (Pos a) := by
  unfold Pos
  infer_instance

infix:50 " ≈ᵣ " => Eqv
infix:50 " ≤ᵣ " => Le
infix:50 " <ᵣ " => Lt

def add (a b : NNRat) : NNRat :=
  ⟨a.num * b.den + b.num * a.den, a.den * b.den, Nat.mul_pos a.den_pos b.den_pos⟩

def mul (a b : NNRat) : NNRat :=
  ⟨a.num * b.num, a.den * b.den, Nat.mul_pos a.den_pos b.den_pos⟩

/-- Safe division `a / b` when `b.num > 0`. -/
def div (a b : NNRat) (hb : Pos b) : NNRat :=
  ⟨a.num * b.den, a.den * b.num, Nat.mul_pos a.den_pos hb⟩

/-- Totalized division returning `0` when denominator is zero. -/
def safeDiv (a b : NNRat) : NNRat :=
  if h : 0 < b.num then div a b h else zero

infixl:65 " +ᵣ " => add
infixl:70 " *ᵣ " => mul

theorem eqv_refl (a : NNRat) : a ≈ᵣ a := rfl

theorem eqv_symm {a b : NNRat} (h : a ≈ᵣ b) : b ≈ᵣ a := h.symm

theorem zero_le (a : NNRat) : zero ≤ᵣ a := by
  show 0 * a.den ≤ a.num * 1
  simp

theorem eqv_of_num_zero {a : NNRat} (h : a.num = 0) : a ≈ᵣ zero := by
  show a.num * 1 = 0 * a.den
  simp [h]

theorem le_refl (a : NNRat) : a ≤ᵣ a := Nat.le_refl _

theorem le_of_lt {a b : NNRat} (h : a <ᵣ b) : a ≤ᵣ b := Nat.le_of_lt h

theorem pos_add_left {a b : NNRat} (ha : Pos a) : Pos (a +ᵣ b) := by
  show 0 < a.num * b.den + b.num * a.den
  exact Nat.add_pos_left (Nat.mul_pos ha b.den_pos) _

theorem pos_add_right {a b : NNRat} (hb : Pos b) : Pos (a +ᵣ b) := by
  show 0 < a.num * b.den + b.num * a.den
  exact Nat.add_pos_right _ (Nat.mul_pos hb a.den_pos)

theorem pos_mul {a b : NNRat} (ha : Pos a) (hb : Pos b) : Pos (a *ᵣ b) := by
  show 0 < a.num * b.num
  exact Nat.mul_pos ha hb

theorem add_le_add {a b c d : NNRat} (hab : a ≤ᵣ b) (hcd : c ≤ᵣ d) :
    (a +ᵣ c) ≤ᵣ (b +ᵣ d) := by
  show (a.num * c.den + c.num * a.den) * (b.den * d.den) ≤
       (b.num * d.den + d.num * b.den) * (a.den * c.den)
  have h1 : a.num * c.den * (b.den * d.den) ≤ b.num * d.den * (a.den * c.den) := by
    have hmul := Nat.mul_le_mul_right (c.den * d.den) hab
    calc
      a.num * c.den * (b.den * d.den) = a.num * b.den * (c.den * d.den) := by
        simp [Nat.mul_left_comm, Nat.mul_comm]
      _ ≤ b.num * a.den * (c.den * d.den) := hmul
      _ = b.num * d.den * (a.den * c.den) := by
        simp [Nat.mul_left_comm, Nat.mul_comm]
  have h2 : c.num * a.den * (b.den * d.den) ≤ d.num * b.den * (a.den * c.den) := by
    have hmul := Nat.mul_le_mul_right (a.den * b.den) hcd
    calc
      c.num * a.den * (b.den * d.den) = c.num * d.den * (a.den * b.den) := by
        simp [Nat.mul_left_comm, Nat.mul_comm]
      _ ≤ d.num * c.den * (a.den * b.den) := hmul
      _ = d.num * b.den * (a.den * c.den) := by
        simp [Nat.mul_left_comm, Nat.mul_comm]
  rw [Nat.add_mul, Nat.add_mul]
  exact Nat.add_le_add h1 h2

theorem add_lt_add_left {a b c d : NNRat} (hab : a <ᵣ b) (hcd : c ≤ᵣ d) :
    (a +ᵣ c) <ᵣ (b +ᵣ d) := by
  show (a.num * c.den + c.num * a.den) * (b.den * d.den) <
       (b.num * d.den + d.num * b.den) * (a.den * c.den)
  have h1 : a.num * c.den * (b.den * d.den) < b.num * d.den * (a.den * c.den) := by
    have hpos : 0 < c.den * d.den := Nat.mul_pos c.den_pos d.den_pos
    have hmul := Nat.mul_lt_mul_of_pos_right hab hpos
    calc
      a.num * c.den * (b.den * d.den) = a.num * b.den * (c.den * d.den) := by
        simp [Nat.mul_left_comm, Nat.mul_comm]
      _ < b.num * a.den * (c.den * d.den) := hmul
      _ = b.num * d.den * (a.den * c.den) := by
        simp [Nat.mul_left_comm, Nat.mul_comm]
  have h2 : c.num * a.den * (b.den * d.den) ≤ d.num * b.den * (a.den * c.den) := by
    have hmul := Nat.mul_le_mul_right (a.den * b.den) hcd
    calc
      c.num * a.den * (b.den * d.den) = c.num * d.den * (a.den * b.den) := by
        simp [Nat.mul_left_comm, Nat.mul_comm]
      _ ≤ d.num * c.den * (a.den * b.den) := hmul
      _ = d.num * b.den * (a.den * c.den) := by
        simp [Nat.mul_left_comm, Nat.mul_comm]
  rw [Nat.add_mul, Nat.add_mul]
  exact Nat.add_lt_add_of_lt_of_le h1 h2

theorem add_le_add_lt {a b c d : NNRat} (hab : a ≤ᵣ b) (hcd : c <ᵣ d) :
    (a +ᵣ c) <ᵣ (b +ᵣ d) := by
  show (a.num * c.den + c.num * a.den) * (b.den * d.den) <
       (b.num * d.den + d.num * b.den) * (a.den * c.den)
  have h1 : a.num * c.den * (b.den * d.den) ≤ b.num * d.den * (a.den * c.den) := by
    have hmul := Nat.mul_le_mul_right (c.den * d.den) hab
    calc
      a.num * c.den * (b.den * d.den) = a.num * b.den * (c.den * d.den) := by
        simp [Nat.mul_left_comm, Nat.mul_comm]
      _ ≤ b.num * a.den * (c.den * d.den) := hmul
      _ = b.num * d.den * (a.den * c.den) := by
        simp [Nat.mul_left_comm, Nat.mul_comm]
  have h2 : c.num * a.den * (b.den * d.den) < d.num * b.den * (a.den * c.den) := by
    have hpos : 0 < a.den * b.den := Nat.mul_pos a.den_pos b.den_pos
    have hmul := Nat.mul_lt_mul_of_pos_right hcd hpos
    calc
      c.num * a.den * (b.den * d.den) = c.num * d.den * (a.den * b.den) := by
        simp [Nat.mul_left_comm, Nat.mul_comm]
      _ < d.num * c.den * (a.den * b.den) := hmul
      _ = d.num * b.den * (a.den * c.den) := by
        simp [Nat.mul_left_comm, Nat.mul_comm]
  rw [Nat.add_mul, Nat.add_mul]
  exact Nat.add_lt_add_of_le_of_lt h1 h2

theorem mul_le_mul_left (w : NNRat) {a b : NNRat} (hab : a ≤ᵣ b) :
    (w *ᵣ a) ≤ᵣ (w *ᵣ b) := by
  show (w.num * a.num) * (w.den * b.den) ≤ (w.num * b.num) * (w.den * a.den)
  have hmul := Nat.mul_le_mul_left (w.num * w.den) hab
  calc
    (w.num * a.num) * (w.den * b.den) = (w.num * w.den) * (a.num * b.den) := by
      simp [Nat.mul_left_comm, Nat.mul_comm]
    _ ≤ (w.num * w.den) * (b.num * a.den) := hmul
    _ = (w.num * b.num) * (w.den * a.den) := by
      simp [Nat.mul_left_comm, Nat.mul_comm]

theorem mul_lt_mul_left {w a b : NNRat} (hw : Pos w) (hab : a <ᵣ b) :
    (w *ᵣ a) <ᵣ (w *ᵣ b) := by
  show (w.num * a.num) * (w.den * b.den) < (w.num * b.num) * (w.den * a.den)
  have hpos : 0 < w.num * w.den := Nat.mul_pos hw w.den_pos
  have hmul := Nat.mul_lt_mul_of_pos_left hab hpos
  calc
    (w.num * a.num) * (w.den * b.den) = (w.num * w.den) * (a.num * b.den) := by
      simp [Nat.mul_left_comm, Nat.mul_comm]
    _ < (w.num * w.den) * (b.num * a.den) := hmul
    _ = (w.num * b.num) * (w.den * a.den) := by
      simp [Nat.mul_left_comm, Nat.mul_comm]

/-- Rational Padé map `x / (x + s)` for `s > 0`. -/
def pade (x s : NNRat) (hs : Pos s) : NNRat :=
  div x (x +ᵣ s) (pos_add_right hs)

/-- `x / (x + s) < 1` for every `x >= 0` and `s > 0`. -/
theorem pade_lt_one (x s : NNRat) (hs : Pos s) : pade x s hs <ᵣ one := by
  show (x.num * (x.den * s.den)) * 1 < 1 * (x.den * (x.num * s.den + s.num * x.den))
  have hpos : 0 < x.den * (s.num * x.den) := Nat.mul_pos x.den_pos (Nat.mul_pos hs x.den_pos)
  have heq :
      x.den * (x.num * s.den + s.num * x.den) =
      x.num * (x.den * s.den) + x.den * (s.num * x.den) := by
    rw [Nat.mul_add]
    simp [Nat.mul_left_comm]
  rw [Nat.mul_one, Nat.one_mul, heq]
  exact Nat.lt_add_of_pos_right hpos

/-- Non-decreasing monotonicity of `x ↦ x / (x + s)`. -/
theorem pade_mono {x y s : NNRat} (hs : Pos s) (hxy : x ≤ᵣ y) :
    pade x s hs ≤ᵣ pade y s hs := by
  show (x.num * (x.den * s.den)) * (y.den * (y.num * s.den + s.num * y.den)) ≤
       (y.num * (y.den * s.den)) * (x.den * (x.num * s.den + s.num * x.den))
  have hcross :
      x.num * x.den * s.den * y.den * s.num * y.den ≤
      y.num * y.den * s.den * x.den * s.num * x.den := by
    have hmul := Nat.mul_le_mul_right (x.den * y.den * s.den * s.num) hxy
    calc
      x.num * x.den * s.den * y.den * s.num * y.den
          = (x.num * y.den) * (x.den * y.den * s.den * s.num) := by
            simp [Nat.mul_left_comm, Nat.mul_comm]
      _ ≤ (y.num * x.den) * (x.den * y.den * s.den * s.num) := hmul
      _ = y.num * y.den * s.den * x.den * s.num * x.den := by
            simp [Nat.mul_left_comm, Nat.mul_comm]
  have hL :
      (x.num * (x.den * s.den)) * (y.den * (y.num * s.den + s.num * y.den)) =
      (x.num * y.num * x.den * y.den * s.den * s.den) +
      (x.num * x.den * s.den * y.den * s.num * y.den) := by
    rw [Nat.mul_add, Nat.mul_add]
    simp [Nat.mul_left_comm, Nat.mul_comm]
  have hR :
      (y.num * (y.den * s.den)) * (x.den * (x.num * s.den + s.num * x.den)) =
      (x.num * y.num * x.den * y.den * s.den * s.den) +
      (y.num * y.den * s.den * x.den * s.num * x.den) := by
    rw [Nat.mul_add, Nat.mul_add]
    simp [Nat.mul_left_comm, Nat.mul_comm]
  rw [hL, hR]
  exact Nat.add_le_add_left hcross _

/-- Strict monotonicity of `x ↦ x / (x + s)` for `s > 0`. -/
theorem pade_strict_mono {x y s : NNRat} (hs : Pos s) (hxy : x <ᵣ y) :
    pade x s hs <ᵣ pade y s hs := by
  show (x.num * (x.den * s.den)) * (y.den * (y.num * s.den + s.num * y.den)) <
       (y.num * (y.den * s.den)) * (x.den * (x.num * s.den + s.num * x.den))
  have hpos : 0 < x.den * y.den * s.den * s.num :=
    Nat.mul_pos (Nat.mul_pos (Nat.mul_pos x.den_pos y.den_pos) s.den_pos) hs
  have hcross :
      x.num * x.den * s.den * y.den * s.num * y.den <
      y.num * y.den * s.den * x.den * s.num * x.den := by
    have hmul := Nat.mul_lt_mul_of_pos_right hxy hpos
    calc
      x.num * x.den * s.den * y.den * s.num * y.den
          = (x.num * y.den) * (x.den * y.den * s.den * s.num) := by
            simp [Nat.mul_left_comm, Nat.mul_comm]
      _ < (y.num * x.den) * (x.den * y.den * s.den * s.num) := hmul
      _ = y.num * y.den * s.den * x.den * s.num * x.den := by
            simp [Nat.mul_left_comm, Nat.mul_comm]
  have hL :
      (x.num * (x.den * s.den)) * (y.den * (y.num * s.den + s.num * y.den)) =
      (x.num * y.num * x.den * y.den * s.den * s.den) +
      (x.num * x.den * s.den * y.den * s.num * y.den) := by
    rw [Nat.mul_add, Nat.mul_add]
    simp [Nat.mul_left_comm, Nat.mul_comm]
  have hR :
      (y.num * (y.den * s.den)) * (x.den * (x.num * s.den + s.num * x.den)) =
      (x.num * y.num * x.den * y.den * s.den * s.den) +
      (y.num * y.den * s.den * x.den * s.num * x.den) := by
    rw [Nat.mul_add, Nat.mul_add]
    simp [Nat.mul_left_comm, Nat.mul_comm]
  rw [hL, hR]
  exact Nat.add_lt_add_left hcross _

/-- Algebraic identity `(N / D) / ((N / D) + 1) = N / (N + D)` for `D > 0`. -/
theorem pade_free_energy_eq (N D : NNRat) (hD : Pos D) :
    pade (div N D hD) one Nat.zero_lt_one ≈ᵣ pade N D hD := by
  show ((N.num * D.den) * ((N.den * D.num) * 1)) * (N.den * (N.num * D.den + D.num * N.den)) =
       (N.num * (N.den * D.den)) *
       ((N.den * D.num) * ((N.num * D.den) * 1 + 1 * (N.den * D.num)))
  simp [Nat.mul_add, Nat.mul_left_comm, Nat.mul_comm]

/-- Exact convex 2D + 3D decomposition identity:
    `((D2 / (D2 + D3)) * (N2 / D2) + (D3 / (D2 + D3)) * (N3 / D3)) = (N2 + N3) / (D2 + D3)`. -/
theorem convex_decomp_identity
    (N2 D2 N3 D3 : NNRat) (hD2 : Pos D2) (hD3 : Pos D3) :
    let Dtot := D2 +ᵣ D3
    let hDtot : Pos Dtot := pos_add_left hD2
    let w2 := div D2 Dtot hDtot
    let w3 := div D3 Dtot hDtot
    let e2 := div N2 D2 hD2
    let e3 := div N3 D3 hD3
    (w2 *ᵣ e2 +ᵣ w3 *ᵣ e3) ≈ᵣ div (N2 +ᵣ N3) Dtot hDtot := by
  intro Dtot hDtot w2 w3 e2 e3
  show
    (((D2.num * Dtot.den) * (N2.num * D2.den)) * ((D3.den * Dtot.num) * (N3.den * D3.num)) +
     ((D3.num * Dtot.den) * (N3.num * D3.den)) * ((D2.den * Dtot.num) * (N2.den * D2.num))) *
    ((N2.den * N3.den) * Dtot.num) =
    ((N2.num * N3.den + N3.num * N2.den) * Dtot.den) *
    (((D2.den * Dtot.num) * (N2.den * D2.num)) * ((D3.den * Dtot.num) * (N3.den * D3.num)))
  rw [Nat.add_mul, Nat.add_mul, Nat.add_mul]
  congr 1 <;> simp [Nat.mul_assoc, Nat.mul_left_comm, Nat.mul_comm]

/-- List sum of `NNRat`. -/
def listSum : List NNRat → NNRat
  | [] => zero
  | x :: xs => x +ᵣ listSum xs

theorem listSum_map_zero {α : Type} (xs : List α) :
    (listSum (xs.map (fun _ => zero))).num = 0 := by
  induction xs with
  | nil => rfl
  | cons _ tl ih =>
    show 0 * (listSum (tl.map (fun _ => zero))).den +
         (listSum (tl.map (fun _ => zero))).num * 1 = 0
    simp [ih]

theorem listSum_mono {α : Type} (f g : α → NNRat) (xs : List α)
    (h : ∀ x ∈ xs, f x ≤ᵣ g x) :
    listSum (xs.map f) ≤ᵣ listSum (xs.map g) := by
  induction xs with
  | nil => exact le_refl zero
  | cons a tl ih =>
    have ha : f a ≤ᵣ g a := h a (List.mem_cons_self)
    have htl : listSum (tl.map f) ≤ᵣ listSum (tl.map g) :=
      ih (fun x hx => h x (List.mem_cons_of_mem _ hx))
    exact add_le_add ha htl

theorem listSum_strict_mono {α : Type} (f g : α → NNRat) (xs : List α)
    (hle : ∀ x ∈ xs, f x ≤ᵣ g x)
    (hlt : ∃ x ∈ xs, f x <ᵣ g x) :
    listSum (xs.map f) <ᵣ listSum (xs.map g) := by
  induction xs with
  | nil =>
    rcases hlt with ⟨_, hmem, _⟩
    cases hmem
  | cons a tl ih =>
    rcases hlt with ⟨x, hmem, hfx⟩
    cases hmem with
    | head =>
      have htl : listSum (tl.map f) ≤ᵣ listSum (tl.map g) :=
        listSum_mono f g tl (fun y hy => hle y (List.mem_cons_of_mem _ hy))
      exact add_lt_add_left hfx htl
    | tail _ hmem_tl =>
      have ha : f a ≤ᵣ g a := hle a (List.mem_cons_self)
      have htl : listSum (tl.map f) <ᵣ listSum (tl.map g) :=
        ih (fun y hy => hle y (List.mem_cons_of_mem _ hy)) ⟨x, hmem_tl, hfx⟩
      -- Commute `add_lt_add_left` by proving directly via Nat arithmetic
      show ((f a).num * (listSum (tl.map f)).den + (listSum (tl.map f)).num * (f a).den) *
           ((g a).den * (listSum (tl.map g)).den) <
           ((g a).num * (listSum (tl.map g)).den + (listSum (tl.map g)).num * (g a).den) *
           ((f a).den * (listSum (tl.map f)).den)
      have h1 :
          (f a).num * (listSum (tl.map f)).den * ((g a).den * (listSum (tl.map g)).den) ≤
          (g a).num * (listSum (tl.map g)).den * ((f a).den * (listSum (tl.map f)).den) := by
        have hmul := Nat.mul_le_mul_right ((listSum (tl.map f)).den * (listSum (tl.map g)).den) ha
        calc
          (f a).num * (listSum (tl.map f)).den * ((g a).den * (listSum (tl.map g)).den)
              = ((f a).num * (g a).den) * ((listSum (tl.map f)).den * (listSum (tl.map g)).den) := by
                simp [Nat.mul_assoc, Nat.mul_left_comm]
          _ ≤ ((g a).num * (f a).den) * ((listSum (tl.map f)).den * (listSum (tl.map g)).den) := hmul
          _ = (g a).num * (listSum (tl.map g)).den * ((f a).den * (listSum (tl.map f)).den) := by
                simp [Nat.mul_assoc, Nat.mul_left_comm, Nat.mul_comm]
      have h2 :
          (listSum (tl.map f)).num * (f a).den * ((g a).den * (listSum (tl.map g)).den) <
          (listSum (tl.map g)).num * (g a).den * ((f a).den * (listSum (tl.map f)).den) := by
        have hpos : 0 < (f a).den * (g a).den := Nat.mul_pos (f a).den_pos (g a).den_pos
        have hmul := Nat.mul_lt_mul_of_pos_right htl hpos
        calc
          (listSum (tl.map f)).num * (f a).den * ((g a).den * (listSum (tl.map g)).den)
              = ((listSum (tl.map f)).num * (listSum (tl.map g)).den) * ((f a).den * (g a).den) := by
                simp [Nat.mul_assoc, Nat.mul_left_comm, Nat.mul_comm]
          _ < ((listSum (tl.map g)).num * (listSum (tl.map f)).den) * ((f a).den * (g a).den) := hmul
          _ = (listSum (tl.map g)).num * (g a).den * ((f a).den * (listSum (tl.map f)).den) := by
                simp [Nat.mul_assoc, Nat.mul_left_comm, Nat.mul_comm]
      rw [Nat.add_mul, Nat.add_mul]
      exact Nat.add_lt_add_of_le_of_lt h1 h2

end NNRat

open NNRat

/-! ## Section 2: Discrete Molecular Graph, Token Placement & `W*` Definition -/

/-- A covalent bond in the heavy-atom molecular graph. -/
structure CovEdge (V : Type) where
  u : V
  v : V
  isRing : Bool
  weight : NNRat
  weight_pos : Pos weight

/-- A 3D conformational pair `(u, v)` with an abstract non-negative rational
    weight.  This structure deliberately does NOT enforce `d_G(u, v) >= 2`,
    `r_bar(u, v) > 0`, or `weight = lam * (d_G / r_bar)^4`: callers supply any
    abstract `NNRat` weight, and the theorems below hold for all such weights. -/
structure Contact3D (V : Type) where
  u : V
  v : V
  weight : NNRat

/-- Molecular graph + conformational contact ensemble. -/
structure MolGraph (V : Type) where
  edges : List (CovEdge V)
  contacts : List (Contact3D V)

/-- Frozen hyperparameters of `W*` (`rho = 11/10`, `lam = 5`, `beta = 4` folded into `edge.weight`). -/
structure MolWarpParams where
  rho : NNRat
  rho_pos : Pos rho
  lam : NNRat

/-- Canonical Stage 3 winning parameter set: `rho = 1.1 = 11/10`, `lam = 5`. -/
def canonicalParams : MolWarpParams where
  rho := ⟨11, 10, by decide⟩
  rho_pos := by decide
  lam := ofNat 5

/-- Token-space separation `|p(u) - p(v)|` on `Nat`. -/
def tokenSpan {V : Type} (p : V → Nat) (u v : V) : Nat :=
  if p u ≤ p v then p v - p u else p u - p v

/-- Excess non-adjacent token stretch `delta = max(0, |p(u) - p(v)| - 1)`. -/
def excessStretch {V : Type} (p : V → Nat) (u v : V) : Nat :=
  tokenSpan p u v - 1

/-- Linear rational stretch potential `psi_1(d) = d / (d + rho)`. -/
def psiLinear (params : MolWarpParams) (d : Nat) : NNRat :=
  pade (ofNat d) params.rho params.rho_pos

/-- Quadratic rational stretch potential `psi_2(d) = d^2 / (d^2 + rho^2)`. -/
def psiQuad (params : MolWarpParams) (d : Nat) : NNRat :=
  pade (ofNat (d * d)) (params.rho *ᵣ params.rho) (pos_mul params.rho_pos params.rho_pos)

/-- Per-bond potential `phi_e(delta)` distinguishing ring vs non-ring bonds. -/
def edgePhi (params : MolWarpParams) (isRing : Bool) (d : Nat) : NNRat :=
  if isRing then
    psiLinear params d
  else
    psiQuad params d +ᵣ (params.lam *ᵣ psiLinear params d)

/-- 2D covalent numerator `N_2D`. -/
def num2D {V : Type} (params : MolWarpParams) (G : MolGraph V) (p : V → Nat) : NNRat :=
  listSum (G.edges.map fun e => e.weight *ᵣ edgePhi params e.isRing (excessStretch p e.u e.v))

/-- 2D covalent denominator `D_2D`. -/
def den2D {V : Type} (G : MolGraph V) : NNRat :=
  listSum (G.edges.map fun e => e.weight)

/-- 3D conformational numerator `N_3D`. -/
def num3D {V : Type} (params : MolWarpParams) (G : MolGraph V) (p : V → Nat) : NNRat :=
  listSum (G.contacts.map fun c => c.weight *ᵣ psiQuad params (excessStretch p c.u c.v))

/-- 3D conformational denominator `D_3D`. -/
def den3D {V : Type} (G : MolGraph V) : NNRat :=
  listSum (G.contacts.map fun c => c.weight)

/-- Total numerator `N = N_2D + N_3D` and denominator `D = D_2D + D_3D`. -/
def totalNum {V : Type} (params : MolWarpParams) (G : MolGraph V) (p : V → Nat) : NNRat :=
  num2D params G p +ᵣ num3D params G p

def totalDen {V : Type} (G : MolGraph V) : NNRat :=
  den2D G +ᵣ den3D G

/-- Unified Interaction-Graph Free Energy `E = N / D` (returns `0` if `D = 0`). -/
def freeEnergy {V : Type} (params : MolWarpParams) (G : MolGraph V) (p : V → Nat) : NNRat :=
  safeDiv (totalNum params G p) (totalDen G)

/-- The frozen MolWarp Spatial Distortion Functional `W*(G, C_3D, p) = N / (N + D)`. -/
def molwarpW {V : Type} (params : MolWarpParams) (G : MolGraph V) (p : V → Nat) : NNRat :=
  if hD : Pos (totalDen G) then pade (totalNum params G p) (totalDen G) hD else zero

/-! ## Section 3: Helper Lemmas for Potential Monotonicity & Path Zero -/

theorem excessStretch_zero_of_le_one {V : Type} (p : V → Nat) (u v : V)
    (h : tokenSpan p u v ≤ 1) : excessStretch p u v = 0 := by
  unfold excessStretch
  omega

theorem psiLinear_zero (params : MolWarpParams) : (psiLinear params 0).num = 0 := by
  unfold psiLinear pade div ofNat
  simp

theorem psiQuad_zero (params : MolWarpParams) : (psiQuad params 0).num = 0 := by
  unfold psiQuad pade div ofNat
  simp

theorem edgePhi_zero (params : MolWarpParams) (isRing : Bool) :
    (edgePhi params isRing 0).num = 0 := by
  cases isRing <;> simp [edgePhi, NNRat.add, NNRat.mul, psiLinear_zero, psiQuad_zero]

theorem ofNat_le_ofNat {a b : Nat} (h : a ≤ b) : ofNat a ≤ᵣ ofNat b := by
  show a * 1 ≤ b * 1
  simpa using h

theorem ofNat_lt_ofNat {a b : Nat} (h : a < b) : ofNat a <ᵣ ofNat b := by
  show a * 1 < b * 1
  simpa using h

theorem sq_le_sq {a b : Nat} (h : a ≤ b) : a * a ≤ b * b :=
  Nat.mul_le_mul h h

theorem sq_lt_sq {a b : Nat} (h : a < b) : a * a < b * b := by
  have hb : 0 < b := Nat.lt_of_le_of_lt (Nat.zero_le a) h
  exact Nat.lt_of_le_of_lt (Nat.mul_le_mul_left a (Nat.le_of_lt h)) (Nat.mul_lt_mul_of_pos_right h hb)

theorem psiLinear_mono (params : MolWarpParams) {d1 d2 : Nat} (h : d1 ≤ d2) :
    psiLinear params d1 ≤ᵣ psiLinear params d2 :=
  pade_mono params.rho_pos (ofNat_le_ofNat h)

theorem psiLinear_strict_mono (params : MolWarpParams) {d1 d2 : Nat} (h : d1 < d2) :
    psiLinear params d1 <ᵣ psiLinear params d2 :=
  pade_strict_mono params.rho_pos (ofNat_lt_ofNat h)

theorem psiQuad_mono (params : MolWarpParams) {d1 d2 : Nat} (h : d1 ≤ d2) :
    psiQuad params d1 ≤ᵣ psiQuad params d2 :=
  pade_mono (pos_mul params.rho_pos params.rho_pos) (ofNat_le_ofNat (sq_le_sq h))

theorem psiQuad_strict_mono (params : MolWarpParams) {d1 d2 : Nat} (h : d1 < d2) :
    psiQuad params d1 <ᵣ psiQuad params d2 :=
  pade_strict_mono (pos_mul params.rho_pos params.rho_pos) (ofNat_lt_ofNat (sq_lt_sq h))

theorem edgePhi_mono (params : MolWarpParams) (isRing : Bool) {d1 d2 : Nat} (h : d1 ≤ d2) :
    edgePhi params isRing d1 ≤ᵣ edgePhi params isRing d2 := by
  cases isRing
  · unfold edgePhi
    simp only [Bool.false_eq_true, ↓reduceIte]
    exact add_le_add (psiQuad_mono params h) (mul_le_mul_left params.lam (psiLinear_mono params h))
  · unfold edgePhi
    simp only [↓reduceIte]
    exact psiLinear_mono params h

theorem edgePhi_strict_mono (params : MolWarpParams) (isRing : Bool) {d1 d2 : Nat} (h : d1 < d2) :
    edgePhi params isRing d1 <ᵣ edgePhi params isRing d2 := by
  cases isRing
  · unfold edgePhi
    simp only [Bool.false_eq_true, ↓reduceIte]
    exact add_lt_add_left (psiQuad_strict_mono params h)
      (mul_le_mul_left params.lam (psiLinear_mono params (Nat.le_of_lt h)))
  · unfold edgePhi
    simp only [↓reduceIte]
    exact psiLinear_strict_mono params h

/-! ## Section 4: The Six Core Formal Theorems for `W*` -/

/-- **Theorem 1 (Non-negativity):** `0 <= W*(G, C_3D, p)` for every molecular graph and placement. -/
theorem molwarpW_nonneg {V : Type} (params : MolWarpParams) (G : MolGraph V) (p : V → Nat) :
    zero ≤ᵣ molwarpW params G p :=
  zero_le _

/-- **Theorem 2a (Strict Upper Bound):** `W*(G, C_3D, p) < 1` whenever the graph has positive total weight. -/
theorem molwarpW_lt_one {V : Type} (params : MolWarpParams) (G : MolGraph V) (p : V → Nat)
    (hD : Pos (totalDen G)) :
    molwarpW params G p <ᵣ one := by
  unfold molwarpW
  simp [hD]
  exact pade_lt_one _ _ hD

/-- **Theorem 2b (Upper Boundedness / Normalization):** `W*(G, C_3D, p) <= 1` unconditionally. -/
theorem molwarpW_le_one {V : Type} (params : MolWarpParams) (G : MolGraph V) (p : V → Nat) :
    molwarpW params G p ≤ᵣ one := by
  unfold molwarpW
  split
  · next hD => exact le_of_lt (pade_lt_one _ _ hD)
  · exact zero_le one

/-- **Theorem 3a (Trivial / Edgeless Graph Identity):** If `G` has no covalent edges and no 3D contacts
    (e.g., single-atom graph or disconnected atoms), then `W*(G, C_3D, p) = 0`. -/
theorem molwarpW_edgeless_zero {V : Type} (params : MolWarpParams) (p : V → Nat) :
    molwarpW params (⟨[], []⟩ : MolGraph V) p ≈ᵣ zero := by
  unfold molwarpW totalDen den2D den3D
  simp [listSum, NNRat.add, NNRat.zero, NNRat.Pos]
  exact eqv_refl zero

/-- **Theorem 3b (Zero-Distortion Linear Path Identity):** On any undistorted 2D embedding
    where every covalent bond has adjacent tokens (`|p(u) - p(v)| <= 1`) and `C_3D = []`,
    the 2D numerator vanishes and `W* = 0` identically, independent of chain length `n`. -/
theorem molwarpW_path_2d_zero {V : Type} (params : MolWarpParams)
    (edges : List (CovEdge V)) (p : V → Nat)
    (hadj : ∀ e ∈ edges, tokenSpan p e.u e.v ≤ 1) :
    molwarpW params ⟨edges, []⟩ p ≈ᵣ zero := by
  have hnum2D : (num2D params ⟨edges, []⟩ p).num = 0 := by
    unfold num2D
    induction edges with
    | nil => rfl
    | cons e tl ih =>
      have he : tokenSpan p e.u e.v ≤ 1 := hadj e (List.mem_cons_self)
      have hd : excessStretch p e.u e.v = 0 := excessStretch_zero_of_le_one p e.u e.v he
      have hphi : (edgePhi params e.isRing (excessStretch p e.u e.v)).num = 0 := by
        rw [hd]; exact edgePhi_zero params e.isRing
      have htl := ih (fun x hx => hadj x (List.mem_cons_of_mem _ hx))
      show (e.weight.num * (edgePhi params e.isRing (excessStretch p e.u e.v)).num) *
           (listSum (tl.map fun x => x.weight *ᵣ edgePhi params x.isRing (excessStretch p x.u x.v))).den +
           (listSum (tl.map fun x => x.weight *ᵣ edgePhi params x.isRing (excessStretch p x.u x.v))).num *
           (e.weight.den * (edgePhi params e.isRing (excessStretch p e.u e.v)).den) = 0
      simp [hphi, htl]
  have htot : (totalNum params ⟨edges, []⟩ p).num = 0 := by
    show (num2D params ⟨edges, []⟩ p).num * (num3D params ⟨edges, []⟩ p).den +
         (num3D params ⟨edges, []⟩ p).num * (num2D params ⟨edges, []⟩ p).den = 0
    have h3 : (num3D params ⟨edges, []⟩ p).num = 0 := rfl
    simp [hnum2D, h3]
  unfold molwarpW
  split
  · next hD =>
    apply eqv_of_num_zero
    show (totalNum params ⟨edges, []⟩ p).num *
         (totalNum params ⟨edges, []⟩ p +ᵣ totalDen ⟨edges, []⟩).den = 0
    simp [htot]
  · exact eqv_refl zero

/-- Relabel every vertex of a molecular graph via a map `sigma : V -> W`. -/
def relabelGraph {V W : Type} (sigma : V → W) (G : MolGraph V) : MolGraph W where
  edges := G.edges.map fun e => ⟨sigma e.u, sigma e.v, e.isRing, e.weight, e.weight_pos⟩
  contacts := G.contacts.map fun c => ⟨sigma c.u, sigma c.v, c.weight⟩

/-- **Theorem 4 (Graph Isomorphism / Vertex-Relabeling Invariance):**
    Relabeling vertices by any bijection `sigma : V -> W` while composing placement `p' ∘ sigma = p`
    preserves `W*` identically (definitional equality!). -/
theorem molwarpW_relabel_invariant {V W : Type} (params : MolWarpParams)
    (G : MolGraph V) (sigma : V → W) (p : V → Nat) (p' : W → Nat)
    (hcomp : ∀ v, p' (sigma v) = p v) :
    molwarpW params (relabelGraph sigma G) p' = molwarpW params G p := by
  have hspan : ∀ u v, tokenSpan p' (sigma u) (sigma v) = tokenSpan p u v := by
    intro u v
    unfold tokenSpan
    rw [hcomp u, hcomp v]
  have hstretch : ∀ u v, excessStretch p' (sigma u) (sigma v) = excessStretch p u v := by
    intro u v
    unfold excessStretch
    rw [hspan u v]
  have hN2 : num2D params (relabelGraph sigma G) p' = num2D params G p := by
    unfold num2D relabelGraph
    simp [List.map_map, Function.comp_def, hstretch]
  have hD2 : den2D (relabelGraph sigma G) = den2D G := by
    unfold den2D relabelGraph
    simp [List.map_map, Function.comp_def]
  have hN3 : num3D params (relabelGraph sigma G) p' = num3D params G p := by
    unfold num3D relabelGraph
    simp [List.map_map, Function.comp_def, hstretch]
  have hD3 : den3D (relabelGraph sigma G) = den3D G := by
    unfold den3D relabelGraph
    simp [List.map_map, Function.comp_def]
  unfold molwarpW totalNum totalDen
  rw [hN2, hN3, hD2, hD3]

/-- **Theorem 5a (Weak Monotonicity under Span Expansion):**
    Increasing (non-decreasing) excess token stretch on every covalent edge and 3D contact
    never decreases `W*`. -/
theorem molwarpW_mono_stretch {V : Type} (params : MolWarpParams)
    (G : MolGraph V) (p1 p2 : V → Nat)
    (he : ∀ e ∈ G.edges, excessStretch p1 e.u e.v ≤ excessStretch p2 e.u e.v)
    (hc : ∀ c ∈ G.contacts, excessStretch p1 c.u c.v ≤ excessStretch p2 c.u c.v) :
    molwarpW params G p1 ≤ᵣ molwarpW params G p2 := by
  have hN2 : num2D params G p1 ≤ᵣ num2D params G p2 := by
    unfold num2D
    apply listSum_mono
    intro e hmem
    exact mul_le_mul_left e.weight (edgePhi_mono params e.isRing (he e hmem))
  have hN3 : num3D params G p1 ≤ᵣ num3D params G p2 := by
    unfold num3D
    apply listSum_mono
    intro c hmem
    exact mul_le_mul_left c.weight (psiQuad_mono params (hc c hmem))
  have hN : totalNum params G p1 ≤ᵣ totalNum params G p2 := add_le_add hN2 hN3
  unfold molwarpW
  split
  · next hD => exact pade_mono hD hN
  · exact le_refl zero

/-- **Theorem 5b (Strict Monotonicity under Covalent Edge Stretch):**
    If no edge or contact shrinks and at least one covalent bond strictly increases its
    excess token stretch, then `W*` **strictly increases**. -/
theorem molwarpW_strict_mono_edge_stretch {V : Type} (params : MolWarpParams)
    (G : MolGraph V) (p1 p2 : V → Nat)
    (hD : Pos (totalDen G))
    (he : ∀ e ∈ G.edges, excessStretch p1 e.u e.v ≤ excessStretch p2 e.u e.v)
    (hc : ∀ c ∈ G.contacts, excessStretch p1 c.u c.v ≤ excessStretch p2 c.u c.v)
    (hstrict : ∃ e ∈ G.edges, excessStretch p1 e.u e.v < excessStretch p2 e.u e.v) :
    molwarpW params G p1 <ᵣ molwarpW params G p2 := by
  have hN2 : num2D params G p1 <ᵣ num2D params G p2 := by
    unfold num2D
    apply listSum_strict_mono
    · intro e hmem
      exact mul_le_mul_left e.weight (edgePhi_mono params e.isRing (he e hmem))
    · rcases hstrict with ⟨e, hmem, hlt⟩
      exact ⟨e, hmem, mul_lt_mul_left e.weight_pos (edgePhi_strict_mono params e.isRing hlt)⟩
  have hN3 : num3D params G p1 ≤ᵣ num3D params G p2 := by
    unfold num3D
    apply listSum_mono
    intro c hmem
    exact mul_le_mul_left c.weight (psiQuad_mono params (hc c hmem))
  have hN : totalNum params G p1 <ᵣ totalNum params G p2 := add_lt_add_left hN2 hN3
  unfold molwarpW
  simp [hD]
  exact pade_strict_mono hD hN

/-- **Theorem 5c (Strict Monotonicity under 3D Contact Stretch):**
    If no edge or contact shrinks and at least one positively weighted 3D contact
    strictly increases its excess token stretch, then `W*` **strictly increases**. -/
theorem molwarpW_strict_mono_contact_stretch {V : Type} (params : MolWarpParams)
    (G : MolGraph V) (p1 p2 : V → Nat)
    (hD : Pos (totalDen G))
    (he : ∀ e ∈ G.edges, excessStretch p1 e.u e.v ≤ excessStretch p2 e.u e.v)
    (hc : ∀ c ∈ G.contacts, excessStretch p1 c.u c.v ≤ excessStretch p2 c.u c.v)
    (hstrict : ∃ c ∈ G.contacts, Pos c.weight ∧
      excessStretch p1 c.u c.v < excessStretch p2 c.u c.v) :
    molwarpW params G p1 <ᵣ molwarpW params G p2 := by
  have hN2 : num2D params G p1 ≤ᵣ num2D params G p2 := by
    unfold num2D
    apply listSum_mono
    intro e hmem
    exact mul_le_mul_left e.weight (edgePhi_mono params e.isRing (he e hmem))
  have hN3 : num3D params G p1 <ᵣ num3D params G p2 := by
    unfold num3D
    apply listSum_strict_mono
    · intro c hmem
      exact mul_le_mul_left c.weight (psiQuad_mono params (hc c hmem))
    · rcases hstrict with ⟨c, hmem, hpos, hlt⟩
      exact ⟨c, hmem, mul_lt_mul_left hpos (psiQuad_strict_mono params hlt)⟩
  have hN : totalNum params G p1 <ᵣ totalNum params G p2 := by
    unfold totalNum
    exact add_le_add_lt hN2 hN3
  unfold molwarpW
  simp [hD]
  exact pade_strict_mono hD hN

/-- **Theorem 6a (Exact 2D + 3D Convex Decomposition of Free Energy):**
    Whenever both 2D covalent and 3D conformational denominators are positive, the unified
    free energy `E = N / D` decomposes identically as the exact convex combination
    `E = (1 - alpha_3D) * E_2D + alpha_3D * E_3D` with `alpha_3D = D_3D / (D_2D + D_3D)`. -/
theorem freeEnergy_convex_decomp {V : Type} (params : MolWarpParams)
    (G : MolGraph V) (p : V → Nat)
    (hD2 : Pos (den2D G)) (hD3 : Pos (den3D G)) :
    let Dtot := totalDen G
    let hDtot : Pos Dtot := pos_add_left hD2
    let w2 := div (den2D G) Dtot hDtot
    let w3 := div (den3D G) Dtot hDtot
    let E2 := div (num2D params G p) (den2D G) hD2
    let E3 := div (num3D params G p) (den3D G) hD3
    (w2 *ᵣ E2 +ᵣ w3 *ᵣ E3) ≈ᵣ freeEnergy params G p := by
  intro Dtot hDtot w2 w3 E2 E3
  unfold freeEnergy safeDiv
  simp only [show 0 < (totalDen G).num from hDtot, ↓reduceDIte]
  exact convex_decomp_identity (num2D params G p) (den2D G) (num3D params G p) (den3D G) hD2 hD3

/-- **Theorem 6b (Exact Padé Partition Representation):**
    `W*(G, C_3D, p) = E / (1 + E)` whenever `D > 0`. -/
theorem molwarpW_eq_pade_freeEnergy {V : Type} (params : MolWarpParams)
    (G : MolGraph V) (p : V → Nat) (hD : Pos (totalDen G)) :
    pade (freeEnergy params G p) one Nat.zero_lt_one ≈ᵣ molwarpW params G p := by
  unfold freeEnergy safeDiv molwarpW
  simp only [hD, show 0 < (totalDen G).num from hD, ↓reduceDIte]
  exact pade_free_energy_eq (totalNum params G p) (totalDen G) hD

end MolWarp
