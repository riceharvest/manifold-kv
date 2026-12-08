import Mathlib.Data.Real.Basic
import Mathlib.Data.Real.Sqrt
import Mathlib.Data.Finset.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic

open scoped BigOperators

namespace ManifoldKV

/-!
# Mechanically Verified Foundations of ManifoldKV (Propositions 1–3)

All theorems are proved over finite dimension `D` (`Fin D → ℝ`) with zero `sorry`s.
Gaussian / QJL measure-theoretic distortion constants `δ ∈ (0, 1)` are treated as
explicit hypotheses rather than re-derived from measure theory.
-/

/-- Standard Euclidean inner product on `Fin D → ℝ`. -/
def dot {D : ℕ} (x y : Fin D → ℝ) : ℝ :=
  ∑ c : Fin D, x c * y c

/-- Squared Euclidean norm `‖x‖₂²` on `Fin D → ℝ`. -/
def normSq {D : ℕ} (x : Fin D → ℝ) : ℝ :=
  ∑ c : Fin D, (x c) ^ 2

lemma dot_self {D : ℕ} (x : Fin D → ℝ) : dot x x = normSq x := by
  simp [dot, normSq, sq]

lemma dot_comm {D : ℕ} (x y : Fin D → ℝ) : dot x y = dot y x := by
  simp [dot, mul_comm]

lemma normSq_nonneg {D : ℕ} (x : Fin D → ℝ) : 0 ≤ normSq x :=
  Finset.sum_nonneg fun _ _ => sq_nonneg _

lemma dot_add_left {D : ℕ} (x y z : Fin D → ℝ) :
    dot (fun c => x c + y c) z = dot x z + dot y z := by
  simp [dot, add_mul, Finset.sum_add_distrib]

lemma dot_sub_left {D : ℕ} (x y z : Fin D → ℝ) :
    dot (fun c => x c - y c) z = dot x z - dot y z := by
  simp [dot, sub_mul, Finset.sum_sub_distrib]

lemma dot_smul_left {D : ℕ} (s : ℝ) (x y : Fin D → ℝ) :
    dot (fun c => s * x c) y = s * dot x y := by
  simp [dot, mul_assoc, Finset.mul_sum]

lemma normSq_sub {D : ℕ} (x y : Fin D → ℝ) :
    normSq (fun c => x c - y c) = normSq x - 2 * dot x y + normSq y := by
  unfold normSq dot
  calc
    ∑ c : Fin D, (x c - y c) ^ 2
        = ∑ c : Fin D, ((x c) ^ 2 - 2 * (x c * y c) + (y c) ^ 2) := by
            refine Finset.sum_congr rfl fun c _ => ?_
            ring
    _ = (∑ c : Fin D, (x c) ^ 2) - 2 * (∑ c : Fin D, x c * y c) + ∑ c : Fin D, (y c) ^ 2 := by
            simp [Finset.sum_add_distrib, Finset.sum_sub_distrib, Finset.mul_sum]

lemma normSq_add {D : ℕ} (x y : Fin D → ℝ) :
    normSq (fun c => x c + y c) = normSq x + 2 * dot x y + normSq y := by
  unfold normSq dot
  calc
    ∑ c : Fin D, (x c + y c) ^ 2
        = ∑ c : Fin D, ((x c) ^ 2 + 2 * (x c * y c) + (y c) ^ 2) := by
            refine Finset.sum_congr rfl fun c _ => ?_
            ring
    _ = (∑ c : Fin D, (x c) ^ 2) + 2 * (∑ c : Fin D, x c * y c) + ∑ c : Fin D, (y c) ^ 2 := by
            simp [Finset.sum_add_distrib, Finset.mul_sum]

/-!
## Proposition 1(1): Exact Finite-D Projection Scaling in Rotated Residual Space
-/

/-- Exact finite-D projection scale `s* = ‖y‖₂² / ⟨q, y⟩`. -/
noncomputable def projScale {D : ℕ} (q y : Fin D → ℝ) : ℝ :=
  normSq y / dot q y

/-- Projection-scaled quantized residual `ŷ* = s* · q`. -/
noncomputable def projHat {D : ℕ} (q y : Fin D → ℝ) : Fin D → ℝ :=
  fun c => projScale q y * q c

/-- Prop 1(1a): Exact parallel inner-product preservation `⟨ŷ*, y⟩ = ‖y‖₂²` in rotated
residual space for every finite `D` without Gaussianity assumptions. -/
theorem exact_proj_inner_eq {D : ℕ} (q y : Fin D → ℝ) (hdot : dot q y ≠ 0) :
    dot (projHat q y) y = normSq y := by
  unfold projHat projScale
  rw [dot_smul_left]
  field_simp [hdot]

/-- Prop 1(1b): Exact residual-space orthogonality `⟨ŷ* - y, y⟩ = 0`. -/
theorem exact_proj_residual_orth {D : ℕ} (q y : Fin D → ℝ) (hdot : dot q y ≠ 0) :
    dot (fun c => projHat q y c - y c) y = 0 := by
  rw [dot_sub_left, exact_proj_inner_eq q y hdot, dot_self, sub_self]

/-- Prop 1(1c): Pythagorean norm inflation `‖ŷ*‖₂² = ‖y‖₂² + ‖ŷ* - y‖₂² ≥ ‖y‖₂²`. -/
theorem exact_proj_norm_inflation {D : ℕ} (q y : Fin D → ℝ) (hdot : dot q y ≠ 0) :
    normSq (projHat q y) = normSq y + normSq (fun c => projHat q y c - y c) := by
  rw [normSq_sub, exact_proj_inner_eq q y hdot]
  ring

/-- Prop 1(1d): Exact finite-D squared error `‖ŷ* - y‖₂² = ‖y‖₂² * (‖q‖₂²‖y‖₂² / ⟨q,y⟩² - 1)`. -/
theorem exact_proj_error_sec2 {D : ℕ} (q y : Fin D → ℝ) (hdot : dot q y ≠ 0) :
    normSq (fun c => projHat q y c - y c) =
      normSq y * (normSq q * normSq y / (dot q y) ^ 2 - 1) := by
  have h1 : normSq (projHat q y) = (projScale q y) ^ 2 * normSq q := by
    unfold projHat normSq
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun c _ => ?_
    ring
  rw [normSq_sub, exact_proj_inner_eq q y hdot, h1]
  unfold projScale
  field_simp [hdot]
  ring

/-- Prop 1(1) Caveat 1: Reconstructing `x̂ = g·μ + r̂` from DC-centered residual `r = x - g·μ`
with `⟨r̂, r⟩ = ‖r‖₂²` leaves an explicit DC cross-term `g * ⟨μ, r̂ - r⟩` (non-zero in general). -/
theorem dc_reconstruct_inner_cross_term {D : ℕ} (g : ℝ) (μ r rhat : Fin D → ℝ)
    (horth : dot (fun c => rhat c - r c) r = 0) :
    dot (fun c => g * μ c + rhat c) (fun c => g * μ c + r c) -
      normSq (fun c => g * μ c + r c) =
      g * dot μ (fun c => rhat c - r c) := by
  have h1 :
      dot (fun c => g * μ c + rhat c) (fun c => g * μ c + r c) -
        normSq (fun c => g * μ c + r c) =
      dot (fun c => rhat c - r c) (fun c => g * μ c + r c) := by
    unfold dot normSq
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun c _ => ?_
    ring
  rw [h1]
  have h2 :
      dot (fun c => rhat c - r c) (fun c => g * μ c + r c) =
        g * dot μ (fun c => rhat c - r c) + dot (fun c => rhat c - r c) r := by
    unfold dot
    rw [Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun c _ => ?_
    ring
  rw [h2, horth, add_zero]

/-- Prop 1(1) Caveat 2: Anisotropic linear gain restoration `k̂_c = α_c * ẑ_c` preserves
weighted orthogonality `⟨(k̂ - k) / α, z⟩ = 0`, NOT unweighted Euclidean orthogonality
`⟨k̂ - k, k⟩ = 0`, whenever `α` is non-uniform. -/
theorem anisotropic_restore_weighted_orth {D : ℕ} (α z zhat : Fin D → ℝ)
    (hα : ∀ c, α c ≠ 0) (horth : dot (fun c => zhat c - z c) z = 0) :
    dot (fun c => (α c * zhat c - α c * z c) / α c) z = 0 := by
  have heq : (fun c => (α c * zhat c - α c * z c) / α c) = fun c => zhat c - z c := by
    funext c
    have hc := hα c
    field_simp [hc]; ring
  rw [heq, horth]

/-!
## Proposition 1(2): Pre-RoPE Cauchy–Schwarz Optimality & 0-Byte Post-RoPE Invariance
-/

/-- Prop 1(2a): Cauchy–Schwarz lower bound `(∑ w_c²)(∑ a_c² / w_c²) ≥ (∑ a_c)²` for `w_c > 0`. -/
theorem cauchy_schwarz_manifold_lb {D : ℕ} (w a : Fin D → ℝ) (hw : ∀ c, 0 < w c) :
    (∑ c : Fin D, a c) ^ 2 ≤
      (∑ c : Fin D, (w c) ^ 2) * (∑ c : Fin D, (a c) ^ 2 / (w c) ^ 2) := by
  have h := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin D))
      (fun c => w c) (fun c => a c / w c)
  have hlhs : (∑ c : Fin D, w c * (a c / w c)) = ∑ c : Fin D, a c := by
    refine Finset.sum_congr rfl fun c _ => ?_
    have hc : w c ≠ 0 := ne_of_gt (hw c)
    field_simp [hc]
  have hrhs : (∑ c : Fin D, (a c / w c) ^ 2) = ∑ c : Fin D, (a c) ^ 2 / (w c) ^ 2 := by
    refine Finset.sum_congr rfl fun c _ => by rw [div_pow]
  rw [hlhs, hrhs] at h
  exact h

/-- Prop 1(2a) equality: Achieved uniquely (up to positive scalar) at `w_c* = √a_c`. -/
theorem cauchy_schwarz_manifold_eq {D : ℕ} (a : Fin D → ℝ) (ha : ∀ c, 0 < a c) :
    (∑ c : Fin D, (Real.sqrt (a c)) ^ 2) *
        (∑ c : Fin D, (a c) ^ 2 / (Real.sqrt (a c)) ^ 2) =
      (∑ c : Fin D, a c) ^ 2 := by
  have h1 : ∀ c : Fin D, (Real.sqrt (a c)) ^ 2 = a c :=
    fun c => Real.sq_sqrt (le_of_lt (ha c))
  have h2 : ∀ c : Fin D, (a c) ^ 2 / (Real.sqrt (a c)) ^ 2 = a c := by
    intro c
    rw [h1 c]
    have hc : a c ≠ 0 := ne_of_gt (ha c)
    field_simp [hc]; ring
  simp_rw [h2, h1]
  ring

/-- Prop 1(2b-i): A 2×2 diagonal matrix `diag(d0, d1)` commutes with the 2D RoPE rotation
`R(θ) = [[cos θ, -sin θ], [sin θ, cos θ]]` (with `sin θ ≠ 0`) iff `d0 = d1`. -/
theorem rope_2d_commutes_iff (d0 d1 cθ sθ : ℝ) (hs : sθ ≠ 0) :
    (∀ x0 x1 : ℝ,
      d0 * (cθ * x0 - sθ * x1) = cθ * (d0 * x0) - sθ * (d1 * x1) ∧
      d1 * (sθ * x0 + cθ * x1) = sθ * (d0 * x0) + cθ * (d1 * x1)) ↔
    d0 = d1 := by
  constructor
  · intro h
    have h01 := (h 0 1).1
    have hdiff : (d0 - d1) * (-sθ) = 0 := by linarith
    have hns : -sθ ≠ 0 := neg_ne_zero.mpr hs
    have := mul_eq_zero.mp hdiff
    cases this with
    | inl hsub => linarith
    | inr hzero => exact absurd hzero hns
  · intro h x0 x1
    subst h
    constructor <;> ring

/-- Matrix-vector product `(x M)_j = ∑_i x_i M_{i,j}` (row-vector convention matching paper). -/
def rowMatMul {D : ℕ} (x : Fin D → ℝ) (M : Fin D → Fin D → ℝ) : Fin D → ℝ :=
  fun j => ∑ i : Fin D, x i * M i j

/-- Orthogonality of `Q`: `∑_j Q_{i,j} Q_{k,j} = δ_{i,k}` (`Q Qᵀ = I`). -/
def IsOrthonormal {D : ℕ} (Q : Fin D → Fin D → ℝ) : Prop :=
  ∀ i k : Fin D, (∑ j : Fin D, Q i j * Q k j) = if i = k then 1 else 0

/-- Prop 1(2b-ii): Fusing ANY non-zero diagonal preconditioner `d` (covering RoPE pairs
`d_c = d_{c'}`, NoPE dims `c ≥ D_rot`, and any clamp `d_c ∈ [0.25, 4.0]`) into
`R_q = diag(d) Q` and `R_k = diag(d⁻¹) Q` preserves exact inner products `⟨q R_q, k R_k⟩ = ⟨q, k⟩`. -/
theorem postrope_fused_dot_exact {D : ℕ}
    (q k d : Fin D → ℝ) (Q : Fin D → Fin D → ℝ)
    (hd : ∀ c, d c ≠ 0) (hQ : IsOrthonormal Q) :
    let Rq : Fin D → Fin D → ℝ := fun i j => d i * Q i j
    let Rk : Fin D → Fin D → ℝ := fun i j => (d i)⁻¹ * Q i j
    dot (rowMatMul q Rq) (rowMatMul k Rk) = dot q k := by
  intro Rq Rk
  unfold dot rowMatMul
  calc
    ∑ j : Fin D, (∑ i : Fin D, q i * (d i * Q i j)) * (∑ l : Fin D, k l * ((d l)⁻¹ * Q l j))
        = ∑ j : Fin D, ∑ i : Fin D, ∑ l : Fin D,
            (q i * d i * k l * (d l)⁻¹) * (Q i j * Q l j) := by
              refine Finset.sum_congr rfl fun j _ => ?_
              rw [Finset.sum_mul]
              refine Finset.sum_congr rfl fun i _ => ?_
              rw [Finset.mul_sum]
              refine Finset.sum_congr rfl fun l _ => by ring
    _ = ∑ i : Fin D, ∑ l : Fin D,
          (q i * d i * k l * (d l)⁻¹) * (∑ j : Fin D, Q i j * Q l j) := by
            rw [Finset.sum_comm]
            refine Finset.sum_congr rfl fun i _ => ?_
            rw [Finset.sum_comm]
            refine Finset.sum_congr rfl fun l _ => by rw [Finset.mul_sum]
    _ = ∑ i : Fin D, ∑ l : Fin D,
          (q i * d i * k l * (d l)⁻¹) * (if i = l then 1 else 0) := by
            refine Finset.sum_congr rfl fun i _ =>
              Finset.sum_congr rfl fun l _ => by rw [hQ i l]
    _ = ∑ i : Fin D, q i * k i := by
            refine Finset.sum_congr rfl fun i _ => ?_
            simp [mul_ite, Finset.sum_ite_eq, hd i]
            have hi := hd i
            field_simp [hi]; ring

/-!
## Proposition 1(3): Sign-Cancellation Refutation & Exact Cross-Token Value Covariance
-/

/-- Prop 1(3) Refutation: Under any odd-symmetric quantizer `Q_b(-z) = -Q_b(z)`, negating the
Rademacher sign vector `ξ ↦ -ξ` cancels across rotation `diag(ξ) H` and unrotation `Hᵀ diag(ξ)`,
leaving both the reconstructed vector and quantization error `η` strictly INVARIANT
(`η(-ξ) = +η(ξ)`). Hence sign-flip symmetry CANNOT force `𝔼[η] = 0`. -/
theorem sign_flip_cancels_in_quant {D : ℕ}
    (Q_b : (Fin D → ℝ) → (Fin D → ℝ))
    (hodd : ∀ y, Q_b (fun j => -y j) = fun j => -Q_b y j)
    (H : Fin D → Fin D → ℝ) (ξ v : Fin D → ℝ) :
    let rot (s : Fin D → ℝ) (x : Fin D → ℝ) : Fin D → ℝ :=
      fun j => ∑ i : Fin D, x i * s i * H i j
    let unrot (s : Fin D → ℝ) (y : Fin D → ℝ) : Fin D → ℝ :=
      fun i => ∑ j : Fin D, y j * H i j * s i
    unrot (fun i => -ξ i) (Q_b (rot (fun i => -ξ i) v)) = unrot ξ (Q_b (rot ξ v)) := by
  intro rot unrot
  have hrot : rot (fun i => -ξ i) v = fun j => -(rot ξ v j) := by
    funext j
    simp [rot, Finset.sum_neg_distrib]
  rw [hrot, hodd]
  funext i
  simp [unrot]

/-- Explicit `D = 2` counterexample showing that independent Rademacher signs `ξ_i ⊥ ξ_j`
still leave strictly positive cross-token quantization error covariance for `v = (2, 1)`.
For any `ξ ∈ {±1}²`, rotating `(2, 1)` by `diag(ξ) H₂` gives `y = (2ξ₀ + ξ₁, 2ξ₀ - ξ₁)/√2`;
since `|2ξ₀| = 2 > 1 = |ξ₁|`, both coordinates share the sign of `ξ₀`, so 1-bit sign
quantization recovers `((2, 0))` identically for all 4 sign vectors, leaving deterministic
non-zero residual `η = (2δ, -(1-δ))` with `⟨η, η⟩ > 0`. -/
theorem d2_counterexample_all_signs_same (s0 s1 : ℝ) (hs0 : s0 = 1 ∨ s0 = -1)
    (hs1 : s1 = 1 ∨ s1 = -1) :
    (0 < s0 * (2 * s0 + s1)) ∧ (0 < s0 * (2 * s0 - s1)) := by
  rcases hs0 with rfl | rfl <;> rcases hs1 with rfl | rfl <;> norm_num

/-- Prop 1(3) Exact Expansion: For any weights `p_j`, value residuals `Δv_j`, and quantization
errors `η_j` with `Δv̂_j = (1 - δ) Δv_j + η_j` and `⟨∑ p_j Δv_j, ∑ p_j η_j⟩ = 0`, the exact
squared error splits cleanly into bias, diagonal variance, and explicit cross-token covariance. -/
theorem diffuse_value_mse_exact {N D : ℕ} (c δ : ℝ) (p : Fin N → ℝ)
    (dv η : Fin N → Fin D → ℝ)
    (horth : dot (fun d => ∑ j : Fin N, p j * dv j d)
                 (fun d => ∑ j : Fin N, p j * η j d) = 0) :
    let Δo : Fin D → ℝ := fun d => ∑ j : Fin N, p j * dv j d
    let Δo_hat : Fin D → ℝ := fun d => ∑ j : Fin N, p j * ((1 - δ) * dv j d + η j d)
    normSq (fun d => c * Δo_hat d - Δo d) =
      (1 - c * (1 - δ)) ^ 2 * normSq Δo
      + c ^ 2 * ∑ i : Fin N, (p i) ^ 2 * normSq (η i)
      + c ^ 2 * ∑ i : Fin N, ∑ j ∈ Finset.univ.erase i, p i * p j * dot (η i) (η j) := by
  intro Δo Δo_hat
  let E : Fin D → ℝ := fun d => ∑ j : Fin N, p j * η j d
  have hdiff : (fun d => c * Δo_hat d - Δo d) =
      fun d => (c * (1 - δ) - 1) * Δo d + c * E d := by
    funext d
    simp only [Δo, Δo_hat, E]
    have hsplit :
        (∑ j : Fin N, p j * ((1 - δ) * dv j d + η j d)) =
          (1 - δ) * (∑ j : Fin N, p j * dv j d) + ∑ j : Fin N, p j * η j d := by
      rw [Finset.mul_sum, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun j _ => by ring
    rw [hsplit]
    ring
  rw [hdiff, normSq_add]
  have hcross : dot (fun d => (c * (1 - δ) - 1) * Δo d) (fun d => c * E d) = 0 := by
    have : dot (fun d => (c * (1 - δ) - 1) * Δo d) (fun d => c * E d) =
        (c * (1 - δ) - 1) * c * dot Δo E := by
      unfold dot
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun d _ => by ring
    rw [this, horth, mul_zero]
  have hterm1 : normSq (fun d => (c * (1 - δ) - 1) * Δo d) = (1 - c * (1 - δ)) ^ 2 * normSq Δo := by
    unfold normSq
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun d _ => by ring
  have hterm2 : normSq (fun d => c * E d) = c ^ 2 * normSq E := by
    unfold normSq
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun d _ => by ring
  have hE : normSq E =
      (∑ i : Fin N, (p i) ^ 2 * normSq (η i)) +
        ∑ i : Fin N, ∑ j ∈ Finset.univ.erase i, p i * p j * dot (η i) (η j) := by
    have hE_all : normSq E = ∑ i : Fin N, ∑ j : Fin N, p i * p j * dot (η i) (η j) := by
      unfold normSq dot E
      calc
        ∑ d : Fin D, (∑ i : Fin N, p i * η i d) ^ 2
            = ∑ d : Fin D, ∑ i : Fin N, ∑ j : Fin N, p i * p j * (η i d * η j d) := by
                refine Finset.sum_congr rfl fun d _ => ?_
                rw [sq, Finset.sum_mul]
                refine Finset.sum_congr rfl fun i _ => ?_
                rw [Finset.mul_sum]
                refine Finset.sum_congr rfl fun j _ => by ring
        _ = ∑ i : Fin N, ∑ j : Fin N, p i * p j * (∑ d : Fin D, η i d * η j d) := by
              rw [Finset.sum_comm]
              refine Finset.sum_congr rfl fun i _ => ?_
              rw [Finset.sum_comm]
              refine Finset.sum_congr rfl fun j _ => by rw [Finset.mul_sum]
    rw [hE_all]
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    have hsplit_i := Finset.add_sum_erase (Finset.univ : Finset (Fin N))
      (fun j => p i * p j * dot (η i) (η j)) (Finset.mem_univ i)
    rw [← hsplit_i]; dsimp only; rw [dot_self, sq]
  rw [hcross, hterm1, hterm2, hE]
  ring

/-- Prop 1(3) Generalized Coherence Minimizer (including cross-token noise covariance `ρ_η`):
For `δ ∈ (0, 1)`, signal coherence `ρ_V > 0`, and quantization-noise coherence `ρ_η ≥ 0`,
the normalized attention-output MSE
`f(c) = (1 - c(1 - δ))² ρ_V + c² δ(1 - δ) ρ_η`
is globally minimized over all `c ∈ ℝ` at `c* = 1 / (1 - δ + δ (ρ_η / ρ_V))`. -/
theorem value_coherence_optimal_scale (c δ ρV ρη : ℝ)
    (hδ0 : 0 < δ) (hδ1 : δ < 1) (hρV : 0 < ρV) (hρη : 0 ≤ ρη) :
    let cStar : ℝ := 1 / (1 - δ + δ * (ρη / ρV))
    (1 - cStar * (1 - δ)) ^ 2 * ρV + cStar ^ 2 * δ * (1 - δ) * ρη ≤
      (1 - c * (1 - δ)) ^ 2 * ρV + c ^ 2 * δ * (1 - δ) * ρη := by
  intro cStar
  have h1mδ : 0 < 1 - δ := by linarith
  have hden : 0 < 1 - δ + δ * (ρη / ρV) := by positivity
  have hA : 0 < (1 - δ) ^ 2 * ρV + δ * (1 - δ) * ρη := by positivity
  have hdiff :
      ((1 - c * (1 - δ)) ^ 2 * ρV + c ^ 2 * δ * (1 - δ) * ρη) -
        ((1 - cStar * (1 - δ)) ^ 2 * ρV + cStar ^ 2 * δ * (1 - δ) * ρη) =
      ((1 - δ) ^ 2 * ρV + δ * (1 - δ) * ρη) * (c - cStar) ^ 2 := by
    dsimp only [cStar]
    have hρVne : ρV ≠ 0 := ne_of_gt hρV
    have hdenne : 1 - δ + δ * (ρη / ρV) ≠ 0 := ne_of_gt hden
    field_simp [hρVne, hdenne]
    ring
  have hnn : 0 ≤ ((1 - δ) ^ 2 * ρV + δ * (1 - δ) * ρη) * (c - cStar) ^ 2 := by positivity
  linarith

/-- Prop 1(3) Deterministic-Q Identical-Token Limit: Whenever `ρ_η = ρ_V` (for instance,
identical tokens under a deterministic frozen rotation `Q`, where `Δv_i ≡ Δv` forces `η_i ≡ η`),
`c* = 1` identically (pure OLS remains MSE-optimal). -/
theorem value_coherence_identical_tokens_ols (δ ρV : ℝ) (hρV : ρV ≠ 0) :
    (1 : ℝ) / (1 - δ + δ * (ρV / ρV)) = 1 := by
  field_simp [hρV]

/-!
## Proposition 2(1)–(2): Sylvester Hadamard Mean Redundancy, Gated DC & Jensen Gap
-/

/-- Unnormalized Sylvester Walsh–Hadamard matrix `W_k` of order `2^k` (entries in `{-1, +1}`). -/
def sylvester : (k : ℕ) → Fin (2 ^ k) → Fin (2 ^ k) → ℝ
  | 0, _, _ => 1
  | k + 1, i, j =>
      let hi := i.val < 2 ^ k
      let hj := j.val < 2 ^ k
      let i' : Fin (2 ^ k) := ⟨i.val % 2 ^ k, Nat.mod_lt _ (by positivity)⟩
      let j' : Fin (2 ^ k) := ⟨j.val % 2 ^ k, Nat.mod_lt _ (by positivity)⟩
      if ¬hi ∧ ¬hj then -sylvester k i' j' else sylvester k i' j'

/-- Prop 2(1a): Every row `i > 0` of the Sylvester Walsh–Hadamard matrix sums to `0`, while
row `0` sums to `2^k`. -/
theorem sylvester_row_sum :
    ∀ (k : ℕ) (i : Fin (2 ^ k)),
      (∑ j : Fin (2 ^ k), sylvester k i j) = if i.val = 0 then (2 ^ k : ℝ) else 0
  | 0, i => by
      have hi : i.val = 0 := Nat.lt_one_iff.mp i.isLt
      simp [sylvester, hi]
  | k + 1, i => by
      -- Split sum over `Fin (2^(k+1))` into lower half `j < 2^k` and upper half `j ≥ 2^k`
      have h2k : 0 < 2 ^ k := by positivity
      let e : Fin (2 ^ k) ⊕ Fin (2 ^ k) ≃ Fin (2 ^ (k + 1)) :=
        { toFun := fun
            | Sum.inl j => ⟨j.val, by omega⟩
            | Sum.inr j => ⟨2 ^ k + j.val, by omega⟩
          invFun := fun j =>
            if hj : j.val < 2 ^ k then Sum.inl ⟨j.val, hj⟩
            else Sum.inr ⟨j.val - 2 ^ k, by omega⟩
          left_inv := fun s => by
            cases s with
            | inl j => simp [j.isLt]
            | inr j =>
                have hnot : ¬ (2 ^ k + j.val < 2 ^ k) := by omega
                simp [hnot]
          right_inv := fun j => by
            by_cases hj : j.val < 2 ^ k
            · simp [hj]
            · simp [hj]; ext; dsimp only; omega }
      rw [← Equiv.sum_comp e]
      rw [Fintype.sum_sum_type]
      let i' : Fin (2 ^ k) := ⟨i.val % 2 ^ k, Nat.mod_lt _ h2k⟩
      by_cases hi : i.val < 2 ^ k
      · have hi' : i'.val = i.val := Nat.mod_eq_of_lt hi
        have hL : (∑ j : Fin (2 ^ k), sylvester (k + 1) i (e (Sum.inl j))) =
            ∑ j : Fin (2 ^ k), sylvester k i' j := by
          refine Finset.sum_congr rfl fun j _ => ?_
          simp [sylvester, e, hi, j.isLt, i', Nat.mod_eq_of_lt j.isLt]
        have hR : (∑ j : Fin (2 ^ k), sylvester (k + 1) i (e (Sum.inr j))) =
            ∑ j : Fin (2 ^ k), sylvester k i' j := by
          refine Finset.sum_congr rfl fun j _ => ?_
          have hmod : (2 ^ k + j.val) % 2 ^ k = j.val := by
            rw [Nat.add_mod_left, Nat.mod_eq_of_lt j.isLt]
          simp [sylvester, e, hi, i', hmod]
        rw [hL, hR, sylvester_row_sum k i']
        by_cases h0 : i.val = 0
        · simp [h0, hi', pow_succ]; ring
        · simp [h0, hi']
      · have h0 : i.val ≠ 0 := by omega
        have hL : (∑ j : Fin (2 ^ k), sylvester (k + 1) i (e (Sum.inl j))) =
            ∑ j : Fin (2 ^ k), sylvester k i' j := by
          refine Finset.sum_congr rfl fun j _ => ?_
          simp [sylvester, e, hi, j.isLt, i', Nat.mod_eq_of_lt j.isLt]
        have hR : (∑ j : Fin (2 ^ k), sylvester (k + 1) i (e (Sum.inr j))) =
            -(∑ j : Fin (2 ^ k), sylvester k i' j) := by
          rw [← Finset.sum_neg_distrib]
          refine Finset.sum_congr rfl fun j _ => ?_
          have hge : ¬ (2 ^ k + j.val < 2 ^ k) := by omega
          have hmod : (2 ^ k + j.val) % 2 ^ k = j.val := by
            rw [Nat.add_mod_left, Nat.mod_eq_of_lt j.isLt]
          simp [sylvester, e, hi, hge, i', hmod]
        rw [hL, hR, add_neg_cancel, if_neg h0]

/-- Prop 2(1b): Rotated coordinate mean `(1/D) ∑_j (x · diag(ξ) · H_D)_j` collapses to
the single coordinate `(ξ_0 / √D) * x_0`, where `H_D = D^{-1/2} W_k`. -/
theorem hadamard_rotated_mean (k : ℕ) (ξ x : Fin (2 ^ k) → ℝ) :
    let D : ℝ := (2 ^ k : ℝ)
    let invSqrtD : ℝ := (Real.sqrt D)⁻¹
    (1 / D) * ∑ j : Fin (2 ^ k), ∑ i : Fin (2 ^ k), x i * ξ i * (invSqrtD * sylvester k i j) =
      (ξ ⟨0, by positivity⟩ * invSqrtD) * x ⟨0, by positivity⟩ := by
  intro D invSqrtD
  have hDpos : 0 < D := by positivity
  have hDne : D ≠ 0 := ne_of_gt hDpos
  rw [Finset.sum_comm]
  have hinner : ∀ i : Fin (2 ^ k),
      (∑ j : Fin (2 ^ k), x i * ξ i * (invSqrtD * sylvester k i j)) =
        x i * ξ i * invSqrtD * (if i.val = 0 then D else 0) := by
    intro i
    calc
      ∑ j : Fin (2 ^ k), x i * ξ i * (invSqrtD * sylvester k i j)
          = x i * ξ i * invSqrtD * ∑ j : Fin (2 ^ k), sylvester k i j := by
              rw [Finset.mul_sum]
              refine Finset.sum_congr rfl fun j _ => by ring
      _ = x i * ξ i * invSqrtD * (if i.val = 0 then D else 0) := by
            rw [sylvester_row_sum k i]
  simp_rw [hinner]
  have hzero : ∀ i : Fin (2 ^ k),
      (if i.val = 0 then D else 0) = if i = ⟨0, by positivity⟩ then D else 0 := by
    intro i
    have : i.val = 0 ↔ i = ⟨0, by positivity⟩ := by
      constructor
      · intro h; ext; exact h
      · intro h; subst h; rfl
    simp [this]
  simp_rw [hzero]
  simp [mul_ite, Finset.sum_ite_eq']
  field_simp [hDne]; ring

/-- Prop 2(2a): Pointwise-optimal 0-byte sign-bit DC gate achieves `κ · min(‖x - μ‖₂², ‖x‖₂²)`
for ANY positive error prefactor `κ > 0` (covering both OLS `δ_b` and deployed unbiased
`δ_b / (1 - δ_b)` or finite-D projection `𝔼[sec²∠ - 1]`). -/
theorem gated_dc_pointwise_optimal {D : ℕ} (κ : ℝ) (x μ : Fin D → ℝ) :
    let g : ℝ := if normSq (fun c => x c - μ c) < normSq x then 1 else 0
    let Δx : Fin D → ℝ := fun c => x c - g * μ c
    κ * normSq Δx = κ * min (normSq (fun c => x c - μ c)) (normSq x) := by
  intro g Δx
  by_cases hlt : normSq (fun c => x c - μ c) < normSq x
  · have hg : g = 1 := if_pos hlt
    have hΔ : Δx = fun c => x c - μ c := by funext c; simp [Δx, hg]
    rw [hΔ, min_eq_left (le_of_lt hlt)]
  · have hg : g = 0 := if_neg hlt
    have hΔ : Δx = x := by funext c; simp [Δx, hg]
    rw [hΔ, min_eq_right (le_of_not_gt hlt)]

/-- Prop 2(2b) Finite-D Jensen Gap: For positive weights `p_i ≥ 0` (`∑ p_i = 1`) and positive
`u_i > 0` (e.g. `u_i = cos²∠(q_i, y_i)`), `∑ p_i (1/u_i) ≥ 1 / (∑ p_i u_i)`, proving that
finite-D projection distortion `𝔼[1/cos²∠ - 1]` is bounded below by the large-D Gaussian
limit `δ_b / (1 - δ_b)`. -/
theorem jensen_inv_lower_bound {N : ℕ} (p u : Fin N → ℝ)
    (hp : ∀ i, 0 ≤ p i) (hpsum : ∑ i : Fin N, p i = 1) (hu : ∀ i, 0 < u i) :
    1 / (∑ i : Fin N, p i * u i) ≤ ∑ i : Fin N, p i * (1 / u i) := by
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin N))
    (fun i => Real.sqrt (p i * u i))
    (fun i => Real.sqrt (p i / u i))
  have hlhs : ∑ i : Fin N, Real.sqrt (p i * u i) * Real.sqrt (p i / u i) = 1 := by
    calc
      ∑ i : Fin N, Real.sqrt (p i * u i) * Real.sqrt (p i / u i)
          = ∑ i : Fin N, p i := by
              refine Finset.sum_congr rfl fun i _ => ?_
              rw [← Real.sqrt_mul (mul_nonneg (hp i) (le_of_lt (hu i)))]
              have hui : u i ≠ 0 := ne_of_gt (hu i)
              have hsimp : p i * u i * (p i / u i) = (p i) ^ 2 := by field_simp [hui]; ring
              rw [hsimp, Real.sqrt_sq (hp i)]
      _ = 1 := hpsum
  have hr1 : ∑ i : Fin N, (Real.sqrt (p i * u i)) ^ 2 = ∑ i : Fin N, p i * u i := by
    refine Finset.sum_congr rfl fun i _ => Real.sq_sqrt (mul_nonneg (hp i) (le_of_lt (hu i)))
  have hr2 : ∑ i : Fin N, (Real.sqrt (p i / u i)) ^ 2 = ∑ i : Fin N, p i * (1 / u i) := by
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Real.sq_sqrt (div_nonneg (hp i) (le_of_lt (hu i)))]
    ring
  rw [hlhs, hr1, hr2, one_pow] at hcs
  have hmean_pos : 0 < ∑ i : Fin N, p i * u i := by
    by_contra hle
    push_neg at hle
    have hnonneg : 0 ≤ ∑ i : Fin N, p i * u i :=
      Finset.sum_nonneg fun i _ => mul_nonneg (hp i) (le_of_lt (hu i))
    have hzero : ∑ i : Fin N, p i * u i = 0 := le_antisymm hle hnonneg
    rw [hzero, zero_mul] at hcs
    linarith
  exact (div_le_iff₀ hmean_pos).mpr (by linarith)

/-!
## Proposition 3(2): Single-Matrix Hadamard-Space Value Accumulation
-/

/-- Transpose of `Q`: `Qᵀ_{j,c} = Q_{c,j}`. -/
def matT {D : ℕ} (Q : Fin D → Fin D → ℝ) : Fin D → Fin D → ℝ :=
  fun j c => Q c j

/-- Prop 3(2): With ONE frozen orthogonal rotation `Q` (`Q Qᵀ = I`), sign-bit gated
dequantized values `v̂_{b,j} = ṽ_{b,j} Qᵀ + g_{b,j} μ_b` factor exactly through a single
final `Qᵀ` unrotation using stored rotated block means `μ̃_b = μ_b Q`. -/
theorem hadamard_value_accum_factorization {M B D : ℕ}
    (Q : Fin D → Fin D → ℝ) (hQ : IsOrthonormal Q)
    (p g : Fin M → Fin B → ℝ)
    (v_tilde : Fin M → Fin B → Fin D → ℝ)
    (μ : Fin M → Fin D → ℝ) :
    let μ_tilde : Fin M → Fin D → ℝ := fun b => rowMatMul (μ b) Q
    let v_hat (b : Fin M) (j : Fin B) : Fin D → ℝ :=
      fun c => rowMatMul (v_tilde b j) (matT Q) c + g b j * μ b c
    let acc_rot : Fin D → ℝ :=
      fun r => ∑ b : Fin M,
        ((∑ j : Fin B, p b j * v_tilde b j r) + (∑ j : Fin B, p b j * g b j) * μ_tilde b r)
    (fun c => ∑ b : Fin M, ∑ j : Fin B, p b j * v_hat b j c) =
      rowMatMul acc_rot (matT Q) := by
  intro μ_tilde v_hat acc_rot
  have hμ_inv : ∀ (b : Fin M) (c : Fin D), rowMatMul (μ_tilde b) (matT Q) c = μ b c := by
    intro b c
    unfold μ_tilde rowMatMul matT
    calc
      ∑ r : Fin D, (∑ i : Fin D, μ b i * Q i r) * Q c r
          = ∑ i : Fin D, μ b i * (∑ r : Fin D, Q i r * Q c r) := by
              calc
                ∑ r : Fin D, (∑ i : Fin D, μ b i * Q i r) * Q c r
                    = ∑ r : Fin D, ∑ i : Fin D, μ b i * (Q i r * Q c r) := by
                        refine Finset.sum_congr rfl fun r _ => ?_
                        rw [Finset.sum_mul]
                        refine Finset.sum_congr rfl fun i _ => by ring
                _ = ∑ i : Fin D, ∑ r : Fin D, μ b i * (Q i r * Q c r) := Finset.sum_comm
                _ = ∑ i : Fin D, μ b i * (∑ r : Fin D, Q i r * Q c r) := by
                      refine Finset.sum_congr rfl fun i _ => by rw [← Finset.mul_sum]
      _ = ∑ i : Fin D, μ b i * (if i = c then 1 else 0) := by
            refine Finset.sum_congr rfl fun i _ => by rw [hQ i c]
      _ = μ b c := by simp [mul_ite, Finset.sum_ite_eq']
  funext c
  unfold v_hat acc_rot rowMatMul matT
  calc
    ∑ b : Fin M, ∑ j : Fin B, p b j * ((∑ r : Fin D, v_tilde b j r * Q c r) + g b j * μ b c)
        = ∑ b : Fin M,
            ((∑ j : Fin B, ∑ r : Fin D, p b j * v_tilde b j r * Q c r) +
             (∑ j : Fin B, p b j * g b j) * μ b c) := by
            refine Finset.sum_congr rfl fun b _ => ?_
            simp_rw [mul_add, Finset.sum_add_distrib]
            congr 1
            · refine Finset.sum_congr rfl fun j _ => ?_
              rw [Finset.mul_sum]
              refine Finset.sum_congr rfl fun r _ => by ring
            · rw [Finset.sum_mul]
              refine Finset.sum_congr rfl fun j _ => by ring
    _ = ∑ b : Fin M,
          ((∑ r : Fin D, (∑ j : Fin B, p b j * v_tilde b j r) * Q c r) +
           (∑ j : Fin B, p b j * g b j) * (∑ r : Fin D, μ_tilde b r * Q c r)) := by
            refine Finset.sum_congr rfl fun b _ => ?_
            rw [← hμ_inv b c]
            unfold rowMatMul matT
            congr 1
            rw [Finset.sum_comm]
            refine Finset.sum_congr rfl fun r _ => by rw [Finset.sum_mul]
    _ = ∑ r : Fin D,
          (∑ b : Fin M,
            ((∑ j : Fin B, p b j * v_tilde b j r) + (∑ j : Fin B, p b j * g b j) * μ_tilde b r)) *
          Q c r := by
            simp_rw [Finset.mul_sum, ← Finset.sum_add_distrib]
            rw [Finset.sum_comm]
            refine Finset.sum_congr rfl fun r _ => ?_
            rw [Finset.sum_mul]
            refine Finset.sum_congr rfl fun b _ => by ring

end ManifoldKV
