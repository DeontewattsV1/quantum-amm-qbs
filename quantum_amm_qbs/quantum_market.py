"""
quantum_market.py
=================
Verified mathematical and computational core for:
  1. Quantum-Contextual Belief States, Lüders Instruments & Bell-CHSH / Leggett-Garg
     vs. Classical Context-Memory Comparisons
  2. Separated Quantum Brier Score (QBS) Formalisms:
       - Hilbert-Schmidt State-Target QBS (QBS_HS)
       - Informationally Complete POVM Outcome QBS (QBS_POVM)
       - Classical Diagonal Brier Score (BS_diag)
       - Exact Generalized Quantum Murphy & Krogh-Vedelsby Ambiguity Identities
  3. Diluted R-rho-R MLE Quantum State Tomography from Order-Book Features
  4. Fixed-b Quantum AMM (BKM Hessian, Identity Gauge, Cash Telescoping, Klein Bounds)
     & Convex Path-Independent Quantum LS-LMSR (QLS-LMSR)
  5. Krylov / SLQ Large-Basket Sparse AMM (fixed-b and sparse QLS-LMSR, with strict
     settlement qualification & Hermiticity guards)
  6. [[7,1,3]] 4.8.8 Color-Code Belief Protection & Coherence-Adjusted Quantum Kelly
  7. Causal, Slippage-Aware 7-Layer Recursive Swarm Desk (SwarmDesk) + CSV Loader
     and Diebold-Mariano Forecasting Skill Significance Tests

Epistemic scope:
    Density matrices provide a quantum-inspired linear-algebraic representation of
    contextual beliefs and non-commuting observables. Executing this code on a classical
    CPU verifies mathematical consistency, simulated kinematic bounds, and empirical
    performance on synthetic or user-supplied CSV datasets; it does NOT establish
    physical quantum effects on hardware or guarantee future trading profitability.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
import csv
import math
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import expm_multiply


# =============================================================================
# 1. PAULI OPERATORS, VALIDATION GUARDS & QUANTUM BELIEF PRIMITIVES
# =============================================================================

I2 = np.eye(2, dtype=complex)
SX = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
SY = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=complex)
SZ = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
PAULI_1Q: dict[str, np.ndarray] = {"I": I2, "X": SX, "Y": SY, "Z": SZ}
PAULI_2Q: dict[str, np.ndarray] = {
    a + b: np.kron(PAULI_1Q[a], PAULI_1Q[b]) for a in "IXYZ" for b in "IXYZ"
}
PAULI_2Q_TRACELESS: list[str] = [lbl for lbl in PAULI_2Q if lbl != "II"]


def hermitize(mat: np.ndarray) -> np.ndarray:
    """Enforces exact Hermiticity: 0.5 * (A + A^dagger)."""
    return 0.5 * (mat + mat.conj().T)


def _validate_hermitian_operator(
    mat: np.ndarray, dim: int, name: str = "operator", tol: float = 1e-8
) -> np.ndarray:
    """Validates 2D shape (dim, dim), finite entries, and Hermiticity."""
    arr = np.asarray(mat, dtype=complex)
    if arr.ndim != 2 or arr.shape != (dim, dim):
        raise ValueError(f"{name} must have shape ({dim}, {dim}), got {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values.")
    if not np.allclose(arr, arr.conj().T, atol=tol):
        raise ValueError(f"{name} must be Hermitian within tol={tol}.")
    return hermitize(arr)


def _validate_sparse_hermitian_operator(
    mat: sp.spmatrix, dim: int, name: str = "sparse_operator", tol: float = 1e-8
) -> sp.csr_matrix:
    """Validates sparse 2D shape (dim, dim), finite entries, and Hermiticity."""
    if not sp.issparse(mat):
        raise ValueError(f"{name} must be a scipy.sparse matrix.")
    csr = mat.tocsr().astype(complex)
    if csr.shape != (dim, dim):
        raise ValueError(f"{name} must have shape ({dim}, {dim}), got {csr.shape}.")
    if csr.nnz > 0 and not np.all(np.isfinite(csr.data)):
        raise ValueError(f"{name} contains non-finite entries.")
    diff = (csr - csr.getH()).tocsr()
    if diff.nnz > 0 and float(np.max(np.abs(diff.data))) > tol:
        raise ValueError(f"{name} must be Hermitian within tol={tol}.")
    return (0.5 * (csr + csr.getH())).tocsr()


def is_valid_density_matrix(rho: np.ndarray, tol: float = 1e-8) -> bool:
    """Checks 2D square shape, finiteness, Hermiticity, unit trace, and PSD."""
    arr = np.asarray(rho, dtype=complex)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1] or arr.shape[0] == 0:
        return False
    if not np.all(np.isfinite(arr)):
        return False
    if not np.allclose(arr, arr.conj().T, atol=tol):
        return False
    if not np.isclose(np.trace(arr), 1.0, atol=tol):
        return False
    eigvals = np.linalg.eigvalsh(hermitize(arr))
    return bool(np.all(eigvals >= -tol))


def _validate_settlement_state(tau: np.ndarray, dim: int, tol: float = 1e-8) -> np.ndarray:
    """Enforces that settlement target tau is a valid (dim, dim) PSD trace-one state."""
    arr = np.asarray(tau, dtype=complex)
    if arr.ndim != 2 or arr.shape != (dim, dim):
        raise ValueError(
            f"Settlement state tau must have shape ({dim}, {dim}), got {arr.shape}."
        )
    if not is_valid_density_matrix(arr, tol=tol):
        raise ValueError(
            "Settlement state tau failed qualification: must be Hermitian, PSD, and trace-one "
            "(nonphysical tomography duals and incompatible classical outcomes are rejected)."
        )
    return hermitize(arr)


def project_psd(rho: np.ndarray, min_eig: float = 1e-12) -> np.ndarray:
    """Projects a square matrix onto the interior of the density-matrix cone."""
    h = hermitize(np.asarray(rho, dtype=complex))
    w, v = np.linalg.eigh(h)
    w = np.clip(w, min_eig, None)
    out = (v * w) @ v.conj().T
    out = hermitize(out)
    return out / np.real(np.trace(out))


def density_from_bloch_1q(rx: float, ry: float, rz: float, dilute: float = 0.0) -> np.ndarray:
    """Constructs a 2x2 density matrix from a Bloch vector, normalizing if ||r|| > 1."""
    if not (0.0 <= dilute <= 1.0):
        raise ValueError(f"dilute must lie in [0, 1], got {dilute}.")
    r_norm = math.sqrt(rx * rx + ry * ry + rz * rz)
    if r_norm > 1.0:
        rx, ry, rz = rx / r_norm, ry / r_norm, rz / r_norm
    rho = 0.5 * (I2 + rx * SX + ry * SY + rz * SZ)
    if dilute > 0.0:
        rho = (1.0 - dilute) * rho + dilute * 0.5 * I2
    return hermitize(rho)


def density_from_bloch_2q(r: dict[str, float], dilute: float = 0.0) -> np.ndarray:
    """Constructs a 4x4 PSD density matrix from 2-qubit Pauli moments."""
    if not (0.0 <= dilute <= 1.0):
        raise ValueError(f"dilute must lie in [0, 1], got {dilute}.")
    rho = 0.25 * np.eye(4, dtype=complex)
    for lbl in PAULI_2Q_TRACELESS:
        val = r.get(lbl, 0.0)
        if val != 0.0:
            rho = rho + 0.25 * val * PAULI_2Q[lbl]
    rho = project_psd(rho, min_eig=1e-12)
    if dilute > 0.0:
        rho = (1.0 - dilute) * rho + dilute * (np.eye(4, dtype=complex) / 4.0)
    return hermitize(rho)


def bloch_vector_1q(rho: np.ndarray) -> np.ndarray:
    """Returns (Tr(rho X), Tr(rho Y), Tr(rho Z)) for a 2x2 density matrix."""
    return np.array(
        [np.real(np.trace(rho @ SX)), np.real(np.trace(rho @ SY)), np.real(np.trace(rho @ SZ))],
        dtype=float,
    )


def partial_trace_B(rho4: np.ndarray) -> np.ndarray:
    """Traces out subsystem B from a 4x4 bipartite state (|a,b> ordering) -> 2x2 rho_A."""
    tensor = rho4.reshape(2, 2, 2, 2)  # (a, b, a', b')
    return hermitize(np.einsum("abcb->ac", tensor))


def partial_trace_A(rho4: np.ndarray) -> np.ndarray:
    """Traces out subsystem A from a 4x4 bipartite state (|a,b> ordering) -> 2x2 rho_B."""
    tensor = rho4.reshape(2, 2, 2, 2)  # (a, b, a', b')
    return hermitize(np.einsum("abac->bc", tensor))


def purity(rho: np.ndarray) -> float:
    """Computes Tr(rho^2) in [1/d, 1]."""
    return float(np.real(np.trace(rho @ rho)))


def linear_entropy(rho: np.ndarray) -> float:
    """Computes S_L(rho) = 1 - Tr(rho^2) in [0, 1 - 1/d]."""
    return float(1.0 - purity(rho))


def von_neumann_entropy(rho: np.ndarray) -> float:
    """Computes S_vN(rho) = -Tr(rho ln rho) in nats."""
    w = np.linalg.eigvalsh(hermitize(rho))
    w = w[w > 1e-15]
    return float(-np.sum(w * np.log(w)))


def quantum_relative_entropy(tau: np.ndarray, rho: np.ndarray) -> float:
    """
    Computes Umegaki quantum relative entropy D(tau || rho) = Tr(tau (ln tau - ln rho))
    in nats. Returns +inf if supp(tau) is not contained in supp(rho).
    """
    if tau.shape != rho.shape:
        raise ValueError(f"Shape mismatch: {tau.shape} vs {rho.shape}.")
    w_t, _ = np.linalg.eigh(hermitize(tau))
    w_r, v_r = np.linalg.eigh(hermitize(rho))
    if np.any(w_r <= 1e-15):
        zero_proj = v_r[:, w_r <= 1e-15]
        if zero_proj.shape[1] > 0:
            leak = float(np.linalg.norm(zero_proj.conj().T @ tau @ zero_proj))
            if leak > 1e-12:
                return float("inf")
    s_neg = 0.0
    pos_t = w_t > 1e-15
    if np.any(pos_t):
        s_neg = float(np.sum(w_t[pos_t] * np.log(w_t[pos_t])))
    w_r_safe = np.clip(w_r, 1e-300, None)
    log_rho = (v_r * np.log(w_r_safe)) @ v_r.conj().T
    cross = float(np.real(np.trace(tau @ log_rho)))
    return float(max(0.0, s_neg - cross))


def coherence_frobenius_ratio(rho: np.ndarray) -> float:
    """Returns ||rho - diag(rho)||_F^2 / Tr(rho^2) in [0, 1]."""
    diag = np.diag(np.diag(rho))
    off = rho - diag
    off_sq = float(np.real(np.trace(off @ off.conj().T)))
    return float(np.clip(off_sq / max(purity(rho), 1e-12), 0.0, 1.0))


def coherence_l1(rho: np.ndarray) -> float:
    """Computes l1-norm of coherence sum_{i != j} |rho_{ij}|."""
    off = rho - np.diag(np.diag(rho))
    return float(np.sum(np.abs(off)))


def luders_update(rho: np.ndarray, effect: np.ndarray) -> tuple[float, np.ndarray]:
    """
    Applies the canonical square-root Lüders instrument update for a valid POVM effect
    0 <= effect <= I:
        prob = Tr(effect @ rho)
        rho_post = sqrt(effect) @ rho @ sqrt(effect) / prob
    """
    e = _validate_hermitian_operator(effect, rho.shape[0], name="effect")
    w, v = np.linalg.eigh(e)
    if float(np.min(w)) < -1e-8 or float(np.max(w)) > 1.0 + 1e-8:
        raise ValueError(f"POVM effect eigenvalues must lie in [0, 1], got [{w.min()}, {w.max()}].")
    w = np.clip(w, 0.0, 1.0)
    sqrt_e = (v * np.sqrt(w)) @ v.conj().T
    unnorm = sqrt_e @ rho @ sqrt_e
    prob = float(np.real(np.trace(unnorm)))
    if prob <= 1e-15:
        return 0.0, rho.copy()
    return prob, hermitize(unnorm / prob)


def sequential_luders_joint(
    rho: np.ndarray, first_effect: np.ndarray, second_effect: np.ndarray
) -> dict[str, object]:
    """Computes P(first -> second | rho) via sequential Lüders updates."""
    p1, rho_mid = luders_update(rho, first_effect)
    if p1 <= 1e-15:
        return {"p_first": 0.0, "p_second_given_first": 0.0, "p_joint": 0.0, "post_state": rho.copy()}
    p2_given_1, rho_final = luders_update(rho_mid, second_effect)
    return {
        "p_first": p1,
        "p_second_given_first": p2_given_1,
        "p_joint": p1 * p2_given_1,
        "mid_state": rho_mid,
        "post_state": rho_final,
    }


def law_of_total_probability_interference(
    rho: np.ndarray, pi_a: np.ndarray, b_projectors: Sequence[np.ndarray]
) -> dict[str, float]:
    """Computes P(A), decohered LTP mixture P_LTP(A|B), and interference residual."""
    p_direct = float(np.real(np.trace(pi_a @ rho)))
    rho_dephased = np.zeros_like(rho, dtype=complex)
    p_ltp = 0.0
    for pb in b_projectors:
        prob_b, rho_b = luders_update(rho, pb)
        p_a_given_b = float(np.real(np.trace(pi_a @ rho_b))) if prob_b > 1e-15 else 0.0
        p_ltp += prob_b * p_a_given_b
        rho_dephased += pb @ rho @ pb
    return {
        "p_direct": p_direct,
        "p_ltp_after_b": p_ltp,
        "interference_term": p_direct - p_ltp,
        "dephased_check": float(np.real(np.trace(pi_a @ rho_dephased))) - p_ltp,
    }


# =============================================================================
# 1B. CONTEXTUALITY BOUNDS (BELL-CHSH / LEGGETT-GARG) VS. CLASSICAL MEMORY
# =============================================================================

def bell_chsh_correlator(
    rho_2q: np.ndarray,
    angles: tuple[float, float, float, float] = (0.0, math.pi / 2.0, math.pi / 4.0, -math.pi / 4.0),
) -> dict[str, float | bool]:
    """
    Evaluates the CHSH correlator S = E(a0,b0) + E(a0,b1) + E(a1,b0) - E(a1,b1)
    on a 4x4 bipartite density matrix using spin axes A(theta) = cos(theta) Z + sin(theta) X.

    Note: Computing S on a classical CPU verifies simulated quantum kinematics (|S| <= 2 sqrt(2)).
    Establishing *physical* quantum nonlocality requires spacelike-separated hardware measurements.
    """
    rho = _validate_settlement_state(rho_2q, 4, tol=1e-8)
    a0, a1, b0, b1 = angles

    def spin_obs(theta: float) -> np.ndarray:
        return math.cos(theta) * SZ + math.sin(theta) * SX

    def corr(th_a: float, th_b: float) -> float:
        return float(np.real(np.trace(rho @ np.kron(spin_obs(th_a), spin_obs(th_b)))))

    s_val = corr(a0, b0) + corr(a0, b1) + corr(a1, b0) - corr(a1, b1)
    return {
        "chsh_s": s_val,
        "abs_chsh_s": abs(s_val),
        "classical_local_bound": 2.0,
        "tsirelson_bound": 2.0 * math.sqrt(2.0),
        "violates_bell_chsh": abs(s_val) > 2.0 + 1e-12,
    }


def leggett_garg_k3(rho_1q: np.ndarray, omega: float = math.pi / 3.0) -> dict[str, float | bool]:
    """
    Evaluates the 3-time Leggett-Garg temporal correlator K3 = C12 + C23 - C13
    for qubit Z-measurements separated by unitary precession U = exp(-i (omega/2) sigma_x).
    Classical macrorealist hidden-variable models satisfy K3 <= 1; quantum qubits reach 1.5.
    """
    rho = _validate_settlement_state(rho_1q, 2, tol=1e-8)
    c, s = math.cos(omega / 2.0), math.sin(omega / 2.0)
    u = c * I2 - 1j * s * SX

    def two_time_corr(steps_first: int, steps_second: int) -> float:
        # Symmetrized temporal correlation C_ij = (1/2) Tr(rho {Z(t_i), Z(t_j)})
        u_i = np.linalg.matrix_power(u, steps_first)
        u_j = np.linalg.matrix_power(u, steps_second)
        z_i = u_i.conj().T @ SZ @ u_i
        z_j = u_j.conj().T @ SZ @ u_j
        return float(np.real(0.5 * np.trace(rho @ (z_i @ z_j + z_j @ z_i))))

    c12 = two_time_corr(0, 1)
    c23 = two_time_corr(1, 2)
    c13 = two_time_corr(0, 2)
    k3 = c12 + c23 - c13
    return {
        "k3": k3,
        "c12": c12,
        "c23": c23,
        "c13": c13,
        "macrorealist_bound": 1.0,
        "quantum_max": 1.5,
        "violates_macrorealism": k3 > 1.0 + 1e-12,
    }


class ClassicalContextMemoryModel:
    """
    Constructive classical Markov/memory baseline reproducing order-of-information effects
    (e.g., P(M+ -> L+) = 0.400 vs. P(L+ -> M+) = 0.325) purely via classical transition memory,
    demonstrating why sequential order effects alone do not prove quantum physics.
    """

    def __init__(self, p_m_prior: float = 0.8, p_l_prior: float = 0.65) -> None:
        self.p_m_prior = float(p_m_prior)
        self.p_l_prior = float(p_l_prior)

    def sequential_joint(self, order: tuple[str, str]) -> dict[str, float]:
        if order == ("M+", "L+"):
            p1 = self.p_m_prior
            p2_given_1 = 0.5  # Classical transition conditioned on prior query = M
            post_m_prob = 0.5
        elif order == ("L+", "M+"):
            p1 = self.p_l_prior
            p2_given_1 = 0.5  # Classical transition conditioned on prior query = L
            post_m_prob = 1.0  # Last classical query observed M+
        else:
            raise ValueError(f"Unsupported classical query order: {order}")
        return {
            "p_first": p1,
            "p_second_given_first": p2_given_1,
            "p_joint": p1 * p2_given_1,
            "post_m_probe": post_m_prob,
        }


# =============================================================================
# 2. QUANTUM BRIER SCORE (QBS), IC-POVM SCORING & MURPHY DECOMPOSITION
# =============================================================================

def bs_classical_outcome(probs: np.ndarray, outcome_idx: int) -> float:
    """Classical multi-category Brier score sum_i (p_i - delta_{i, outcome})^2 in [0, 2]."""
    p = np.asarray(probs, dtype=float)
    one_hot = np.zeros_like(p)
    one_hot[outcome_idx] = 1.0
    return float(np.sum((p - one_hot) ** 2))


def qbs_hs(rho: np.ndarray, tau: np.ndarray) -> float:
    """Hilbert-Schmidt state-target QBS: Tr[(rho - tau)^2] in [0, 2]."""
    diff = rho - tau
    return float(np.real(np.trace(diff @ diff)))


def qbs_hs_outcome(rho: np.ndarray, outcome_idx: int) -> float:
    """QBS_HS against computational-basis projector |outcome_idx><outcome_idx|."""
    pi = np.zeros_like(rho, dtype=complex)
    pi[outcome_idx, outcome_idx] = 1.0
    return qbs_hs(rho, pi)


def build_ic_pauli_povm_1q() -> list[np.ndarray]:
    """Single-qubit symmetric Informationally Complete Pauli POVM (6 elements)."""
    elements: list[np.ndarray] = []
    for axis in (SX, SY, SZ):
        elements.append((1.0 / 6.0) * (I2 + axis))
        elements.append((1.0 / 6.0) * (I2 - axis))
    return elements


def build_ic_pauli_povm_nq(n_qubits: int) -> list[np.ndarray]:
    """n-qubit tensor-product Pauli IC-POVM with 6^n elements summing to I."""
    single = build_ic_pauli_povm_1q()
    elements = [np.array([[1.0]], dtype=complex)]
    for _ in range(n_qubits):
        elements = [np.kron(a, b) for a in elements for b in single]
    return elements


def qbs_povm_shot(rho: np.ndarray, outcome_idx: int, povm: Sequence[np.ndarray]) -> float:
    """POVM outcome Brier score for a single measurement click k: sum_m (Tr(rho E_m) - delta_{mk})^2."""
    probs = np.array([float(np.real(np.trace(rho @ e))) for e in povm], dtype=float)
    one_hot = np.zeros_like(probs)
    one_hot[outcome_idx] = 1.0
    return float(np.sum((probs - one_hot) ** 2))


def qbs_povm_expected(rho: np.ndarray, tau_true: np.ndarray, povm: np.ndarray | Sequence[np.ndarray]) -> float:
    """Expected POVM Brier score when outcomes follow Born probabilities Tr(tau_true E_m)."""
    povm_arr = povm if isinstance(povm, np.ndarray) and povm.ndim == 3 else np.asarray(povm, dtype=complex)
    if povm_arr.size == 0:
        return 0.0
    p_pred = np.real(np.einsum("mij,ji->m", povm_arr, rho))
    p_true = np.real(np.einsum("mij,ji->m", povm_arr, tau_true))
    return float(np.sum(p_pred ** 2) - 2.0 * np.sum(p_pred * p_true) + np.sum(p_true))


def qbs_povm_regret(rho: np.ndarray, sigma_bar: np.ndarray, povm: Sequence[np.ndarray]) -> float:
    """Truthful-report excess expected POVM Brier loss: E[QBS_POVM(rho)] - E[QBS_POVM(sigma_bar)]."""
    return float(sum((float(np.real(np.trace((rho - sigma_bar) @ e)))) ** 2 for e in povm))


def quantum_brier_skill_score(qbs_model: float, qbs_ref: float) -> float:
    """Skill score 1 - qbs_model / qbs_ref (returns 0.0 when qbs_ref <= 1e-15)."""
    if qbs_ref <= 1e-15:
        return 0.0
    return float(1.0 - qbs_model / qbs_ref)


def diebold_mariano_test(loss_model: Sequence[float], loss_ref: Sequence[float]) -> dict[str, float]:
    """
    Two-sided Diebold-Mariano test on loss differential d_t = loss_model_t - loss_ref_t
    with Newey-West HAC variance (Bartlett kernel, lag floor sqrt(T)).
    Negative dm_stat means the model strictly outperforms the reference benchmark.
    """
    d = np.asarray(loss_model, dtype=float) - np.asarray(loss_ref, dtype=float)
    n = len(d)
    if n < 5:
        return {"mean_diff": float(np.mean(d)) if n else 0.0, "dm_stat": 0.0, "p_value": 1.0}
    mean_d = float(np.mean(d))
    dc = d - mean_d
    max_lag = max(1, min(n // 4, int(math.floor(n ** (1.0 / 3.0)))))
    gamma0 = float(np.dot(dc, dc) / n)
    var_hac = gamma0
    for lag in range(1, max_lag + 1):
        wt = 1.0 - lag / (max_lag + 1.0)
        cov = float(np.dot(dc[lag:], dc[:-lag]) / n)
        var_hac += 2.0 * wt * cov
    var_hac = max(var_hac, 1e-18)
    se = math.sqrt(var_hac / n)
    dm_stat = mean_d / se if se > 1e-15 else 0.0
    p_val = float(math.erfc(abs(dm_stat) / math.sqrt(2.0)))
    return {"mean_diff": mean_d, "dm_stat": float(dm_stat), "p_value": p_val}


def ensemble_ambiguity_decomposition(
    weights: Sequence[float], rhos: Sequence[np.ndarray], tau: np.ndarray
) -> dict[str, float]:
    """Verifies exact Quantum Krogh-Vedelsby Ambiguity Identity."""
    w = np.asarray(weights, dtype=float)
    w = w / np.sum(w)
    rho_bar = sum(wi * ri for wi, ri in zip(w, rhos))
    weighted_qbs = sum(float(wi) * qbs_hs(ri, tau) for wi, ri in zip(w, rhos))
    barycenter_qbs = qbs_hs(rho_bar, tau)
    ambiguity = sum(float(wi) * qbs_hs(ri, rho_bar) for wi, ri in zip(w, rhos))
    return {
        "weighted_mean_qbs": float(weighted_qbs),
        "barycenter_qbs": float(barycenter_qbs),
        "diversity_bonus": float(weighted_qbs - barycenter_qbs),
        "ensemble_ambiguity": float(ambiguity),
        "identity_residual": float((weighted_qbs - barycenter_qbs) - ambiguity),
    }


def quantum_murphy_decomposition(
    rhos: Sequence[np.ndarray],
    taus: Sequence[np.ndarray],
    group_labels: Sequence[int] | None = None,
    n_bins: int = 5,
) -> dict[str, float]:
    """Exact Generalized Quantum Murphy Decomposition for pure or mixed targets tau_t."""
    n = len(rhos)
    if n == 0 or n != len(taus):
        raise ValueError("rhos and taus must be non-empty sequences of equal length.")

    if group_labels is None:
        probs = np.array([float(np.real(r[0, 0])) for r in rhos])
        edges = np.linspace(0.0, 1.0 + 1e-12, n_bins + 1)
        group_ids = np.clip(np.digitize(probs, edges) - 1, 0, n_bins - 1)
    else:
        group_ids = np.asarray(group_labels)

    tau_bar = sum(taus) / n
    mean_tau_purity = float(np.mean([purity(t) for t in taus]))
    uncertainty = float(mean_tau_purity - purity(tau_bar))

    reliability = 0.0
    resolution = 0.0
    within_bin_dispersion = 0.0

    for g in np.unique(group_ids):
        idx = np.where(group_ids == g)[0]
        w_g = len(idx) / n
        rho_g = sum(rhos[i] for i in idx) / len(idx)
        tau_g = sum(taus[i] for i in idx) / len(idx)
        reliability += w_g * qbs_hs(rho_g, tau_g)
        resolution += w_g * qbs_hs(tau_g, tau_bar)
        for i in idx:
            dr = rhos[i] - rho_g
            dt = taus[i] - tau_g
            within_bin_dispersion += (
                float(np.real(np.trace(dr @ dr))) - 2.0 * float(np.real(np.trace(dr @ dt)))
            ) / n

    qbs_exact = float(np.mean([qbs_hs(r, t) for r, t in zip(rhos, taus)]))
    reconstructed = float(reliability - resolution + uncertainty + within_bin_dispersion)

    return {
        "qbs_exact": qbs_exact,
        "reliability": float(reliability),
        "resolution": float(resolution),
        "uncertainty": uncertainty,
        "pure_limit_linear_entropy": float(1.0 - purity(tau_bar)),
        "within_bin_dispersion": float(within_bin_dispersion),
        "reconstructed_qbs": reconstructed,
        "identity_error": abs(qbs_exact - reconstructed),
    }


# =============================================================================
# 3. DILUTED R-rho-R MLE QUANTUM STATE TOMOGRAPHY FROM ORDER BOOKS
# =============================================================================

def diluted_r_rho_r_tomography(
    freqs: np.ndarray,
    projectors: np.ndarray | Sequence[np.ndarray],
    dim: int | None = None,
    max_iter: int = 200,
    tol: float = 1e-10,
    dilution: float = 0.5,
    depol_lambda: float = 0.05,
) -> tuple[np.ndarray, list[float]]:
    """Diluted R-rho-R Maximum-Likelihood Quantum State Tomography (Rehacek et al.)."""
    proj_stack = (
        projectors
        if isinstance(projectors, np.ndarray) and projectors.ndim == 3
        else np.asarray(projectors, dtype=complex)
    )
    if proj_stack.ndim != 3 or proj_stack.shape[0] == 0:
        raise ValueError(f"projectors must have shape (M, d, d) with M > 0, got {proj_stack.shape}.")
    f = np.asarray(freqs, dtype=float)
    if f.shape != (proj_stack.shape[0],):
        raise ValueError(f"freqs shape {f.shape} must match number of projectors ({proj_stack.shape[0]},).")
    f = np.clip(f, 1e-12, None)
    f = f / np.sum(f)
    if dim is None:
        dim = int(proj_stack.shape[1])
    if proj_stack.shape[1:] != (dim, dim):
        raise ValueError(f"projector shape {proj_stack.shape[1:]} does not match dim={dim}.")
    if not (0.0 <= depol_lambda <= 1.0):
        raise ValueError(f"depol_lambda must be in [0, 1], got {depol_lambda}.")

    n_proj = proj_stack.shape[0]
    proj_flat = np.ascontiguousarray(proj_stack.reshape(n_proj, dim * dim))
    rho = np.eye(dim, dtype=complex) / dim
    eye_d = np.eye(dim, dtype=complex)
    ll_hist: list[float] = []

    for _ in range(max_iter):
        probs = np.maximum(1e-12, np.real(proj_flat @ rho.T.reshape(-1)))
        ll_hist.append(float(np.sum(f * np.log(probs))))

        r_op = ((f / probs) @ proj_flat).reshape(dim, dim)
        op = (1.0 - dilution) * eye_d + dilution * r_op
        rho_next = hermitize(op @ rho @ op)
        rho_next = rho_next / np.real(np.trace(rho_next))

        if np.linalg.norm(rho_next - rho, ord="fro") < tol:
            rho = rho_next
            break
        rho = rho_next

    if depol_lambda > 0.0:
        rho = (1.0 - depol_lambda) * rho + depol_lambda * (eye_d / dim)
    return hermitize(rho), ll_hist


def extract_orderbook_bloch_moments(df_win) -> dict[str, float]:
    """Maps rolling order-book DataFrame columns onto 2-qubit Pauli Bloch moments."""
    if len(df_win) < 2:
        raise ValueError("df_win must contain at least 2 rows to compute drift moments.")
    z_a = float(np.clip(2.0 * df_win["mid_A"].iloc[-1] - 1.0, -0.99, 0.99))
    z_b = float(np.clip(2.0 * df_win["mid_B"].iloc[-1] - 1.0, -0.99, 0.99))

    obi_a = (df_win["bid_vol_A"] - df_win["ask_vol_A"]) / (
        df_win["bid_vol_A"] + df_win["ask_vol_A"] + 1e-9
    )
    obi_b = (df_win["bid_vol_B"] - df_win["ask_vol_B"]) / (
        df_win["bid_vol_B"] + df_win["ask_vol_B"] + 1e-9
    )
    x_a = float(np.clip(obi_a.iloc[-1], -0.99, 0.99))
    x_b = float(np.clip(obi_b.iloc[-1], -0.99, 0.99))

    dp_a = df_win["mid_A"].diff().fillna(0.0)
    dp_b = df_win["mid_B"].diff().fillna(0.0)
    sd_a = float(dp_a.std())
    sd_b = float(dp_b.std())
    y_a = 0.0 if np.isnan(sd_a) else float(np.tanh(dp_a.iloc[-1] / (sd_a + 1e-6)))
    y_b = 0.0 if np.isnan(sd_b) else float(np.tanh(dp_b.iloc[-1] / (sd_b + 1e-6)))

    def safe_corr(s1, s2) -> float:
        if len(s1) < 2 or float(s1.std()) < 1e-8 or float(s2.std()) < 1e-8:
            return 0.0
        val = float(s1.corr(s2))
        return 0.0 if np.isnan(val) else float(np.clip(val, -0.99, 0.99))

    za_series = 2.0 * df_win["mid_A"] - 1.0
    zb_series = 2.0 * df_win["mid_B"] - 1.0
    c_xy = safe_corr(obi_a.shift(1).fillna(0.0), dp_b)
    c_yx = safe_corr(obi_b.shift(1).fillna(0.0), dp_a)

    return {
        "II": 1.0,
        "ZI": z_a,
        "IZ": z_b,
        "XI": x_a,
        "IX": x_b,
        "YI": y_a,
        "IY": y_b,
        "ZZ": safe_corr(za_series, zb_series),
        "XX": safe_corr(obi_a, obi_b),
        "YY": safe_corr(dp_a, dp_b),
        "XZ": safe_corr(obi_a, zb_series),
        "ZX": safe_corr(za_series, obi_b),
        "XY": c_xy,
        "YX": -c_yx,
        "YZ": safe_corr(dp_a, zb_series),
        "ZY": safe_corr(za_series, dp_b),
    }


def estimate_rho_from_orderbook(
    df_win, projectors: Sequence[np.ndarray] | None = None, depol_lambda: float = 0.05
) -> np.ndarray:
    """Point-in-time IC-POVM R-rho-R tomography from a trailing order-book window."""
    if projectors is None:
        projectors = build_ic_pauli_povm_nq(2)
    bloch = extract_orderbook_bloch_moments(df_win)
    rho_raw = sum(0.25 * val * PAULI_2Q[lbl] for lbl, val in bloch.items())
    freqs = np.array([max(1e-6, float(np.real(np.trace(rho_raw @ pi)))) for pi in projectors])
    freqs /= np.sum(freqs)
    rho_mle, _ = diluted_r_rho_r_tomography(freqs, projectors, dim=4, depol_lambda=depol_lambda)
    return rho_mle


# =============================================================================
# 4. QUANTUM AMM MECHANICS (EXACT GIBBS LMSR & CONVEX QUANTUM LS-LMSR)
# =============================================================================

def _log_mean_matrix(eigvals_scaled: np.ndarray, probs: np.ndarray) -> np.ndarray:
    """
    Computes K_{ij} = Lambda(p_i, p_j) = (p_i - p_j) / (x_i - x_j) stably across all
    spectral spreads (including |x_i - x_j| > 1000 without 0 * inf = NaN overflow).
    """
    dx = eigvals_scaled[:, None] - eigvals_scaled[None, :]
    d = len(probs)
    k_mat = np.empty((d, d), dtype=float)
    p_row = np.broadcast_to(probs[:, None], (d, d))
    p_col = np.broadcast_to(probs[None, :], (d, d))

    small_mask = np.abs(dx) < 1e-7
    mid_mask = (~small_mask) & (np.abs(dx) < 1.0)
    large_mask = np.abs(dx) >= 1.0

    dx_s = dx[small_mask]
    k_mat[small_mask] = p_col[small_mask] * (1.0 + 0.5 * dx_s + (dx_s * dx_s) / 6.0)

    dx_m = dx[mid_mask]
    k_mat[mid_mask] = p_col[mid_mask] * (np.expm1(dx_m) / dx_m)

    dx_l = dx[large_mask]
    k_mat[large_mask] = (p_row[large_mask] - p_col[large_mask]) / dx_l

    return 0.5 * (k_mat + k_mat.T)


class QuantumAMM:
    """
    Matrix-Exponential Quantum LMSR Automated Market Maker:
        C(Q) = b * ln Tr(exp(Q / b))
    with exact Gibbs state, BKM Hessian, identity gauge invariance, cash telescoping,
    and strict settlement-qualified Klein relative-entropy bounds.
    """

    def __init__(self, dim: int = 4, liquidity_b: float = 100.0, Q0: np.ndarray | None = None):
        if dim < 2:
            raise ValueError("dim must be >= 2.")
        if liquidity_b <= 0:
            raise ValueError("liquidity_b must be strictly positive.")
        self.dim = int(dim)
        self.b = float(liquidity_b)
        if Q0 is None:
            self.Q0 = np.zeros((self.dim, self.dim), dtype=complex)
        else:
            self.Q0 = _validate_hermitian_operator(Q0, self.dim, name="Q0", tol=1e-8)
        self.Q = self.Q0.copy()
        self.cash_collected = 0.0
        self.trade_count = 0

    def cost(self, Q_mat: np.ndarray | None = None) -> float:
        target = self.Q if Q_mat is None else _validate_hermitian_operator(Q_mat, self.dim, "Q_mat")
        eigvals = np.linalg.eigvalsh(target / self.b)
        m = float(np.max(eigvals))
        return float(self.b * (m + np.log(np.sum(np.exp(eigvals - m)))))

    def market_state(self, Q_mat: np.ndarray | None = None) -> np.ndarray:
        target = self.Q if Q_mat is None else _validate_hermitian_operator(Q_mat, self.dim, "Q_mat")
        eigvals, eigvecs = np.linalg.eigh(target / self.b)
        exp_ev = np.exp(eigvals - np.max(eigvals))
        probs = exp_ev / np.sum(exp_ev)
        return hermitize((eigvecs * probs) @ eigvecs.conj().T)

    def directional_price(self, delta_Q: np.ndarray, Q_mat: np.ndarray | None = None) -> float:
        dq = _validate_hermitian_operator(delta_Q, self.dim, "delta_Q")
        rho = self.market_state(Q_mat)
        return float(np.real(np.trace(rho @ dq)))

    def bkm_hessian(
        self, delta_1: np.ndarray, delta_2: np.ndarray, Q_mat: np.ndarray | None = None
    ) -> float:
        d1 = _validate_hermitian_operator(delta_1, self.dim, "delta_1")
        d2 = _validate_hermitian_operator(delta_2, self.dim, "delta_2")
        target = self.Q if Q_mat is None else _validate_hermitian_operator(Q_mat, self.dim, "Q_mat")
        eigvals_scaled, V = np.linalg.eigh(target / self.b)
        exp_ev = np.exp(eigvals_scaled - np.max(eigvals_scaled))
        probs = exp_ev / np.sum(exp_ev)
        k_mat = _log_mean_matrix(eigvals_scaled, probs)

        d1_tilde = V.conj().T @ d1 @ V
        d2_tilde = V.conj().T @ d2 @ V
        bkm_cov = float(np.real(np.sum(k_mat * (d1_tilde.T * d2_tilde))))
        mean_1 = float(np.real(np.sum(probs * np.diag(d1_tilde))))
        mean_2 = float(np.real(np.sum(probs * np.diag(d2_tilde))))
        return float((bkm_cov - mean_1 * mean_2) / self.b)

    def golden_thompson_upper_bound(self, delta_Q: np.ndarray, Q_mat: np.ndarray | None = None) -> float:
        dq = _validate_hermitian_operator(delta_Q, self.dim, "delta_Q")
        rho = self.market_state(Q_mat)
        ev, v = np.linalg.eigh(dq / self.b)
        m = float(np.max(ev))
        exp_dq_shifted = (v * np.exp(ev - m)) @ v.conj().T
        tr_val = max(1e-300, float(np.real(np.trace(rho @ exp_dq_shifted))))
        return float(self.b * (m + np.log(tr_val)))

    def quote_trade(self, delta_Q: np.ndarray) -> dict[str, float]:
        dq = _validate_hermitian_operator(delta_Q, self.dim, "delta_Q")
        mid = self.directional_price(dq)
        cost = self.cost(self.Q + dq) - self.cost(self.Q)
        gt_ub = self.golden_thompson_upper_bound(dq)
        hess_2nd = 0.5 * self.bkm_hessian(dq, dq)
        comm = float(np.linalg.norm(self.Q @ dq - dq @ self.Q, ord="fro"))
        return {
            "instantaneous_value": mid,
            "execution_cost": cost,
            "slippage": cost - mid,
            "bkm_quadratic_approx": hess_2nd,
            "golden_thompson_upper_bound": gt_ub,
            "commutator_norm": comm,
        }

    def solve_shares_for_budget(
        self, proj: np.ndarray, max_cost: float, target_marginal_cap: float
    ) -> tuple[float, float]:
        """
        Solves for share count s >= 0 buying projector proj such that:
          1. C(Q + s*proj) - C(Q) <= max_cost
          2. Post-trade marginal price Tr(rho(Q + s*proj) proj) <= target_marginal_cap.
        Uses exact bisection on the monotone convex AMM cost curve (zero slippage surprise).
        Returns (shares, expected_cost).
        """
        p_op = _validate_hermitian_operator(proj, self.dim, "proj")
        if max_cost <= 0.0:
            return 0.0, 0.0
        p0 = self.directional_price(p_op)
        if p0 >= target_marginal_cap or p0 <= 1e-12:
            return 0.0, 0.0

        # Upper bound s_hi: since cost >= s * p0, max_cost / p0 is a tight guaranteed upper bound on budget
        s_lo, s_hi = 0.0, max_cost / max(p0, 1e-9)
        c0 = self.cost(self.Q)

        # Bisect on BOTH budget constraint and marginal price cap
        for _ in range(40):
            s_mid = 0.5 * (s_lo + s_hi)
            q_cand = self.Q + s_mid * p_op
            c_mid = self.cost(q_cand) - c0
            p_mid = self.directional_price(p_op, q_cand)
            if c_mid <= max_cost and p_mid <= target_marginal_cap:
                s_lo = s_mid
            else:
                s_hi = s_mid

        final_cost = self.cost(self.Q + s_lo * p_op) - c0
        return float(s_lo), float(final_cost)

    def execute_trade(self, delta_Q: np.ndarray) -> dict[str, object]:
        receipt = self.quote_trade(delta_Q)
        dq = _validate_hermitian_operator(delta_Q, self.dim, "delta_Q")
        self.Q = self.Q + dq
        self.cash_collected += receipt["execution_cost"]
        self.trade_count += 1
        state = self.market_state()
        return {
            **receipt,
            "new_marginal_probs": np.real(np.diag(state)),
            "cash_telescoping_error": abs(self.cash_collected - (self.cost(self.Q) - self.cost(self.Q0))),
        }

    def settlement_loss(self, tau: np.ndarray) -> dict[str, float]:
        """Evaluates dealer P&L against a settlement-qualified state tau in D(H)."""
        tau_valid = _validate_settlement_state(tau, self.dim, tol=1e-8)
        rho_0 = self.market_state(self.Q0)
        rho_t = self.market_state(self.Q)
        payout = float(np.real(np.trace((self.Q - self.Q0) @ tau_valid)))
        loss = payout - self.cash_collected
        d_prior = quantum_relative_entropy(tau_valid, rho_0)
        d_post = quantum_relative_entropy(tau_valid, rho_t)
        fixed_bound = self.b * d_prior
        min_eig_q0 = float(np.min(np.linalg.eigvalsh(self.Q0)))
        uniform_bound = float(self.cost(self.Q0) - min_eig_q0)
        return {
            "realized_dealer_loss": loss,
            "klein_identity_loss": float(self.b * (d_prior - d_post)),
            "fixed_state_bound": float(fixed_bound),
            "uniform_bound": uniform_bound,
            "b_log_d": float(self.b * np.log(self.dim)),
        }

    def find_optimal_arbitrage(self, rho_target: np.ndarray) -> dict[str, object]:
        rho_t = _validate_settlement_state(rho_target, self.dim, tol=1e-8)
        ev, v = np.linalg.eigh(rho_t)
        ev_safe = np.clip(ev, 1e-12, 1.0)
        log_rho = (v * np.log(ev_safe)) @ v.conj().T
        dq_opt = hermitize((self.b * log_rho) - self.Q)
        dq_opt -= (np.real(np.trace(dq_opt)) / self.dim) * np.eye(self.dim, dtype=complex)
        quote = self.quote_trade(dq_opt)
        exp_payoff = float(np.real(np.trace(rho_t @ dq_opt)))
        return {
            "optimal_delta_Q": dq_opt,
            "execution_cost": quote["execution_cost"],
            "expected_payout": exp_payoff,
            "expected_arbitrage_profit": exp_payoff - quote["execution_cost"],
        }


class QuantumLSLMSR:
    """
    Convex, Strictly Path-Independent Quantum Liquidity-Sensitive LMSR (QLS-LMSR):
        C_QLS(Q) = b(Q) * ln Tr(exp(Q / b(Q))),   where b(Q) = b0 + alpha * Tr(Q).
    Guaranteed worst-case dealer loss <= b0 * ln(d) whenever b(Q) > 0 and tau in D(H).
    """

    def __init__(self, dim: int = 4, b0: float = 100.0, alpha: float = 0.05):
        if dim < 2:
            raise ValueError("dim must be >= 2.")
        if b0 <= 0 or alpha < 0:
            raise ValueError("Require b0 > 0 and alpha >= 0.")
        self.dim = int(dim)
        self.b0 = float(b0)
        self.alpha = float(alpha)
        self.Q = np.zeros((self.dim, self.dim), dtype=complex)
        self.cash_collected = 0.0

    def liquidity_depth(self, Q_mat: np.ndarray | None = None) -> float:
        target = self.Q if Q_mat is None else _validate_hermitian_operator(Q_mat, self.dim, "Q_mat")
        b_val = self.b0 + self.alpha * float(np.real(np.trace(target)))
        if b_val <= 1e-12:
            raise ValueError(f"Inventory left domain b(Q) > 0 (b={b_val}).")
        return float(b_val)

    def cost(self, Q_mat: np.ndarray | None = None) -> float:
        target = self.Q if Q_mat is None else _validate_hermitian_operator(Q_mat, self.dim, "Q_mat")
        b_val = self.liquidity_depth(target)
        ev = np.linalg.eigvalsh(target / b_val)
        m = float(np.max(ev))
        return float(b_val * (m + np.log(np.sum(np.exp(ev - m)))))

    def gibbs_state(self, Q_mat: np.ndarray | None = None) -> np.ndarray:
        target = self.Q if Q_mat is None else _validate_hermitian_operator(Q_mat, self.dim, "Q_mat")
        b_val = self.liquidity_depth(target)
        ev, v = np.linalg.eigh(target / b_val)
        exp_ev = np.exp(ev - np.max(ev))
        probs = exp_ev / np.sum(exp_ev)
        return hermitize((v * probs) @ v.conj().T)

    def price_operator(self, Q_mat: np.ndarray | None = None) -> np.ndarray:
        rho = self.gibbs_state(Q_mat)
        s_vn = von_neumann_entropy(rho)
        return hermitize(rho + self.alpha * s_vn * np.eye(self.dim, dtype=complex))

    def directional_price(self, delta_Q: np.ndarray, Q_mat: np.ndarray | None = None) -> float:
        dq = _validate_hermitian_operator(delta_Q, self.dim, "delta_Q")
        p_op = self.price_operator(Q_mat)
        return float(np.real(np.trace(p_op @ dq)))

    def execute_trade(self, delta_Q: np.ndarray) -> dict[str, float]:
        dq = _validate_hermitian_operator(delta_Q, self.dim, "delta_Q")
        inst_price = self.directional_price(dq)
        c_before = self.cost(self.Q)
        c_after = self.cost(self.Q + dq)
        charge = c_after - c_before
        self.Q = self.Q + dq
        self.cash_collected += charge
        p_op = self.price_operator(self.Q)
        return {
            "instantaneous_value": inst_price,
            "execution_cost": charge,
            "slippage": charge - inst_price,
            "new_b": self.liquidity_depth(),
            "overround": float(np.real(np.trace(p_op)) - 1.0),
        }

    def settlement_loss(self, tau: np.ndarray) -> float:
        tau_valid = _validate_settlement_state(tau, self.dim, tol=1e-8)
        return float(np.real(np.trace(self.Q @ tau_valid)) - self.cash_collected)


# =============================================================================
# 5. SPARSE PAULI / KRYLOV SLQ ENGINE FOR LARGE BASKETS (n > 8 CONTRACTS)
# =============================================================================

def sparse_pauli_string(pauli_map: dict[int, str], n_qubits: int) -> sp.csr_matrix:
    """Constructs a sparse 2^n x 2^n Pauli tensor product operator."""
    ops = {
        "I": sp.eye(2, format="csr", dtype=complex),
        "X": sp.csr_matrix(SX),
        "Y": sp.csr_matrix(SY),
        "Z": sp.csr_matrix(SZ),
    }
    mat = sp.csr_matrix([[1.0]], dtype=complex)
    for q in range(n_qubits):
        mat = sp.kron(mat, ops[pauli_map.get(q, "I")], format="csr")
    return mat


class AdaptiveKrylovQuantumAMM:
    """
    Sparse Path-Independent Quantum LMSR / LS-LMSR AMM for large baskets (n > 8):
      - b(Q) = b_min + alpha * Tr(Q) > 0 (alpha=0 => fixed-b Quantum LMSR; alpha>0 => convex
        path-independent Quantum LS-LMSR). Never uses ad-hoc non-path-independent Q rescaling!
      - Spectrally shifted reorthogonalized SLQ for C(Q) and symmetric half-exponential
        Krylov expectation Tr(rho(Q) O) immune to overflow/underflow.
      - Enforces strict Hermiticity, shape validation, and PSD trace-one settlement checking.
    """

    def __init__(
        self,
        n_contracts: int,
        b_min: float = 50.0,
        alpha: float = 0.05,
        use_krylov: bool | None = None,
        num_probe_vectors: int = 32,
        lanczos_steps: int = 24,
        seed: int = 42,
    ):
        if n_contracts < 1:
            raise ValueError("n_contracts must be >= 1.")
        if b_min <= 0.0 or alpha < 0.0:
            raise ValueError("Require b_min > 0 and alpha >= 0.")
        if num_probe_vectors < 1 or lanczos_steps < 1:
            raise ValueError("num_probe_vectors and lanczos_steps must be >= 1.")

        self.n = int(n_contracts)
        self.dim = 2 ** self.n
        self.b0 = float(b_min)
        self.b = float(b_min)
        self.alpha = float(alpha)

        self.use_krylov = (self.n > 8) if use_krylov is None else bool(use_krylov)
        self.K = int(num_probe_vectors)
        self.m = int(lanczos_steps)
        self.rng = np.random.default_rng(seed)

        # Complex Rademacher-phase probes (random {+1,-1,+i,-i}) for variance reduction
        phases = self.rng.choice([1.0, -1.0, 1.0j, -1.0j], size=(self.dim, self.K))
        self._probes = phases.astype(complex)

        self.Q = sp.csr_matrix((self.dim, self.dim), dtype=complex)
        self.cash_collected = 0.0

    def liquidity_depth(self, Q_op: sp.spmatrix | None = None) -> float:
        target = self.Q if Q_op is None else _validate_sparse_hermitian_operator(Q_op, self.dim, "Q_op")
        tr_q = float(np.real(target.diagonal().sum()))
        b_val = self.b0 + self.alpha * tr_q
        if b_val <= 1e-12:
            raise ValueError(f"Sparse inventory left domain b(Q) > 0 (b={b_val}).")
        return float(b_val)

    def _estimate_spectral_max(self, a_sparse: sp.csr_matrix) -> float:
        """Fast Lanczos upper-bound shift so exp(A - s I) never overflows."""
        if a_sparse.nnz == 0:
            return 0.0
        v = self._probes[:, 0].copy()
        v /= np.linalg.norm(v)
        basis = [v]
        alphas, betas = [], []
        m_max = min(self.m, self.dim)
        for j in range(m_max):
            w = a_sparse @ basis[j]
            if j > 0:
                w = w - betas[-1] * basis[j - 1]
            alpha = float(np.real(np.vdot(basis[j], w)))
            w = w - alpha * basis[j]
            for q_vec in basis:
                w = w - np.vdot(q_vec, w) * q_vec
            alphas.append(alpha)
            beta = float(np.linalg.norm(w))
            if beta < 1e-12 or j == m_max - 1:
                break
            betas.append(beta)
            basis.append(w / beta)
        t_mat = np.diag(alphas)
        if betas:
            t_mat += np.diag(betas, k=1) + np.diag(betas, k=-1)
        return float(np.max(np.linalg.eigvalsh(t_mat)))

    def _slq_log_trace_exp(self, a_sparse: sp.csr_matrix, probes: np.ndarray | None = None) -> float:
        """Evaluates ln Tr(exp(A)) via reorthogonalized Stochastic Lanczos Quadrature."""
        p_mat = self._probes if probes is None else probes
        log_estimates = []
        m_max = min(self.m, self.dim)

        for k in range(p_mat.shape[1]):
            v = p_mat[:, k].copy()
            v /= np.linalg.norm(v)
            basis = [v]
            alphas: list[float] = []
            betas: list[float] = []

            for j in range(m_max):
                w = a_sparse @ basis[j]
                if j > 0:
                    w = w - betas[-1] * basis[j - 1]
                alpha = float(np.real(np.vdot(basis[j], w)))
                w = w - alpha * basis[j]
                for q_vec in basis:
                    w = w - np.vdot(q_vec, w) * q_vec
                alphas.append(alpha)
                beta = float(np.linalg.norm(w))
                if beta < 1e-12 or j == m_max - 1:
                    break
                betas.append(beta)
                basis.append(w / beta)

            t_mat = np.diag(alphas)
            if betas:
                t_mat += np.diag(betas, k=1) + np.diag(betas, k=-1)
            eigvals, eigvecs = np.linalg.eigh(t_mat)
            weights = eigvecs[0, :] ** 2
            max_ev = float(np.max(eigvals))
            quad = max_ev + np.log(max(1e-300, float(np.sum(weights * np.exp(eigvals - max_ev)))))
            log_estimates.append(quad)

        arr = np.asarray(log_estimates, dtype=float)
        m_arr = float(np.max(arr))
        return float(np.log(self.dim) + m_arr + np.log(np.mean(np.exp(arr - m_arr))))

    def cost(self, Q_op: sp.spmatrix | None = None) -> float:
        target = self.Q if Q_op is None else _validate_sparse_hermitian_operator(Q_op, self.dim, "Q_op")
        b_val = self.liquidity_depth(target)
        if self.use_krylov:
            return float(b_val * self._slq_log_trace_exp(target / b_val))
        ev = np.linalg.eigvalsh(hermitize(target.toarray()) / b_val)
        m = float(np.max(ev))
        return float(b_val * (m + np.log(np.sum(np.exp(ev - m)))))

    def dense_market_state(self) -> np.ndarray:
        if self.dim > 1024:
            raise MemoryError("Refusing dense_market_state for dim > 1024.")
        b_val = self.liquidity_depth(self.Q)
        ev, v = np.linalg.eigh(hermitize(self.Q.toarray()) / b_val)
        exp_ev = np.exp(ev - np.max(ev))
        probs = exp_ev / np.sum(exp_ev)
        return hermitize((v * probs) @ v.conj().T)

    def instantaneous_expectation(self, observable: sp.spmatrix) -> float:
        """
        Evaluates Tr(rho(Q) observable) via spectrally shifted symmetric half-exponential
        y = exp(0.5 * (Q/b - sI)) v, guaranteeing output within [lambda_min(O), lambda_max(O)]
        and preventing overflow/underflow at extreme Q/b.
        """
        obs = _validate_sparse_hermitian_operator(observable, self.dim, "observable")
        if self.use_krylov:
            b_val = self.liquidity_depth(self.Q)
            a_mat = self.Q / b_val
            s_shift = self._estimate_spectral_max(a_mat)
            a_shifted = a_mat - s_shift * sp.eye(self.dim, format="csr", dtype=complex)
            y = expm_multiply(0.5 * a_shifted, self._probes)
            z_est = float(np.real(np.sum(y.conj() * y)))
            obs_y = obs @ y
            num_est = float(np.real(np.sum(y.conj() * obs_y)))
            return float(num_est / max(z_est, 1e-300))
        rho = self.dense_market_state()
        return float(np.real(np.trace(rho @ obs.toarray())))

    def normalized_entropy(self) -> float:
        """S_vN(rho) / ln(d) via S_vN = ln Z - (1/b) Tr(rho Q)."""
        b_val = self.liquidity_depth(self.Q)
        ln_z = self.cost() / b_val
        exp_q = self.instantaneous_expectation(self.Q)
        s_vn = max(0.0, ln_z - (exp_q / b_val))
        return float(np.clip(s_vn / np.log(self.dim), 0.0, 1.0))

    def directional_price(self, delta_Q: sp.spmatrix) -> float:
        """Exact QLS-LMSR directional derivative: Tr(rho(Q) dQ) + alpha S_vN(rho(Q)) Tr(dQ)."""
        dq = _validate_sparse_hermitian_operator(delta_Q, self.dim, "delta_Q")
        gibbs_val = self.instantaneous_expectation(dq)
        if self.alpha == 0.0:
            return gibbs_val
        s_vn = self.normalized_entropy() * math.log(self.dim)
        tr_dq = float(np.real(dq.diagonal().sum()))
        return float(gibbs_val + self.alpha * s_vn * tr_dq)

    def execute_trade(self, delta_Q: sp.spmatrix) -> dict[str, float]:
        dq = _validate_sparse_hermitian_operator(delta_Q, self.dim, "delta_Q")
        inst_val = self.directional_price(dq)
        exec_cost = self.cost(self.Q + dq) - self.cost(self.Q)
        self.Q = (self.Q + dq).tocsr()
        self.b = self.liquidity_depth(self.Q)
        self.cash_collected += exec_cost
        return {
            "inst_value": inst_val,
            "exec_cost": exec_cost,
            "slippage": exec_cost - inst_val,
            "adapted_b": self.b,
            "b0_ln_d_bound": float(self.b0 * math.log(self.dim)),
        }

    def settlement_loss(self, tau: np.ndarray) -> dict[str, float]:
        """Enforces PSD trace-one qualification on tau and checks loss against b0 * ln(d)."""
        tau_valid = _validate_settlement_state(tau, self.dim, tol=1e-8)
        q_coo = self.Q.tocoo()
        q_tau = float(np.real(np.sum(q_coo.data * tau_valid[q_coo.col, q_coo.row]))) if q_coo.nnz else 0.0
        loss = q_tau - self.cash_collected
        bound = float(self.b0 * math.log(self.dim))
        return {
            "realized_dealer_loss": loss,
            "theoretical_bound_b0_ln_d": bound,
            "within_bound": bool(loss <= bound + 1e-8),
        }


# =============================================================================
# 6. QEC [[7,1,3]] 4.8.8 COLOR CODE PROTECTION & QUANTUM KELLY SIZING
# =============================================================================

class ColorCode713:
    """
    Distance-3 triangular 4.8.8 self-dual CSS color code [[7,1,3]].
    Computes exact logical bit-flip suppression p_log(p) under noise rate p.
    """

    H = np.array(
        [
            [0, 1, 1, 1, 1, 0, 0],
            [1, 1, 0, 1, 0, 1, 0],
            [0, 0, 0, 1, 1, 1, 1],
        ],
        dtype=int,
    )
    LOGICAL = np.array([1, 1, 1, 0, 0, 0, 0], dtype=int)

    def __init__(self) -> None:
        self.syndrome_table: dict[tuple[int, int, int], np.ndarray] = {
            (0, 0, 0): np.zeros(7, dtype=int)
        }
        for q in range(7):
            err = np.zeros(7, dtype=int)
            err[q] = 1
            syn = tuple(((self.H @ err) % 2).tolist())
            self.syndrome_table[syn] = err

    def verify_css_invariants(self) -> bool:
        hh = (self.H @ self.H.T) % 2
        hl = (self.H @ self.LOGICAL) % 2
        return bool(
            np.all(hh == 0)
            and np.all(hl == 0)
            and (int(np.sum(self.LOGICAL)) % 2 == 1)
            and len(self.syndrome_table) == 8
        )

    def decode(self, error_vec: np.ndarray) -> tuple[np.ndarray, bool]:
        syn = tuple(((self.H @ error_vec) % 2).tolist())
        corr = self.syndrome_table[syn]
        residual = (error_vec ^ corr) % 2
        logical_flip = bool(int(np.dot(residual, self.LOGICAL) % 2) == 1)
        return residual, logical_flip

    @staticmethod
    def analytic_logical_error_rate(p: float) -> float:
        code = ColorCode713()
        total = 0.0
        for mask in range(128):
            vec = np.array([(mask >> i) & 1 for i in range(7)], dtype=int)
            wt = int(np.sum(vec))
            _, flip = code.decode(vec)
            if flip:
                total += (p ** wt) * ((1.0 - p) ** (7 - wt))
        return float(total)

    def simulate_logical_error_rate(self, p: float, trials: int = 2000, seed: int = 108) -> float:
        rng = np.random.default_rng(seed)
        errors = (rng.random((trials, 7)) < p).astype(int)
        flips = 0
        for row in errors:
            _, flip = self.decode(row)
            flips += int(flip)
        return float(flips / trials)


def quantum_kelly_fraction(
    p_model: float,
    p_mkt: float,
    rho: np.ndarray,
    kelly_mult: float = 0.20,
    cap_frac: float = 0.08,
    qec_p_logical: float = 0.0,
) -> float:
    """Coherence- and QEC-adjusted fractional Kelly position sizing."""
    edge = p_model - p_mkt
    if edge <= 0.0 or p_mkt >= 0.99:
        return 0.0
    raw_kelly = edge / max(1.0 - p_mkt, 1e-6)
    coh = coherence_frobenius_ratio(rho)
    qec_factor = max(0.0, 1.0 - 2.0 * qec_p_logical)
    f = kelly_mult * raw_kelly * max(0.0, 1.0 - coh) * qec_factor
    return float(np.clip(f, 0.0, cap_frac))


# =============================================================================
# 7. CAUSAL, SLIPPAGE-AWARE RECURSIVE SWARM DESK
# =============================================================================

@dataclass
class MarketFeatures:
    zA: float
    zB: float
    xA: float
    xB: float
    yA: float
    yB: float
    cZZ: float
    cXX: float
    cYY: float
    chiral: float


class ScoutAgent:
    """
    Calibrated forecaster archetype mapping microstructure features into a 4x4 density matrix.
    All archetypes anchor marginal probabilities at market mid-polarity (no artificial <1
    mean-reversion shrinkage bias) and apply bounded signal innovations.
    """

    def __init__(
        self,
        name: str,
        kind: str,
        rng: np.random.Generator,
        povm: np.ndarray | Sequence[np.ndarray] | None = None,
    ):
        self.name = name
        self.kind = kind
        self.rng = rng
        self.weight = 1.0
        self.dilute = 0.02
        if isinstance(povm, np.ndarray) and povm.ndim == 3:
            self._povm_stack = povm
        elif povm is not None:
            self._povm_stack = np.asarray(povm, dtype=complex)
        else:
            self._povm_stack = np.asarray(build_ic_pauli_povm_nq(2), dtype=complex)
        self._povm = self._povm_stack

    def propose(self, f: MarketFeatures, swarm_hint: np.ndarray | None = None) -> np.ndarray:
        k = self.kind
        zA, zB = f.zA, f.zB

        if k == "mid_anchor":
            # Exact separable product state calibrated cleanly to current market midpoints
            rho_a = density_from_bloch_1q(0.0, 0.0, zA, dilute=0.0)
            rho_b = density_from_bloch_1q(0.0, 0.0, zB, dilute=0.0)
            return np.kron(rho_a, rho_b)
        elif k == "momentum_lead":
            # Momentum continuation & cross-market lead on lagging contract B
            zA_p = float(np.clip(zA + 0.05 * f.yA, -0.96, 0.96))
            zB_p = float(np.clip(zB + 0.12 * f.yA + 0.05 * f.yB, -0.96, 0.96))
            cap_a = math.sqrt(max(0.0, 0.96 - zA_p * zA_p))
            cap_b = math.sqrt(max(0.0, 0.96 - zB_p * zB_p))
            ry_a = float(np.clip(0.35 * f.yA, -cap_a, cap_a))
            ry_b = float(np.clip(0.35 * f.yB, -cap_b, cap_b))
            rho_a = density_from_bloch_1q(0.0, ry_a, zA_p, dilute=self.dilute)
            rho_b = density_from_bloch_1q(0.0, ry_b, zB_p, dilute=self.dilute)
            return np.kron(rho_a, rho_b)
        elif k == "flow_luders":
            # Sequential Luders update with non-commuting order-flow effect
            cap_a = math.sqrt(max(0.0, 0.96 - zA * zA))
            cap_b = math.sqrt(max(0.0, 0.96 - zB * zB))
            rx_a = float(np.clip(0.35 * f.xA, -cap_a, cap_a))
            rx_b = float(np.clip(0.35 * f.xB, -cap_b, cap_b))
            base_rho = np.kron(
                density_from_bloch_1q(rx_a, 0.0, zA, dilute=0.02),
                density_from_bloch_1q(rx_b, 0.0, zB, dilute=0.02),
            )
            eff_a = 0.5 * (np.eye(4, dtype=complex) + 0.12 * f.xA * PAULI_2Q["XI"])
            eff_b = 0.5 * (np.eye(4, dtype=complex) + 0.12 * f.xB * PAULI_2Q["IX"])
            _, rho_a = luders_update(base_rho, eff_a)
            _, rho_ab = luders_update(rho_a, eff_b)
            return rho_ab
        elif k == "chiral_tomo":
            # Runs diluted R-rho-R MLE tomography incorporating chiral order-flow lead
            zA_p = float(np.clip(zA + 0.06 * f.xA, -0.96, 0.96))
            zB_p = float(np.clip(zB + 0.08 * f.xA + 0.05 * f.chiral, -0.96, 0.96))
            cap_a = math.sqrt(max(0.0, 0.94 - zA_p * zA_p))
            cap_b = math.sqrt(max(0.0, 0.94 - zB_p * zB_p))
            rx_a = float(np.clip(0.35 * f.xA, -cap_a, cap_a))
            rx_b = float(np.clip(0.35 * f.xB, -cap_b, cap_b))
            rho_sep = np.kron(
                density_from_bloch_1q(rx_a, 0.0, zA_p, dilute=0.01),
                density_from_bloch_1q(rx_b, 0.0, zB_p, dilute=0.01),
            )
            min_eig = float(np.min(np.linalg.eigvalsh(rho_sep)))
            c_chiral = float(np.clip(0.35 * f.chiral, -0.9 * min_eig, 0.9 * min_eig))
            c_xx = float(np.clip(0.25 * f.cXX, -min_eig, min_eig))
            rho_raw = project_psd(
                rho_sep
                + 0.25 * c_chiral * (PAULI_2Q["XY"] - PAULI_2Q["YX"])
                + 0.25 * c_xx * PAULI_2Q["XX"],
                min_eig=1e-12,
            )
            freqs = np.maximum(1e-6, np.real(np.einsum("mij,ji->m", self._povm_stack, rho_raw)))
            freqs /= np.sum(freqs)
            rho_mle, _ = diluted_r_rho_r_tomography(freqs, self._povm_stack, dim=4, max_iter=30, depol_lambda=0.01)
            return rho_mle
        elif k == "adversary":
            # Red-team counter-hypothesis flipping coherence sign and probing overconfidence
            zA_a, zB_a = zA, zB
            if swarm_hint is not None:
                p_a = float(np.real(partial_trace_B(swarm_hint)[0, 0]))
                p_b = float(np.real(partial_trace_A(swarm_hint)[0, 0]))
                zA_a = float(np.clip(0.85 * (2.0 * p_a - 1.0), -0.96, 0.96))
                zB_a = float(np.clip(0.85 * (2.0 * p_b - 1.0), -0.96, 0.96))
            return density_from_bloch_2q(
                {"ZI": zA_a, "IZ": zB_a, "ZZ": zA_a * zB_a, "XX": -0.35 * f.cXX, "YY": -0.35 * f.cYY},
                dilute=self.dilute,
            )
        else:
            raise ValueError(f"Unknown scout kind: {k}")


@dataclass
class FeeSchedule:
    taker_bps: float = 60.0
    profit_fee: float = 0.07


@dataclass
class SwarmConfig:
    window: int = 30
    kelly: float = 0.20
    hurdle: float = 0.025
    cap_frac: float = 0.08
    eta: float = 0.25  # Exact 1/4 exp-concavity constant for 4 ln K constant regret
    bss_gate: float = 0.0
    bss_min_obs: int = 15
    b_min: float = 120.0
    b_max: float = 360.0
    b_gamma: float = 2.0
    strikes_to_halt: int = 3
    halt_days: int = 10
    qec_noise_p: float = 0.02


MARGINAL_PROJECTORS: dict[str, tuple[np.ndarray, tuple[int, int]]] = {
    "A_yes": (np.diag([1.0, 1.0, 0.0, 0.0]).astype(complex), (0, 1)),
    "A_no": (np.diag([0.0, 0.0, 1.0, 1.0]).astype(complex), (2, 3)),
    "B_yes": (np.diag([1.0, 0.0, 1.0, 0.0]).astype(complex), (0, 2)),
    "B_no": (np.diag([0.0, 1.0, 0.0, 1.0]).astype(complex), (1, 3)),
}


class SwarmDesk:
    """
    Causal Seven-Layer Recursive Swarm Desk:
      L0 Sentinel -> L1 Scouts -> L2 Tomographer (Barycenter) -> L3 Adversary Check
      -> L4 Arbiter (Strictly Past Rolling BSS Gate) -> L5 Risk & Finite-b AMM Sizing
      -> L6 Execution & Strike Monitor -> L7 Scribe (Separated BS_diag / QBS_HS / QBS_POVM & Reweight)
    """

    DEFAULT_ROSTER = ["mid_anchor", "momentum_lead", "flow_luders", "chiral_tomo"]

    def __init__(
        self,
        bankroll: float = 10_000.0,
        cfg: SwarmConfig | None = None,
        fees: FeeSchedule | None = None,
        seed: int = 7,
    ):
        self.bankroll = float(bankroll)
        self.cfg = cfg or SwarmConfig()
        self.fees = fees or FeeSchedule()
        self.rng = np.random.default_rng(seed)
        self.povm = build_ic_pauli_povm_nq(2)
        self._povm_stack = np.asarray(self.povm, dtype=complex)
        self.scouts = [ScoutAgent(f"{k}_{i}", k, self.rng, povm=self._povm_stack) for i, k in enumerate(self.DEFAULT_ROSTER)]
        for s in self.scouts:
            s.weight = 1.0 / len(self.scouts)
        self.adversary = ScoutAgent("adversary_redteam", "adversary", self.rng, povm=self._povm_stack)
        self.amm = QuantumAMM(dim=4, liquidity_b=200.0)
        self.qec = ColorCode713()
        self.p_log = self.qec.analytic_logical_error_rate(self.cfg.qec_noise_p)

        # Separated loss logs: diagonal classical BS vs HS state-target QBS vs IC-POVM QBS
        self.bs_diag_swarm: list[float] = []
        self.bs_diag_mkt: list[float] = []
        self.qbs_hs_swarm: list[float] = []
        self.qbs_hs_mkt: list[float] = []
        self.qbs_povm_swarm: list[float] = []
        self.qbs_povm_mkt: list[float] = []
        self.qbs_scouts_hs: dict[str, list[float]] = {s.name: [] for s in self.scouts}
        self.bs_scouts_diag: dict[str, list[float]] = {s.name: [] for s in self.scouts}

        self.equity: list[float] = [self.bankroll]
        self.halt_until = -1
        self.strikes = 0
        self.log: list[dict] = []

    def rolling_diag_bss(self) -> float | None:
        """Strictly causal rolling diagonal BSS computed from ticks < t only."""
        if len(self.bs_diag_swarm) < self.cfg.bss_min_obs:
            return None
        m_s = float(np.mean(self.bs_diag_swarm[-60:]))
        m_m = float(np.mean(self.bs_diag_mkt[-60:]))
        return quantum_brier_skill_score(m_s, m_m)

    def _seed_amm_from_joint(self, mkt_probs: np.ndarray) -> None:
        p = np.clip(mkt_probs, 1e-4, 1.0)
        p /= np.sum(p)
        self.amm.Q0 = self.amm.b * np.diag(np.log(p)).astype(complex)
        self.amm.Q = self.amm.Q0.copy()
        self.amm.cash_collected = 0.0

    def step(
        self,
        t: int,
        f: MarketFeatures,
        mkt_probs: np.ndarray,
        outcome: int,
        tau_true: np.ndarray | None = None,
    ) -> dict:
        cfg, fees = self.cfg, self.fees

        # ------------------------------------------------------------------
        # PHASE A (STRICTLY PRE-OUTCOME): L1 Scouts, L2 Barycenter, L3 Adversary
        # ------------------------------------------------------------------
        weights = np.array([s.weight for s in self.scouts], dtype=float)
        weights /= np.sum(weights)
        proposals = [s.propose(f, None) for s in self.scouts]
        rho_swarm = project_psd(sum(wi * ri for wi, ri in zip(weights, proposals)))
        rho_adv = self.adversary.propose(f, swarm_hint=rho_swarm)
        adv_divergence = qbs_hs(rho_swarm, rho_adv)

        # Seed AMM to current order book and adapt liquidity depth cleanly via QuantumAMM
        s_norm = float(np.clip(von_neumann_entropy(rho_swarm) / np.log(4.0), 0.0, 1.0))
        b_tick = cfg.b_min + (cfg.b_max - cfg.b_min) * ((1.0 - s_norm) ** cfg.b_gamma)
        self.amm = QuantumAMM(dim=4, liquidity_b=b_tick)
        self._seed_amm_from_joint(mkt_probs)
        rho_amm = self.amm.market_state()

        # L4 Arbiter: evaluated STRICTLY BEFORE seeing tick t's outcome!
        bss_past = self.rolling_diag_bss()
        rec: dict = {
            "t": t,
            "equity": self.bankroll,
            "traded": False,
            "pnl": 0.0,
            "bss_past": bss_past,
            "adv_div": adv_divergence,
            "coh": coherence_frobenius_ratio(rho_swarm),
            "b": self.amm.b,
            "strikes": self.strikes,
        }

        gated = (bss_past is not None) and (bss_past > cfg.bss_gate)
        halted = t < self.halt_until

        if gated and not halted and self.bankroll > 1e-6:
            rho_a = partial_trace_B(rho_swarm)
            rho_b = partial_trace_A(rho_swarm)
            p_a_mod = float(np.real(rho_a[0, 0]))
            p_b_mod = float(np.real(rho_b[0, 0]))
            p_a_mkt = float(mkt_probs[0] + mkt_probs[1])
            p_b_mkt = float(mkt_probs[0] + mkt_probs[2])

            candidates = [
                (p_a_mod - p_a_mkt, "A_yes", p_a_mod, p_a_mkt),
                (p_a_mkt - p_a_mod, "A_no", 1.0 - p_a_mod, 1.0 - p_a_mkt),
                (p_b_mod - p_b_mkt, "B_yes", p_b_mod, p_b_mkt),
                (p_b_mkt - p_b_mod, "B_no", 1.0 - p_b_mod, 1.0 - p_b_mkt),
            ]
            edge, side, p_mod, p_mk = max(candidates, key=lambda x: x[0])

            # Net-of-fee break-even fill cap:
            # E[net] = p_mod*(1-pf)*(s - w) - (1-p_mod)*w - tf*w > 0
            # => w/s < p_mod*(1-pf) / (1 - p_mod*pf + tf)
            tf = fees.taker_bps / 1e4
            pf = fees.profit_fee
            breakeven_fill = (p_mod * (1.0 - pf)) / max(1.0 - p_mod * pf + tf, 1e-9)
            target_marginal_cap = min(p_mod - 0.5 * cfg.hurdle, breakeven_fill - 0.5 * cfg.hurdle)

            if edge > cfg.hurdle and p_mk < target_marginal_cap and p_mk < 0.985:
                f_kelly = quantum_kelly_fraction(
                    p_model=p_mod,
                    p_mkt=p_mk,
                    rho=rho_swarm,
                    kelly_mult=cfg.kelly,
                    cap_frac=cfg.cap_frac,
                    qec_p_logical=self.p_log,
                )
                wager_cap = min(self.bankroll * f_kelly, self.bankroll * cfg.cap_frac, self.bankroll)
                proj, win_outcomes = MARGINAL_PROJECTORS[side]
                shares, est_cost = self.amm.solve_shares_for_budget(proj, wager_cap, target_marginal_cap)

                if shares > 1e-6 and 0.0 < est_cost <= self.bankroll:
                    avg_fill = est_cost / shares
                    exp_net = p_mod * (1.0 - pf) * (shares - est_cost) - (1.0 - p_mod) * est_cost - tf * est_cost
                    if exp_net > 0.0 and avg_fill < breakeven_fill:
                        receipt = self.amm.execute_trade(shares * proj)
                        wager = float(receipt["execution_cost"])
                        fee = wager * tf
                        won = outcome in win_outcomes
                        gross = (shares - wager) if won else (-wager)
                        if won and gross > 0.0:
                            gross -= gross * pf
                        net_pnl = gross - fee
                        self.bankroll = max(0.0, self.bankroll + net_pnl)
                        rec.update(
                            traded=True,
                            pnl=net_pnl,
                            side=side,
                            edge=edge,
                            shares=shares,
                            wager=wager,
                            avg_fill=wager / shares,
                            comm=float(receipt["commutator_norm"]),
                        )

        # ------------------------------------------------------------------
        # PHASE B (POST-DECISION OUTCOME REVEAL): L7 Scribe & Reweighting
        # ------------------------------------------------------------------
        p_diag_swarm = np.clip(np.real(np.diag(rho_swarm)), 1e-12, 1.0)
        p_diag_swarm /= np.sum(p_diag_swarm)
        p_diag_mkt = np.clip(np.real(np.diag(rho_amm)), 1e-12, 1.0)
        p_diag_mkt /= np.sum(p_diag_mkt)

        bs_d_s = bs_classical_outcome(p_diag_swarm, outcome)
        bs_d_m = bs_classical_outcome(p_diag_mkt, outcome)
        self.bs_diag_swarm.append(bs_d_s)
        self.bs_diag_mkt.append(bs_d_m)

        qs_hs = qbs_hs_outcome(rho_swarm, outcome)
        qm_hs = qbs_hs_outcome(rho_amm, outcome)
        self.qbs_hs_swarm.append(qs_hs)
        self.qbs_hs_mkt.append(qm_hs)

        if tau_true is not None:
            self.qbs_povm_swarm.append(qbs_povm_expected(rho_swarm, tau_true, self._povm_stack))
            self.qbs_povm_mkt.append(qbs_povm_expected(rho_amm, tau_true, self._povm_stack))

        for s, prop in zip(self.scouts, proposals):
            p_diag_prop = np.clip(np.real(np.diag(prop)), 1e-12, 1.0)
            p_diag_prop /= np.sum(p_diag_prop)
            loss_diag = bs_classical_outcome(p_diag_prop, outcome)
            loss_hs = qbs_hs_outcome(prop, outcome)
            self.bs_scouts_diag[s.name].append(loss_diag)
            self.qbs_scouts_hs[s.name].append(loss_hs)
            # Reweight strictly using the proper binary outcome score (BS_diag) when settling binary outcomes
            s.weight *= math.exp(-cfg.eta * loss_diag)
        tw = sum(s.weight for s in self.scouts)
        for s in self.scouts:
            s.weight /= max(tw, 1e-15)

        if rec["traded"] and rec["pnl"] < 0.0:
            self.strikes += 1
            if self.strikes >= cfg.strikes_to_halt:
                self.halt_until = t + cfg.halt_days
                self.strikes = 0
        elif rec["traded"]:
            self.strikes = 0

        self.equity.append(self.bankroll)
        self.log.append(rec)
        return rec

    def report(self) -> dict:
        eq = np.asarray(self.equity, dtype=float)
        denom = np.maximum(eq[:-1], 1e-12)
        ret = np.diff(eq) / denom
        traded = [r for r in self.log if r["traded"]]
        pnl = np.array([r["pnl"] for r in traded]) if traded else np.array([0.0])
        active_ret = np.array([r["pnl"] / max(r["equity"], 1e-12) for r in traded]) if traded else np.array([0.0])

        n = len(ret)
        mu = float(np.mean(ret)) if n > 0 else 0.0
        sd = float(np.std(ret, ddof=1)) if n > 1 else 0.0
        tstat_daily = mu / (sd / math.sqrt(n)) if sd > 1e-12 and n > 2 else 0.0

        nt = len(traded)
        mu_t = float(np.mean(active_ret)) if nt > 0 else 0.0
        sd_t = float(np.std(active_ret, ddof=1)) if nt > 1 else 0.0
        tstat_trade = mu_t / (sd_t / math.sqrt(nt)) if sd_t > 1e-12 and nt > 2 else 0.0

        peak = np.maximum.accumulate(eq)
        dd = float(np.min((eq - peak) / np.maximum(peak, 1e-12)))

        cum_swarm_diag = float(np.sum(self.bs_diag_swarm))
        best_scout_diag = min(float(np.sum(v)) for v in self.bs_scouts_diag.values()) if self.bs_scouts_diag else 0.0
        dm_diag = diebold_mariano_test(self.bs_diag_swarm, self.bs_diag_mkt)

        out = {
            "days": n,
            "trades": nt,
            "final_equity": float(eq[-1]),
            "total_return_pct": float((eq[-1] / eq[0] - 1.0) * 100.0),
            "mean_daily_bps": float(mu * 1e4),
            "daily_sharpe": float(mu / sd) if sd > 1e-12 else 0.0,
            "daily_t_stat": float(tstat_daily),
            "trade_sharpe": float(mu_t / sd_t) if sd_t > 1e-12 else 0.0,
            "trade_t_stat": float(tstat_trade),
            "max_drawdown_pct": float(dd * 100.0),
            "hit_rate": float(np.mean(pnl > 0.0)) if traded else 0.0,
            "mean_edge_bps": float(np.mean([r["edge"] for r in traded]) * 1e4) if traded else 0.0,
            "bss_diag_overall": quantum_brier_skill_score(
                float(np.mean(self.bs_diag_swarm)) if self.bs_diag_swarm else 0.0,
                float(np.mean(self.bs_diag_mkt)) if self.bs_diag_mkt else 0.0,
            ),
            "qbss_hs_overall": quantum_brier_skill_score(
                float(np.mean(self.qbs_hs_swarm)) if self.qbs_hs_swarm else 0.0,
                float(np.mean(self.qbs_hs_mkt)) if self.qbs_hs_mkt else 0.0,
            ),
            "dm_diag_stat": dm_diag["dm_stat"],
            "dm_diag_p_value": dm_diag["p_value"],
            "swarm_cumulative_bs_diag": cum_swarm_diag,
            "best_scout_cumulative_bs_diag": best_scout_diag,
            "swarm_regret_vs_best_scout": cum_swarm_diag - best_scout_diag,
            "theoretical_regret_bound_4lnK": float(4.0 * math.log(len(self.scouts))),
            "final_weights": {s.name: round(s.weight, 4) for s in self.scouts},
        }
        if self.qbs_povm_swarm:
            out["qbss_ic_povm_overall"] = quantum_brier_skill_score(
                float(np.mean(self.qbs_povm_swarm)),
                float(np.mean(self.qbs_povm_mkt)),
            )
            dm_povm = diebold_mariano_test(self.qbs_povm_swarm, self.qbs_povm_mkt)
            out["dm_povm_p_value"] = dm_povm["p_value"]
        return out


def load_coupled_ticks(n: int = 400, seed: int = 108) -> dict[str, np.ndarray]:
    """
    Strictly causal synthetic coupled prediction-market generator (zero wrap-around leakage).
    Contract B lags the latent state of Contract A by 1 tick; OBI leads price drift.
    """
    rng = np.random.default_rng(seed)
    lat = np.zeros(n)
    for i in range(1, n):
        lat[i] = 0.90 * lat[i - 1] + rng.normal(0.0, 0.14)
    lat_lag = np.concatenate(([0.0], lat[:-1]))
    mid_a = np.clip(0.50 + 0.30 * np.tanh(lat), 0.05, 0.95)
    mid_b = np.clip(0.50 + 0.30 * np.tanh(lat_lag), 0.05, 0.95)
    obi_a = np.clip(2.2 * (lat - 0.5 * lat_lag) + rng.normal(0.0, 0.25, n), -0.95, 0.95)
    obi_b = np.clip(2.2 * lat_lag + rng.normal(0.0, 0.25, n), -0.95, 0.95)
    return {"midA": mid_a, "midB": mid_b, "obiA": obi_a, "obiB": obi_b}


def load_csv_ticks(csv_path: str) -> dict[str, np.ndarray]:
    """
    Loads real prediction-market CSV columns (`midA`, `midB`, `obiA`, `obiB` or
    `mid_A`, `mid_B`, `bid_vol_A`, `ask_vol_A`, `bid_vol_B`, `ask_vol_B`, optional `outcome`).
    """
    rows: list[dict[str, float]] = []
    with open(csv_path, "r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            ma = float(row.get("midA", row.get("mid_A", 0.5)))
            mb = float(row.get("midB", row.get("mid_B", 0.5)))
            if "obiA" in row:
                oa = float(row["obiA"])
            else:
                bva, ava = float(row["bid_vol_A"]), float(row["ask_vol_A"])
                oa = (bva - ava) / max(bva + ava, 1e-9)
            if "obiB" in row:
                ob = float(row["obiB"])
            else:
                bvb, avb = float(row["bid_vol_B"]), float(row["ask_vol_B"])
                ob = (bvb - avb) / max(bvb + avb, 1e-9)
            rec = {"midA": ma, "midB": mb, "obiA": oa, "obiB": ob}
            if "outcome" in row:
                rec["outcome"] = int(row["outcome"])
            rows.append(rec)
    out = {k: np.array([r[k] for r in rows], dtype=float) for k in ("midA", "midB", "obiA", "obiB")}
    if rows and "outcome" in rows[0]:
        out["outcome"] = np.array([r["outcome"] for r in rows], dtype=int)
    return out


def features_at(d: dict[str, np.ndarray], i: int, w: int) -> MarketFeatures:
    """Strictly causal feature extraction using [max(0, i-w) : i+1] (no future ticks > i)."""
    if i < 1 or i >= len(d["midA"]):
        raise ValueError(f"Index i={i} must satisfy 1 <= i < {len(d['midA'])}.")
    sl = slice(max(0, i - w), i + 1)
    win_a = d["midA"][sl]
    win_b = d["midB"][sl]
    obi_a_win = d["obiA"][sl]
    obi_b_win = d["obiB"][sl]
    da = np.diff(win_a, prepend=win_a[0])
    db = np.diff(win_b, prepend=win_b[0])

    def corr(a: np.ndarray, b: np.ndarray) -> float:
        if len(a) < 2 or np.std(a) <= 1e-9 or np.std(b) <= 1e-9:
            return 0.0
        val = float(np.corrcoef(a, b)[0, 1])
        return 0.0 if np.isnan(val) else float(np.clip(val, -1.0, 1.0))

    c_ab = corr(obi_a_win[:-1], db[1:]) if len(db) > 2 else 0.0
    c_ba = corr(obi_b_win[:-1], da[1:]) if len(da) > 2 else 0.0

    return MarketFeatures(
        zA=float(2.0 * d["midA"][i] - 1.0),
        zB=float(2.0 * d["midB"][i] - 1.0),
        xA=float(d["obiA"][i]),
        xB=float(d["obiB"][i]),
        yA=float(np.tanh(da[-1] / (float(da.std()) + 1e-6))),
        yB=float(np.tanh(db[-1] / (float(db.std()) + 1e-6))),
        cZZ=corr(win_a, win_b),
        cXX=corr(obi_a_win, obi_b_win),
        cYY=corr(da, db),
        chiral=float(np.clip(0.5 * (c_ab - c_ba), -1.0, 1.0)),
    )


def run_swarm_backtest(n: int = 300, bankroll: float = 10_000.0, seed: int = 108) -> dict:
    """Efficient-market null benchmark where market quotes already equal the true distribution."""
    ticks = load_coupled_ticks(n, seed=seed)
    desk = SwarmDesk(bankroll=bankroll, seed=seed)
    rng = np.random.default_rng(seed + 1)
    for t in range(desk.cfg.window, n - 1):
        f = features_at(ticks, t, desk.cfg.window)
        pa, pb = ticks["midA"][t], ticks["midB"][t]
        mkt = np.clip(np.array([pa * pb, pa * (1.0 - pb), (1.0 - pa) * pb, (1.0 - pa) * (1.0 - pb)]), 1e-4, 1.0)
        mkt /= np.sum(mkt)
        outcome = int(rng.choice(4, p=mkt))
        desk.step(t, f, mkt, outcome)
    return desk.report()


if __name__ == "__main__":
    import json

    rho_canon = np.array([[0.8, 0.15 + 0.05j], [0.15 - 0.05j, 0.2]], dtype=complex)
    pi_m_plus = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex)
    pi_l_plus = 0.5 * (I2 + SX)
    ml = sequential_luders_joint(rho_canon, pi_m_plus, pi_l_plus)
    lm = sequential_luders_joint(rho_canon, pi_l_plus, pi_m_plus)
    bell_ent = bell_chsh_correlator(np.outer([1, 0, 0, 1], [1, 0, 0, 1]) / 2.0)
    print(json.dumps({
        "momentum_then_liquidity_plus_plus": ml["p_joint"],
        "liquidity_then_momentum_plus_plus": lm["p_joint"],
        "bell_chsh_maximally_entangled": bell_ent,
        "efficient_market_null_seed_108": run_swarm_backtest(n=250, seed=108),
    }, indent=2))
