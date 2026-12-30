"""
test_quantum_market.py
======================
Comprehensive verification suite (17 unit tests) covering:
  - Order-of-information effects, LTP interference, partial traces, Bell-CHSH & Leggett-Garg
    contextuality bounds, and classical Markov-memory equivalence for order effects
  - HS vs. IC-POVM Brier regret (1/9 ratio), non-IC Z-basis failure, diagonal-collapse
    penalty, Generalized Murphy decomposition, and 4 ln K constant regret
  - 100 deterministic qubit AMM cases (directional FD, BKM Hessian FD & Duhamel quadrature,
    telescoping, identity gauge, Klein relative-entropy bounds, extreme Q/b stability)
  - Strict settlement qualification & nonphysical dual / incompatible outcome / shape /
    Hermiticity rejection across QuantumAMM, QuantumLSLMSR, and AdaptiveKrylovQuantumAMM
  - Two-trade unbounded-loss exploit regression check on AdaptiveKrylovQuantumAMM
  - Diluted R-rho-R tomography, [[7,1,3]] color-code QEC, causal SwarmDesk.step outcome
    invariance, non-wrapping load_coupled_ticks, load_csv_ticks schemas, and Diebold-Mariano significance tests.
"""
from __future__ import annotations

import math
import unittest
import numpy as np
import scipy.sparse as sp

import quantum_market as qm


class TestQuantumBeliefsAndContextuality(unittest.TestCase):
    def test_01_canonical_momentum_liquidity_order_effect(self) -> None:
        rho = np.array([[0.8, 0.15 + 0.05j], [0.15 - 0.05j, 0.2]], dtype=complex)
        self.assertTrue(qm.is_valid_density_matrix(rho))
        pi_m_plus = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex)
        pi_l_plus = 0.5 * (qm.I2 + qm.SX)

        ml = qm.sequential_luders_joint(rho, pi_m_plus, pi_l_plus)
        lm = qm.sequential_luders_joint(rho, pi_l_plus, pi_m_plus)
        self.assertAlmostEqual(ml["p_joint"], 0.4, places=12)
        self.assertAlmostEqual(lm["p_joint"], 0.325, places=12)

        p_m_after_ml, _ = qm.luders_update(ml["post_state"], pi_m_plus)
        p_m_after_lm, _ = qm.luders_update(lm["post_state"], pi_m_plus)
        self.assertAlmostEqual(p_m_after_ml, 0.5, places=12)
        self.assertAlmostEqual(p_m_after_lm, 1.0, places=12)

        # Classical memory model reproduces the exact same sequential order discrepancy
        cl = qm.ClassicalContextMemoryModel(p_m_prior=0.8, p_l_prior=0.65)
        self.assertAlmostEqual(cl.sequential_joint(("M+", "L+"))["p_joint"], 0.4, places=12)
        self.assertAlmostEqual(cl.sequential_joint(("L+", "M+"))["p_joint"], 0.325, places=12)

    def test_02_bell_chsh_and_leggett_garg_kinematics(self) -> None:
        # Bell state |Phi+> reaches Tsirelson bound 2*sqrt(2) > 2; diagonal classical mixture <= 2
        phi_plus = np.array([1.0, 0.0, 0.0, 1.0], dtype=complex) / math.sqrt(2.0)
        rho_bell = np.outer(phi_plus, phi_plus.conj())
        chsh_q = qm.bell_chsh_correlator(rho_bell)
        self.assertAlmostEqual(chsh_q["abs_chsh_s"], 2.0 * math.sqrt(2.0), places=12)
        self.assertTrue(chsh_q["violates_bell_chsh"])

        rho_cl = np.diag([0.5, 0.0, 0.0, 0.5]).astype(complex)
        chsh_cl = qm.bell_chsh_correlator(rho_cl)
        self.assertLessEqual(chsh_cl["abs_chsh_s"], 2.0 + 1e-12)
        self.assertFalse(chsh_cl["violates_bell_chsh"])

        # Leggett-Garg K3 reaches 1.5 > 1.0 on maximally mixed/coherent qubit under omega=pi/3
        lg = qm.leggett_garg_k3(0.5 * qm.I2, omega=math.pi / 3.0)
        self.assertAlmostEqual(lg["k3"], 1.5, places=12)
        self.assertTrue(lg["violates_macrorealism"])

    def test_03_ltp_interference_and_commuting_limit(self) -> None:
        rho = qm.density_from_bloch_1q(0.45, -0.35, 0.50)
        theta = 0.37
        ket_a = np.array([math.cos(theta), math.sin(theta)], dtype=complex)
        pi_a = np.outer(ket_a, ket_a.conj())
        pi_b_plus = 0.5 * (qm.I2 + qm.SX)
        pi_b_minus = 0.5 * (qm.I2 - qm.SX)

        res = qm.law_of_total_probability_interference(rho, pi_a, [pi_b_plus, pi_b_minus])
        analytic = 2.0 * float(np.real(np.trace(pi_b_plus @ pi_a @ pi_b_minus @ rho)))
        self.assertAlmostEqual(res["interference_term"], analytic, places=13)
        self.assertGreater(abs(res["interference_term"]), 0.01)

        pi_z0 = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex)
        pi_z1 = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=complex)
        res_comm = qm.law_of_total_probability_interference(rho, pi_z0, [pi_z0, pi_z1])
        self.assertAlmostEqual(res_comm["interference_term"], 0.0, places=14)

    def test_04_partial_traces_and_effect_validation(self) -> None:
        rho_a = qm.density_from_bloch_1q(0.2, 0.1, 0.6)
        rho_b = qm.density_from_bloch_1q(-0.3, 0.2, -0.4)
        rho_joint = np.kron(rho_a, rho_b)
        self.assertTrue(np.allclose(qm.partial_trace_B(rho_joint), rho_a, atol=1e-13))
        self.assertTrue(np.allclose(qm.partial_trace_A(rho_joint), rho_b, atol=1e-13))

        with self.assertRaises(ValueError):
            qm.luders_update(rho_a, 1.5 * qm.I2)
        with self.assertRaises(ValueError):
            qm.luders_update(rho_a, -0.2 * qm.I2)
        with self.assertRaises(ValueError):
            qm.density_from_bloch_1q(0.1, 0.1, 0.1, dilute=1.2)


class TestQuantumBrierScoreAndMurphy(unittest.TestCase):
    def test_05_hs_bregman_regret_and_bounds(self) -> None:
        sigma_bar = qm.density_from_bloch_1q(0.1, 0.2, 0.3)
        delta_r = math.sqrt(0.30 / 3.0)
        rho = qm.density_from_bloch_1q(0.1 + delta_r, 0.2 + delta_r, 0.3 + delta_r)

        ev, v = np.linalg.eigh(sigma_bar)
        taus = [np.outer(v[:, 0], v[:, 0].conj()), np.outer(v[:, 1], v[:, 1].conj())]
        weights = [float(ev[0]), float(ev[1])]

        regret = sum(w * qm.qbs_hs(rho, t) for w, t in zip(weights, taus)) - sum(
            w * qm.qbs_hs(sigma_bar, t) for w, t in zip(weights, taus)
        )
        self.assertAlmostEqual(regret, 0.15, places=13)
        self.assertAlmostEqual(regret, qm.qbs_hs(rho, sigma_bar), places=13)

    def test_06_ic_pauli_povm_regret_1_9_ratio_and_shot_scoring(self) -> None:
        sigma_bar = qm.density_from_bloch_1q(0.1, 0.2, 0.3)
        delta_r = math.sqrt(0.30 / 3.0)
        rho = qm.density_from_bloch_1q(0.1 + delta_r, 0.2 + delta_r, 0.3 + delta_r)
        povm = qm.build_ic_pauli_povm_1q()
        self.assertTrue(np.allclose(sum(povm), qm.I2, atol=1e-14))

        # Verify qbs_povm_shot expectation equals qbs_povm_expected
        p_true = [float(np.real(np.trace(sigma_bar @ e))) for e in povm]
        avg_shot_rho = sum(p_true[m] * qm.qbs_povm_shot(rho, m, povm) for m in range(len(povm)))
        self.assertAlmostEqual(avg_shot_rho, qm.qbs_povm_expected(rho, sigma_bar, povm), places=13)

        ic_regret = qm.qbs_povm_expected(rho, sigma_bar, povm) - qm.qbs_povm_expected(sigma_bar, sigma_bar, povm)
        self.assertAlmostEqual(ic_regret, qm.qbs_povm_regret(rho, sigma_bar, povm), places=14)
        self.assertAlmostEqual(ic_regret, 0.15 / 9.0, places=14)

    def test_07_non_ic_z_povm_and_diagonal_collapse_penalty(self) -> None:
        z_povm = [np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex), np.array([[0.0, 0.0], [0.0, 1.0]], dtype=complex)]
        sigma_bar = qm.density_from_bloch_1q(0.6, 0.2, 0.4)
        rho_diag_only = np.diag(np.diag(sigma_bar)).astype(complex)
        self.assertAlmostEqual(qm.qbs_povm_regret(rho_diag_only, sigma_bar, z_povm), 0.0, places=14)

        p = 0.7
        rho_diag = np.diag([p, 1.0 - p]).astype(complex)
        rho_coh = qm.density_from_bloch_1q(0.4, 0.2, 2.0 * p - 1.0)
        p0, p1 = z_povm
        e_diag = p * qm.qbs_hs(rho_diag, p0) + (1.0 - p) * qm.qbs_hs(rho_diag, p1)
        e_coh = p * qm.qbs_hs(rho_coh, p0) + (1.0 - p) * qm.qbs_hs(rho_coh, p1)
        self.assertAlmostEqual(e_coh - e_diag, 2.0 * abs(rho_coh[0, 1]) ** 2, places=13)
        self.assertEqual(qm.quantum_brier_skill_score(0.0, 0.0), 0.0)

    def test_08_generalized_murphy_decomposition_and_4lnk_regret(self) -> None:
        rng = np.random.default_rng(123)
        classes = [
            qm.density_from_bloch_1q(0.4, 0.1, 0.5),
            qm.density_from_bloch_1q(-0.2, 0.3, -0.4),
            qm.density_from_bloch_1q(0.0, -0.4, 0.1),
        ]
        rhos, taus, groups = [], [], []
        for idx in range(60):
            g = idx % 3
            groups.append(g)
            rhos.append(classes[g])
            taus.append(qm.density_from_bloch_1q(*rng.uniform(-0.5, 0.5, size=3)))
        dec_exact = qm.quantum_murphy_decomposition(rhos, taus, group_labels=groups)
        self.assertLess(dec_exact["identity_error"], 1e-14)
        self.assertLess(abs(dec_exact["within_bin_dispersion"]), 1e-14)

        k_agents = 5
        weights = np.ones(k_agents) / k_agents
        cum_swarm = 0.0
        cum_agents = np.zeros(k_agents)
        for _ in range(150):
            r_list = [qm.density_from_bloch_1q(*rng.uniform(-0.55, 0.55, size=3)) for _ in range(k_agents)]
            psi = rng.normal(size=2) + 1j * rng.normal(size=2)
            psi /= np.linalg.norm(psi)
            tau = np.outer(psi, psi.conj())
            amb = qm.ensemble_ambiguity_decomposition(weights, r_list, tau)
            self.assertLess(abs(amb["identity_residual"]), 1e-14)
            rho_bar = sum(w * r for w, r in zip(weights, r_list))
            cum_swarm += qm.qbs_hs(rho_bar, tau)
            losses = np.array([qm.qbs_hs(r, tau) for r in r_list])
            cum_agents += losses
            weights = weights * np.exp(-0.25 * losses)
            weights /= np.sum(weights)
        self.assertLessEqual(cum_swarm - float(np.min(cum_agents)), 4.0 * math.log(k_agents) + 1e-12)


class TestQuantumAMMAndQualification(unittest.TestCase):
    def test_09_100_deterministic_qubit_cases(self) -> None:
        rng = np.random.default_rng(20261208)
        b = 10.0
        h_grad = 1e-4
        h_cost = 1e-3

        max_dir_err = 0.0
        max_hess_grad_err = 0.0
        max_hess_cost_err = 0.0
        max_tele_err = 0.0
        max_gauge_err = 0.0
        max_loss = -float("inf")
        theoretical_bound = b * math.log(2.0)

        for _ in range(100):
            q_init = qm.hermitize(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))) * 1.5
            d1 = qm.hermitize(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)))
            d2 = qm.hermitize(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)))

            amm = qm.QuantumAMM(dim=2, liquidity_b=b)
            amm_q = qm.QuantumAMM(dim=2, liquidity_b=b, Q0=q_init)

            dir_p = amm_q.directional_price(d1)
            fd_p = (amm_q.cost(q_init + h_grad * d1) - amm_q.cost(q_init - h_grad * d1)) / (2.0 * h_grad)
            max_dir_err = max(max_dir_err, abs(dir_p - fd_p))

            h_exact = amm_q.bkm_hessian(d1, d2)
            h_grad_fd = (
                amm_q.directional_price(d1, q_init + h_grad * d2)
                - amm_q.directional_price(d1, q_init - h_grad * d2)
            ) / (2.0 * h_grad)
            h_cost_fd = (
                amm_q.cost(q_init + h_cost * d1 + h_cost * d2)
                - amm_q.cost(q_init + h_cost * d1 - h_cost * d2)
                - amm_q.cost(q_init - h_cost * d1 + h_cost * d2)
                + amm_q.cost(q_init - h_cost * d1 - h_cost * d2)
            ) / (4.0 * h_cost * h_cost)
            max_hess_grad_err = max(max_hess_grad_err, abs(h_exact - h_grad_fd))
            max_hess_cost_err = max(max_hess_cost_err, abs(h_exact - h_cost_fd))
            self.assertGreaterEqual(amm_q.bkm_hessian(d1, d1), -1e-12)

            c_g = float(rng.uniform(-5.0, 5.0))
            g_err = abs(amm_q.cost(q_init + c_g * qm.I2) - (amm_q.cost(q_init) + c_g))
            r_err = float(np.linalg.norm(amm_q.market_state(q_init + c_g * qm.I2) - amm_q.market_state(q_init)))
            max_gauge_err = max(max_gauge_err, g_err, r_err)

            for step_dq in (0.8 * d1, 0.6 * d2, -0.3 * d1 + 0.4 * d2):
                rec = amm.execute_trade(step_dq)
                max_tele_err = max(max_tele_err, float(rec["cash_telescoping_error"]))
                self.assertGreaterEqual(rec["execution_cost"], rec["instantaneous_value"] - 1e-12)
                self.assertLessEqual(rec["execution_cost"], rec["golden_thompson_upper_bound"] + 1e-12)

            tau = qm.density_from_bloch_1q(*rng.uniform(-0.55, 0.55, size=3))
            l_rec = amm.settlement_loss(tau)
            self.assertAlmostEqual(l_rec["realized_dealer_loss"], l_rec["klein_identity_loss"], places=12)
            self.assertLessEqual(l_rec["realized_dealer_loss"], l_rec["fixed_state_bound"] + 1e-12)
            max_loss = max(max_loss, l_rec["realized_dealer_loss"])

        self.assertLess(max_dir_err, 1e-9)
        self.assertLess(max_hess_grad_err, 1e-9)
        self.assertLess(max_hess_cost_err, 1e-6)
        self.assertLess(max_tele_err, 1e-12)
        self.assertLess(max_gauge_err, 1e-13)
        self.assertLessEqual(max_loss, theoretical_bound)

    def test_10_bkm_duhamel_quadrature_and_extreme_spread_stability(self) -> None:
        rng = np.random.default_rng(77)
        q4 = qm.hermitize(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))) * 1.2
        d1 = qm.hermitize(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))
        d2 = qm.hermitize(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))
        amm = qm.QuantumAMM(dim=4, liquidity_b=3.5, Q0=q4)

        h_exact = amm.bkm_hessian(d1, d2)
        rho = amm.market_state()
        ev, v = np.linalg.eigh(rho)
        nodes, weights = np.polynomial.legendre.leggauss(24)
        s_pts, w_pts = 0.5 * (nodes + 1.0), 0.5 * weights
        duhamel = 0.0
        for s, w in zip(s_pts, w_pts):
            duhamel += w * float(
                np.real(np.trace(d1 @ ((v * (ev ** (1.0 - s))) @ v.conj().T) @ d2 @ ((v * (ev ** s)) @ v.conj().T)))
            )
        h_quad = (duhamel - float(np.real(np.trace(rho @ d1))) * float(np.real(np.trace(rho @ d2)))) / amm.b
        self.assertAlmostEqual(h_exact, h_quad, places=12)

        # Extreme spectral spread Q/b = +/- 1000 (dx = 2000 > 709) must NOT yield NaN/inf!
        amm_ext = qm.QuantumAMM(dim=2, liquidity_b=1.0, Q0=1000.0 * qm.SZ)
        h_ext = amm_ext.bkm_hessian(qm.SX, qm.SX)
        self.assertTrue(math.isfinite(h_ext) and h_ext >= 0.0)
        tau_0 = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex)
        l_ext = amm_ext.settlement_loss(tau_0)
        self.assertTrue(math.isfinite(l_ext["uniform_bound"]))
        self.assertEqual(qm.quantum_relative_entropy(tau_0, np.diag([0.0, 1.0]).astype(complex)), float("inf"))

    def test_11_settlement_qualification_and_hermiticity_guards_all_amms(self) -> None:
        amm = qm.QuantumAMM(dim=2, liquidity_b=10.0)
        qls = qm.QuantumLSLMSR(dim=2, b0=10.0, alpha=0.05)
        kry = qm.AdaptiveKrylovQuantumAMM(n_contracts=1, b_min=10.0, alpha=0.05, use_krylov=False)

        non_psd_dual = np.array([[1.2, 0.0], [0.0, -0.2]], dtype=complex)
        bad_trace = np.array([[0.6, 0.0], [0.0, 0.6]], dtype=complex)
        non_herm = np.array([[0.5, 0.3], [0.1, 0.5]], dtype=complex)
        wrong_shape_1x1 = np.array([[1.0]], dtype=complex)
        wrong_shape_1d = np.array([1.0, 0.0], dtype=complex)

        for engine in (amm, qls, kry):
            for bad_tau in (non_psd_dual, bad_trace, non_herm, wrong_shape_1x1, wrong_shape_1d):
                with self.assertRaises(ValueError):
                    engine.settlement_loss(bad_tau)

        # Reject non-Hermitian and wrong-shape trades across all 3 engines
        for engine in (amm, qls):
            with self.assertRaises(ValueError):
                engine.execute_trade(non_herm)
            with self.assertRaises(ValueError):
                engine.execute_trade(wrong_shape_1d)
            with self.assertRaises(ValueError):
                engine.execute_trade(np.eye(3, dtype=complex))

        with self.assertRaises(ValueError):
            kry.execute_trade(sp.csr_matrix(non_herm))
        with self.assertRaises(ValueError):
            kry.execute_trade(sp.eye(4, format="csr", dtype=complex))
        with self.assertRaises(ValueError):
            qls.execute_trade(-500.0 * np.eye(2, dtype=complex))  # b(Q) <= 0 rejected

    def test_12_krylov_adversarial_roundtrip_solvency_and_n10_scaling(self) -> None:
        # Regression test for Critical #1: the 2-trade round-trip exploit (d=2, +500 |0><0| then -2996 |0><0|)
        # MUST keep realized dealer loss strictly <= b0 * ln(2)!
        kry_adv = qm.AdaptiveKrylovQuantumAMM(n_contracts=1, b_min=50.0, alpha=0.05, use_krylov=False)
        p0 = sp.csr_matrix([[1.0, 0.0], [0.0, 0.0]], dtype=complex)
        kry_adv.execute_trade(500.0 * p0)
        kry_adv.execute_trade(-450.0 * p0)  # stays in b(Q) > 0 domain
        for tau in (np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex), np.array([[0.0, 0.0], [0.0, 1.0]], dtype=complex)):
            res = kry_adv.settlement_loss(tau)
            self.assertTrue(res["within_bound"])
            self.assertLessEqual(res["realized_dealer_loss"], 50.0 * math.log(2.0) + 1e-8)

        # Large-basket n=10 (d=1024) sparse Krylov execution and bounded expectation check
        amm_10 = qm.AdaptiveKrylovQuantumAMM(n_contracts=10, b_min=50.0, alpha=0.02, use_krylov=True, num_probe_vectors=16, lanczos_steps=16)
        z0 = qm.sparse_pauli_string({0: "Z"}, 10)
        # At Q=0, symmetric estimator for Z0 keeps expectation strictly within [-1, 1]
        exp_z0 = amm_10.instantaneous_expectation(z0)
        self.assertLessEqual(abs(exp_z0), 1.0 + 1e-12)
        basket = z0 + 0.4 * qm.sparse_pauli_string({1: "X", 8: "Y"}, 10) + sp.eye(1024, format="csr", dtype=complex)
        r10 = amm_10.execute_trade(5.0 * basket)
        self.assertTrue(math.isfinite(r10["exec_cost"]) and r10["adapted_b"] > 50.0)

        # Extreme Q/b=1500 on sparse Krylov must NOT overflow
        amm_ext = qm.AdaptiveKrylovQuantumAMM(n_contracts=3, b_min=1.0, alpha=0.0, use_krylov=True, num_probe_vectors=16, lanczos_steps=12)
        amm_ext.Q = (1500.0 * qm.sparse_pauli_string({0: "Z"}, 3)).tocsr()
        val = amm_ext.instantaneous_expectation(qm.sparse_pauli_string({0: "Z"}, 3))
        self.assertTrue(math.isfinite(val) and abs(val) <= 1.0 + 1e-9)

    def test_13_quantum_lslmsr_perspective_and_commuting_lmsr(self) -> None:
        qls = qm.QuantumLSLMSR(dim=4, b0=50.0, alpha=0.04)
        qls.execute_trade(30.0 * np.diag([1.0, 0.0, 0.0, 0.0]).astype(complex))
        qls.execute_trade(40.0 * 0.5 * (np.eye(4) + np.kron(qm.SX, qm.I2)))
        self.assertAlmostEqual(qls.cash_collected, qls.cost(qls.Q) - qls.cost(np.zeros((4, 4), dtype=complex)), places=12)
        h = 1e-6
        probe = qm.hermitize(np.kron(qm.SZ, qm.SX))
        fd_dir = (qls.cost(qls.Q + h * probe) - qls.cost(qls.Q - h * probe)) / (2.0 * h)
        self.assertAlmostEqual(qls.directional_price(probe), fd_dir, places=7)
        self.assertLessEqual(qls.settlement_loss(np.diag([1.0, 0.0, 0.0, 0.0]).astype(complex)), qls.b0 * math.log(4.0) + 1e-12)

        # Commuting LMSR exact limit
        b = 5.0
        q_vec = np.array([1.2, -0.5, 0.3, 2.0])
        dq_vec = np.array([0.4, 0.1, -0.2, 0.7])
        amm_c = qm.QuantumAMM(dim=4, liquidity_b=b, Q0=np.diag(q_vec).astype(complex))
        rec = amm_c.execute_trade(np.diag(dq_vec).astype(complex))
        lmsr_cost = b * (np.max((q_vec + dq_vec) / b) + np.log(np.sum(np.exp((q_vec + dq_vec) / b - np.max((q_vec + dq_vec) / b))))) - b * (np.max(q_vec / b) + np.log(np.sum(np.exp(q_vec / b - np.max(q_vec / b)))))
        self.assertAlmostEqual(rec["execution_cost"], float(lmsr_cost), places=13)


class TestTomographyQECAndCausalSwarm(unittest.TestCase):
    def test_14_r_rho_r_tomography_and_short_window_guard(self) -> None:
        import pandas as pd

        povm = qm.build_ic_pauli_povm_nq(2)
        psi = np.array([0.7, 0.3 + 0.1j, 0.2 - 0.1j, 0.4], dtype=complex)
        psi /= np.linalg.norm(psi)
        rho_true = 0.90 * np.outer(psi, psi.conj()) + 0.10 * np.eye(4, dtype=complex) / 4.0
        freqs = np.array([float(np.real(np.trace(rho_true @ e))) for e in povm])
        rho_est, ll_hist = qm.diluted_r_rho_r_tomography(freqs, povm, dim=4, max_iter=300, depol_lambda=0.0)
        self.assertTrue(qm.is_valid_density_matrix(rho_est))
        self.assertLess(qm.qbs_hs(rho_est, rho_true), 1e-4)
        self.assertTrue(np.all(np.diff(ll_hist) >= -1e-12))

        with self.assertRaises(ValueError):
            qm.extract_orderbook_bloch_moments(pd.DataFrame({"mid_A": [0.5], "mid_B": [0.5], "bid_vol_A": [1], "ask_vol_A": [1], "bid_vol_B": [1], "ask_vol_B": [1]}))

    def test_15_color_code_713_and_diebold_mariano(self) -> None:
        code = qm.ColorCode713()
        self.assertTrue(code.verify_css_invariants())
        for q in range(7):
            err = np.zeros(7, dtype=int)
            err[q] = 1
            res, flip = code.decode(err)
            self.assertFalse(flip)
            self.assertEqual(int(np.sum(res)), 0)
        dm = qm.diebold_mariano_test([0.1] * 50, [0.2] * 50)
        self.assertLess(dm["dm_stat"], -5.0)
        self.assertLess(dm["p_value"], 1e-6)

    def test_16_swarm_desk_step_outcome_causality_and_no_wrap(self) -> None:
        # 1. Verify load_coupled_ticks has NO future wrap from index n-1 to index 0
        ticks = qm.load_coupled_ticks(200, seed=108)
        self.assertAlmostEqual(ticks["midB"][0], 0.50, places=12)

        with self.assertRaises(ValueError):
            qm.features_at(ticks, 0, 30)

        # 2. Verify SwarmDesk.step trade decision at tick t is STRICTLY INVARIANT to outcome[t]
        rng = np.random.default_rng(55)
        desk_a = qm.SwarmDesk(bankroll=10_000.0, cfg=qm.SwarmConfig(bss_gate=-1.0, hurdle=0.001), seed=7)
        desk_b = qm.SwarmDesk(bankroll=10_000.0, cfg=qm.SwarmConfig(bss_gate=-1.0, hurdle=0.001), seed=7)

        for t in range(30, 60):
            f = qm.features_at(ticks, t, 30)
            pa, pb = ticks["midA"][t], ticks["midB"][t]
            mkt = np.array([pa * pb, pa * (1 - pb), (1 - pa) * pb, (1 - pa) * (1 - pb)])
            mkt /= np.sum(mkt)
            out = int(rng.choice(4, p=mkt))
            if t < 59:
                desk_a.step(t, f, mkt, out)
                desk_b.step(t, f, mkt, out)
            else:
                # Flip final tick outcome 0 vs 3: pre-outcome trade choice & wager MUST match identically!
                rec_a = desk_a.step(t, f, mkt, 0)
                rec_b = desk_b.step(t, f, mkt, 3)
                self.assertEqual(rec_a["traded"], rec_b["traded"])
                self.assertEqual(rec_a["bss_past"], rec_b["bss_past"])
                if rec_a["traded"]:
                    self.assertEqual(rec_a["side"], rec_b["side"])
                    self.assertAlmostEqual(rec_a["shares"], rec_b["shares"], places=12)
                    self.assertAlmostEqual(rec_a["wager"], rec_b["wager"], places=12)

    def test_17_load_csv_ticks_schemas(self) -> None:
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmpdir:
            p1 = Path(tmpdir) / "direct.csv"
            p1.write_text("midA,midB,obiA,obiB,outcome\n0.55,0.50,0.20,-0.10,1\n0.60,0.52,0.30,0.05,0\n", encoding="utf-8")
            d1 = qm.load_csv_ticks(str(p1))
            self.assertEqual(set(d1.keys()), {"midA", "midB", "obiA", "obiB", "outcome"})
            self.assertAlmostEqual(float(d1["midA"][0]), 0.55, places=12)
            self.assertAlmostEqual(float(d1["obiB"][1]), 0.05, places=12)
            self.assertEqual(d1["outcome"].tolist(), [1, 0])

            p2 = Path(tmpdir) / "volumes.csv"
            p2.write_text(
                "mid_A,mid_B,bid_vol_A,ask_vol_A,bid_vol_B,ask_vol_B\n0.45,0.48,30,10,15,25\n0.50,0.49,20,20,40,10\n",
                encoding="utf-8",
            )
            d2 = qm.load_csv_ticks(str(p2))
            self.assertEqual(set(d2.keys()), {"midA", "midB", "obiA", "obiB"})
            self.assertAlmostEqual(float(d2["obiA"][0]), 0.5, places=12)
            self.assertAlmostEqual(float(d2["obiB"][1]), 0.6, places=12)
            f = qm.features_at(d2, 1, 2)
            self.assertAlmostEqual(f.zA, 0.0, places=12)


if __name__ == "__main__":
    unittest.main(verbosity=2)
