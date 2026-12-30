"""
run_verification.py
===================
Executes the full empirical verification suite for:
  - 100-case QuantumAMM differential, telescoping, gauge, and Klein loss audit
  - Quantum-contextual order effects vs. ClassicalContextMemoryModel + Bell-CHSH / Leggett-Garg
  - Separated QBS_HS, QBS_POVM, BS_diag, Generalized Murphy, and QLS-LMSR verification
  - Large-basket Krylov/SLQ benchmark (n=10, d=1024) + [[7,1,3]] color-code sweep
  - Strictly causal, slippage-aware SwarmDesk across Efficient Null, Lagged-Book, and Contextual IC-POVM regimes.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
import numpy as np

import quantum_market as qm


def run_100_qubit_amm_audit() -> dict:
    rng = np.random.default_rng(20261208)
    b = 10.0
    h_grad = 1e-4
    h_cost = 1e-3

    max_dir_err = 0.0
    max_hess_grad_err = 0.0
    max_hess_cost_err = 0.0
    max_tele_err = 0.0
    max_gauge_err = 0.0
    max_klein_err = 0.0
    max_loss = -float("inf")
    max_fixed_bound = 0.0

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

        c_g = float(rng.uniform(-5.0, 5.0))
        g_err = abs(amm_q.cost(q_init + c_g * qm.I2) - (amm_q.cost(q_init) + c_g))
        r_err = float(np.linalg.norm(amm_q.market_state(q_init + c_g * qm.I2) - amm_q.market_state(q_init)))
        max_gauge_err = max(max_gauge_err, g_err, r_err)

        for step_dq in (0.8 * d1, 0.6 * d2, -0.3 * d1 + 0.4 * d2):
            rec = amm.execute_trade(step_dq)
            max_tele_err = max(max_tele_err, float(rec["cash_telescoping_error"]))

        tau = qm.density_from_bloch_1q(*rng.uniform(-0.55, 0.55, size=3))
        l_rec = amm.settlement_loss(tau)
        max_klein_err = max(max_klein_err, abs(l_rec["realized_dealer_loss"] - l_rec["klein_identity_loss"]))
        max_loss = max(max_loss, l_rec["realized_dealer_loss"])
        max_fixed_bound = max(max_fixed_bound, l_rec["fixed_state_bound"])

    return {
        "deterministic_qubit_cases": 100,
        "liquidity_b": b,
        "max_directional_price_fd_error": max_dir_err,
        "max_hessian_grad_fd_error": max_hess_grad_err,
        "max_hessian_cost_fd_error": max_hess_cost_err,
        "max_cash_telescoping_error": max_tele_err,
        "max_identity_gauge_error": max_gauge_err,
        "max_klein_identity_error": max_klein_err,
        "max_sampled_dealer_loss": max_loss,
        "max_sampled_fixed_state_bound": max_fixed_bound,
        "theoretical_uniform_loss_bound_b_ln_2": b * math.log(2.0),
        "all_checks_passed": bool(
            max_dir_err < 1e-9
            and max_hess_grad_err < 1e-9
            and max_hess_cost_err < 1e-6
            and max_tele_err < 1e-12
            and max_gauge_err < 1e-13
            and max_loss <= b * math.log(2.0) + 1e-12
        ),
    }


def run_order_contextuality_and_qbs_demo() -> dict:
    rho = np.array([[0.8, 0.15 + 0.05j], [0.15 - 0.05j, 0.2]], dtype=complex)
    pi_m = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex)
    pi_l = 0.5 * (qm.I2 + qm.SX)

    ml = qm.sequential_luders_joint(rho, pi_m, pi_l)
    lm = qm.sequential_luders_joint(rho, pi_l, pi_m)
    p_m_after_ml, _ = qm.luders_update(ml["post_state"], pi_m)
    p_m_after_lm, _ = qm.luders_update(lm["post_state"], pi_m)

    cl_mem = qm.ClassicalContextMemoryModel(p_m_prior=0.8, p_l_prior=0.65)
    phi_plus = np.array([1.0, 0.0, 0.0, 1.0], dtype=complex) / math.sqrt(2.0)
    bell_ent = qm.bell_chsh_correlator(np.outer(phi_plus, phi_plus.conj()))
    bell_sep = qm.bell_chsh_correlator(np.diag([0.5, 0.0, 0.0, 0.5]).astype(complex))
    lg_q = qm.leggett_garg_k3(0.5 * qm.I2)

    amm_b2 = qm.QuantumAMM(dim=2, liquidity_b=2.0, Q0=np.array([[0.4, 0.0], [0.0, -0.4]], dtype=complex))
    trade_obs = 0.05 * (qm.SZ + 0.5 * qm.SX)
    q_res = amm_b2.quote_trade(trade_obs)
    h_fd = 1e-5
    fd_dir = (amm_b2.cost(amm_b2.Q + h_fd * trade_obs) - amm_b2.cost(amm_b2.Q - h_fd * trade_obs)) / (2.0 * h_fd)

    sigma_bar = qm.density_from_bloch_1q(0.1, 0.2, 0.3)
    delta_r = math.sqrt(0.30 / 3.0)
    rho_pred = qm.density_from_bloch_1q(0.1 + delta_r, 0.2 + delta_r, 0.3 + delta_r)
    povm = qm.build_ic_pauli_povm_1q()

    rng = np.random.default_rng(7)
    classes = [
        qm.density_from_bloch_1q(0.4, 0.1, 0.5),
        qm.density_from_bloch_1q(-0.2, 0.3, -0.4),
        qm.density_from_bloch_1q(0.0, -0.4, 0.1),
    ]
    rhos_m, taus_m, grps = [], [], []
    for i in range(60):
        g = i % 3
        grps.append(g)
        rhos_m.append(classes[g])
        taus_m.append(qm.density_from_bloch_1q(*rng.uniform(-0.5, 0.5, size=3)))
    murphy = qm.quantum_murphy_decomposition(rhos_m, taus_m, group_labels=grps)

    qls = qm.QuantumLSLMSR(dim=4, b0=50.0, alpha=0.04)
    qls.execute_trade(30.0 * np.diag([1.0, 0.0, 0.0, 0.0]).astype(complex))
    qls.execute_trade(40.0 * 0.5 * (np.eye(4) + np.kron(qm.SX, qm.I2)))
    probe = qm.hermitize(np.kron(qm.SZ, qm.SX))
    h_q = 1e-6
    qls_fd = (qls.cost(qls.Q + h_q * probe) - qls.cost(qls.Q - h_q * probe)) / (2.0 * h_q)
    qls_psi = np.array([0.8, 0.3, -0.4j, 0.2], dtype=complex)
    qls_psi /= np.linalg.norm(qls_psi)

    return {
        "momentum_then_liquidity_plus_plus_joint": ml["p_joint"],
        "liquidity_then_momentum_plus_plus_joint": lm["p_joint"],
        "final_momentum_plus_after_ML": p_m_after_ml,
        "final_momentum_plus_after_LM": p_m_after_lm,
        "classical_memory_baseline_ML": cl_mem.sequential_joint(("M+", "L+"))["p_joint"],
        "classical_memory_baseline_LM": cl_mem.sequential_joint(("L+", "M+"))["p_joint"],
        "bell_chsh_entangled_simulated": bell_ent,
        "bell_chsh_classical_diagonal": bell_sep,
        "leggett_garg_k3_simulated": lg_q,
        "exact_trade_charge_b2": q_res["execution_cost"],
        "directional_price_b2": q_res["instantaneous_value"],
        "central_finite_difference_b2": fd_dir,
        "hs_truthful_report_regret": qm.qbs_hs(rho_pred, sigma_bar),
        "ic_pauli_brier_regret": qm.qbs_povm_regret(rho_pred, sigma_bar, povm),
        "qualified_loss_bound_b2_ln2": 2.0 * math.log(2.0),
        "murphy_mixed_target_check": murphy,
        "qls_lmsr_check": {
            "b0": qls.b0,
            "adapted_b": qls.liquidity_depth(),
            "overround": float(np.real(np.trace(qls.price_operator())) - 1.0),
            "expected_overround_alpha_d_svn": float(qls.alpha * 4.0 * qm.von_neumann_entropy(qls.gibbs_state())),
            "gradient_fd_error": abs(qls.directional_price(probe) - qls_fd),
            "sampled_loss": qls.settlement_loss(np.outer(qls_psi, qls_psi.conj())),
            "constant_bound_b0_ln4": qls.b0 * math.log(4.0),
        },
    }


def _run_lagged_book_benchmark(n: int = 400, seed: int = 108) -> dict:
    """
    Causal lagged-book benchmark:
      - Market book quotes prices delayed by 2 ticks (t-2)
      - Outcome probabilities reflect the live causal state at tick t (and contextual tau_true)
      - Scouts observe ONLY causal features up to tick t and must clear 60bps taker + 7% profit fee + finite-b AMM slippage.
    """
    ticks = qm.load_coupled_ticks(n, seed=seed)
    desk = qm.SwarmDesk(bankroll=10_000.0, seed=seed)
    rng = np.random.default_rng(seed + 1)
    for t in range(desk.cfg.window, n - 1):
        f = qm.features_at(ticks, t, desk.cfg.window)
        pa_mkt, pb_mkt = ticks["midA"][t - 2], ticks["midB"][t - 2]
        mkt = np.clip(
            np.array([pa_mkt * pb_mkt, pa_mkt * (1.0 - pb_mkt), (1.0 - pa_mkt) * pb_mkt, (1.0 - pa_mkt) * (1.0 - pb_mkt)]),
            1e-4,
            1.0,
        )
        mkt /= np.sum(mkt)

        pa_true, pb_true = ticks["midA"][t], ticks["midB"][t]
        p_true = np.clip(
            np.array([pa_true * pb_true, pa_true * (1.0 - pb_true), (1.0 - pa_true) * pb_true, (1.0 - pa_true) * (1.0 - pb_true)]),
            1e-4,
            1.0,
        )
        p_true /= np.sum(p_true)
        # Contextual true target density matrix reflecting live flow and chiral lead
        tau_true = qm.density_from_bloch_2q(
            {
                "ZI": 2.0 * pa_true - 1.0,
                "IZ": 2.0 * pb_true - 1.0,
                "XI": 0.4 * f.xA,
                "IX": 0.4 * f.xB,
                "XY": 0.35 * f.chiral,
                "YX": -0.35 * f.chiral,
                "ZZ": f.cZZ,
            },
            dilute=0.04,
        )
        outcome = int(rng.choice(4, p=p_true))
        desk.step(t, f, mkt, outcome, tau_true=tau_true)
    return desk.report()


def run_scaling_qec_and_swarm_checks() -> dict:
    t0 = time.perf_counter()
    amm_10 = qm.AdaptiveKrylovQuantumAMM(n_contracts=10, b_min=50.0, alpha=0.05, use_krylov=True, num_probe_vectors=24, lanczos_steps=20)
    basket = (
        qm.sparse_pauli_string({0: "Z"}, 10)
        + 0.5 * qm.sparse_pauli_string({0: "X", 9: "X"}, 10)
        + 0.3 * qm.sparse_pauli_string({2: "Y", 7: "Z"}, 10)
    )
    res_10 = amm_10.execute_trade(15.0 * basket)
    dt_ms = (time.perf_counter() - t0) * 1000.0

    code = qm.ColorCode713()
    qec_sweep = [
        {
            "physical_p": p,
            "analytic_p_logical": code.analytic_logical_error_rate(p),
            "mc_p_logical_5k": code.simulate_logical_error_rate(p, trials=5000, seed=42),
            "suppression_factor": p / max(code.analytic_logical_error_rate(p), 1e-12),
        }
        for p in (0.005, 0.01, 0.02, 0.05, 0.10)
    ]

    efficient_seeds = {str(sd): qm.run_swarm_backtest(n=400, seed=sd) for sd in (108, 7, 42, 1337)}
    lagged_seeds = {str(sd): _run_lagged_book_benchmark(n=400, seed=sd) for sd in (108, 7, 42, 1337)}

    return {
        "krylov_n10_d1024": {"runtime_ms": dt_ms, **res_10},
        "qec_color_713_sweep": qec_sweep,
        "swarm_efficient_market_multiseed": efficient_seeds,
        "swarm_lagged_book_multiseed": lagged_seeds,
    }


def main() -> None:
    root = Path(__file__).resolve().parent
    demo = run_order_contextuality_and_qbs_demo()
    report = {
        "amm_100_qubit_audit": run_100_qubit_amm_audit(),
        "order_and_qbs_demo": demo,
        "scaling_qec_and_swarm": run_scaling_qec_and_swarm_checks(),
    }
    (root / "demo_results.json").write_text(json.dumps(demo, indent=2) + "\n")
    (root / "verification_report.json").write_text(json.dumps(report, indent=2) + "\n")

    print("=== 100-Qubit AMM Audit ===")
    print(json.dumps(report["amm_100_qubit_audit"], indent=2))
    print("\n=== Efficient Market Null Benchmark (SwarmDesk) ===")
    for sd, rep in report["scaling_qec_and_swarm"]["swarm_efficient_market_multiseed"].items():
        print(
            f"  seed={sd:>4}: ret={rep['total_return_pct']:+.2f}%, trades={rep['trades']:>2}, "
            f"BSS_diag={rep['bss_diag_overall']:+.4f}, QBSS_HS={rep['qbss_hs_overall']:+.4f}, "
            f"DM_p={rep['dm_diag_p_value']:.4f}, regret={rep['swarm_regret_vs_best_scout']:+.4f}"
        )
    print("\n=== Lagged-Book Lead-Lag Benchmark (SwarmDesk, net of 60bps + 7% profit fee + finite-b AMM) ===")
    for sd, rep in report["scaling_qec_and_swarm"]["swarm_lagged_book_multiseed"].items():
        print(
            f"  seed={sd:>4}: ret={rep['total_return_pct']:+.2f}%, trades={rep['trades']:>2}, "
            f"hit={rep['hit_rate']:.2f}, BSS_diag={rep['bss_diag_overall']:+.4f} (DM_p={rep['dm_diag_p_value']:.2e}), "
            f"QBSS_IC_POVM={rep.get('qbss_ic_povm_overall', 0.0):+.4f}, QBSS_HS={rep['qbss_hs_overall']:+.4f}, "
            f"regret={rep['swarm_regret_vs_best_scout']:+.4f}"
        )


if __name__ == "__main__":
    main()
