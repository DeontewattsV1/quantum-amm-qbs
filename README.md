# Quantum AMM & Quantum Brier Score (QBS)

Research reference implementation by Deonté O'dell Watts (ORCID 0009-0005-8586-3650). The original December 22, 2026 bundle is preserved as individually accessible files, not a ZIP in the active tree.

## Run locally

Use Python 3.13 and a virtual environment.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-verified.txt
sha256sum -c quantum_amm_qbs/SHA256SUMS.txt
cd quantum_amm_qbs
python -m unittest -v test_quantum_market.py
python quantum_market.py
```

To regenerate benchmark outputs without replacing the historical, hashed reports, copy the quantum_amm_qbs directory to a temporary workspace and run `python run_verification.py` there. The runner overwrites both JSON reports in its own directory; runtime timings vary.

## Contents

- [Core Python library](quantum_amm_qbs/quantum_market.py), [17 unit tests](quantum_amm_qbs/test_quantum_market.py), [verification runner](quantum_amm_qbs/run_verification.py)
- [Original demo](quantum_amm_qbs/demo_results.json) and [original report](quantum_amm_qbs/verification_report.json)
- [Belief and QBS foundations](QUANTUM_BELIEFS_AND_QBS_FOUNDATIONS.md), [market mechanics](MARKET_MECHANICS.md), [integrated treatise](create-a-super-mathematical-mechanics-of-the-qu-20261208.md)
- [Circuit and schedule fixtures](experiments/README.md)
- [Source scope and audit](docs/SOURCE_SCOPE.md)

The implementation includes density operators, Lüders updates, classical context memory, separated Hilbert–Schmidt and POVM scores, tomography, matrix-exponential AMMs, BKM curvature, liquidity-sensitive LMSR, sparse Krylov/SLQ, a color-code model, and synthetic market backtests. The original treatises retain source-local absolute links for provenance; the links above are repository-relative.

## Evidence boundaries

Mathematical identities and deterministic simulation checks are not empirical proof of physical quantum behavior in markets, trading alpha, hardware performance, or production solvency. QNM, scientific admissibility, stable records, and geometric-coherence manuscripts are related background rather than AMM executable specifications. No new novelty or licensing grant is asserted.
