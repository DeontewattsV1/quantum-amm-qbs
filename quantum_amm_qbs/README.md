# Quantum AMM & Quantum Brier Score (QBS) Verified Reference Suite

Durable, self-contained mathematical & Python implementation of Quantum Beliefs (with Bell-CHSH / Leggett-Garg kinematics and `ClassicalContextMemoryModel`), separated Quantum Brier Score (`QBS_HS`, `QBS_POVM`, `BS_diag`) + Diebold–Mariano tests, IC-POVM $R\rho R$ State Tomography, Matrix-Exponential Quantum AMM (with exact BKM Hessian, identity gauge, cash telescoping, Klein relative-entropy loss bounds, and finite-`b` budget solver), Convex Path-Independent Quantum LS-LMSR, Large-Basket Sparse Krylov/SLQ QLS-LMSR Scaling, `[[7,1,3]]` 4.8.8 Color-Code Belief Protection, CSV tick ingestion (`load_csv_ticks`), and the Causal Recursive Swarm Desk.

## Contents

- `quantum_market.py` — Core library, CSV loader, and runnable canonical demo
- `test_quantum_market.py` — 17-test `unittest` verification suite (100 deterministic qubit AMM audits, adversarial Krylov roundtrip solvency, strict Hermiticity/settlement qualification guards, Bell-CHSH/Leggett-Garg vs. classical memory, causal outcome invariance, and `load_csv_ticks` schemas)
- `run_verification.py` — Full empirical benchmark & JSON report generator (Efficient Null vs. Lagged-Book Lead-Lag benchmarks)
- `demo_results.json` — Deterministic verification outputs for order effects, `ClassicalContextMemoryModel`, Bell-CHSH/Leggett-Garg, QBS regrets, Murphy identity, and QLS-LMSR
- `verification_report.json` — Full 100-qubit audit, Krylov scaling, QEC sweep, and multi-seed SwarmDesk diagnostics
- `requirements.txt` — Minimal runtime dependencies (`numpy`, `scipy`, `pandas`)
- `SHA256SUMS.txt` — File integrity hashes

Companion Markdown treatises in the workspace root:
- `../create-a-super-mathematical-mechanics-of-the-qu-20261208.md`
- `../QUANTUM_BELIEFS_AND_QBS_FOUNDATIONS.md`
- `../MARKET_MECHANICS.md`

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest -v test_quantum_market.py
python run_verification.py
python quantum_market.py
```
