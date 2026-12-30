# Source scope and verification

Research attribution: Deonté O'dell Watts, independent researcher, ORCID 0009-0005-8586-3650. Repository organization and verification assistance: ChatGPT. No new scientific discovery claimed.

## Immutable source baseline

- Uploaded quantum_amm_qbs_bundle(1).zip: SHA-256 fb955c7173be0b4bc397d4cb8ecb0935b7226624533f562bc1e17223b05fbde0 (65,211 bytes). Byte-identical to the previous GitHub ZIP. All ten original manifest entries verified before execution. All eleven archive members retained verbatim at original paths.
- The original reports remain historical snapshots; new runs should write to an isolated copy.
- Prior main commit: 9f62cf886c05a2d9ed735ec14b5a618b761533eaa387d9484cfb22213ea8d0c0. History retained.

## Local verification (2026-12-30)

Python 3.13.5; NumPy 2.3.5; SciPy 1.17.0; pandas 2.2.3. All 17 supplied tests passed. The full run_verification.py completed and the 100-qubit AMM audit reported all_checks_passed=true. Max directional finite-difference error 8.480327551296796e-11; max Hessian-from-gradient error 6.577333122592677e-11; max Hessian-from-cost error 8.081583569019557e-09; cash telescoping error 0; identity-gauge error 3.552713678800501e-15. The efficient-market null generated zero trades across four seeds. Lagged-book results are synthetic (+0.65%, +1.09%, +6.13%, -0.46% rounded), not live returns.

Independent special-function reference: 2F1(1,1;2;1/2) = 2 ln 2 = 1.38629436111989061883446424291635313615100026872051050824136 (Precise Special Functions, 60-digit request). For Gibbs eigenvalues (2/3,1/3), BKM logarithmic mean is 1/(3 ln 2). Local implementation 0.4808983469629878 versus double-precision reference 0.48089834696298783; absolute error 5.55e-17. This is one numerical cross-check, not a complete proof.

## Companion uploads

The following PDF originals are not committed by this text/blob transfer; hashes identify the supplied research documents. They are not required for running the AMM.

| Source | SHA-256 | Role |
|---|---|---|
| qnm_final_clean_manuscript.pdf | f3660f13284c451e8df7b7774eb118ac3aec83db5f010e187d667dbb0e241be0 | Conceptual quantum measurement, QCD and plasma shielding; not an AMM specification |
| stable_record_dynamics_scientific_admissibility(1).pdf | 8281b68d68d8571eee00e9b4a43096e810157c84e3f70e952a4d11f762679e4e | Record provenance distinct from admissibility |
| scientific_admissibility_v0_3(1).pdf | e2880022ca4b557f24177b82d80aba20bd954de19765bd1d2044955448f6de08 | Registered calibration, power and governance methodology |
| geometric_coherence_construct_audit.pdf | bfbf743e7f4985884d62861d1dd2e0a3fa571a83c89bd5312b0a26d405d0ba0e | Geometric vs. construct validity; not physical market evidence |

The separate hardware fixtures are unvalidated on hardware. Live-market validation, independent replication, and comprehensive scientific/production qualification remain NOT RUN. The existing suite is finite and does not certify all input domains. No license was supplied; no open-source license is inferred.
