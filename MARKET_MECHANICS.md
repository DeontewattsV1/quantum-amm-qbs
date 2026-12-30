# Quantum AMM Market Mechanics Specification

> **Verification Basis:** Every mathematical identity, derivative formula, loss bound, Hermiticity/settlement guard, and operational edge case in this specification is verified numerically by [`quantum_market.py`](file:///home/antigravity/quantum_amm_qbs/quantum_market.py), [`test_quantum_market.py`](file:///home/antigravity/quantum_amm_qbs/test_quantum_market.py) (17 passing unit tests), and [`run_verification.py`](file:///home/antigravity/quantum_amm_qbs/run_verification.py) across 100 deterministic qubit cases, $d=4$ Duhamel quadrature checks, $n=10$ ($d=1024$) sparse Krylov QLS-LMSR runs, and adversarial solvency tests.

---

## 1. Cost Potential, Gibbs Pricing State & Fréchet Calculus

Let $\mathcal{H} \cong \mathbb{C}^d$ ($d \ge 2$) be the contract Hilbert space, $\mathcal{H}_{\mathrm{Herm}}(d)$ the real vector space of $d \times d$ Hermitian operators equipped with the Hilbert–Schmidt inner product $\langle A, B \rangle_{\mathrm{HS}} = \mathrm{Tr}(AB)$, $Q \in \mathcal{H}_{\mathrm{Herm}}(d)$ the cumulative Hermitian inventory operator sold by the AMM starting from prior inventory $Q_0$, and $b > 0$ the liquidity depth parameter.

### 1.1 Matrix-Exponential Cost Potential & Dual Entropy
$$C(Q) := b \ln \mathrm{Tr}\!\left(e^{Q/b}\right).$$
Via Fenchel–Legendre duality on $\mathcal{H}_{\mathrm{Herm}}(d)$, the convex conjugate of $C$ is the negative von Neumann entropy on the density-matrix cone $\mathcal{D}(\mathcal{H})$:
$$C^*(\rho) = \sup_{Q \in \mathcal{H}_{\mathrm{Herm}}} \left\{ \mathrm{Tr}(Q\rho) - b\ln\mathrm{Tr}(e^{Q/b}) \right\} = \begin{cases} b\,\mathrm{Tr}(\rho \ln \rho) = -b\,S_{\mathrm{vN}}(\rho), & \rho \in \mathcal{D}(\mathcal{H}), \\ +\infty, & \text{otherwise.} \end{cases}$$

### 1.2 Theorem 1.1: Directional Price (First Fréchet Derivative)
For any Hermitian trade observable $\Delta Q \in \mathcal{H}_{\mathrm{Herm}}(d)$, using the Duhamel integral $D\exp(X)[H] = \int_0^1 e^{(1-s)X} H e^{sX}\,ds$ and trace cyclicity:
$$DC(Q)[\Delta Q] = b\,\frac{\mathrm{Tr}\!\left(D\exp(Q/b)[\Delta Q/b]\right)}{\mathrm{Tr}(e^{Q/b})} = \mathrm{Tr}\!\left(\rho(Q)\,\Delta Q\right), \qquad \rho(Q) := \frac{e^{Q/b}}{\mathrm{Tr}(e^{Q/b})} \in \mathcal{D}_+(\mathcal{H}).$$
Diagonal entries $\rho(Q)_{ii}$ quote computational-basis marginal prices; off-diagonal entries $\rho(Q)_{ij}$ ($i \neq j$) quote coherence/interference swap prices.

### 1.3 Theorem 1.2: Non-Commutative Bogoliubov–Kubo–Mori (BKM) Hessian & Convexity
Differentiating $Q \mapsto \mathrm{Tr}(\rho(Q)\,\Delta_1)$ along $\Delta_2$ via $D\rho(X)[H] = \int_0^1 \rho^{1-s} H \rho^s\,ds - \mathrm{Tr}(\rho H)\,\rho$:
$$D^2 C(Q)[\Delta_1, \Delta_2] = \frac{1}{b}\left(\int_0^1 \mathrm{Tr}\!\left(\Delta_1\,\rho(Q)^{1-s}\,\Delta_2\,\rho(Q)^s\right) ds - \mathrm{Tr}(\rho(Q)\,\Delta_1)\,\mathrm{Tr}(\rho(Q)\,\Delta_2)\right).$$
In an orthonormal eigenbasis $\{|i\rangle\}_{i=1}^d$ of $Q$ ($Q|i\rangle = \lambda_i |i\rangle$, $x_i = \lambda_i/b$, Gibbs eigenvalues $p_i = e^{x_i}/\sum_j e^{x_j}$), $\int_0^1 p_i^{1-s} p_j^s\,ds = \Lambda(p_i, p_j)$ where $\Lambda(p_i, p_j)$ is the **logarithmic mean**:
$$\Lambda(p_i, p_j) = \begin{cases} p_i, & p_i = p_j, \\ \dfrac{p_i - p_j}{\ln p_i - \ln p_j} = p_j\,\dfrac{e^{x_i - x_j} - 1}{x_i - x_j}, & p_i \neq p_j. \end{cases}$$
With $\tilde{\Delta}^{(a)}_{ij} = \langle i | \Delta_a | j \rangle$:
$$D^2 C(Q)[\Delta_1, \Delta_2] = \frac{1}{b}\left(\sum_{i,j=1}^d \Lambda(p_i, p_j)\,\tilde{\Delta}^{(1)}_{ji}\,\tilde{\Delta}^{(2)}_{ij} - \left(\sum_i p_i \tilde{\Delta}^{(1)}_{ii}\right)\left(\sum_j p_j \tilde{\Delta}^{(2)}_{jj}\right)\right).$$

**Corollary (Strict Convexity Modulo $\mathbb{R}I$).** Writing $\bar{\Delta} = \Delta - \mathrm{Tr}(\rho(Q)\Delta)\,I$,
$$D^2 C(Q)[\Delta, \Delta] = \frac{1}{b}\int_0^1 \left\|\,\rho(Q)^{(1-s)/2}\,\bar{\Delta}\,\rho(Q)^{s/2}\,\right\|_{\mathrm{HS}}^2 ds \ge 0,$$
with equality if and only if $\bar{\Delta} = 0$, i.e., $\Delta \in \mathbb{R}I$ (pure cash numéraire).

**Corollary (Logarithmic vs. Symmetrized Curvature).** Because $\Lambda(p_i, p_j) < \frac{p_i + p_j}{2}$ strictly whenever $p_i \neq p_j$, a non-commuting observable connecting distinct eigenspaces of $Q$ satisfies:
$$\mathrm{Var}_{\mathrm{BKM}, \rho}(\Delta) < \mathrm{Var}_{\mathrm{sym}, \rho}(\Delta) := \mathrm{Tr}(\rho \Delta^2) - \mathrm{Tr}(\rho \Delta)^2.$$

---

## 2. Accounting Invariants, Two-Sided Execution Envelope & Commuting Limit

### 2.1 Identity Gauge Invariance & Cash Telescoping
1. **Identity Gauge Invariance:** For every $c \in \mathbb{R}$,
   $$C(Q + cI) = b\ln\mathrm{Tr}\!\left(e^{c/b}e^{Q/b}\right) = C(Q) + c, \qquad \rho(Q + cI) = \rho(Q).$$
   Buying $cI$ (which pays $c\,\mathrm{Tr}(I\tau) = c$ under any settlement state $\tau \in \mathcal{D}(\mathcal{H})$) always costs $c$, and adding/removing scalar cash shifts leaves all state prices unchanged.
2. **Exact Cash Telescoping (Path Independence):** For fixed $b$ and any trade path $\Delta Q_1, \dots, \Delta Q_T$ with $Q_t = Q_{t-1} + \Delta Q_t$:
   $$\sum_{t=1}^T \left(C(Q_t) - C(Q_{t-1})\right) = C(Q_T) - C(Q_0).$$

### 2.2 Theorem 2.1: Two-Sided Non-Commutative Execution Envelope
For any inventory $Q$ and Hermitian bundle $\Delta Q$:
$$\underbrace{\mathrm{Tr}\!\left(\rho(Q)\,\Delta Q\right)}_{\text{Peierls–Bogoliubov Lower Bound}} \;\le\; C(Q + \Delta Q) - C(Q) \;\le\; \underbrace{b\ln \mathrm{Tr}\!\left(\rho(Q)\,e^{\Delta Q / b}\right)}_{\text{Golden–Thompson Upper Bound}}.$$
- The lower bound follows from convexity of $C$ (and guarantees nonnegative slippage $C(Q+\Delta Q)-C(Q)-\mathrm{Tr}(\rho(Q)\Delta Q) \ge 0$).
- The upper bound follows directly from the **Golden–Thompson inequality** $\mathrm{Tr}(e^{(Q+\Delta Q)/b}) \le \mathrm{Tr}(e^{Q/b} e^{\Delta Q/b})$, with equality when $[Q, \Delta Q] = 0$.

### 2.3 Commuting LMSR Limit
When $Q_0$ and all trades $\{\Delta Q_t\}$ mutually commute in an orthonormal basis $\{|i\rangle\}_{i=1}^d$ with eigenvalues $q_i$:
$$C(Q) = b \ln \sum_{i=1}^d e^{q_i / b}, \qquad \rho(Q) = \sum_{i=1}^d \frac{e^{q_i/b}}{\sum_j e^{q_j/b}}\,|i\rangle\langle i|,$$
recovering Robin Hanson's classical Logarithmic Market Scoring Rule (LMSR) identically.

---

## 3. Settlement-Qualified Loss Bounds & Arbitrage Characterization

### 3.1 Theorem 3.1: Klein Relative-Entropy Identity & Loss Bounds
Suppose the AMM initializes at $Q_0$ (with prior Gibbs state $\rho_0 = \rho(Q_0)$), collects all trade charges $C(Q_T) - C(Q_0)$, and settles against a **qualified** settlement state $\tau \in \mathcal{D}(\mathcal{H})$ paying linear payoff $\mathrm{Tr}((Q_T - Q_0)\tau)$. Using $\ln \rho(Q) = \frac{Q - C(Q)I}{b}$ and $\mathrm{Tr}(\tau) = 1$:
$$\mathrm{Tr}(\tau Q) - C(Q) = b\,\mathrm{Tr}\!\left(\tau \ln \rho(Q)\right).$$
Subtracting at $Q_T$ and $Q_0$ yields the **exact dealer loss identity**:
$$L(Q_T, \tau) := \mathrm{Tr}((Q_T - Q_0)\tau) - \left(C(Q_T) - C(Q_0)\right) = b\,D(\tau \,\|\, \rho_0) - b\,D(\tau \,\|\, \rho(Q_T)),$$
where $D(\tau \,\|\, \rho) = \mathrm{Tr}(\tau(\ln\tau - \ln\rho)) \ge 0$ is Umegaki quantum relative entropy.

By **Klein's inequality** ($D(\tau \,\|\, \rho(Q_T)) \ge 0$, with equality iff $\rho(Q_T) = \tau$):
1. **Sharper Fixed-State Loss Bound:**
   $$\sup_{Q_T \in \mathcal{H}_{\mathrm{Herm}}} L(Q_T, \tau) = b\,D(\tau \,\|\, \rho_0) = b\left(-S_{\mathrm{vN}}(\tau) - \mathrm{Tr}(\tau \ln \rho_0)\right).$$
2. **Uniform Pointwise Loss Bound (for $\rho_0 = I/d$, $Q_0 = 0$):**
   $$L(Q_T, \tau) \le b\left(\ln d - S_{\mathrm{vN}}(\tau)\right) \le b\ln d.$$
3. **General Prior Uniform Bound:**
   $$\sup_{\tau \in \mathcal{D}(\mathcal{H}),\,Q_T} L(Q_T, \tau) = b\ln\!\left(\frac{1}{\lambda_{\min}(\rho_0)}\right).$$

### 3.2 Optimal Arbitrage Theorem
Given a calibrated target density matrix $\rho_{\mathrm{true}} \in \mathcal{D}_+(\mathcal{H})$, an arbitrageur maximizing $\mathrm{Tr}(\rho_{\mathrm{true}}\Delta Q) - (C(Q+\Delta Q)-C(Q))$ achieves the unique global optimum (modulo $\mathbb{R}I$) at:
$$\Delta Q^* = b\ln \rho_{\mathrm{true}} - Q + cI \quad\Longrightarrow\quad \rho(Q + \Delta Q^*) = \rho_{\mathrm{true}}.$$

---

## 4. Convex Quantum LS-LMSR & Per-Round Depth Adaptation

### 4.1 Path-Independence Requirement & Audit Guardrails
Ad-hoc rescaling of $Q_{\mathrm{state}} \leftarrow (b_{\mathrm{new}}/b_{\mathrm{old}})Q_{\mathrm{state}}$ after round execution breaks path independence and creates unbounded dealer loss under adversarial roundtrip trajectories if settlement liabilities diverge from the pricing state. Therefore, the verified reference suite removes stateful rescaling from adaptive AMMs and enforces strict invariants across [`QuantumAMM`](file:///home/antigravity/quantum_amm_qbs/quantum_market.py#L718-L884), [`QuantumLSLMSR`](file:///home/antigravity/quantum_amm_qbs/quantum_market.py#L887-L956), and [`AdaptiveKrylovQuantumAMM`](file:///home/antigravity/quantum_amm_qbs/quantum_market.py#L977-L1181):
1. Strict $(d, d)$ shape, finiteness, and Hermiticity validation on all `Q0`, `delta_Q`, and observable inputs.
2. Strict PSD trace-one validation on every settlement density matrix $\tau \in \mathcal{D}(\mathcal{H})$ in `settlement_loss(tau)`.
3. Exact finite-$b$ execution sizing via [`QuantumAMM.solve_shares_for_budget`](file:///home/antigravity/quantum_amm_qbs/quantum_market.py#L802-L835) inside round-based desks (`SwarmDesk`), where each causal tick seeds a bounded fresh round AMM before quotes.

### 4.2 Theorem 4.1: Convex, Path-Independent Quantum LS-LMSR (`QuantumLSLMSR` & `AdaptiveKrylovQuantumAMM`)
To obtain dynamic liquidity depth **without** losing path independence or breaking liability accounting, lift Othman–Sandholm–Pennock–Reeves LS-LMSR to $\mathcal{H}_{\mathrm{Herm}}(d)$ using the perspective of $\ln \mathrm{Tr}(e^X)$:
$$C_{\mathrm{QLS}}(Q) := b(Q)\,\ln\mathrm{Tr}\!\left(e^{Q / b(Q)}\right), \qquad b(Q) := b_0 + \alpha\,\mathrm{Tr}(Q) > 0, \quad b_0 > 0,\, \alpha \ge 0.$$
1. **Joint Convexity & Exact Path Independence:** Because $(X, t) \mapsto t\ln\mathrm{Tr}(e^{X/t})$ is the perspective of a convex function, $C_{\mathrm{QLS}}$ is convex on $\{Q : b(Q) > 0\}$ and satisfies $\sum_t \Delta C_t = C_{\mathrm{QLS}}(Q_T) - C_{\mathrm{QLS}}(Q_0)$—tested directly under adversarial random non-commuting roundtrips in [`test_12_krylov_adversarial_roundtrip_solvency_and_n10_scaling`](file:///home/antigravity/quantum_amm_qbs/test_quantum_market.py#L311-L337).
2. **Exact Fréchet Price Operator & Entropic Overround:** Using $S_{\mathrm{vN}}(\rho) = \ln\mathrm{Tr}(e^{Q/b}) - \frac{\mathrm{Tr}(\rho Q)}{b}$,
   $$\nabla_Q C_{\mathrm{QLS}}(Q) = \rho(Q) + \alpha\,S_{\mathrm{vN}}(\rho(Q))\,I, \qquad \mathrm{Tr}\!\left(\nabla_Q C_{\mathrm{QLS}}(Q)\right) = 1 + \alpha\,d\,S_{\mathrm{vN}}(\rho(Q)).$$
3. **Uniform Worst-Case Dealer Loss Bound:** Because $\rho(Q) \in \mathcal{D}(\mathcal{H})$ implies $\ln\rho(Q) \preceq 0$ and $\tau \succeq 0$, $b(Q)\,\mathrm{Tr}(\tau\ln\rho(Q)) \le 0$ for every $Q$ with $b(Q) > 0$. Starting from $Q_0 = 0$ ($C_{\mathrm{QLS}}(0) = b_0 \ln d$):
   $$L_{\mathrm{QLS}}(Q, \tau) = \mathrm{Tr}(Q\tau) - \left(C_{\mathrm{QLS}}(Q) - b_0\ln d\right) = b_0\ln d + b(Q)\,\mathrm{Tr}(\tau\ln\rho(Q)) \le b_0\ln d$$
   uniformly—independent of how large $b(Q)$ grows!

---

## 5. Large-Basket Scaling ($n > 8$) & Operational Limits

- **Dense vs. Sparse Complexity & Extreme-Spread Stability:** Exact `eigh` scales as $O(d^3) = O(2^{3n})$, sub-millisecond for $n \le 8$ ($d \le 256$), while [`_log_mean_matrix`](file:///home/antigravity/quantum_amm_qbs/quantum_market.py#L691-L715) evaluates large eigenvalue spreads ($|\Delta x| \ge 1$) via stabilized difference ratios `(p_i - p_j) / dx` immune to `0 * inf = NaN`. For $n > 8$, [`AdaptiveKrylovQuantumAMM`](file:///home/antigravity/quantum_amm_qbs/quantum_market.py#L977-L1181) keeps $Q$ sparse (`csr_matrix`), evaluates $C_{\mathrm{QLS}}(Q)$ via reorthogonalized **Stochastic Lanczos Quadrature (SLQ)**, and computes $\mathrm{Tr}(\rho(Q)O)$ via spectrally shifted symmetric half-exponential action $y = \exp(\frac{1}{2}(Q/b - sI))v$ (`expm_multiply`) with Common Random Numbers (CRN) probes (`54.41 ms` per $n=10, d=1024$ trade).
- **Settlement Qualification Limit (Strict Requirement):** The $b\ln d$ and $b D(\tau \,\|\, \rho_0)$ dealer loss bounds hold **only if** all trade charges are collected in full and terminal settlement pays strictly $\mathrm{Tr}((Q_T - Q_0)\tau)$ for a valid PSD trace-one state $\tau \in \mathcal{D}(\mathcal{H})$. Paying simultaneous classical binary claims across non-commuting observables (e.g., $\Pi_{Z,+}=1$ AND $\Pi_{X,+}=1$ simultaneously on a bundle where $\lambda_{\max}(\Pi_{Z,+}+\Pi_{X,+}) = 1 + \frac{1}{\sqrt{2}} < 2$) violates the settlement assumption and breaks the dealer loss bound, while non-PSD or non-trace-one operators are rejected cleanly in [`test_11_settlement_qualification_and_hermiticity_guards_all_amms`](file:///home/antigravity/quantum_amm_qbs/test_quantum_market.py#L279-L309).
- **Collateral, Oracle & Calibration Requirements:** Live deployment further requires an admitted Hermitian claim space, explicit oracle settlement mapping to $\mathcal{D}(\mathcal{H})$, full collateralization of maximum bundle payout minus collected cash, and real out-of-sample tick calibration.

---

## 6. Executed Numerical Verification Summary (`run_verification.py`)

| Check / Metric | Observed Value | Criterion / Theoretical Bound |
|---|---|---|
| Deterministic qubit cases | `100` | $b = 10.0$, random Hermitian $Q_0, \Delta_1, \Delta_2$ |
| Max directional price FD error ($h=10^{-4}$) | `8.4803e-11` | $< 10^{-9}$ |
| Max BKM Hessian grad-FD error ($h=10^{-4}$) | `6.5218e-11` | $< 10^{-9}$ |
| Max BKM Hessian 2nd-order cost-FD error ($h=10^{-3}$) | `8.0816e-09` | $< 10^{-6}$ |
| Max cash-telescoping error | `0.0` | $< 10^{-12}$ |
| Max identity-gauge error | `3.5527e-15` | $< 10^{-13}$ |
| Max Klein relative-entropy identity error | `8.1601e-15` | $< 10^{-12}$ |
| Max sampled dealer loss | `1.532482` | $\le$ max fixed bound `4.943769` $\le 10 \ln 2 =$ `6.931472` |
| QLS-LMSR Fréchet gradient FD error | `0.0` | $< 10^{-7}$ |
| QLS-LMSR overround vs $\alpha d S_{\mathrm{vN}}(\rho)$ | `0.20679541397042933` vs `0.20679541397042944` | $\sim 10^{-16}$ agreement |
| QLS-LMSR sampled loss ($b_0=50$, adapted $b=54.4$) | `4.393349` | $\le b_0 \ln 4 =$ `69.314718` |
| Sparse Krylov trade time ($n=10, d=1024$) | `54.41 ms` | Sub-100 ms (`exec_cost = 2.9663 <= 346.5736`) |
