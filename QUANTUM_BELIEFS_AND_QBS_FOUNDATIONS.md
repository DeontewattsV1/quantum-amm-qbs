# Quantum Beliefs & Quantum Brier Score (QBS) Foundations

> **Scope & Epistemic Note:** This standalone foundations treatise establishes the non-commutative probability spaces, Lüders belief-updating mechanics, Quantum Brier Score (QBS) properness theory, Generalized Quantum Murphy Decomposition, $4\ln K$ constant-regret barycenter aggregation, and diluted $R\rho R$ quantum state tomography underlying the verified Python reference implementation in [`quantum_market.py`](file:///home/antigravity/quantum_amm_qbs/quantum_market.py). Density matrices provide a compact **quantum-inspired** mathematical model of contextual dependence and non-commuting order-book signals; these mathematical results do **not** imply that financial markets exhibit physical quantum mechanics or that any scoring rule automatically generates live trading alpha.

---

## 1. Beyond Kolmogorov: Contextual Beliefs & Non-Commuting Market Observables

### 1.1 Axiomatic Comparison: Classical vs. Non-Commutative Belief Spaces

| Structure | Classical Probability $(\Omega, \mathcal{F}, \mathbb{P})$ | Quantum Probability $(\mathcal{H}, \mathcal{P}(\mathcal{H}), \rho)$ |
|---|---|---|
| **Event Algebra** | Boolean $\sigma$-algebra $\mathcal{F}$ (distributive) | Orthomodular lattice of projectors $\mathcal{P}(\mathcal{H})$ ($\Pi = \Pi^\dagger = \Pi^2$, non-distributive when $[\Pi_A, \Pi_B] \neq 0$) |
| **Belief State** | Simplex vector $p \in \Delta_{d-1}$, $p_i \ge 0$, $\sum_i p_i = 1$ | Density matrix $\rho \in \mathcal{D}(\mathcal{H}) := \{\rho \in \mathbb{C}^{d \times d} : \rho = \rho^\dagger,\, \rho \succeq 0,\, \mathrm{Tr}(\rho)=1\}$ |
| **Observable / Payoff** | Real random variable $f: \Omega \to \mathbb{R}$ (all commute) | Hermitian operator $A = A^\dagger \in \mathcal{H}_{\mathrm{Herm}}(d)$ (non-commuting observables $[A, B] \neq 0$) |
| **Expected Value / Born Rule** | $\mathbb{E}_{\mathbb{P}}[f] = \sum_\omega p(\omega) f(\omega)$ | $\langle A \rangle_\rho = \mathrm{Tr}(\rho A)$ |
| **Evidence / Measurement Update** | Commutative Bayes rule $p(\omega \mid E) \propto p(\omega)\mathbb{I}_E(\omega)$ | Non-commutative Lüders instrument $\Phi_M(\rho) = \dfrac{\sqrt{M}\,\rho\,\sqrt{M}}{\mathrm{Tr}(M\rho)}$ for effect $0 \preceq M \preceq I$ |
| **Irreducible Uncertainty** | Shannon entropy $H(p) = -\sum_i p_i \ln p_i$ | von Neumann entropy $S_{\mathrm{vN}}(\rho) = -\mathrm{Tr}(\rho \ln \rho)$ |

For $n$ coupled binary prediction contracts, the composite Hilbert space is $\mathcal{H} = (\mathbb{C}^2)^{\otimes n}$ of dimension $d = 2^n$. A classical joint distribution $p \in \Delta_{d-1}$ embeds canonically as the diagonal (incoherent) density matrix $\rho_{\mathrm{cl}} = \mathrm{diag}(p)$. The extra degrees of freedom in $\mathcal{D}(\mathcal{H})$—specifically the complex off-diagonal entries $\rho_{ij}$ ($i \neq j$)—encode phase/context correlations across incompatible market regimes.

---

### 1.2 Theorem 1.1: Breakdown of the Law of Total Probability & Interference Term

Let $\Pi_A \in \mathcal{P}(\mathcal{H})$ be a target event projector and let $\{\Pi_{B,j}\}_{j=1}^m \subset \mathcal{P}(\mathcal{H})$ be an orthogonal resolution of the identity ($\sum_j \Pi_{B,j} = I$, $\Pi_{B,j}\Pi_{B,k} = \delta_{jk}\Pi_{B,j}$) representing a conditioning market context (e.g., liquidity regime).

- **Direct evaluation (no prior $B$-measurement):**
  $$P(A \mid \rho) = \mathrm{Tr}(\Pi_A \rho).$$
- **Sequential evaluation (unrevealed $B$-measurement followed by $A$):**
  Applying the non-selective Lüders channel $\mathcal{E}_B(\rho) = \sum_{j=1}^m \Pi_{B,j}\rho\,\Pi_{B,j}$ yields the classical Law of Total Probability (LTP) mixture:
  $$P_{\mathrm{LTP}}(A \text{ after } B \mid \rho) = \mathrm{Tr}\!\left(\Pi_A\,\mathcal{E}_B(\rho)\right) = \sum_{j=1}^m P(B_j \mid \rho)\,P(A \mid B_j, \rho).$$

Using $\Pi_A = I \Pi_A I = \sum_{j,k} \Pi_{B,j} \Pi_A \Pi_{B,k}$ and trace cyclicity:
$$\begin{aligned}
P(A \mid \rho) &= \sum_{j=1}^m \mathrm{Tr}(\Pi_{B,j}\Pi_A \Pi_{B,j}\rho) + \sum_{j \neq k} \mathrm{Tr}(\Pi_{B,j}\Pi_A \Pi_{B,k}\rho) \\
&= P_{\mathrm{LTP}}(A \text{ after } B \mid \rho) + \underbrace{\sum_{j < k} 2\,\mathrm{Re}\,\mathrm{Tr}\!\left(\Pi_{B,j}\,\Pi_A\,\Pi_{B,k}\,\rho\right)}_{\text{Quantum Interference Residual } \mathcal{I}_{A \mid B}(\rho)}.
\end{aligned}$$

**Corollary (Classical Commuting Reduction).** Whenever $[\Pi_A, \Pi_{B,j}] = 0$ for all $j$ (or $[\rho, \Pi_{B,j}] = 0$ for all $j$, as in diagonal classical beliefs), $\Pi_{B,j}\Pi_A\Pi_{B,k} = \Pi_A \Pi_{B,j}\Pi_{B,k} = 0$ for $j \neq k$, so $\mathcal{I}_{A \mid B}(\rho) \equiv 0$ and the classical Law of Total Probability holds identically.

---

### 1.3 Theorem 1.2: Order-of-Information Non-Commutativity & Canonical Verification

Consider two sequential market signals represented by Hermitian projectors $\Pi_1, \Pi_2 \in \mathcal{P}(\mathcal{H})$ with $[\Pi_1, \Pi_2] \neq 0$. Under sequential Lüders updating:
$$P(1 \to 2 \mid \rho) = \mathrm{Tr}(\Pi_1 \rho)\cdot \mathrm{Tr}\!\left(\Pi_2\,\frac{\Pi_1 \rho \Pi_1}{\mathrm{Tr}(\Pi_1\rho)}\right) = \mathrm{Tr}\!\left(\Pi_2 \Pi_1 \rho \Pi_1\right),$$
$$P(2 \to 1 \mid \rho) = \mathrm{Tr}\!\left(\Pi_1 \Pi_2 \rho \Pi_2\right).$$
Therefore the **order-of-information discrepancy** is:
$$P(1 \to 2 \mid \rho) - P(2 \to 1 \mid \rho) = \mathrm{Tr}\!\left(\rho\,\left(\Pi_1\Pi_2\Pi_1 - \Pi_2\Pi_1\Pi_2\right)\right),$$
which vanishes identically when $[\Pi_1, \Pi_2] = 0$ and is generically non-zero otherwise.

#### Canonical Qubit Benchmark: Price Momentum ($Z$) vs. Order-Book Liquidity ($X$)
Let a single binary contract carry non-commuting observables $M = \sigma_z$ (momentum/price polarity, $\Pi_{M,+} = |0\rangle\langle 0|$) and $L = \sigma_x$ (liquidity/order-flow shock, $\Pi_{L,+} = |+\rangle\langle +|$ with $|\langle 0 | + \rangle|^2 = \frac{1}{2}$), and take the coherent prior state:
$$\rho = \begin{pmatrix} 0.8 & 0.15 + 0.05i \\ 0.15 - 0.05i & 0.2 \end{pmatrix} \in \mathcal{D}(\mathbb{C}^2).$$
Since $\det(\rho) = 0.16 - (0.15^2 + 0.05^2) = 0.135 > 0$, $\rho \succ 0$. Computing both orders analytically and via [`sequential_luders_joint`](file:///home/antigravity/quantum_amm_qbs/quantum_market.py#L254-L268):
1. **Momentum then Liquidity ($M_+ \to L_+$):**
   - $P(M=+) = \rho_{00} = 0.800$, post-state $\rho_{|M_+} = |0\rangle\langle 0|$.
   - $P(L=+ \mid M=+) = |\langle + | 0 \rangle|^2 = 0.500$, post-state $\rho_{|M_+ \to L_+} = |+\rangle\langle +|$.
   - Joint probability: $P(M_+ \to L_+) = 0.800 \times 0.500 = \mathbf{0.400}$.
   - Subsequent momentum probe: $P(M=+ \text{ after } M_+ \to L_+) = |\langle 0 | + \rangle|^2 = \mathbf{0.500}$.
2. **Liquidity then Momentum ($L_+ \to M_+$):**
   - $P(L=+) = \langle + | \rho | + \rangle = \frac{1}{2} + \mathrm{Re}(\rho_{01}) = 0.500 + 0.150 = 0.650$, post-state $\rho_{|L_+} = |+\rangle\langle +|$.
   - $P(M=+ \mid L=+) = |\langle 0 | + \rangle|^2 = 0.500$, post-state $\rho_{|L_+ \to M_+} = |0\rangle\langle 0|$.
   - Joint probability: $P(L_+ \to M_+) = 0.650 \times 0.500 = \mathbf{0.325}$.
   - Subsequent momentum probe: $P(M=+ \text{ after } L_+ \to M_+) = |\langle 0 | 0 \rangle|^2 = \mathbf{1.000}$.

> **Epistemic Clarification (Classical Memory & Physical Hardware):** [`ClassicalContextMemoryModel`](file:///home/antigravity/quantum_amm_qbs/quantum_market.py#L358-L385) explicitly reproduces the exact order-effect probabilities $P(M_+ \to L_+) = 0.400$ vs. $P(L_+ \to M_+) = 0.325$ using classical path-dependent transitions alone—proving that order-of-information effects do not establish physical quantum mechanics. Conversely, simulated Bell–CHSH ($|S| = 2.8284 > 2$ on $|\Phi^+\rangle$ vs. $1.4142 \le 2$ classically, [`bell_chsh_correlator`](file:///home/antigravity/quantum_amm_qbs/quantum_market.py#L295-L322)) and Leggett–Garg ($K_3 = 1.5000 > 1$, [`leggett_garg_k3`](file:///home/antigravity/quantum_amm_qbs/quantum_market.py#L325-L355)) illustrate mathematical quantum vs. classical local/macrorealist bounds in linear algebra; genuine empirical violation of local realism or macrorealism requires physical measurements on actual quantum hardware or controlled physical experiments rather than classical CPU matrix arithmetic.

---

### 1.4 Order-Book Microstructure Embedding & Robertson–Schrödinger Uncertainty

For a coupled two-contract system ($d = 4$, $\mathcal{H} = \mathbb{C}^2 \otimes \mathbb{C}^2$) expanded in the 16-element Pauli basis $\{\sigma_\mu \otimes \sigma_\nu\}_{\mu,\nu \in \{I, X, Y, Z\}}$,
$$\rho = \frac{1}{4} \sum_{\mu,\nu \in \{I, X, Y, Z\}} r_{\mu\nu}\,(\sigma_\mu \otimes \sigma_\nu), \qquad r_{\mu\nu} = \mathrm{Tr}\!\left(\rho\,(\sigma_\mu \otimes \sigma_\nu)\right) \in [-1, 1],$$
we assign the 15 traceless coordinates to causal trailing-window order-book statistics:

| Pauli Basis Element | Microstructure Proxy | Operational Meaning |
|---|---|---|
| $Z_A, Z_B$ | Vig-free mid-price polarity $2p_{\mathrm{mid}} - 1$ | Marginal settlement consensus probability |
| $X_A, X_B$ | Signed order-book imbalance $\frac{V_{\mathrm{bid}} - V_{\mathrm{ask}}}{V_{\mathrm{bid}} + V_{\mathrm{ask}}}$ | Aggressive liquidity / taker pressure |
| $Y_A, Y_B$ | Normalized short-horizon drift $\tanh(\Delta p / \sigma_{\Delta p})$ | Instantaneous belief phase rotation |
| $Z_A Z_B$ | Rolling correlation of mid-price polarities | Classical joint outcome co-movement |
| $X_A X_B,\, Y_A Y_B$ | Simultaneous OBI & drift cross-correlations | Cross-book shock coherence |
| $X_A Y_B - Y_A X_B$ | Lagged cross-correlation $\mathrm{Corr}(\mathrm{OBI}_{A,t-1}, \Delta p_{B,t}) - \dots$ | Chiral lead-lag / order-of-news asymmetry |
| $X_A Z_B, Z_A X_B, Y_A Z_B, Z_A Y_B$ | Cross-market flow-to-price & momentum-to-level couplings | Contextual spillover across books |

On each qubit, the Robertson uncertainty relation imposes a fundamental tradeoff between price-level precision ($Z$) and order-flow precision ($X$):
$$\sigma_\rho(Z)\,\sigma_\rho(X) \ge \frac{1}{2}\left|\mathrm{Tr}(\rho\,[Z, X])\right| = \left|\mathrm{Tr}(\rho\,Y)\right|.$$
Notice that empirical sample moments $\hat{r}_{\mu\nu}$ estimated from asynchronous ticks frequently lie outside the quantum state cone ($\rho_{\mathrm{raw}}$ has negative eigenvalues), motivating constrained PSD projection or $R\rho R$ Maximum-Likelihood Tomography (§5).

---

## 2. The Two Formulations of Quantum Brier Score (QBS)

A critical distinction—often conflated in informal treatments—separates **state-target scoring** over density matrices from **discrete measurement-outcome scoring** over POVM clicks.

### 2.1 Hilbert–Schmidt State-Target QBS ($\mathrm{QBS}_{\mathrm{HS}}$)

Given a predicted density matrix $\rho \in \mathcal{D}(\mathcal{H})$ and a realized state / settlement density matrix $\tau \in \mathcal{D}(\mathcal{H})$:
$$\mathrm{QBS}_{\mathrm{HS}}(\rho, \tau) := \|\rho - \tau\|_{\mathrm{HS}}^2 = \mathrm{Tr}\!\left[(\rho - \tau)^2\right] = \mathrm{Tr}(\rho^2) + \mathrm{Tr}(\tau^2) - 2\,\mathrm{Tr}(\rho\tau).$$

**Proposition 2.1 (Range & Fidelity Reduction).**
1. $0 \le \mathrm{QBS}_{\mathrm{HS}}(\rho, \tau) \le 2$, with $\mathrm{QBS}_{\mathrm{HS}} = 0 \iff \rho = \tau$ and $\mathrm{QBS}_{\mathrm{HS}} = 2 \iff \rho\tau = 0$ with both pure.
2. When $\tau = |\psi\rangle\langle\psi|$ is pure, $\mathrm{Tr}(\rho\tau) = \langle\psi|\rho|\psi\rangle = F(\rho, \psi)$ (Uhlmann fidelity squared), giving $\mathrm{QBS}_{\mathrm{HS}}(\rho, \psi) = 1 + \mathrm{Tr}(\rho^2) - 2\langle\psi|\rho|\psi\rangle$.

**Theorem 2.2 (Bregman Representation & Strict Properness of $\mathrm{QBS}_{\mathrm{HS}}$).**
Define the strictly convex negative linear entropy $G(\rho) := \mathrm{Tr}(\rho^2) = 1 - S_L(\rho)$ on $\mathcal{D}(\mathcal{H})$. Its Bregman divergence is:
$$D_G(\tau \,\|\, \rho) = G(\tau) - G(\rho) - \mathrm{Tr}\!\left(\nabla G(\rho)\,(\tau - \rho)\right) = \mathrm{Tr}(\tau^2) - \mathrm{Tr}(\rho^2) - 2\,\mathrm{Tr}(\rho(\tau - \rho)) = \mathrm{QBS}_{\mathrm{HS}}(\rho, \tau).$$
For any ensemble of target states $\tau \sim \mathcal{P}$ with barycenter $\bar{\tau} = \mathbb{E}[\tau] \in \mathcal{D}(\mathcal{H})$ and any reported $\rho \in \mathcal{D}(\mathcal{H})$, the expected score satisfies the **exact regret identity**:
$$\mathbb{E}\!\left[\mathrm{QBS}_{\mathrm{HS}}(\rho, \tau)\right] = \underbrace{\mathrm{Tr}\!\left[(\rho - \bar{\tau})^2\right]}_{\text{Truthful-report regret } \ge 0} + \underbrace{\left(\mathbb{E}[\mathrm{Tr}(\tau^2)] - \mathrm{Tr}(\bar{\tau}^2)\right)}_{\text{Irreducible ensemble variance}}.$$
**Proof.** Expand $\mathbb{E}[\mathrm{Tr}((\rho-\tau)^2)] = \mathrm{Tr}(\rho^2) - 2\mathrm{Tr}(\rho\bar{\tau}) + \mathbb{E}[\mathrm{Tr}(\tau^2)]$, add and subtract $\mathrm{Tr}(\bar{\tau}^2)$, and factor $\mathrm{Tr}(\rho^2) - 2\mathrm{Tr}(\rho\bar{\tau}) + \mathrm{Tr}(\bar{\tau}^2) = \mathrm{Tr}[(\rho-\bar{\tau})^2]$. Since $\|\rho - \bar{\tau}\|_{\mathrm{HS}}^2 = 0 \iff \rho = \bar{\tau}$, $\mathrm{QBS}_{\mathrm{HS}}$ is **strictly proper** on $\mathcal{D}(\mathcal{H})$. $\square$

---

### 2.2 POVM Measurement-Outcome QBS ($\mathrm{QBS}_{\mathrm{POVM}}$) & IC-POVM Criterion

When a single trial returns only a discrete outcome click $k \in \{1, \dots, M\}$ from a Positive Operator-Valued Measure $\{E_m\}_{m=1}^M$ ($E_m \succeq 0$, $\sum_{m=1}^M E_m = I$), the predicted outcome distribution is $p_m(\rho) = \mathrm{Tr}(\rho E_m)$ and the **POVM Brier Score** is:
$$\mathrm{QBS}_{\mathrm{POVM}}(\rho, k \mid \{E_m\}) := \sum_{m=1}^M \left(\mathrm{Tr}(\rho E_m) - \delta_{mk}\right)^2.$$

**Theorem 2.3 (POVM Regret & Informational Completeness Criterion).**
If outcomes $k$ are drawn from true state $\bar{\tau}$ via Born probabilities $p_m(\bar{\tau}) = \mathrm{Tr}(\bar{\tau} E_m)$, then:
$$\mathbb{E}_{k \sim \bar{\tau}}\!\left[\mathrm{QBS}_{\mathrm{POVM}}(\rho, k)\right] - \mathbb{E}_{k \sim \bar{\tau}}\!\left[\mathrm{QBS}_{\mathrm{POVM}}(\bar{\tau}, k)\right] = \sum_{m=1}^M \left[\mathrm{Tr}\!\left((\rho - \bar{\tau}) E_m\right)\right]^2.$$
Consequently, $\mathrm{QBS}_{\mathrm{POVM}}$ is **strictly proper** on all of $\mathcal{D}(\mathcal{H})$ **if and only if** $\mathrm{span}_{\mathbb{R}}\{E_1, \dots, E_M\} = \mathcal{H}_{\mathrm{Herm}}(d)$, i.e., $\{E_m\}$ is an **Informationally Complete POVM (IC-POVM)**.

#### Exact Canonical Equivalence Ratio ($1/9$) for the Single-Qubit IC Pauli POVM
Consider the 6-outcome qubit IC Pauli POVM $E_{a,\pm} = \frac{1}{6}(I \pm \sigma_a)$ for $a \in \{X, Y, Z\}$ (equivalently, choosing axis $a \in \{X,Y,Z\}$ uniformly at random and measuring $\pm$). Writing $\rho - \bar{\tau} = \frac{1}{2}(\mathbf{r} - \mathbf{s})\cdot \boldsymbol{\sigma}$:
$$\mathrm{Tr}\!\left((\rho - \bar{\tau})E_{a,\pm}\right) = \pm \frac{1}{6}(r_a - s_a),$$
$$\mathrm{Regret}_{\mathrm{IC\text{-}Pauli}}(\rho, \bar{\tau}) = \sum_{a \in \{X,Y,Z\}} 2\left(\frac{r_a - s_a}{6}\right)^2 = \frac{1}{18}\|\mathbf{r} - \mathbf{s}\|_2^2 = \frac{1}{9}\|\rho - \bar{\tau}\|_{\mathrm{HS}}^2 = \frac{1}{9}\,\mathrm{Regret}_{\mathrm{HS}}(\rho, \bar{\tau}).$$
In [`test_06_ic_pauli_povm_regret_1_9_ratio_and_shot_scoring`](file:///home/antigravity/quantum_amm_qbs/test_quantum_market.py#L116-L130) and [`run_verification.py`](file:///home/antigravity/quantum_amm_qbs/run_verification.py#L123-L166), choosing $\|\rho - \bar{\tau}\|_{\mathrm{HS}}^2 = 0.15$ yields $\mathrm{Regret}_{\mathrm{HS}} = 0.15$ and $\mathrm{Regret}_{\mathrm{IC\text{-}Pauli}} = 0.15 / 9 = 0.016666666666666666$ identically.

---

### 2.3 The Diagonal-Outcome Collapse Theorem (Why Classical Binary Settlement Penalizes Off-Diagonal Coherence)

Suppose a binary prediction market settles solely on classical computational-basis outcomes $z \in \{0, \dots, d-1\}$ represented by diagonal projectors $\Pi_z = |z\rangle\langle z|$ with distribution $q_z = \mathbb{P}(Z=z)$. Then the ensemble target barycenter is purely diagonal: $\bar{\tau} = \sum_z q_z |z\rangle\langle z| = \mathrm{diag}(q)$. Applying Theorem 2.2:
$$\mathbb{E}_{z \sim q}\!\left[\mathrm{QBS}_{\mathrm{HS}}(\rho, |z\rangle\langle z|)\right] = \sum_{z=0}^{d-1} (\rho_{zz} - q_z)^2 + \underbrace{\sum_{i \neq j} |\rho_{ij}|^2}_{\|\rho - \mathrm{diag}(\rho)\|_{\mathrm{HS}}^2 \ge 0} + \left(1 - \sum_z q_z^2\right).$$
**Operational Consequence:** Under pure computational-basis settlement without IC-POVM context probes, ANY nonzero off-diagonal coherence in $\rho$ adds a strictly positive penalty $\|\rho_{\mathrm{off}}\|_{\mathrm{HS}}^2$ to $\mathrm{QBS}_{\mathrm{HS}}$. Therefore:
1. Off-diagonal coherence can only improve expected score when either (a) outcomes are evaluated via an **IC-POVM** $\{E_m\}$ across multiple non-commuting market contexts (`qbs_povm_expected`), or (b) the target is a full **state/contextual settlement** $\tau \in \mathcal{D}(\mathcal{H})$ (`qbs_hs`).
2. On classical binary-only backtests, [`SwarmDesk`](file:///home/antigravity/quantum_amm_qbs/quantum_market.py#L1424-L1698) tracks diagonal classical [`bs_classical_outcome`](file:///home/antigravity/quantum_amm_qbs/quantum_market.py#L392-L397) ($\mathrm{BS}_{\mathrm{diag}}$) for Scout reweighting, causal skill gating, and [`diebold_mariano_test`](file:///home/antigravity/quantum_amm_qbs/quantum_market.py#L461-L484) separately from $\mathrm{QBS}_{\mathrm{HS}}$ and $\mathrm{QBS}_{\mathrm{POVM}}$.

---

## 3. Exact Generalized Quantum Murphy Decomposition

Classical Brier decompositions often implicitly assume binary/pure targets and exact discrete forecast binning. Removing both assumptions yields an exact identity holding to machine precision for arbitrary mixed target sequences $\{\tau_t\}_{t=1}^N \subset \mathcal{D}(\mathcal{H})$ and arbitrary forecast partitions $\{B_k\}_{k=1}^K$ of $\{1, \dots, N\}$ with $n_k = |B_k|$, $w_k = n_k / N$, $\bar{\rho}_k = \frac{1}{n_k}\sum_{t \in B_k}\rho_t$, $\bar{\tau}_k = \frac{1}{n_k}\sum_{t \in B_k}\tau_t$, and $\bar{\tau} = \frac{1}{N}\sum_{t=1}^N \tau_t$.

**Theorem 3.1 (Exact Generalized Quantum Murphy Identity).**
$$\begin{aligned}
\overline{\mathrm{QBS}}_{\mathrm{HS}} := \frac{1}{N}\sum_{t=1}^N \mathrm{Tr}\!\left[(\rho_t - \tau_t)^2\right] &= \underbrace{\sum_{k=1}^K w_k\,\mathrm{Tr}\!\left[(\bar{\rho}_k - \bar{\tau}_k)^2\right]}_{\text{Quantum Reliability (Calibration)}} - \underbrace{\sum_{k=1}^K w_k\,\mathrm{Tr}\!\left[(\bar{\tau}_k - \bar{\tau})^2\right]}_{\text{Quantum Resolution (Discrimination)}} \\
&\quad + \underbrace{\left(\frac{1}{N}\sum_{t=1}^N \mathrm{Tr}(\tau_t^2) - \mathrm{Tr}(\bar{\tau}^2)\right)}_{\text{Generalized Quantum Uncertainty}} + \underbrace{\frac{1}{N}\sum_{k=1}^K \sum_{t \in B_k}\left[\mathrm{Tr}(\delta\rho_t^2) - 2\,\mathrm{Tr}(\delta\rho_t\,\delta\tau_t)\right]}_{\text{Within-Bin Dispersion Residual}},
\end{aligned}$$
where $\delta\rho_t := \rho_t - \bar{\rho}_k$ and $\delta\tau_t := \tau_t - \bar{\tau}_k$.

**Special Cases:**
1. **Exact forecast grouping** ($\rho_t = \bar{\rho}_k$ on each $B_k$): $\delta\rho_t = 0$, so Within-Bin Dispersion vanishes **identically**.
2. **Pure targets** ($\mathrm{Tr}(\tau_t^2) = 1$ for all $t$): Generalized Quantum Uncertainty simplifies to the linear entropy $S_L(\bar{\tau}) = 1 - \mathrm{Tr}(\bar{\tau}^2)$. For mixed targets ($\mathrm{Tr}(\tau_t^2) < 1$), using $1 - \mathrm{Tr}(\bar{\tau}^2)$ overstates uncertainty by $\frac{1}{N}\sum_t S_L(\tau_t)$!

*(Verified in [`quantum_murphy_decomposition`](file:///home/antigravity/quantum_amm_qbs/quantum_market.py#L506-L558): mixed-target exact grouping achieves `identity_error = 2.22e-16`.)*

---

## 4. Barycenter Aggregation, Diversity Bonus & $4 \ln K$ Constant Regret

Suppose $K$ forecasters produce density matrices $\rho_{t,1}, \dots, \rho_{t,K} \in \mathcal{D}(\mathcal{H})$ weighted by $w_t \in \Delta_{K-1}$, and aggregate via the weighted arithmetic mean $\bar{\rho}_{w_t} = \sum_{k=1}^K w_{t,k}\rho_{t,k} \in \mathcal{D}(\mathcal{H})$.

### 4.1 Theorem 4.1: Quantum Krogh–Vedelsby Ambiguity Identity
For every trial $t$ and every settlement state $\tau_t \in \mathcal{D}(\mathcal{H})$,
$$\sum_{k=1}^K w_{t,k}\,\mathrm{QBS}_{\mathrm{HS}}(\rho_{t,k}, \tau_t) - \mathrm{QBS}_{\mathrm{HS}}(\bar{\rho}_{w_t}, \tau_t) = \sum_{k=1}^K w_{t,k}\,\|\rho_{t,k} - \bar{\rho}_{w_t}\|_{\mathrm{HS}}^2 \ge 0.$$
**Proof.** Expand $\mathrm{Tr}((\rho_{t,k}-\tau_t)^2) = \mathrm{Tr}(\rho_{t,k}^2) - 2\mathrm{Tr}(\rho_{t,k}\tau_t) + \mathrm{Tr}(\tau_t^2)$. Taking the $w$-weighted average eliminates the linear cross-term against $-2\mathrm{Tr}(\bar{\rho}_{w_t}\tau_t)$ and leaves $\sum_k w_{t,k}\mathrm{Tr}(\rho_{t,k}^2) - \mathrm{Tr}(\bar{\rho}_{w_t}^2) = \sum_k w_{t,k}\mathrm{Tr}((\rho_{t,k}-\bar{\rho}_{w_t})^2)$, completely independent of $\tau_t$. $\square$

Notice two immediate structural consequences:
1. $\bar{\rho}_{w_t}$ is the **unique Hilbert–Schmidt Fréchet barycenter** minimizing $\sum_k w_{t,k}\,\mathrm{QBS}_{\mathrm{HS}}(\sigma, \rho_{t,k})$ over $\sigma \in \mathcal{D}(\mathcal{H})$.
2. The ensemble **strictly outperforms** the weighted-average individual QBS on every round by the **Quantum Ensemble Ambiguity** $\sum_k w_{t,k}\|\rho_{t,k} - \bar{\rho}_{w_t}\|_{\mathrm{HS}}^2$.

### 4.2 Theorem 4.2: $\frac{1}{4}$-Exp-Concavity & $4 \ln K$ Time-Independent Regret

Consider the exponentiated-gradient (Vovk Aggregating) update on realized QBS losses $\ell_{t,k} = \mathrm{QBS}_{\mathrm{HS}}(\rho_{t,k}, \tau_t)$ (or classical diagonal $\mathrm{BS}_{\mathrm{diag}} \in [0, 2]$ on computational-basis outcomes):
$$w_{t+1, k} = \frac{w_{t,k}\,e^{-\eta\,\ell_{t,k}}}{\sum_{j=1}^K w_{t,j}\,e^{-\eta\,\ell_{t,j}}}, \qquad w_{1,k} = \frac{1}{K}.$$

**Theorem 4.2 (Constant $O(\ln K)$ Regret).** For any learning rate $0 < \eta \le \frac{1}{4}$, the loss $\rho \mapsto \mathrm{QBS}_{\mathrm{HS}}(\rho, \tau)$ is $\eta$-exp-concave on $\mathcal{D}(\mathcal{H})$, and the barycenter sequence $\bar{\rho}_{w_t} = \sum_{k=1}^K w_{t,k}\rho_{t,k}$ satisfies, for ALL $T \ge 1$ and ANY adversarial sequence $\{\tau_t\}_{t=1}^T \subset \mathcal{D}(\mathcal{H})$:
$$\sum_{t=1}^T \mathrm{QBS}_{\mathrm{HS}}(\bar{\rho}_{w_t}, \tau_t) - \min_{k \in \{1,\dots,K\}} \sum_{t=1}^T \mathrm{QBS}_{\mathrm{HS}}(\rho_{t,k}, \tau_t) \le \frac{\ln K}{\eta}.$$
At the optimal rate $\eta = \frac{1}{4}$, the cumulative regret is bounded uniformly in $T$ by **$4\ln K$** (`5.5452` for $K=4$ scouts in `SwarmDesk`; improving sharply over the generic $O(\sqrt{T \ln K})$ Hedge bound).

**Proof.** Let $g_t(\rho) = e^{-\eta \|\rho - \tau_t\|_{\mathrm{HS}}^2}$. Along any Hermitian trace-zero tangent direction $u$ ($\|u\|_{\mathrm{HS}} = 1$), the second directional derivative is:
$$D^2 g_t(\rho)[u,u] = 2\eta\,e^{-\eta \|\rho - \tau_t\|_{\mathrm{HS}}^2}\left(2\eta\,\langle \rho - \tau_t, u \rangle_{\mathrm{HS}}^2 - \|u\|_{\mathrm{HS}}^2\right).$$
By Cauchy–Schwarz and Proposition 2.1, $\langle \rho - \tau_t, u \rangle_{\mathrm{HS}}^2 \le \|\rho - \tau_t\|_{\mathrm{HS}}^2 \le 2$. Hence for $\eta \le \frac{1}{4}$, $2\eta\,\|\rho-\tau_t\|_{\mathrm{HS}}^2 \le 2(\frac{1}{4})(2) = 1$, so $D^2 g_t(\rho)[u, u] \le 0$ everywhere on $\mathcal{D}(\mathcal{H})$, proving $g_t$ is globally concave. By Jensen's inequality,
$$e^{-\eta\,\mathrm{QBS}_{\mathrm{HS}}(\bar{\rho}_{w_t}, \tau_t)} = g_t(\bar{\rho}_{w_t}) \ge \sum_{k=1}^K w_{t,k}\,g_t(\rho_{t,k}) = \sum_{k=1}^K w_{t,k}\,e^{-\eta \ell_{t,k}}.$$
Taking $-\frac{1}{\eta}\ln(\cdot)$ and telescoping $\prod_{t=1}^T \sum_k w_{t,k} e^{-\eta \ell_{t,k}} = \sum_{k=1}^K \frac{1}{K} e^{-\eta \sum_{t=1}^T \ell_{t,k}} \ge \frac{1}{K} e^{-\eta \min_k \sum_{t=1}^T \ell_{t,k}}$ yields the exact bound $\frac{\ln K}{\eta}$. $\square$

---

## 5. Diluted $R\rho R$ Maximum-Likelihood Quantum State Tomography

Because raw empirical Pauli moments $\hat{r}_{\mu\nu}$ from finite order-book windows can yield a non-PSD operator $\rho_{\mathrm{raw}}$, [`diluted_r_rho_r_tomography`](file:///home/antigravity/quantum_amm_qbs/quantum_market.py#L565-L616) evaluates non-negative empirical IC-POVM frequencies $f_m \propto \max(\epsilon, \mathrm{Tr}(\rho_{\mathrm{raw}} E_m))$ and maximizes the multinomial log-likelihood $\mathcal{L}(\rho) = \sum_m f_m \ln \mathrm{Tr}(\rho E_m)$ over $\mathcal{D}(\mathcal{H})$ via the vectorized **Diluted $R\rho R$ fixed-point iteration** (Řeháček, Hradil, Knill, Lvovsky 2007):
$$R(\rho^{(k)}) = \sum_{m=1}^M \frac{f_m}{\mathrm{Tr}(\rho^{(k)} E_m)}\,E_m, \qquad \mathcal{T}_a(\rho^{(k)}) = \frac{\big((1-a)I + a R(\rho^{(k)})\big)\,\rho^{(k)}\,\big((1-a)I + a R(\rho^{(k)})\big)}{\mathrm{Tr}(\cdots)},$$
with dilution parameter $a \in (0, 1]$ (default $a = 0.5$) guaranteeing Hermiticity, unit trace, and strict positive semi-definiteness at every iteration without eigenvalue clipping, followed by depolarization regularization:
$$\rho_{\mathrm{model}} = (1 - \lambda_{\mathrm{dep}})\,\rho_{\mathrm{MLE}} + \lambda_{\mathrm{dep}}\,\frac{I}{d}, \qquad \lambda_{\mathrm{dep}} \in [0, 1].$$
Depolarization ensures $\lambda_{\min}(\rho_{\mathrm{model}}) \ge \lambda_{\mathrm{dep}}/d > 0$, keeping $\ln \rho_{\mathrm{model}}$ bounded when computing optimal arbitrage bundles $b\ln\rho_{\mathrm{model}} - Q$ in the Quantum AMM.
