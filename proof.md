# Analytical Proofs, Numerical Certificates, and Primary-Source Audit for PC-1013

This document collects five certified theorems and analyses addressing **PC-1013** (*First-principles dihadron fragmentation in hard jets*), an independent zero-dependency ISO C++17 cross-check (`scripts/crosscheck.cpp`, including an exact Kogut–Susskind massive Schwinger model solver), and a dynamic primary-source printed-PDF audit (`scripts/audit_literature.py`).

## Scope: What Remains Strictly Open

This submission is a **partial result** toward **PC-1013** (`PC-001013`). Computing the *nonperturbative* dihadron fragmentation functions $D_1^{h_1 h_2/i}(z_1, z_2, M_{12}^2; \mu_0)$ and interference functions $H_1^{\sphericalangle\, h_1 h_2/i}(z_1, z_2, M_{12}^2; \mu_0)$ from first principles in continuum 3+1D QCD with controlled errors in the **hadronic-size** regime $M_{12} \sim \Lambda_{\mathrm{QCD}}$ remains strictly **open**. As explicitly noted in the card sources (`arXiv:2610.25607v1`, `arXiv:2610.28207v1`), the operator product expansion does not apply to fragmentation functions (unlike PDF Mellin moments in Euclidean lattice QCD), and Minkowski real-time hadronization into two correlated hadrons is not yet computable from first principles with controlled systematic errors in 4D QCD.

What **can** be proved and computed with controlled errors in continuum QCD (and benchmarked nonperturbatively in 1+1D $\mathrm{QED}_2$) is established in Theorems 1–5 below.

---

## Theorem 1 — Operator Normalization, Frame Jacobians, Sum Rules, and Exact LO RG Closure

**Source:** `scripts/prove_theorem_1.py` $\to$ `data/results_t1.json` (`SymPy 1.14.0`, 80-dps `python-flint 0.9.0` Arb intervals).

### 1.1 Parton-to-dihadron frame Jacobians and normalization conventions

In light-cone coordinates $V^\pm = (V^0 \pm V^3)/\sqrt{2}$, transform from parton-frame variables $(z_1, z_2, \vec{P}_{1\perp}, \vec{P}_{2\perp})$ to dihadron-frame variables $(z, \zeta, \vec{k}_T, \vec{R}_T)$ via

$$z_1 = \frac{z(1+\zeta)}{2}, \qquad z_2 = \frac{z(1-\zeta)}{2}, \qquad \vec{P}_{1\perp} = -\frac{z(1+\zeta)}{2}\vec{k}_T + \vec{R}_T, \qquad \vec{P}_{2\perp} = -\frac{z(1-\zeta)}{2}\vec{k}_T - \vec{R}_T.$$

Exact $6\times 6$ determinant evaluation in SymPy yields $\mathcal{J}_1 = z^3/2$. Multiplying the number-density quark correlator prefactor of Pitonyak–Cocuzza–Metz–Prokudin–Sato (`arXiv:2305.11995v2`, PRL 132, 011902) gives

$$\frac{1}{64\pi^3 z_1 z_2} \cdot \mathcal{J}_1 = \frac{z}{32\pi^3(1-\zeta^2)},$$

using $z_1 z_2 = z^2(1-\zeta^2)/4$. For collinear variables $(z_1, z_2) \to (z, \zeta)$, $\mathcal{J}_{\mathrm{coll}} = z/2$.

From the on-shell constraints $P_1^2 = M_1^2$, $P_2^2 = M_2^2$, and $(P_1 + P_2)^2 = M_{12}^2$, SymPy confirms

$$\vec{R}_T^{\,2} = \frac{1-\zeta^2}{4} M_{12}^2 - \frac{1-\zeta}{2} M_1^2 - \frac{1+\zeta}{2} M_2^2.$$

Transforming $(\vec{R}_T) \to (M_{12}, \phi_{R_T})$ yields Jacobian $\mathcal{J}_{R_T\to(M_{12},\phi_{R_T})} = \frac{1}{2}\frac{\partial \vec{R}_T^{\,2}}{\partial M_{12}} = \frac{1-\zeta^2}{4} M_{12}$, so the full Jacobian is

$$\mathcal{J}_2 = \frac{z^3 (1-\zeta^2) M_{12}}{8}.$$

Integrating over $\phi_{R_T} \in [0, 2\pi]$ gives the exact weight $\frac{\pi}{2} M_{12} (1-\zeta^2)$ appearing in `arXiv:2305.11995v2` Eq. (17). *Audit catch:* the prose immediately preceding Eq. (17) (printed p. 4) writes $\mathcal{J} = z^3(1-\zeta^2)/8$, omitting the factor $M_h$ required both dimensionally and by the equation itself.

### 1.2 Exact kinematic threshold domain

Setting $\vec{R}_T^{\,2} \ge 0$ gives the exact Källén-function boundary for arbitrary hadron masses $(M_1, M_2)$:

$$\zeta_\pm(M_{12}; M_1, M_2) = \frac{M_1^2 - M_2^2 \pm \sqrt{\lambda(M_{12}^2, M_1^2, M_2^2)}}{M_{12}^2}, \qquad \lambda = \bigl(M_{12}^2 - (M_1+M_2)^2\bigr)\bigl(M_{12}^2 - (M_1-M_2)^2\bigr),$$

reducing to $|\zeta| \le \sqrt{1 - 4M_\pi^2/M_{12}^2}$ for equal masses $M_1 = M_2 = M_\pi$. Sample 80-dps Arb certified bounds (`data/results_t1.json`, 21 points total):

| Pair | $M_{12}$ (GeV) | Threshold (GeV) | $\zeta_-$ | $\zeta_+$ | $R_{T,\max}$ (GeV) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| $\pi^+\pi^-$ | `0.30` | `0.27914078` | `-0.36636995` | `+0.36636995` | `0.05495549` |
| $\pi^+\pi^-$ | `0.77` | `0.27914078` | `-0.93197580` | `+0.93197580` | `0.35881068` |
| $\pi^+\pi^-$ | `1.50` | `0.27914078` | `-0.98253197` | `+0.98253197` | `0.73689898` |
| $\pi^+\pi^-$ | `3.00` | `0.27914078` | `-0.99566172` | `+0.99566172` | `1.49349259` |
| $\pi^+ K^-$ | `0.77` | `0.63324739` | `-0.88338633` | `+0.12697855` | `0.19449524` |
| $\pi^+ K^-$ | `3.00` | `0.63324739` | `-0.99555037` | `+0.94571991` | `1.45595271` |
| $K^+ K^-$ | `1.00` | `0.98735400` | `-0.15853100` | `+0.15853100` | `0.07926550` |
| $p\bar p$ | `2.00` | `1.87654418` | `-0.34589809` | `+0.34589809` | `0.34589809` |

### 1.3 Sum rules, exact LO RG closure, and equivalence of the $1/(4z)$ and $1/(64\pi^3 z_1 z_2)$ conventions

1. **Factorial number sum rules.** Verified symbolically for $n = 1, 2, 3, 4$ on Poisson($\lambda$) multiplicities: $\int d\mathcal{PS}_n\, D_1^{\{h_i\}_n/i} = \langle \prod_{k=0}^{n-1}(\mathcal{N}-k)\rangle$.
2. **Conditional momentum sum rule & continuous 3-body realization.** For the symmetric Dirichlet($\alpha, \alpha, \alpha$) 3-body distribution ($\mathcal{N}=3$), SymPy proves identically for all symbolic $\alpha > 0$ (and by explicit integration at $\alpha=2$) that $\int D_1 = 6$, $\int d_1 = 3$, $\int z_2 d_1 = 1$, and $\int_0^{1-z_2} dz_1\, z_1 D_1(z_1, z_2) = (1-z_2) d_1(z_2)$.
3. **Exact LO RG closure of the conditional momentum sum rule.** Applying $\frac{\partial}{\partial \ln\mu^2}$ to $\sum_{h_1} \int_0^{1-z_2} dz_1\, z_1 D_1^{h_1 h_2/i}(z_1, z_2, \mu^2)$ under the coupled homogeneous + inhomogeneous LO evolution equation (`hep-ph/0703265`, Eq. (4)) and using $\sum_{h_1} \int_0^1 dx\, x D_1^{h_1/k}(x) = 1$ yields the exact kernel condition

$$(v - z_2) P_{ji}(v) + (1 - v) \sum_k \hat{P}_{kj}^i(1 - v) = (1 - z_2) P_{ji}(v) \iff \sum_k \hat{P}_{kj}^i(1 - v) = P_{ji}(v).$$

SymPy verifies this identity exactly across all four LO channels ($q\to q+g$, $q\to g+q$, $g\to q+\bar q$, $g\to g+g$) and verifies exact cancellation of the regulated $(1-v)^{-1}$ plus-distribution endpoint term as $\epsilon \to 0$.
4. **Normalization conventions and LO RG equivalence (`1/(4z)` vs `1/(64\pi^3 z_1 z_2)`).** The legacy single-hadron-style prefactor $1/(4z)$ (`hep-ph/9907475`, `arXiv:2412.12282`, `arXiv:2602.09211`) defines a function related to the PCMS $(z_1, z_2, \vec P_{1\perp}, \vec P_{2\perp})$ number-density DiFF (`arXiv:2305.11995`, `arXiv:2502.15817`) by $D_1^{\mathrm{legacy}}(z_1, z_2) = c(z, \zeta)\, D_1^{\mathrm{ND}}(z_1, z_2)$ with $c(z, \zeta) = 16\pi^3 z_1 z_2 / z = 4\pi^3 z(1 - \zeta^2)$. Because $\zeta$ is strictly invariant under $(z_1, z_2) \to (z_1/u, z_2/u)$ and $c(z, \zeta) \propto z$ at fixed $\zeta$, multiplying the homogeneous $du/u^2$ LO evolution equation by $c(z, \zeta)$ yields **identically** the ordinary single-hadron LO DGLAP equation with measure $du/u$ and the same standard splitting kernels $P_{ji}(u)$ (the exact $z\cdot D_1$ equation solved in Theorem 4). When the inhomogeneous term and the conditional momentum sum rule are consistently reweighted by $1/c(z, \zeta)$, LO RG closure holds identically (`0` residual) across all four splitting channels in SymPy. *(Correction to earlier revisions: the nonzero residual $-C_F(v - z_2)(v^2 + 1)$ reported previously arose solely from changing $1/u^2 \to 1/u$ in the homogeneous term without reweighting the inhomogeneous term or sum-rule right-hand side by $1/c$, and we withdraw the claim that $1/(4z)$ fails LO RG closure or that $1/(64\pi^3 z_1 z_2)$ is uniquely required.)* Whether to adopt $1/(4z)$ (preserving a state-independent hard part and $du/u$ evolution) or $1/(64\pi^3 z_1 z_2)$ (preserving the $(z_1, z_2, \vec P_{1\perp}, \vec P_{2\perp})$ number-density operator and unweighted sum rules) is an active **convention** debate in the published literature; see `arXiv:2412.12282v1` (Rogers–Radici–Courtoy–Rainaldi, 2024), `arXiv:2502.15817v2` (Pitonyak–Cocuzza–Metz–Prokudin–Sato, Comment, shorter version accepted in PRD, 2025), and `arXiv:2602.09211v1` (Rogers–Radici–Courtoy–Rainaldi, Reply, to appear in PRD, 2026).
5. **Exact $C$, $P$, and isospin symmetries for $\pi^+\pi^-$.**
   - Integrated unpolarized: $D_1^{\pi^+\pi^-/u}(z, M_{12}) = D_1^{\pi^+\pi^-/d}(z, M_{12}) = D_1^{\pi^+\pi^-/\bar u}(z, M_{12}) = D_1^{\pi^+\pi^-/\bar d}(z, M_{12})$.
   - Gluon $\zeta$-parity: $D_1^{\pi^+\pi^-/g}(z, \zeta, M_{12}) = +D_1^{\pi^+\pi^-/g}(z, -\zeta, M_{12})$ (even; all odd-$\ell$ partial waves vanish identically).
   - Interference FF: $H_1^{\sphericalangle\,\pi^+\pi^-/u}(z, M_{12}) = -H_1^{\sphericalangle\,\pi^+\pi^-/d}(z, M_{12}) = -H_1^{\sphericalangle\,\pi^+\pi^-/\bar u}(z, M_{12}) = +H_1^{\sphericalangle\,\pi^+\pi^-/\bar d}(z, M_{12})$, while $H_1^{\sphericalangle\,\pi^+\pi^-/g}(z, M_{12}) = 0$.

---

## Theorem 2 — Double-Mellin LO DGLAP Evolution, Closed-Form Inhomogeneous Solution, and Positivity Preservation

**Source:** `scripts/prove_theorem_2.py` $\to$ `data/results_t2.json` (`SymPy 1.14.0`, 80-dps `python-flint` Arb; cross-checked by ISO C++17 RK4 in `scripts/crosscheck.cpp`).

### 2.1 $\overline{\mathrm{MS}}$ running coupling $\alpha_s(\mu)$ and exact evolution times

Anchored to PDG $\alpha_s(M_Z = 91.1876\,\mathrm{GeV}) = 0.1180 \pm 0.0009$ with continuous flavor-threshold matching at $m_b = 4.18\,\mathrm{GeV}$ ($N_f: 5\leftrightarrow 4$) and $m_c = 1.27\,\mathrm{GeV}$ ($N_f: 4\leftrightarrow 3$), 2-loop $\overline{\mathrm{MS}}$ evolution is certified via midpoint interval Newton root bracketing (`eps = 1e-45`):

| $\mu$ (GeV) | $N_f$ | $\alpha_s^{\text{1-loop}}(\mu)$ | $\alpha_s^{\text{2-loop}}(\mu)$ | $\pm\Delta\alpha_s$ (PDG) | $t_{\mathrm{LO}}(m_b\to\mu)$ |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `2.0` | `4` | `0.26770024` | `0.29655696` | `0.00611` | `-0.05579592` |
| `4.18` | `4` | `0.21216937` | `0.22358181` | `0.00336` | `0.00000000` |
| `10.58` | `5` | `0.17104694` | `0.17557345` | `0.00204` | `+0.05620352` |
| `29.0` | `5` | `0.14130879` | `0.14277554` | `0.00133` | `+0.10602715` |
| `34.8` | `5` | `0.13700193` | `0.13814051` | `0.00124` | `+0.11410171` |
| `53.3` | `5` | `0.12788776` | `0.12841923` | `0.00107` | `+0.13206049` |
| `91.1876` | `5` | `0.11800000` | `0.11800000` | `0.00090` | `+0.15305224` |
| `240.0` | `5` | `0.10356924` | `0.10301226` | `0.00068` | `+0.18708117` |

Independent ISO C++17 RK4 integration (`scripts/crosscheck.cpp`) reproduces these values to `< 1e-11`.

### 2.2 Exact double-Mellin shift, inhomogeneous Beta kernels, and $m=2$ closure

1. **Extended DiFFs (fixed $M_{12}$, homogeneous LO):** Defining $D_{n,m}^i(M_{12}^2, \mu^2) = \int_0^1 dz_1 \int_0^{1-z_1} dz_2\, z_1^{n-1} z_2^{m-1} D_1^{h_1 h_2/i}$, substituting $z_{1,2} = u w_{1,2}$ gives $u^{n+m-2}$, matching the single-hadron LO anomalous dimension matrix $\Gamma^{(0)}(N_{1\mathrm{h}})$ at **$N_{1\mathrm{h}} = n + m - 1$** (`hep-ph/0703265` Eq. (28) writes this as $A_j^i(n+m)$). Because the evolution depends only on $n+m$, the $\zeta$-shape is strictly RG-invariant under LO homogeneous evolution at fixed $M_{12}$.
2. **Exact momentum conservation at $N_{1\mathrm{h}}=2$:** SymPy verifies $\gamma_{qq}^{(0)}(2) + \gamma_{gq}^{(0)}(2) = 0$ and $2 N_f \gamma_{qg}^{(0)}(2) + \gamma_{gg}^{(0)}(2) = 0$ identically (using harmonic sum $S_1(N) = \sum_{k=1}^N 1/k$).
3. **Collinear integrated DiFFs (inhomogeneous LO):** The real splitting moments $\hat{B}_{jk}^i(n,m) = \int_0^1 du\, u^{n-1}(1-u)^{m-1}\hat{P}_{jk}^i(u)$ evaluate to exact Euler Beta functions for all $n, m \ge 2$. SymPy proves exact componentwise $m=2$ sum-rule closure $\hat{B}_{j,\cdot}^i(n, 2) = \gamma_{ji}^{(0)}(n) - \gamma_{ji}^{(0)}(n+1)$ for all $n = 2, 3, 4, 5$ and all four channels. At $(n, m) = (2, 2)$ ($N_{1\mathrm{h}} = 3$, $N_f = 5$), in the $\alpha_s/(4\pi)$ convention:
   - $\gamma_{qq}^{(0)}(3) = -5.555555555556$, $\gamma_{gq}^{(0)}(3) = +1.555555555556$, so $-(\gamma_{qq}^{(0)}(3) + \gamma_{gq}^{(0)}(3)) = 3C_F = 4.000000000000$ (matching `arXiv:2507.15820v1` Eq. (16)!).
   - $\gamma_{qg}^{(0)}(3) = +0.233333333333$ (per flavor), $\gamma_{gg}^{(0)}(3) = -11.733333333333$, so $-(2N_f\gamma_{qg}^{(0)}(3)+\gamma_{gg}^{(0)}(3)) = \frac{14}{5}C_A + \frac{1}{5}N_f = 9.400000000000$.
4. **Closed-form spectral solution & 80-dps EEC-moment closure:** For the inhomogeneous system $\dot{\mathbf u} = M \mathbf u + \mathbf B$, the exact integral $F(t) = (e^{at} - e^{bt})/(a - b)$ (with limit $t e^{bt}$ at $a=b$) reproduces $\Gamma_i(\mu) = 1 - d_{3,i}(\mu)$ across $\mu \in [4.18, 240.0]\,\mathrm{GeV}$ with residuals $\le 4.22\times 10^{-81}$ (quark) and $\le 6.33\times 10^{-81}$ (gluon) at benchmark input $d_3^q(m_b) = 3/8, d_3^g(m_b) = 3/11$:
   - $\mu = 10.58\,\mathrm{GeV}$: $\Gamma_q = 0.66940274$, $\Gamma_g = 0.78425887$
   - $\mu = 29.0\,\mathrm{GeV}$: $\Gamma_q = 0.70507397$, $\Gamma_g = 0.82323344$
   - $\mu = 91.1876\,\mathrm{GeV}$: $\Gamma_q = 0.73565858$, $\Gamma_g = 0.85248944$
   - $\mu = 240.0\,\mathrm{GeV}$: $\Gamma_q = 0.75600646$, $\Gamma_g = 0.87005405$

### 2.3 Chiral-odd $H_1^\sphericalangle$ positivity preservation and suppression

Because $\delta P_{qq}(u) - P_{qq}(u) = -C_F(1 - u) \le 0$ pointwise on $[0, 1]$ and $\delta P_{qg} = \delta P_{gq} = 0$, the exact anomalous-dimension gap is

$$\delta\gamma_{qq}^{(0)}(N) - \gamma_{qq}^{(0)}(N) = -\frac{C_F}{N(N+1)} < 0 \qquad (\forall N \ge 1).$$

Thus LO evolution preserves $|H_1^\sphericalangle| \le D_1$ strictly at all $\mu > \mu_0$ (reinforced in the singlet sector since $P_{gq} D_1^g \ge 0$). From $\mu_0 = 4.18\,\mathrm{GeV}$ to $M_Z = 91.1876\,\mathrm{GeV}$:

| $N_{1\mathrm{h}}$ | $E_{\mathrm{NS}}$ | $E_{\mathrm{trans}}$ | $H_1^\sphericalangle / D_1^{\mathrm{NS}}$ | $E_{qq}^S$ | $E_{gg}^S$ |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `2` | `0.761784` | `0.736310` | `0.966560` | `0.788525` | `0.801742` |
| `3` | `0.653675` | `0.642653` | `0.983138` | `0.659656` | `0.412532` |
| `4` | `0.586266` | `0.580314` | `0.989848` | `0.588748` | `0.297409` |
| `5` | `0.538477` | `0.534826` | `0.993221` | `0.539799` | `0.237382` |
| `6` | `0.502089` | `0.499655` | `0.995153` | `0.502897` | `0.199255` |

---

## Theorem 3 — Large-$M_{12}$ Perturbative Matching, Partial-Wave Parity, EEC-DiFF Bridge, and `arXiv:2507.17444v2` Audit

**Source:** `scripts/prove_theorem_3.py` $\to$ `data/results_t3.json` (cross-checked by ISO C++17 GL-32 in `scripts/crosscheck.cpp`).

### 3.1 Exact $\mathcal{O}(\alpha_s)$ large-$M_{12}$ tail and finite-mass threshold factor

In the perturbative matching window $\Lambda_{\mathrm{QCD}} \ll R_T \ll Q$, the unintegrated DiFF matches onto single-hadron FFs (`arXiv:2507.17444v2` Eq. (5), `arXiv:2507.11495v3` Eq. (12)):

$$D_1^{h_1 h_2/i}(z_1, z_2, \vec{R}_T; \mu) = \frac{\alpha_s(\mu)}{2\pi^2 \vec{R}_T^{\,2}} \sum_{j,k} \int_{z_1}^{1-z_2} \frac{dw}{w(1-w)} \hat{P}_{jk}^i(w) D_1^{h_1/j}\!\left(\frac{z_1}{w}\right) D_1^{h_2/k}\!\left(\frac{z_2}{1-w}\right) + \mathcal{O}(\alpha_s^2, \Lambda_{\mathrm{QCD}}^2/R_T^2).$$

Integrating over $\phi_{R_T}$ with exact hadron masses $(M_1, M_2)$ gives the invariant-mass tail

$$\frac{d^2 \vec{R}_T}{\vec{R}_T^{\,2}} = \frac{\pi\, dM_{12}^2}{M_{12}^2} \left[1 - \frac{2(1-\zeta)M_1^2 + 2(1+\zeta)M_2^2}{(1-\zeta^2) M_{12}^2}\right]^{-1},$$

reducing to $\pi\, dM_{12}^2 / M_{12}^2$ (or $2\pi\, dM_{12}/M_{12}$) in the massless limit.

### 3.2 Exact EEC-DiFF matching for quark and gluon jets

Applying the EEC-DiFF moment $\int d\xi_1 d\xi_2 d^2\vec{R}_T\, \xi_1\xi_2\,\delta\!\left(z_\chi - \frac{R_T^2}{Q^2}\frac{\xi^2}{\xi_1^2\xi_2^2}\right)$ and the single-hadron momentum sum rule yields in SymPy (and independently via C++17 GL-32):

$$\mathcal{D}^q(z_\chi, Q^2) \xrightarrow{R_T \gg \Lambda_{\mathrm{QCD}}} \frac{\alpha_s}{4\pi z_\chi} (3 C_F) = \frac{\alpha_s}{\pi z_\chi}, \qquad \mathcal{D}^g(z_\chi, Q^2) \xrightarrow{R_T \gg \Lambda_{\mathrm{QCD}}} \frac{\alpha_s}{4\pi z_\chi}\left(\frac{14}{5} C_A + \frac{1}{5} N_f\right).$$

At $N_f = 5$ ($C_F = 4/3, C_A = 3, T_R = 1/2$), the coefficients in $\alpha_s/(4\pi z_\chi)$ are `4.000000000000` (quark) and `9.400000000000` (gluon), matching $-2(\gamma_{qq}^{(0)}(3)+\gamma_{gq}^{(0)}(3))$ and $-2(2N_f\gamma_{qg}^{(0)}(3)+\gamma_{gg}^{(0)}(3))$ identically and reproducing the $\mathcal{O}(\alpha_s)$ collinear EEC jet functions.

### 3.3 Exact Legendre partial-wave parity ($\ell = 0, 1, 2$)

In the pair CM frame ($\cos\theta = \zeta/\beta$, $\beta = \sqrt{1 - 4M_\pi^2/M_{12}^2}$), charge conjugation and isospin guarantee that gluon kernels $g\to gg$ and $g\to q\bar q$ are strictly invariant under $(z_1, z_2)\leftrightarrow(z_2, z_1), w\leftrightarrow 1-w$, enforcing **exact zero odd-$\ell$ partial waves** for $\pi^+\pi^-$. By contrast, favored/unfavored quark fragmentation ($D_u^{\pi^+} \neq D_u^{\pi^-}$) breaks $\zeta\to -\zeta$ parity even perturbatively at $\mathcal{O}(\alpha_s)$, generating a large $P$-wave component. Because unweighted $D_1(z, \zeta, M_{12}^2)$ exhibits a soft-gluon $1/z_{1,2}$ endpoint pole from $P_{gq}(w)\sim 2/w$ (yielding a $\ln(M_{12}^2/M_\pi^2)$ divergence as $M_\pi\to 0$), we project the **IRC-safe energy-weighted density** $z_1 z_2 D_1(z, \zeta, M_{12}^2)$ using 2D tanh–sinh quadrature (`n_ts = 64`, `tmax = 3.6`, evaluated in 80-dps Arb and independently cross-checked in ISO C++17 to `< 1e-10`) with benchmark analytic FFs $D_{\mathrm{fav}}=1.5(1-x)$, $D_{\mathrm{unf}}=1.5(1-x)^2$, $D_g=1.8(1-x)^2$:

| Case | $\beta$ | $q$: $S$ ($\ell=0$) | $q$: $P/S$ | $q$: $D/S$ | $g$: $S$ ($\ell=0$) | $g$: $\|P/S\|$ | $g$: $D/S$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Massless, $z=0.4$ | `1.000000` | `0.282534` | `+0.360815` | `0.493890` | `0.554757` | `1.38e-80` | `0.490794` |
| $\pi^+\pi^-, M_{12}=3\text{ GeV}, z=0.4$ | `0.995662` | `0.281770` | `+0.359608` | `0.488088` | `0.553145` | `1.32e-80` | `0.484023` |
| $\pi^+\pi^-, M_{12}=3\text{ GeV}, z=0.6$ | `0.995662` | `0.135287` | `+0.780945` | `1.161237` | `0.202345` | `1.50e-80` | `1.090951` |

### 3.4 Quantitative audit of the $w \to 1$ truncation in `arXiv:2507.17444v2` Eq. (4)

Kang–Metz–Pitonyak–Zhang (`arXiv:2507.17444v2`, Eq. (4)) give the homogeneous EEC-DiFF RG equation

$$\frac{\partial \vec{\mathcal{D}}(z_\chi, Q^2; \mu)}{\partial \ln\mu^2} = \int_0^1 dw\, w^2\, \vec{\mathcal{D}}(z_\chi, w^2 Q^2; \mu) \cdot \hat{P}_T(w; \mu),$$

and state on printed p. 3 that in their LL fit "$w$ is set to $1$ in the argument of $\vec{\mathcal{D}}$ on the r.h.s. of Eq. (4)." However, their Eq. (9) ansatz $\mathcal{D}^q(z_\chi, Q^2; \mu_0) = N Q^2 \exp(-z_\chi Q^2/a)/(1 + z_\chi Q^2/b)$ carries an explicit overall $Q^2$ factor. Thus, under $Q \to w Q$:
- In the **free-hadron plateau** ($\chi Q \to 0$), $w^2 \mathcal{D}^q(z_\chi, w^2 Q^2) = w^4 N Q^2$, so the **exact LO anomalous dimension moment is $N = 5$, not $N = 3$**.
- In the **large-$s$ OPE tail** ($\mathcal{D}^q \propto z_\chi^{-1} \propto Q^2/s$), $w^4 (w^{-2} s^{-1}) = w^2 s^{-1}$, recovering $N = 3$.

Exact 80-dps Arb comparison from $\mu_0 = m_b = 4.18\,\mathrm{GeV}$ (starting with $\mathcal{D}^g(\mu_0) = 0$):

| $\mu$ (GeV) | $t_{\mathrm{LO}}$ | Exact $N=5$ $D^q$ | $w=1$ ($N=3$) $D^q$ | Quark overshoot | Exact $N=5$ $D^g$ | $w=1$ ($N=3$) $D^g$ | Gluon ratio |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `14.5` | `0.072823` | `0.745354` | `0.818688` | **`+9.84%`** | `0.034203` | `0.062199` | **`1.82x`** |
| `45.6` | `0.125630` | `0.602675` | `0.709874` | **`+17.79%`** | `0.041891` | `0.085896` | **`2.05x`** |
| `91.1876` | `0.153052` | `0.539799` | `0.659656` | **`+22.20%`** | `0.042833` | `0.093338` | **`2.18x`** |
| `120.0` | `0.163167` | `0.518314` | `0.642112` | **`+23.88%`** | `0.042826` | `0.095416` | **`2.23x`** |

A Chebyshev–Lobatto + RK4 causal PDE solution of the full $w^2 Q^2$-shifted evolution at $\mu = Q/2 = 45.6\,\mathrm{GeV}$ shows the overshoot smoothly decreases from `+17.79%` ($\chi Q = 0$), `+16.61%` (`1 GeV`), `+13.82%` (`2 GeV`), `+10.65%` (`3 GeV`), `+5.04%` (`5 GeV`), down to `+0.27%` (`7 GeV`). Visual inspection of printed Fig. 2 (p. 4 of `arXiv:2507.17444v2`, $\mu = 60\,\mathrm{GeV}$ curve at $\chi Q \to 0$) matches the $N=3$ curve (`200.5` quark, `129.9` for $5\times$gluon at 1-loop LO) rather than $N=5$ (`167.7`, `61.8`).

---

## Theorem 4 — $\overline{\mathrm{MS}}$ Narrow-Jet Factorization, Exact $d=4-2\epsilon$ de Florian–Vanni NLO Pole Cancellation, Controlled Error Budget, and Full $x$-Space DGLAP Predictions

**Source:** `scripts/prove_theorem_4.py` $\to$ `data/results_t4.json` (cross-checked by ISO C++17 full $x$-space DGLAP evolution in `scripts/crosscheck.cpp`).

### 4.1 Factorization scheme, scale prescription, and narrow-jet domain

We specify the $\overline{\mathrm{MS}}$ scheme with $N_f = 3, 4, 5$ active flavors and continuous threshold matching at $m_c = 1.27\,\mathrm{GeV}$, $m_b = 4.18\,\mathrm{GeV}$, anchored to PDG $\alpha_s(M_Z) = 0.1180 \pm 0.0009$:
- Hard scale: $\mu_H = Q$; fragmentation scale: $\mu_F = Q/2$ (varied over $[Q/4,\, Q]$); large-$M_{12}$ matching scale: $\mu_m = M_{12}$ (varied over $[\max(1\,\mathrm{GeV}, M_{12}/2),\, 2M_{12}]$ in **both** $\alpha_s(\mu_m)$ and the RG evolution starting scale).
- Narrow-jet cone bound ($R_{\mathrm{jet}} = 0.4$): $M_{12}^2 \le M_1^2 + M_2^2 + 2 E_1 E_2 (1 - \beta_1 \beta_2 \cos R_{\mathrm{jet}})$ with $E_a = z_a Q/2$.
- Balancing IR power corrections $c_I (\Lambda_{\mathrm{QCD}}/M_{12})^2$ against UV power corrections $c_U (M_{12}/(zQ))^2$ yields the exact optimal matching-window scaling law

$$M_{12}^*(Q, z) = \left(\frac{c_I}{c_U}\right)^{1/4} \sqrt{\Lambda_{\mathrm{QCD}}\, z Q}, \qquad \Delta_{\mathrm{pow}}^{\min} = \sqrt{2 c_I c_U}\, \frac{\Lambda_{\mathrm{QCD}}}{z Q}.$$

At $z = 0.4$, $R_{\mathrm{jet}} = 0.4$, $\Lambda_{\mathrm{QCD}} = 0.300\,\mathrm{GeV}$ ($c_I = c_U = 1$):

| $Q$ (GeV) | $M_{12}^{\mathrm{opt}}$ (GeV) | $M_{12}^{\max}(R=0.4)$ (GeV) | Min. power error | Narrow-jet perturbative window? |
| :---: | :---: | :---: | :---: | :---: |
| `10.58` (Belle) | `1.1268` | `0.5016` | `10.03%` | No ($M_{12}^{\max} < M_{12}^{\mathrm{opt}}$) |
| `29.0` (PEP) | `1.8655` | `1.1843` | `3.66%` | No (borderline) |
| `91.1876` (LEP) | `3.3079` | `3.6335` | `1.16%` | **Yes** (opens at $Z$ pole) |
| `240.0` (FCC-ee) | `5.3666` | `9.5401` | `0.44%` | **Yes** (wide window) |
| `500.0` (ILC/CLIC) | `7.7460` | `19.8688` | `0.21%` | **Yes** |

### 4.2 Exact $d = 4 - 2\epsilon$ integration of de Florian–Vanni (`hep-ph/0310196`) NLO real + virtual pole cancellation

In `hep-ph/0310196` Eqs. (18)–(20), the $d$-dimensional real matrix element factor $F(x_1, x_2) = (1-\epsilon)^2(x_1^2 + x_2^2) - 2\epsilon(1-\epsilon)(2 - 2x_1 - 2x_2 + x_1 x_2)$ satisfies identically

$$\frac{F(x_1, x_2)}{1-\epsilon} = x_1^2 + x_2^2 - \epsilon (2 - x_1 - x_2)^2, \qquad \frac{1-\epsilon}{\Gamma(2-\epsilon)} = \frac{1}{\Gamma(1-\epsilon)},$$

with three-body invariant-mass conservation $s_{12} + s_{13} + s_{23} = [(x_1+x_2-1) + (1-x_2) + (1-x_1)] Q^2 = Q^2$, exact $d$-dimensional collinear limit $F(x_1, 1)/(1-x_1) = (1-\epsilon) P_{qq}^{(d)}(x_1)/C_F$, and double-soft limit $F(1,1) = 2(1-\epsilon)$.

Integrating the real-emission matrix element over the **full 3-body Dalitz triangle** $0 \le x_1 \le 1$, $1 - x_1 \le x_2 \le 1$ with the exact $d = 4 - 2\epsilon$ phase-space factor $\frac{1}{\Gamma(1-\epsilon)}[(1-x_1)(1-x_2)(x_1+x_2-1)]^{-\epsilon}$ via $x_2 = 1 - x_1 v$ ($v \in [0, 1]$) reduces every term to closed-form Euler Gamma functions. (Note: printed Eq. (18) of `hep-ph/0310196` contains the typo $((1-z^2)/4)^{-\epsilon} x_1^{-2\epsilon} x_2^{-2\epsilon}$, flagged in `data/audit_report.json`, whereas Eq. (20) and the Appendix correspond to the exact 3-body phase-space factor.) Dividing by the common $\overline{\mathrm{MS}}$/CDR prefactor $\Gamma(1-\epsilon)/\Gamma(1-2\epsilon)$ gives in SymPy:

$$I_R(\epsilon) = +\frac{2}{\epsilon^2} + \frac{3}{\epsilon} + \left(\frac{19}{2} - \frac{2\pi^2}{3}\right) + \mathcal{O}(\epsilon),$$

$$I_V(\epsilon) = \Gamma(1+\epsilon)\Gamma(1-\epsilon)\left(-\frac{2}{\epsilon^2} - \frac{3}{\epsilon} - 8 + \pi^2\right) = -\frac{2}{\epsilon^2} - \frac{3}{\epsilon} + \left(\frac{2\pi^2}{3} - 8\right) + \mathcal{O}(\epsilon)$$

(matching the $\cos(\pi\epsilon)(-2/\epsilon^2 - 3/\epsilon - 8)$ CDR virtual form identically through $\mathcal{O}(\epsilon^0)$). Summing real and virtual cancels **both** the $1/\epsilon^2$ pole (`+2 - 2 = 0`) and the $1/\epsilon$ pole (`+3 - 3 = 0`) as well as $\pi^2$ (`-2pi^2/3 + 2pi^2/3 = 0`), leaving the exact finite term

$$I_R(\epsilon) + I_V(\epsilon) = \frac{3}{2} + \mathcal{O}(\epsilon) \implies R_{e^+e^-} = 1 + C_F \frac{\alpha_s}{2\pi}\cdot \frac{3}{2} = 1 + \frac{\alpha_s}{\pi}.$$

Cross-checks verified identically in SymPy (`scripts/prove_theorem_4.py`):
- **Single-quark $x_2$-integrated distribution:** Integrating over $x_2 \in [1-x_1, 1]$ and applying Eq. (20) $(1-x_1)^{-1-\epsilon} = -\delta(1-x_1)/\epsilon + 1/(1-x_1)_+ + \mathcal{O}(\epsilon)$ yields $\delta(1-x_1)$ coefficient $+2/\epsilon^2 + 3/(2\epsilon) + 7/2$; adding $I_V(\epsilon)\delta(1-x_1)$ cancels $1/\epsilon^2$ to `0`, leaves the total $1/\epsilon$ pole $-\frac{1}{\epsilon}\bigl[\bigl(\frac{1+x_1^2}{1-x_1}\bigr)_+ + \frac{3}{2}\delta(1-x_1)\bigr] = -\frac{1}{\epsilon}\frac{P_{qq}(x_1)}{C_F} = +\frac{1}{\hat\epsilon}\frac{P_{qq}(x_1)}{C_F}$ (whose integral over $x_1\in[0,1]$ vanishes identically by quark-number conservation), reproduces the $\delta(1-x_1)$ finite part $2\pi^2/3 - 9/2$, and matches the regular finite term $\frac{3}{2}x_1^2 - 4x_1 + 1 = -\frac{3}{2} + (1-x_1)(\frac{5}{2} - \frac{3}{2}x_1)$ in Appendix $f_q^{(M)}(x)$.
- **Appendix energy sum rule:** Using exact harmonic-number and trigamma identities, $\int_0^1 x f_q^{(M)}(x)/C_F\,dx = 35/6$ and $\int_0^1 x f_g^{(M)}(x)/C_F\,dx = -13/3$, summing to $3/2$ ($R_{e^+e^-} = 1 + \alpha_s/\pi$).
- **Two-hadron $\overline{\mathrm{MS}}$ collinear counterterm cancellation:** From `F(x1, 2-x1-x2)` and `F(x2, 2-x1-x2)` as $x_1+x_2\to 1$, SymPy extracts the exact $d$-dimensional collinear residues $(1-\epsilon) P_{qq}^{(d)}(x_1)/C_F$ and $(1-\epsilon) P_{gq}^{(d)}(x_1)/C_F$ (with convolution measure $\frac{dx_1}{x_1}\frac{dx_2}{x_2}\delta(x_1+x_2-1) = \frac{dx_1}{x_1(1-x_1)}$), verifying exact cancellation of the remaining Zone-A $1/\hat\epsilon\,\delta(x_1+x_2-1)$ poles against the inhomogeneous $DD_i^{H_1 H_2}$ counterterm in Eq. (26). *(Additional printed source typos noted in `hep-ph/0310196`: Eqs. (23)–(24) write $\hat P_{gq}^q$ in the $1/\hat\epsilon$ line where the $\ln(Q^2/\mu^2)$ line correctly has $\hat P_{qq}^g$, and Appendix $f_{qg A}^{(M)}$ writes $2-x_1+x_2$ instead of $2-x_1-x_2$.)*

### 4.3 Full $x$-space LO DGLAP evolution with quark–gluon mixing and predictions $\frac{1}{\sigma_0}\frac{d\sigma_u^{\pi^+\pi^-}}{dz_1 dz_2 dM_{12}^2}$

Under the homogeneous LO evolution equation for extended DiFFs at fixed $(M_{12}, \zeta)$ (`hep-ph/0703265` Eq. (22)), $\zeta = (z_1 - z_2)/(z_1 + z_2)$ is strictly invariant and $\tilde D_i(z; \zeta, M_{12}^2, \mu^2) \equiv z\, D_1^{i\to\pi^+\pi^-}\!\bigl(\frac{z(1+\zeta)}{2}, \frac{z(1-\zeta)}{2}, M_{12}^2; \mu^2\bigr)$ satisfies standard coupled timelike LO DGLAP evolution:

$$\frac{d \tilde D_i(z, t)}{dt} = \sum_j \int_z^1 \frac{du}{u}\, P_{ji}(u)\, \tilde D_j\!\left(\frac{z}{u}, t\right), \qquad dt = \frac{\alpha_s(\mu^2)}{2\pi} d\ln\mu^2.$$

We solve this coupled singlet + non-singlet system directly in $x$-space via Chebyshev–Lobatto collocation (`N_c = 40`, `GL-48`, `RK4` `n_steps = 24` per flavor segment, `z_min = 0.05`) with **full quark–gluon mixing** and **continuous $N_f = 3 \to 4 \to 5$ threshold matching** at $m_c = 1.27\,\mathrm{GeV}$ and $m_b = 4.18\,\mathrm{GeV}$ (where the explicitly labeled analytic benchmark single-hadron FFs are $D_{\mathrm{fav}}=1.5(1-x)$, $D_{\mathrm{unf}}=1.5(1-x)^2$, $D_g=1.8(1-x)^2$ with $D_u^{\pi^+}=D_d^{\pi^-}=D_{\mathrm{fav}}$, $D_u^{\pi^-}=D_d^{\pi^+}=D_s^{\pi^\pm}=D_{\mathrm{unf}}$, and $D_c^{\pi^\pm}=D_b^{\pi^\pm}=0$ at $\mu_m$, generated radiatively above threshold). Independent validation:
- Pointwise 4-channel operator check (`Mqq, Mgq, Mqg, Mgg` vs 80-dps Arb `GL-64` on $f(z) = z^4(1-z)^3$ at Chebyshev nodes near $z \in \{0.2, 0.4, 0.6\}$): max relative error **`1.487e-15`**.
- Time-evolved Mellin moments vs exact 80-dps Arb `exp(t G_N^T)` (`t = 0.1491415495`, $N_f = 5$): non-singlet `N = 2..5` (`1.754e-03`, `1.127e-04`, `7.384e-06`, `4.809e-07`) and coupled singlet+gluon `N = 5..7` (`Sigma`: `8.204e-06`, `5.027e-07`, `3.044e-08`; `g`: `4.391e-05`, `2.960e-06`, `1.145e-07`), displaying geometric $O(z_{\min}^{N-1})$ tail decay from $[0, 0.05]$ without affecting causal $z \ge 0.20$. (For $N=2..4$ coupled singlet, soft-gluon $1/u$ poles generate $f_g(z,t)\sim 1/z$ below $z_{\min}=0.05$.)
- Grid/RK4 refinement (`N_c=40, GL-48, n=24` vs `N_c=52, GL-64, n=48`): max relative difference across all `16` prediction rows is **`1.217e-06`**.
- Independent ISO C++17 `x`-space DGLAP cross-check (`scripts/crosscheck.cpp`): agrees with Python at LEP $M_{12}=3.0$ and $5.0\,\mathrm{GeV}$ to `< 1e-11`.

**Comparison of $x$-space evolution vs the superseded single-moment $N=3$ approximation** at LEP $Q = 91.1876\,\mathrm{GeV}$, $\mu_m = M_{12} = 3.0\,\mathrm{GeV} \to \mu_F = 45.5938\,\mathrm{GeV}$, $z_1 = z_2$ (`t_LO = 0.1491415495`):

| $z$ | $(z_1, z_2)$ | $I_u(z_1, z_2)$ | NS LO ratio | Full $q+g$ LO ratio | Gluon-mixing shift | $D_g / D_u$ at $Q/2$ | Old $e^{\gamma_{qq}(3)t}$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.20` | `(0.10, 0.10)` | `29.314234` | `0.859113` | `1.092666` | **`+27.19%`** | `1.4760` | `0.660815` |
| `0.30` | `(0.15, 0.15)` | `12.638040` | `0.728732` | `0.822516` | **`+12.87%`** | `1.1660` | `0.660815` |
| `0.40` | `(0.20, 0.20)` | `5.524904` | `0.630639` | `0.674166` | **`+6.90%`** | `0.9132` | `0.660815` |
| `0.50` | `(0.25, 0.25)` | `2.272276` | `0.548640` | `0.569892` | **`+3.87%`** | `0.7054` | `0.660815` |
| `0.60` | `(0.30, 0.30)` | `0.820443` | `0.474745` | `0.485111` | **`+2.18%`** | `0.5345` | `0.660815` |

The NS-only ratios (`0.859` at $z=0.2$, `0.631` at $z=0.4$, `0.475` at $z=0.6$) vary strongly across $z$ (confirming the reviewer's check), and quark–gluon mixing adds a further `+2.2%` to `+27.2%` enhancement over `z in [0.2, 0.6]`.

**Regenerated identified-pair predictions** (representative rows; full `16` rows in `data/results_t4.json`; `GL-48` matches exact SymPy $I_u(0.20, 0.20) = 5.524904010225$ to `< 1e-13`):

| $Q$ (GeV) | $(z_1, z_2)$ | $M_{12}$ (GeV) | In $R=0.4$ | $\frac{1}{\sigma_0}\frac{d\sigma_u}{dz_1 dz_2 dM_{12}^2}$ ($\text{GeV}^{-2}$) | $R_{\mathrm{full}}$ | $R_{\mathrm{NS}}$ | $\delta_{\mu_m}$ | $\delta_{\mu_F}$ | $\delta_{\mathrm{scale}}$ | $\delta_{\alpha_s}$ | $\delta_{\mathrm{IR}}$ | $\delta_{\mathrm{UV}}$ | $\delta_{\mathrm{tot}}$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `10.58` | `(0.20,0.20)` | `1.5` | No | `0.108613` | `0.7864` | `0.7454` | `15.27%` | `13.74%` | `20.54%` | `1.98%` | `4.00%` | `12.56%` | `24.49%` |
| `91.1876` | `(0.20,0.20)` | `2.0` | Yes | `0.040514` | `0.6093` | `0.5667` | `19.64%` | `10.13%` | `22.10%` | `1.34%` | `2.25%` | `0.30%` | `22.25%` |
| `91.1876` | `(0.20,0.20)` | `3.0` | Yes | `0.016687` | `0.6742` | `0.6306` | `12.89%` | `9.65%` | `16.10%` | `1.19%` | `1.00%` | `0.68%` | `16.19%` |
| `91.1876` | `(0.28,0.12)` | `3.0` | Yes | `0.026115` | `0.6992` | `0.6592` | `14.49%` | `8.83%` | `16.97%` | `1.23%` | `1.00%` | `0.68%` | `17.06%` |
| `240.0` | `(0.20,0.20)` | `3.0` | Yes | `0.014822` | `0.5988` | `0.5568` | `11.99%` | `8.74%` | `14.83%` | `1.06%` | `1.00%` | `0.10%` | `14.91%` |
| `240.0` | `(0.20,0.20)` | `5.0` | Yes | `0.005013` | `0.6693` | `0.6261` | `8.58%` | `8.30%` | `11.94%` | `0.96%` | `0.36%` | `0.27%` | `11.99%` |
| `240.0` | `(0.20,0.20)` | `8.0` | Yes | `0.001884` | `0.7300` | `0.6872` | `5.87%` | `7.89%` | `9.83%` | `0.91%` | `0.14%` | `0.69%` | `9.90%` |

Varying $\mu_m$ consistently in both $\alpha_s(\mu_m)$ and the RG evolution starting scale gives partial LO scale cancellation ($\delta_{\mu_m} = 5.9\text{–}12.9\%$ for $M_{12} = 3\text{–}8\,\mathrm{GeV}$), with combined $(\mu_m, \mu_F)$ LO scale variation (`9.8–16.1%` inside the optimal LEP/FCC-ee window, vs `<= 1.2%` $\alpha_s$ and `<= 1.0%` power corrections) remaining the dominant uncertainty.

### 4.4 Artru–Collins analyzing-power Mellin-moment RG suppression from Belle ($10.58\,\mathrm{GeV}$)

For $A_{UT}^{\mathrm{AC}} \propto H_1^{\sphericalangle q} H_1^{\sphericalangle \bar q} / (D_1^q D_1^{\bar q})$ in the non-singlet sector, exact 80-dps Arb evolution gives:
- $Q = 29.0\,\mathrm{GeV}$: `0.978100` ($N=2$), `0.988989` ($N=3$), `0.993379` ($N=4$).
- $Q = 91.1876\,\mathrm{GeV}$: `0.957869` ($N=2$), `0.978708` ($N=3$), `0.987170` ($N=4$).
- $Q = 240.0\,\mathrm{GeV}$: `0.943492` ($N=2$), `0.971335` ($N=3$), `0.982701` ($N=4$).

---

## Theorem 5 — Nonperturbative 1+1D Massive Schwinger Model ($\mathrm{QED}_2$) Benchmark

**Source:** `scripts/prove_theorem_5.py` + `scripts/crosscheck.cpp` $\to$ `data/results_t5.json`.

We implement the Kogut–Susskind staggered-fermion Hamiltonian on $N = 8, 10, 12, 14, 16$ sites with open boundary conditions, Gauss's law eliminated exactly in the $Q_{\mathrm{tot}} = 0$ half-filling sector ($\dim = \binom{N}{N/2} = 70, 252, 924, 3432, 12870$), solved via Lanczos with full double-pass reorthogonalization and cyclic Jacobi diagonalization.

### 5.1 Continuum strong-coupling verification (`arXiv:2406.01891v2`)

At 80-dps Arb: $m_S/g = 1/\sqrt{\pi} = 0.564189583548$, $\langle\bar\psi\psi\rangle_0/g = -e^{\gamma_E} m_S/(2\pi g) = -0.159928834922$, and $f_\eta = 1/\sqrt{4\pi} = 0.282094791774$. Comparing bare ($m_{\mathrm{lat}} = 0$) vs Dempsey–Klebanov–Pufu–Zan (DKPZ) mass-shifted ($m_{\mathrm{lat}} = m - g^2 a/8$) sequences at fixed $Lg = 12$ ($m/g = 0$):

| $N$ | $ag$ | $\dim$ | $M_1/g$ (bare) | $\langle\bar\psi\psi\rangle/g$ (bare) | $M_1/g$ (DKPZ) | $\langle\bar\psi\psi\rangle/g$ (DKPZ) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `8` | `1.5000` | `70` | `0.935541` | `-0.235379` | `0.617571` | `-0.171332` |
| `10` | `1.2000` | `252` | `0.856745` | `-0.238959` | `0.607136` | `-0.168562` |
| `12` | `1.0000` | `924` | `0.812103` | `-0.236217` | `0.605538` | `-0.165891` |
| `14` | `0.8571` | `3432` | `0.783145` | `-0.231740` | `0.606533` | `-0.163826` |
| `16` | `0.7500` | `12870` | `0.762431` | `-0.227064` | `0.608166` | `-0.162272` |

The DKPZ shift eliminates the dominant $\mathcal{O}(a)$ mass renormalization, bringing the chiral condensate at $N=16$ to `-0.162272` (within `1.47%` of continuum `-0.159929`, vs `42.0%` bare error) and $M_1/g$ to `0.608166` (matching finite-volume OBC momentum shift $\sqrt{m_S^2 + (\pi/12)^2} = 0.6220$ up to small $\mathcal{O}(a^2, 1/L)$ corrections; linear $a\to 0$ extrapolation gives `0.595567`, `5.56%` above $m_S/g$). At $m/g = 0.25$ with DKPZ shift, $M_1/g = 1.0310, 1.0290, 1.0314$ across $N=10, 12, 14$ (above the strong-coupling formula $m_\eta^{\mathrm{SC}}/g = 0.9059$ as expected in the intermediate-coupling regime).

### 5.2 Real-time $Q\bar Q$ string-breaking quench and exact dihadron number sum rule

Starting from a dipole-excited $Q\bar Q$ string state on $N=12$ ($Lg = 10, m/g = 0.1$, DKPZ shift) and evolving with complex Krylov matrix exponentials ($m=24, dt=0.25/g$), we measure the idempotent meson-content particle operator $\hat p_c = n_{2c+1} \in \{0, 1\}$ per unit cell and the two-pair operator $\sum_{c_1\ne c_2}\hat p_{c_1}\hat p_{c_2}$:

| $t g$ | Norm | Energy drift $\Delta E$ | $\langle \mathcal{N} \rangle$ | $\langle \mathcal{N}(\mathcal{N}-1) \rangle$ | Pair sum-rule error |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `0.0` | `1.000000000000` | `0.000e+00` | `2.332099` | `4.017117` | `0.000e+00` |
| `2.0` | `1.000000000000` | `3.364e-14` | `3.267617` | `8.571199` | `0.000e+00` |
| `4.0` | `1.000000000000` | `5.940e-14` | `2.700829` | `5.536683` | `0.000e+00` |
| `6.0` | `1.000000000000` | `6.595e-14` | `2.983041` | `6.696196` | `0.000e+00` |
| `8.0` | `1.000000000000` | `8.721e-14` | `2.586668` | `4.986411` | `0.000e+00` |

As the initial string breaks ($tg = 0 \to 2.0$), $\langle\mathcal{N}(\mathcal{N}-1)\rangle$ more than doubles (`4.017 -> 8.571`), while unitarity, energy conservation (`<= 8.72e-14`), and the discrete dihadron number sum rule (`0.000e+00`) hold to machine precision.

---

## Primary-Source Printed-PDF Audit

**Source:** `scripts/audit_literature.py` $\to$ `data/audit_report.json` (zero hardcoded `verified`/`confirmed` booleans; all flags computed dynamically).

Split strictly into **`9` `checked_by_calculation` entries** (`4` dynamically flagged, zero hardcoded `verified`/`confirmed` booleans; `2610.25607v1` flagged as a convention difference) and **`20` `manual_reading_only` entries** (including card sources `hep-ph/9411384v2`, `2209.14872v2`, `2610.28207v1`, the 35.8 MB NSAC 2023 LRP PDF, and the `1/(4z)` vs `1/(64\pi^3 z_1 z_2)` convention debate `2412.12282v1`, `2502.15817v2`, `2602.09211v1`):

| Source | Location | Recomputed | Printed / Ref | Flagged? |
| :--- | :--- | :--- | :--- | :---: |
| `arXiv:2305.11995v2` (PRL 132, 011902) | Prose before Eq. (17), p. 4 (PNG inspected) | $J_{\text{exact}}/J_{\text{printed}} = 0.770$ at $M_h=0.77\,\mathrm{GeV}$ | `1.0` (omits $M_h$; Eq. (17) itself includes $M_h$) | **FLAGGED** |
| `arXiv:hep-ph/0310196` (PLB 578, 139) | After Eq. (15), p. 5 (PNG inspected) & Eq. (18) | $(\alpha_s(M_Z)/\alpha_{\mathrm{em}}(M_Z))^2 = 227.95$ | `1.0` (typo $\alpha_s^2$ vs $\alpha_{\mathrm{em}}^2$; Eq. (18) phase space) | **FLAGGED** |
| `arXiv:2507.17444v2` (Feb 2026) | Table I, p. 4 (PNG inspected) | $\sum N_i r_i = 86.33$, $Z(46)=3.4425$, $Z(43)=3.7272$ | $\chi^2=86.4$, $Z=3.44$ | OK (rounding) |
| `arXiv:2507.17444v2` (Feb 2026) | Eq. (4), p. 3 & Fig. 2, p. 4 (PNG inspected) | Quark `+17.79%`, gluon `2.0505x` at $\mu=45.6\,\mathrm{GeV}$ | `0%` / `1.0x` ($w\to 1$ drops $w^2$ inside $Q^2$; caption cites unrendered inset) | **FLAGGED** |
| `arXiv:2507.17444v2` (Feb 2026) | Eq. (6), p. 2 | `4.000000000` ($3C_F$) | `4.000000000` | OK |
| `arXiv:2507.15820v1` (Jul 2025) | Eq. (16) | `4.00000000000` ($3C_F$) | `4.0` ($3C_F$) | OK |
| `arXiv:hep-ph/0703265` (PLB 650, 81) | Eqs. (24)–(28), p. 6 | $N_{1\mathrm{h}} = 3$ at $(n,m)=(2,2)$ | `3` (note $A(n+m)$ index shift) | OK |
| `arXiv:2406.01891v2` (Dec 2024) | Eqs. (2)–(3) | `0.055615` rel. diff. vs $m_S/g$ ($L=12/g$ OBC) | $m_S/g = 0.5641895835$ | OK (FV shift) |
| `arXiv:2610.25607v1` (Card Source 3) | DiFF Eqs. (20)–(23) | $1/(4z)$ vs PCMS ND ratio `62.01255336` ($2\pi^3$) at $z_1=z_2=0.25$ | `1.0` (author notes factor depends on sum-rule convention; `eq-DiFF-evo` consistent w/ `eq-DGLAP`) | **CONVENTION** (see `2412.12282`, `2502.15817`, `2602.09211`) |
