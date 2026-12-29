# PC-1013: First-principles dihadron fragmentation in hard jets (partial result)

Certified analytical and numerical **partial result** for OpenRSI Physics Commons problem **PC-1013** (`PC-001013`).

## Scope

Whether continuum 3+1D QCD allows first-principles computation with controlled errors of the *nonperturbative* dihadron fragmentation functions $D_1^{h_1 h_2/i}(z_1, z_2, M_{12}^2; \mu_0)$ and interference functions $H_1^{\sphericalangle\, h_1 h_2/i}(z_1, z_2, M_{12}^2; \mu_0)$ in the **hadronic-size** region $M_{12} \sim \Lambda_{\mathrm{QCD}}$ remains strictly **open**.

This repository delivers:

1. **Theorem 1 (`scripts/prove_theorem_1.py`, `data/results_t1.json`):** Exact $6\times 6$ frame Jacobians, Källén threshold phase-space bounds (`21` points, 80-dps Arb), Poisson factorial and continuous 3-body Dirichlet sum rules, exact LO RG closure of the conditional momentum sum rule across all four splitting channels (plus regulated endpoint cancellation), exact LO RG equivalence between the $1/(4z)$ and $1/(64\pi^3 z_1 z_2)$ normalization conventions (differing by $4\pi^3 z(1-\zeta^2)$ at fixed $\zeta$, yielding ordinary $du/u$ DGLAP evolution and the identically reweighted sum rule; citing `arXiv:2412.12282`, `2502.15817`, `2602.09211`), and exact $C/P$/isospin symmetries for $\pi^+\pi^-$.
2. **Theorem 2 (`scripts/prove_theorem_2.py`, `data/results_t2.json`):** Exact double-Mellin LO evolution for extended DiFFs ($N_{1\mathrm{h}} = n+m-1$, $\zeta$-invariance) and collinear integrated DiFFs (Euler-Beta real splitting kernels, exact componentwise $m=2$ closure, closed-form spectral solution agreeing with momentum sum rule to $\le 6.33\times 10^{-81}$), exact chiral-odd $H_1^\sphericalangle$ positivity preservation ($\delta\gamma_{qq}^{(0)}(N) - \gamma_{qq}^{(0)}(N) = -C_F/(N(N+1)) < 0$), and 80-dps Arb 1-loop/2-loop $\overline{\mathrm{MS}}$ running $\alpha_s(\mu)$ with continuous $m_c=1.27, m_b=4.18\,\mathrm{GeV}$ matching.
3. **Theorem 3 (`scripts/prove_theorem_3.py`, `data/results_t3.json`):** Large-$M_{12}$ perturbative QCD matching ($\Lambda_{\mathrm{QCD}} \ll M_{12} \ll Q$) with exact finite-mass threshold factor, exact $\mathcal{O}(\alpha_s)$ quark (`3 C_F = 4`) and gluon (`14/5 C_A + 1/5 N_f = 9.4` at $N_f=5$) EEC-DiFF matching, IRC-safe $z_1 z_2 D_1$ Legendre partial-wave parity proof via 2D tanh–sinh quadrature (gluon $P/S = 0$ identically vs nonzero perturbative quark $P$-wave for $\pi^+\pi^-$), and quantitative audit of the $w\to 1$ LL truncation in `arXiv:2507.17444v2` Eq. (4) (`+17.79%` quark overshoot and `2.05x` gluon overshoot at $\mu = 45.6\,\mathrm{GeV}$, visually confirmed against Fig. 2).
4. **Theorem 4 (`scripts/prove_theorem_4.py`, `data/results_t4.json`):** Explicit $\overline{\mathrm{MS}}$ narrow-jet factorization ($\mu_H=Q, \mu_F=Q/2, \mu_m=M_{12}$, $R_{\mathrm{jet}}=0.4$), exact $d=4-2\epsilon$ Dalitz integration of de Florian–Vanni (`hep-ph/0310196`) verifying cancellation of both $1/\epsilon^2$ and $1/\epsilon$ poles (leaving exact finite $+3/2$, i.e. $R_{e^+e^-}=1+\alpha_s/\pi$) plus single-quark $P_{qq}$/Appendix $f_q, f_g$ checks and 2-hadron $\overline{\mathrm{MS}}$ counterterm cancellation, optimal matching-window scaling law $M_{12}^* \propto \sqrt{\Lambda_{\mathrm{QCD}} z Q}$, full $x$-space LO timelike DGLAP convolution evolution with quark–gluon mixing and continuous $N_f=3\to 4\to 5$ threshold matching (regenerated `16` benchmark-FF prediction rows + `5`-point `z`-scan, validated pointwise against 80-dps Arb `GL-64` to `1.49e-15` and via Mellin moments), and Artru–Collins analyzing-power RG suppression ratios.
5. **Theorem 5 (`scripts/prove_theorem_5.py`, `scripts/crosscheck.cpp`, `data/results_t5.json`):** Nonperturbative 1+1D massive Schwinger model ($\mathrm{QED}_2$) Kogut–Susskind Lanczos ED ($N=8\text{–}16$, $\dim$ up to `12870`) comparing bare vs DKPZ mass-shifted continuum convergence against `arXiv:2406.01891v2`, plus a complex Krylov real-time $Q\bar Q$ string-breaking quench verifying energy conservation (`<= 8.72e-14`), unitarity, and the exact discrete dihadron number sum rule $\langle\mathcal{N}(\mathcal{N}-1)\rangle$ (`0.000e+00` residual).
6. **Primary-source printed-PDF audit (`scripts/audit_literature.py`, `data/audit_report.json`):** `9` `checked_by_calculation` entries (`4` dynamically flagged, including `2610.25607v1` noted as a normalization convention difference; zero hardcoded `verified`/`confirmed` booleans) and `20` `manual_reading_only` entries.

## Quick Verification

Requires Python 3 with `sympy`, `mpmath`, `python-flint`, and a standard ISO C++17 compiler (`g++`).

```bash
./verify.sh
```

`verify.sh` refuses `python3 -O` and `PYTHONOPTIMIZE=1`, verifies `manifest.json` (`pc-manifest/1` SHA-256), checks `PYC_COUNT=0` and `LEAK_HITS=0`, compiles & replays `scripts/crosscheck.cpp` (`-std=c++17 -O2 -Wall -Wextra -Werror`) verifying byte-identical output and cross-check residuals against T2–T5, and runs `27` adversarial tamper tests.

## Repository Contents

- `proof.md` — full proofs, tables, scheme specification, and primary-source audit summary
- `log.md` — chronological research and bug-catch log
- `trace/events.jsonl` — redacted `pc-trace/1` provenance log
- `scripts/` — `prove_theorem_1.py`..`5.py`, `crosscheck.cpp`, `audit_literature.py`, `build_manifest.py`, `check_all.py`
- `data/` — deterministic JSON outputs and `crosscheck_out.txt`
- `manifest.json` — SHA-256 manifest (`pc-manifest/1`)
- `check_output.txt` — captured clean `./verify.sh` gate output
- `verify.sh`, `LICENSE`, `.gitignore`

No third-party PDFs, LaTeX sources, or restricted datasets are redistributed.

## License

Apache-2.0 for code; CC BY 4.0 for text, proofs, and data.
