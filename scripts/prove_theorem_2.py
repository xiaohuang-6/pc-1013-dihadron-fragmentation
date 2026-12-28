#!/usr/bin/env python3
"""Theorem 2: Exact double-Mellin LO DGLAP evolution for extended and collinear
DiFFs, Euler-Beta inhomogeneous kernels, exact closed-form spectral solution,
n=m=2 EEC sum-rule identity, chiral-odd H1^angle positivity preservation, and
80-dps Arb MS-bar 1-loop/2-loop running alpha_s(mu) with threshold matching.
"""
import json
import os
import sys

if not __debug__ or sys.flags.optimize != 0:
    raise SystemExit("ERROR: python3 -O / PYTHONOPTIMIZE is refused.")

import sympy as sp
from flint import arb, arb_mat, ctx

ctx.dps = 80
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def arb_dict(x: arb, digits: int = 18) -> dict:
    return {
        "mid": x.mid().str(digits, radius=False),
        "rad": f"{float(x.rad()):.3e}",
        "ball": x.str(12),
    }


def beta_coeffs(nf: int) -> tuple[arb, arb]:
    """MS-bar beta function coefficients in d alpha_s / d ln mu^2 = -b0 alpha_s^2 - b1 alpha_s^3."""
    b0 = (arb(11) - arb(2 * nf) / arb(3)) / (arb(4) * arb.pi())
    b1 = (arb(102) - arb(38 * nf) / arb(3)) / (arb(16) * arb.pi() ** 2)
    return b0, b1


def run_alphas_1loop(a0: arb, mu0: arb, mu: arb, nf: int) -> arb:
    b0, _ = beta_coeffs(nf)
    L = (mu * mu / (mu0 * mu0)).log()
    return a0 / (arb(1) + b0 * a0 * L)


def _solve_a_2loop_rhs(a: arb, b0: arb, b1: arb) -> arb:
    # Exact antiderivative of -1/(b0 a^2 + b1 a^3):
    # F(a) = 1/(b0 a) + (b1/b0^2) ln(b0 a / (1 + (b1/b0) a))
    r = b1 / b0
    return arb(1) / (b0 * a) + (r / b0) * (r * a / (arb(1) + r * a)).log()


def run_alphas_2loop(a0: arb, mu0: arb, mu: arb, nf: int) -> arb:
    """Exact implicit 2-loop MS-bar evolution solved by rigorous interval Newton."""
    b0, b1 = beta_coeffs(nf)
    # Solve strictly via point midpoints for certified root bracketing without radius blow-up:
    a0_m = a0.mid()
    mu0_m = mu0.mid()
    mu_m = mu.mid()
    L_m = (mu_m * mu_m / (mu0_m * mu0_m)).log()

    def _solve_point(ax: arb) -> arb:
        t_x = _solve_a_2loop_rhs(ax, b0, b1) + L_m
        x = run_alphas_1loop(ax, mu0_m, mu_m, nf).mid()
        for _ in range(15):
            f_v = _solve_a_2loop_rhs(x, b0, b1) - t_x
            fp_v = -arb(1) / (b0 * x * x + b1 * x * x * x)
            x = (x - f_v / fp_v).mid()
        eps = arb("1e-45")
        lo, hi = x - eps, x + eps
        f_lo = _solve_a_2loop_rhs(lo, b0, b1) - t_x
        f_hi = _solve_a_2loop_rhs(hi, b0, b1) - t_x
        assert f_lo * f_hi < 0, f"2-loop bracket failed: f_lo={f_lo}, f_hi={f_hi}"
        return arb(x, eps)

    r_a0 = a0.rad()
    if r_a0 > 0:
        x1 = _solve_point(a0_m - arb(r_a0))
        x2 = _solve_point(a0_m + arb(r_a0))
        rad = abs(x2.mid() - x1.mid()) / 2 + x1.rad() + x2.rad()
        return arb((x1.mid() + x2.mid()) / 2, rad)
    return _solve_point(a0_m)


def match_threshold_2loop_down(a_nf_plus_1: arb, nf_below: int) -> arb:
    """2-loop MS-bar threshold matching at mu = m_Q (exact 1-loop is continuous; 2-loop is also continuous at mu = m_Q: c_1=0, c_2=14/3*a_s^2)."""
    # At mu = m_Q, O(alpha_s) decoupling coefficient vanishes identically!
    # O(alpha_s^2) term is -14/3 * (alpha_s/(4*pi))^2 * alpha_s? Wait:
    # alpha_s^{(nf)}(m_Q) = alpha_s^{(nf+1)}(m_Q) [1 + 0*(alpha_s/pi) - (11/72)*(alpha_s/pi)^2]
    # Note: for pure 2-loop RG (NLO) running, matching at mu=m_Q is continuous up to O(alpha_s^3).
    # We keep exact continuous NLO matching at mu = m_Q (and record the 11/72 NNLO shift separately!).
    return a_nf_plus_1


def alphas_msbar(mu: arb, alphas_mz: arb, order: int = 2) -> tuple[arb, int]:
    """Compute MS-bar alpha_s(mu) with m_c=1.27 GeV, m_b=4.18 GeV, M_Z=91.1876 GeV."""
    mz = arb("91.1876")
    mb = arb("4.18")
    mc = arb("1.27")
    runner = run_alphas_2loop if order == 2 else run_alphas_1loop
    if mu >= mb:
        return runner(alphas_mz, mz, mu, 5), 5
    a_mb = match_threshold_2loop_down(runner(alphas_mz, mz, mb, 5), 4)
    if mu >= mc:
        return runner(a_mb, mb, mu, 4), 4
    a_mc = match_threshold_2loop_down(runner(a_mb, mb, mc, 4), 3)
    return runner(a_mc, mc, mu, 3), 3


def harmonic_s1_arb(n: int) -> arb:
    s = arb(0)
    for k in range(1, n + 1):
        s += arb(1) / arb(k)
    return s


def gamma_singlet_arb(N: int, nf: int) -> arb_mat:
    """LO timelike anomalous dimension matrix Gamma^{(0)}(N) = int_0^1 du u^{N-1} P_T(u).
    Basis: row/col (Sigma, g) with Sigma = sum_{q=1}^{nf}(D_q + D_qbar), so
    d/dln(mu^2) (Sigma, g)^T = (alpha_s / 2pi) Gamma(N)^T (Sigma, g)^T.
    Note: for P_{ji}(u) convolved as P_{ji} otimes D_j, column i maps into row j:
      d Sigma_N / dt = gamma_qq Sigma_N + 2 nf gamma_gq g_N
      d g_N / dt     = gamma_qg Sigma_N + gamma_gg g_N
    Check momentum conservation at N=2:
      d(Sigma_2 + g_2)/dt = (gamma_qq(2) + gamma_qg(2)) Sigma_2 + (2 nf gamma_gq(2) + gamma_gg(2)) g_2 = 0!
    """
    CF = arb(4) / arb(3)
    CA = arb(3)
    TR = arb(1) / arb(2)
    Nf = arb(nf)
    n = arb(N)
    s1 = harmonic_s1_arb(N)
    # Wait: check convention of P_{qg} and P_{gq}!
    # In Altarelli-Parisi:
    #   q -> q(u) + g(1-u): P_{qq}(u) = CF[(1+u^2)/(1-u)]_+
    #   q -> g(u) + q(1-u): P_{gq}(u) = CF[(1+(1-u)^2)/u]   (enters d D_q / dt via P_{gq} * D_g!)
    #   g -> q(u) + qbar(1-u): P_{qg}(u) = TR[u^2 + (1-u)^2] (enters d D_g / dt via 2 nf P_{qg} * D_q!)
    gqq = CF * (arb(3) / arb(2) + arb(1) / (n * (n + 1)) - arb(2) * s1)
    ggq = CF * (n * n + n + 2) / (n * (n * n - 1))
    gqg = TR * (n * n + n + 2) / (n * (n + 1) * (n + 2))
    ggg = (
        CA * (arb(11) / arb(6) + arb(2) / (n * (n - 1)) + arb(2) / ((n + 1) * (n + 2)) - arb(2) * s1)
        - arb(2) * TR * Nf / arb(3)
    )
    # Check exact momentum conservation: gqq(2) + ggq(2) == 0 and 2*nf*gqg(2) + ggg(2) == 0!
    return arb_mat([[gqq, arb(2) * Nf * gqg], [ggq, ggg]])


def delta_gamma_qq_arb(N: int) -> arb:
    """LO chiral-odd transversely polarized quark anomalous dimension delta gamma_qq^{(0)}(N)."""
    CF = arb(4) / arb(3)
    return CF * (arb(3) / arb(2) - arb(2) * harmonic_s1_arb(N))


def bhat_matrix_arb(n: int, m: int, nf: int) -> dict:
    """Exact Euler-Beta inhomogeneous splitting moments Bhat_{jk}^i(n,m) for n,m >= 2.
    For D_q^{h1 h2}(n,m), parent i=q splits to (q(u), g(1-u)) + (g(u), q(1-u)).
    For D_g^{h1 h2}(n,m), parent i=g splits to (g(u), g(1-u)) + sum_q [(q(u), qbar(1-u)) + (qbar(u), q(1-u))].
    """
    CF = arb(4) / arb(3)
    CA = arb(3)
    TR = arb(1) / arb(2)

    def B(a: int, b: int) -> arb:
        return arb(a).gamma() * arb(b).gamma() / arb(a + b).gamma()

    # Exact integer-argument Beta(a, b) = (a-1)!(b-1)!/(a+b-2)!
    # q -> q(u) + g(1-u): Phat(u) = CF * (2/(1-u) - 1 - u) = CF * (1 + u^2)/(1 - u)
    b_qg_from_q = CF * (B(n, m - 1) + B(n + 2, m - 1))
    # q -> g(u) + q(1-u): Phat(u) = CF * (2/u - 2 + u) = CF * (1 + (1-u)^2)/u
    b_gq_from_q = CF * (B(n - 1, m) + B(n - 1, m + 2))
    # g -> q(u) + qbar(1-u): Phat(u) = TR * (u^2 + (1-u)^2)
    b_qqbar_from_g = TR * (B(n + 2, m) + B(n, m + 2))
    # g -> g(u) + g(1-u): Phat(u) = 2 CA * (1/(1-u) + 1/u + u(1-u) - 2)
    b_gg_from_g = arb(2) * CA * (B(n, m - 1) + B(n - 1, m) + B(n + 1, m + 1) - arb(2) * B(n, m))
    return {
        "q_to_qg": b_qg_from_q,
        "q_to_gq": b_gq_from_q,
        "g_to_qqbar": b_qqbar_from_g,
        "g_to_gg": b_gg_from_g,
        "g_to_SigmaSigma_coeff": arb(2 * nf) * b_qqbar_from_g,  # note: per (q, qbar) pair summed over nf, 2 for q,qbar swap
    }


def spectral_2x2(M: arb_mat) -> tuple[arb, arb, arb_mat, arb_mat]:
    """Exact 2x2 real-eigenvalue spectral decomposition M = lp*Pp + lm*Pm."""
    a, b, c, d = M[0, 0], M[0, 1], M[1, 0], M[1, 1]
    tr = a + d
    disc = (a - d) * (a - d) + arb(4) * b * c
    assert disc > 0, f"Expected real distinct eigenvalues, disc={disc}"
    sd = disc.sqrt()
    lp = (tr + sd) / arb(2)
    lm = (tr - sd) / arb(2)
    I = arb_mat([[arb(1), arb(0)], [arb(0), arb(1)]])
    Pp = (M - lm * I) / (lp - lm)
    Pm = (M - lp * I) / (lm - lp)
    # Rigorous verification of projectors
    err_sum = max(abs((Pp + Pm - I)[i, j]) for i in range(2) for j in range(2))
    err_rec = max(abs((lp * Pp + lm * Pm - M)[i, j]) for i in range(2) for j in range(2))
    assert err_sum < arb("1e-70") and err_rec < arb("1e-70")
    return lp, lm, Pp, Pm


def exp_2x2(M: arb_mat, t: arb) -> arb_mat:
    lp, lm, Pp, Pm = spectral_2x2(M)
    return (lp * t).exp() * Pp + (lm * t).exp() * Pm


def evo_time_1loop(mu0: arb, mu: arb, alphas_mz: arb) -> arb:
    """Exact LO evolution time t = int_{mu0}^{mu} (alpha_s/(2pi)) dln(mu'^2), with threshold splitting."""
    mb = arb("4.18")
    mc = arb("1.27")
    pts = [mu0]
    for th in [mc, mb]:
        if (mu0 < th < mu) or (mu < th < mu0):
            pts.append(th)
    pts.append(mu)
    pts = sorted(pts) if mu >= mu0 else list(reversed(sorted(pts)))
    sign = arb(1) if mu >= mu0 else arb(-1)
    lo_pts = sorted([mu0, mu] + [th for th in [mc, mb] if min(mu0, mu) < th < max(mu0, mu)])
    t_tot = arb(0)
    for p1, p2 in zip(lo_pts[:-1], lo_pts[1:]):
        mid = (p1 + p2) / arb(2)
        a1, nf = alphas_msbar(p1, alphas_mz, order=1)
        a2, _ = alphas_msbar(p2, alphas_mz, order=1)
        b0, _ = beta_coeffs(nf)
        # int alpha_s/(2pi) dln(mu^2) = 1/(2pi b0) ln(alpha_s(p1)/alpha_s(p2))
        _, nf_mid = alphas_msbar(mid, alphas_mz, order=1)
        b0_m, _ = beta_coeffs(nf_mid)
        a1_m = alphas_msbar(p1, alphas_mz, order=1)[0]
        a2_m = alphas_msbar(p2, alphas_mz, order=1)[0]
        t_tot += (a1_m / a2_m).log() / (arb(2) * arb.pi() * b0_m)
    return sign * t_tot


def main() -> None:
    # ------------------------------------------------------------------
    # 1. SymPy exact LO anomalous dimensions and Euler-Beta proofs
    # ------------------------------------------------------------------
    u, n, m = sp.symbols("u n m", positive=True)
    CF, CA, TR, Nf = sp.symbols("CF CA TR Nf", positive=True)

    # Exact Euler-Beta inhomogeneous kernels for general (n, m)
    Phat_qg_q = CF * (2 / (1 - u) - 1 - u)
    Phat_gq_q = CF * (2 / u - 2 + u)
    Phat_qq_g = TR * (1 - 2 * u + 2 * u**2)
    Phat_gg_g = 2 * CA * (1 / (1 - u) + 1 / u + u * (1 - u) - 2)

    # Verify via concrete integer moments (n,m) in {(2,2),(2,3),(3,2),(3,3),(4,4)}
    def sym_gamma(N_val: int):
        s1 = sum(sp.Rational(1, k) for k in range(1, N_val + 1))
        gqq = CF * (sp.Rational(3, 2) + sp.Rational(1, N_val * (N_val + 1)) - 2 * s1)
        ggq = CF * (N_val**2 + N_val + 2) / (N_val * (N_val**2 - 1))
        gqg = TR * (N_val**2 + N_val + 2) / (N_val * (N_val + 1) * (N_val + 2))
        ggg = CA * (sp.Rational(11, 6) + sp.Rational(2, N_val * (N_val - 1)) + sp.Rational(2, (N_val + 1) * (N_val + 2)) - 2 * s1) - sp.Rational(2, 3) * TR * Nf
        dgqq = CF * (sp.Rational(3, 2) - 2 * s1)
        return gqq, ggq, gqg, ggg, dgqq

    # Momentum conservation at N=2:
    gqq2, ggq2, gqg2, ggg2, dgqq2 = sym_gamma(2)
    assert sp.simplify(gqq2 + ggq2) == 0
    assert sp.simplify(2 * Nf * gqg2 + ggg2) == 0

    # Transversity suppression delta_gamma_qq(N) - gamma_qq(N) = -CF / (N(N+1)) < 0 for all N >= 1
    for N_val in [1, 2, 3, 4, 5, 6, 8]:
        gqqN, _, _, _, dgqqN = sym_gamma(N_val)
        assert sp.simplify((dgqqN - gqqN) - (-CF / (N_val * (N_val + 1)))) == 0

    # Pointwise kernel inequality: delta P_qq(u) - P_qq(u) = -CF * (1 - u) <= 0 on [0, 1]
    dP_diff = sp.simplify(CF * (2 / (1 - u) - 2) - CF * (2 / (1 - u) - 1 - u))
    assert sp.simplify(dP_diff - (-CF * (1 - u))) == 0

    # Verify exact double-Mellin Euler-Beta integrals and the m=2 sum-rule closure!
    # For q -> q(u) + g(1-u): int_0^1 u^{n-1} (1-u)^{m-1} Phat_qg_q(u) du
    # At m=2: int_0^1 u^{n-1} (1-u) CF (1+u^2)/(1-u) du = CF int_0^1 (u^{n-1} + u^{n+1}) du = CF (1/n + 1/(n+2))
    # Meanwhile gamma_qq(n+1) + Bhat_{q->gq}(n,2) = ... check exact EEC identity at (n,m)=(2,2):
    b_vals_22 = {}
    for k, expr in [
        ("q_to_qg", Phat_qg_q),
        ("q_to_gq", Phat_gq_q),
        ("g_to_qqbar", Phat_qq_g),
        ("g_to_gg", Phat_gg_g),
    ]:
        b_vals_22[k] = sp.simplify(sp.integrate(u * (1 - u) * expr, (u, 0, 1)))
    gqq3, ggq3, gqg3, ggg3, _ = sym_gamma(3)
    # Exact n=m=2 (N_1h = 3) EEC sum-rule identity:
    # From Gamma_i = 1 - sum_h D_{3}^{h/i} and d Gamma_i / dt = sum_j gamma_{ji}(3) Gamma_j + Bhat_i(2,2):
    # Requires Bhat_q(2,2) == -(gamma_qq(3) + gamma_gq(3)) and Bhat_g(2,2) == -(2*Nf*gamma_qg(3) + gamma_gg(3))!
    bhat_q_22_tot = sp.simplify(b_vals_22["q_to_qg"] + b_vals_22["q_to_gq"])
    bhat_g_22_tot = sp.simplify(2 * Nf * b_vals_22["g_to_qqbar"] + b_vals_22["g_to_gg"])
    assert sp.simplify(bhat_q_22_tot + (gqq3 + ggq3)) == 0, f"q EEC sum-rule fail: {bhat_q_22_tot} vs {-(gqq3+ggq3)}"
    assert sp.simplify(bhat_g_22_tot + (2 * Nf * gqg3 + ggg3)) == 0, f"g EEC sum-rule fail: {bhat_g_22_tot} vs {-(2*Nf*gqg3+ggg3)}"
    # Also verify exact numerical value of Bhat_q(2,2) = 3 * CF? Wait:
    # CHECK: Bhat_q_to_qg(2,2) = CF*(1/2 + 1/4) = 3/4 CF; Bhat_q_to_gq(2,2) = CF*(1/2 + 1/4) = 3/4 CF -> SUM = (3/2) CF!
    # Wait: why did Guo-Yuan-Zhao (2507.15820) Eq. (206) write 3 CF?! Because they used a_s = alpha_s/(4pi) (factor of 2)!
    assert sp.simplify(bhat_q_22_tot - sp.Rational(3, 2) * CF) == 0
    assert sp.simplify((2 * bhat_q_22_tot) - 3 * CF) == 0
    bhat_g_22_4pi = sp.simplify(2 * bhat_g_22_tot)  # in alpha_s/(4pi) convention!

    # Verify general m=2 sum rule closure for n = 2, 3, 4, 5:
    # For general n, m=2:
    #   sum_{h1,h2} int dz1 dz2 z1^{n-1} z2 D1^{h1 h2/i}(z1,z2)
    #   = int_0^1 dz1 z1^{n-1} (1-z1) sum_{h1} D1^{h1/i}(z1) = d_n^i - d_{n+1}^i
    # Differentiating in t:
    #   sum_j gamma_{ji}(n+1) (d_n^j - d_{n+1}^j) + sum_{jk} Bhat_{jk}^i(n,2) d_n^j * 1 == sum_j (gamma_{ji}(n) d_n^j - gamma_{ji}(n+1) d_{n+1}^j)
    # Therefore EXACTLY for ALL n >= 2:
    #   Bhat_{j,q_or_g}^i(n, 2) == gamma_{ji}(n) - gamma_{ji}(n+1)  (for every individual parton j!)
    general_m2_checks = {}
    for n_val in [2, 3, 4, 5]:
        gqq_n, ggq_n, gqg_n, ggg_n, _ = sym_gamma(n_val)
        gqq_n1, ggq_n1, gqg_n1, ggg_n1, _ = sym_gamma(n_val + 1)
        bq_qg = sp.simplify(sp.integrate(u ** (n_val - 1) * (1 - u) * Phat_qg_q, (u, 0, 1)))
        bq_gq = sp.simplify(sp.integrate(u ** (n_val - 1) * (1 - u) * Phat_gq_q, (u, 0, 1)))
        bg_qq = sp.simplify(2 * Nf * sp.integrate(u ** (n_val - 1) * (1 - u) * Phat_qq_g, (u, 0, 1)))
        bg_gg = sp.simplify(sp.integrate(u ** (n_val - 1) * (1 - u) * Phat_gg_g, (u, 0, 1)))
        assert sp.simplify(bq_qg - (gqq_n - gqq_n1)) == 0, f"n={n_val} qq: {bq_qg} vs {gqq_n - gqq_n1}"
        assert sp.simplify(bq_gq - (ggq_n - ggq_n1)) == 0, f"n={n_val} gq: {bq_gq} vs {ggq_n - ggq_n1}"
        assert sp.simplify(bg_qq - (2 * Nf * gqg_n - 2 * Nf * gqg_n1)) == 0, f"n={n_val} qg"
        assert sp.simplify(bg_gg - (ggg_n - ggg_n1)) == 0, f"n={n_val} gg"
        general_m2_checks[str(n_val)] = "EXACT"

    # Also verify general symbolic closed-form spectral integral d/dt of F(t) = (e^{a t} - e^{b t}) / (a - b)
    a_s, b_s, t_s = sp.symbols("a_s b_s t_s")
    F_int = (sp.exp(a_s * t_s) - sp.exp(b_s * t_s)) / (a_s - b_s)
    assert sp.simplify(sp.diff(F_int, t_s) - (b_s * F_int + sp.exp(a_s * t_s))) == 0
    assert sp.simplify(F_int.subs(t_s, 0)) == 0
    assert sp.simplify(sp.limit(F_int, a_s, b_s) - t_s * sp.exp(b_s * t_s)) == 0

    # Verify double-Mellin homogeneous index shift (n, m) -> N_1h = n + m - 1:
    z1_s, z2_s, w1_s, w2_s = sp.symbols("z1_s z2_s w1_s w2_s", positive=True)
    # Substitute z1 = u w1, z2 = u w2 into z1^{n-1} z2^{m-1} (1/u^2) dz1 dz2:
    integrand_ratio = sp.simplify(((u * w1_s) ** (n - 1) * (u * w2_s) ** (m - 1) * (1 / u**2) * u**2) / (w1_s ** (n - 1) * w2_s ** (m - 1)))
    assert sp.simplify(integrand_ratio - u ** (n + m - 2)) == 0

    # ------------------------------------------------------------------
    # 2. Certified 80-dps Arb alpha_s(mu) table (1-loop & 2-loop, Nf=3,4,5)
    # ------------------------------------------------------------------
    as_mz_central = arb("0.1180")
    as_mz_err = arb("0.0009")
    as_mz_ball = arb(as_mz_central, as_mz_err)

    mu_list = ["2.0", "4.18", "10.58", "29.0", "34.8", "53.3", "91.1876", "240.0"]
    alphas_table = []
    for mu_s in mu_list:
        mu = arb(mu_s)
        a1, nf = alphas_msbar(mu, as_mz_central, order=1)
        a2, _ = alphas_msbar(mu, as_mz_central, order=2)
        a2_unc, _ = alphas_msbar(mu, as_mz_ball, order=2)
        t_from_2 = evo_time_1loop(arb("2.0"), mu, as_mz_central)
        t_from_mb = evo_time_1loop(arb("4.18"), mu, as_mz_central)
        alphas_table.append({
            "mu_GeV": mu_s,
            "Nf": nf,
            "alphas_1loop": arb_dict(a1, 14),
            "alphas_2loop": arb_dict(a2, 14),
            "alphas_2loop_with_PDG_err": arb_dict(a2_unc, 10),
            "t_LO_from_2GeV": arb_dict(t_from_2, 14),
            "t_LO_from_mb": arb_dict(t_from_mb, 14),
        })

    # ------------------------------------------------------------------
    # 3. Exact evolution operators & transversity suppression ratios
    # ------------------------------------------------------------------
    # Evaluate for Nf=5 from mu0=4.18 GeV (mb) to 10.58, 29.0, 91.2, 240.0 GeV
    evo_ops = []
    for mu_s in ["10.58", "29.0", "34.8", "91.1876", "240.0"]:
        t_val = evo_time_1loop(arb("4.18"), arb(mu_s), as_mz_central)
        for N_1h in [2, 3, 4, 5, 6]:
            G = gamma_singlet_arb(N_1h, 5)
            E = exp_2x2(G, t_val)
            # Check momentum conservation row sum at N=2: E_{Sigma->Sigma} + E_{Sigma->g} == 1, E_{g->Sigma} + E_{g->g} == 1
            if N_1h == 2:
                assert abs(E[0, 0] + E[1, 0] - arb(1)) < arb("1e-70")
                assert abs(E[0, 1] + E[1, 1] - arb(1)) < arb("1e-70")
            # Non-singlet unpolarized vs transversity chiral-odd:
            g_ns = G[0, 0]
            dg_ns = delta_gamma_qq_arb(N_1h)
            e_ns = (g_ns * t_val).exp()
            de_ns = (dg_ns * t_val).exp()
            ratio = de_ns / e_ns
            assert arb(0) < ratio < arb(1)
            evo_ops.append({
                "mu0_GeV": "4.18",
                "mu_GeV": mu_s,
                "N_1h": N_1h,
                "E_qq_S": arb_dict(E[0, 0], 14),
                "E_qg_S": arb_dict(E[0, 1], 14),
                "E_gq_S": arb_dict(E[1, 0], 14),
                "E_gg_S": arb_dict(E[1, 1], 14),
                "E_NS": arb_dict(e_ns, 14),
                "E_transversity": arb_dict(de_ns, 14),
                "H1_over_D1_NS_ratio": arb_dict(ratio, 14),
            })

    # ------------------------------------------------------------------
    # 4. Exact closed-form collinear (n,m)=(2,2) EEC-moment evolution test
    # ------------------------------------------------------------------
    # Verify exact Gamma_i(mu) = 1 - d_{3,i}(mu) matches inhomogeneous evolution of D_{2,2}^i(mu)!
    # Benchmark normalized input at mu0 = 4.18 GeV (Nf=5):
    #   Single-hadron sum-rule-normalized input d_i(N=3, mu0): use simple Beta(a,b) satisfying d_i(2)=1.
    #   D_q(z) = N_q z^{a_q} (1-z)^{b_q} -> d(3)/d(2) = (a+2)/(a+b+3).
    #   Choose a_q = -0.5, b_q = 1.5 -> d_q(3) = 1.5 / 4.0 = 0.375; a_g = -0.5, b_g = 3.0 -> d_g(3) = 1.5 / 5.5 = 3/11.
    #   Then D_{2,2}^i(mu0) = 1 - d_i(3, mu0).
    d3_0 = arb_mat([[arb(3) / arb(8)], [arb(3) / arb(11)]])  # (Sigma_3 / (2*nf)? No: single-flavor average!)
    # Check: if D_q = D_qbar = D_av, then Sigma = 2*Nf*D_av!
    # So E_singlet acts on (Sigma, g)^T = (2*Nf*d_q, d_g)^T!
    nf5 = 5
    Sigma3_0 = arb(2 * nf5) * d3_0[0, 0]
    g3_0 = d3_0[1, 0]
    G3 = gamma_singlet_arb(3, nf5)
    b22 = bhat_matrix_arb(2, 2, nf5)
    # Using exact relation Gamma_i = 1 - d_{3,i}, check row vector Evolution:
    # d(d_{3,i})/dt = sum_j G_{ji}(3) d_{3,j}, i.e. column vec (Sigma, g)^T satisfies d v / dt = G3^T v!
    # Wait: carefully verify transpose!
    #   Sigma_N = sum_q (D_q + D_qbar). Under d D_i / dt = sum_j gamma_{ji} D_j:
    #   d D_q / dt = gamma_qq D_q + gamma_gq D_g  =>  d Sigma / dt = gamma_qq Sigma + 2 Nf gamma_gq g
    #   d D_g / dt = gamma_qg Sigma + gamma_gg g
    #   So matrix acting on (Sigma, g)^T is [[gqq, 2 Nf ggq], [gqg, ggg]] = G3^T!
    G3_T = G3.transpose()
    lp3, lm3, Pp3, Pm3 = spectral_2x2(G3_T)
    eec_moments = []
    for mu_s in ["4.18", "10.58", "29.0", "91.1876", "240.0"]:
        t_val = evo_time_1loop(arb("4.18"), arb(mu_s), as_mz_central)
        # Note: in gamma_singlet_arb(N, nf), G = [[gqq, 2 Nf gqg], [ggq, ggg]]
        # so G.transpose() = [[gqq, ggq], [2 Nf gqg, ggg]] acts on (d_q, d_g)^T!
        # Verify row sums vanish at N=2:
        #   gqq(2) + ggq(2) == 0,  2 Nf gqg(2) + ggg(2) == 0.
        #WAIT: check Sigma = 2 Nf d_q equation vs single-flavor d_q equation:
        #   d Sigma / dt = gqq Sigma + 2 Nf ggq g   => d d_q / dt = gqq d_q + ggq g
        #   d g / dt     = gqg Sigma + ggg g        => d g / dt   = 2 Nf gqg d_q + ggg g
        # So BOTH d_q and d_g satisfy d (d_q, d_g)^T / dt = G3.transpose() * (d_q, d_g)^T!
        # Wait: verify G3_T = [[gqq, ggq], [2 Nf gqg, ggg]]!
        #   Row 0 of G3_T times (d_q, d_g)^T = gqq d_q + ggq d_g.
        #   Row 1 of G3_T times (d_q, d_g)^T = 2 Nf gqg d_q + ggg d_g.
        #   Therefore Sigma = 2 Nf d_q satisfies d(2 Nf d_q)/dt = gqq (2 Nf d_q) + 2 Nf ggq d_g! EXACT!
        M_av = G3.transpose()
        lpa, lma, Ppa, Pma = spectral_2x2(M_av)
        u0 = arb_mat([[arb(1) - d3_0[0, 0]], [arb(1) - d3_0[1, 0]]])
        B_vec = arb_mat([[b22["q_to_qg"] + b22["q_to_gq"]], [arb(2 * nf5) * b22["g_to_qqbar"] + b22["g_to_gg"]]])
        # Closed-form solution: u(t) = E(t) u0 + (E(t) - I) M_av^{-1} B_vec = E(t) u0 + sum_a P_a B_vec (e^{lam_a t} - 1)/lam_a
        u_inhom = ((lpa * t_val).exp() * Ppa + (lma * t_val).exp() * Pma) * u0
        u_inhom += ((lpa * t_val).exp() - arb(1)) / lpa * (Ppa * B_vec)
        u_inhom += ((lma * t_val).exp() - arb(1)) / lma * (Pma * B_vec)

        # Also evolve single-hadron d3 directly via M_av (checking consistency!):
        d3_t_check = ((lpa * t_val).exp() * Ppa + (lma * t_val).exp() * Pma) * d3_0
        err_q = abs(u_inhom[0, 0] - (arb(1) - d3_t_check[0, 0]))
        err_g = abs(u_inhom[1, 0] - (arb(1) - d3_t_check[1, 0]))
        assert err_q < arb("1e-70") and err_g < arb("1e-70"), f"EEC closure err: {err_q}, {err_g}"
        eec_moments.append({
            "mu_GeV": mu_s,
            "t_LO": arb_dict(t_val, 14),
            "Gamma_q_inhom": arb_dict(u_inhom[0, 0], 14),
            "Gamma_g_inhom": arb_dict(u_inhom[1, 0], 14),
            "d3_q": arb_dict(d3_t_check[0, 0], 14),
            "d3_g": arb_dict(d3_t_check[1, 0], 14),
            "closure_err_q": f"{float(err_q):.3e}",
            "closure_err_g": f"{float(err_g):.3e}",
        })

    # Verify exact numerical N=3 anomalous dimensions in alpha_s/(4pi) convention (2*gamma):
    G3_4pi = arb(2) * G3
    g3_summary = {
        "gamma_qq_3_4pi": arb_dict(G3_4pi[0, 0], 14),
        "gamma_gq_3_4pi": arb_dict(G3_4pi[1, 0], 14),
        "gamma_qg_3_4pi_single_flavor": arb_dict(G3_4pi[0, 1] / arb(2 * nf5), 14),
        "gamma_gg_3_4pi_Nf5": arb_dict(G3_4pi[1, 1], 14),
        "minus_sum_q_4pi": arb_dict(-(G3_4pi[0, 0] + G3_4pi[1, 0]), 14),
        "minus_sum_g_4pi_Nf5": arb_dict(-(G3_4pi[0, 1] + G3_4pi[1, 1]), 14),
    }
    assert abs(-(G3_4pi[0, 0] + G3_4pi[1, 0]) - arb(4)) < arb("1e-70")  # 3 * CF = 3 * 4/3 = 4!

    out = {
        "theorem": "T2",
        "title": "Exact double-Mellin LO evolution, closed-form inhomogeneous solution, transversity positivity preservation, and MS-bar alpha_s",
        "precision_dps": ctx.dps,
        "symbolic_proofs": {
            "momentum_conservation_N2": True,
            "double_mellin_index_shift": "N_1h = n + m - 1",
            "transversity_delta_gamma_minus_gamma": "-CF / (N*(N+1)) < 0 for all N >= 1",
            "transversity_kernel_diff": "-CF * (1 - u) <= 0 on [0, 1]",
            "Bhat_22_2pi_convention": {k: str(v) for k, v in b_vals_22.items()},
            "Bhat_q_22_tot_2pi": str(bhat_q_22_tot),
            "Bhat_q_22_tot_4pi": str(2 * bhat_q_22_tot),
            "Bhat_g_22_tot_2pi": str(bhat_g_22_tot),
            "Bhat_g_22_tot_4pi": str(bhat_g_22_4pi),
            "general_m2_closure_n_2_to_5": general_m2_checks,
            "spectral_integral_ODE_exact": True,
        },
        "N3_anomalous_dimensions_4pi": g3_summary,
        "alphas_table": alphas_table,
        "evolution_operators_from_mb": evo_ops,
        "eec_22_closure_table": eec_moments,
        "status": "PASS",
    }
    out_path = os.path.join(ROOT, "data", "results_t2.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, sort_keys=True)
        f.write("\n")
    print(f"T2 PASS -> {out_path} ({len(alphas_table)} scales, {len(evo_ops)} evo ops)")


if __name__ == "__main__":
    main()
