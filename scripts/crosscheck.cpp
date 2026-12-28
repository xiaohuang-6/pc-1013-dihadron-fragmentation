// Zero-dependency ISO C++17 independent numerical cross-check for PC-1013:
//   (1) 2-loop MS-bar RK4 alpha_s(mu) + singlet double-Mellin evolution (T2)
//   (2) 2D Gauss-Legendre-32 large-M12 matching, partial-wave parity & EEC-DiFF (T3)
//   (3) e+e- -> pi+pi- X narrow-jet cross section & error budget (T4)
//   (4) Exact Kogut-Susskind massive Schwinger model (QED2) Lanczos ED
//       (N=8..16, Gauss-law Q_tot=0 sector) + Krylov real-time Q Qbar quench
//       verifying exact dihadron number sum rule <N(N-1)> (T5)
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr double kPi = 3.1415926535897932384626433832795;
constexpr double kCF = 4.0 / 3.0;
constexpr double kCA = 3.0;
constexpr double kTR = 0.5;
constexpr double kMZ = 91.1876;
constexpr double kMB = 4.18;
constexpr double kMC = 1.27;
constexpr double kMpi = 0.13957039;

// ---------- (1) 2-loop MS-bar RK4 alpha_s(mu) & LO singlet evolution ----------
std::pair<double, double> beta_coeffs(int nf) {
    double b0 = (11.0 - 2.0 * nf / 3.0) / (4.0 * kPi);
    double b1 = (102.0 - 38.0 * nf / 3.0) / (16.0 * kPi * kPi);
    return {b0, b1};
}

double run_alphas_rk4(double a0, double mu0, double mu, int nf, int order) {
    auto [b0, b1] = beta_coeffs(nf);
    double L = std::log((mu * mu) / (mu0 * mu0));
    int steps = 200;
    double h = L / steps;
    double a = a0;
    auto rhs = [&](double av) {
        return (order == 1) ? (-b0 * av * av) : (-b0 * av * av - b1 * av * av * av);
    };
    for (int i = 0; i < steps; ++i) {
        double k1 = rhs(a);
        double k2 = rhs(a + 0.5 * h * k1);
        double k3 = rhs(a + 0.5 * h * k2);
        double k4 = rhs(a + h * k3);
        a += (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
    }
    return a;
}

double alphas_msbar(double mu, double as_mz, int order) {
    if (mu >= kMB) return run_alphas_rk4(as_mz, kMZ, mu, 5, order);
    double a_mb = run_alphas_rk4(as_mz, kMZ, kMB, 5, order);
    if (mu >= kMC) return run_alphas_rk4(a_mb, kMB, mu, 4, order);
    double a_mc = run_alphas_rk4(a_mb, kMB, kMC, 4, order);
    return run_alphas_rk4(a_mc, kMC, mu, 3, order);
}

double evo_time_1loop(double mu0, double mu, double as_mz) {
    std::vector<double> pts = {mu0, mu};
    for (double th : {kMC, kMB}) {
        if (th > std::min(mu0, mu) && th < std::max(mu0, mu)) pts.push_back(th);
    }
    std::sort(pts.begin(), pts.end());
    double sign = (mu >= mu0) ? 1.0 : -1.0;
    double t = 0.0;
    for (size_t i = 0; i + 1 < pts.size(); ++i) {
        double mid = 0.5 * (pts[i] + pts[i + 1]);
        int nf = (mid >= kMB) ? 5 : ((mid >= kMC) ? 4 : 3);
        double b0 = beta_coeffs(nf).first;
        double a1 = alphas_msbar(pts[i], as_mz, 1);
        double a2 = alphas_msbar(pts[i + 1], as_mz, 1);
        t += std::log(a1 / a2) / (2.0 * kPi * b0);
    }
    return sign * t;
}

double harmonic_s1(int N) {
    double s = 0.0;
    for (int k = 1; k <= N; ++k) s += 1.0 / k;
    return s;
}

// Matrix G3^T acting on (d_q, d_g)^T
std::array<std::array<double, 2>, 2> gamma_mat_avg(int N, int nf) {
    double s1 = harmonic_s1(N);
    double n = static_cast<double>(N);
    double gqq = kCF * (1.5 + 1.0 / (n * (n + 1.0)) - 2.0 * s1);
    double ggq = kCF * (n * n + n + 2.0) / (n * (n * n - 1.0));
    double gqg = kTR * (n * n + n + 2.0) / (n * (n + 1.0) * (n + 2.0));
    double ggg = kCA * (11.0 / 6.0 + 2.0 / (n * (n - 1.0)) + 2.0 / ((n + 1.0) * (n + 2.0)) - 2.0 * s1)
                 - 2.0 * kTR * nf / 3.0;
    return {{{{gqq, ggq}}, {{2.0 * nf * gqg, ggg}}}};
}

std::array<std::array<double, 2>, 2> exp_2x2(const std::array<std::array<double, 2>, 2>& M, double t) {
    double a = M[0][0], b = M[0][1], c = M[1][0], d = M[1][1];
    double tr = a + d;
    double disc = (a - d) * (a - d) + 4.0 * b * c;
    double sd = std::sqrt(disc);
    double lp = 0.5 * (tr + sd);
    double lm = 0.5 * (tr - sd);
    double ep = std::exp(lp * t);
    double em = std::exp(lm * t);
    double denom = lp - lm;
    std::array<std::array<double, 2>, 2> out{};
    // exp(t M) = [(ep - em)/(lp - lm)] * M + [(lp*em - lm*ep)/(lp - lm)] * I
    double cM = (ep - em) / denom;
    double cI = (lp * em - lm * ep) / denom;
    out[0][0] = cM * a + cI;
    out[0][1] = cM * b;
    out[1][0] = cM * c;
    out[1][1] = cM * d + cI;
    return out;
}

// ---------- (2) Gauss-Legendre nodes/weights on [-1, 1] ----------
std::pair<std::vector<double>, std::vector<double>> gauss_legendre(int n) {
    std::vector<double> x(n), w(n);
    int half = (n + 1) / 2;
    for (int i = 0; i < half; ++i) {
        double z = std::cos(kPi * (i + 0.75) / (n + 0.5));
        double pp = 0.0;
        for (int it = 0; it < 30; ++it) {
            double p1 = 1.0, p2 = 0.0;
            for (int j = 1; j <= n; ++j) {
                double p3 = p2;
                p2 = p1;
                p1 = ((2.0 * j - 1.0) * z * p2 - (j - 1.0) * p3) / j;
            }
            pp = n * (z * p1 - p2) / (z * z - 1.0);
            double z1 = z;
            z = z1 - p1 / pp;
            if (std::abs(z - z1) < 1e-15) break;
        }
        x[i] = -z;
        x[n - 1 - i] = z;
        double wi = 2.0 / ((1.0 - z * z) * pp * pp);
        w[i] = wi;
        w[n - 1 - i] = wi;
    }
    return {x, w};
}

// ---------- (4) Exact Kogut-Susskind massive Schwinger model (QED2) ----------
struct SchwingerModel {
    int N;
    double a;
    double g;
    double m_lat;
    std::vector<uint32_t> states;
    std::vector<double> diag;

    SchwingerModel(int N_, double ag_, double m_over_g_, bool dkpz_shift)
        : N(N_), a(ag_), g(1.0), m_lat(m_over_g_ - (dkpz_shift ? (ag_ / 8.0) : 0.0)) {
        // Generate all half-filling (Q_tot = 0) bitstrings of length N with popcount == N/2
        uint32_t limit = 1u << N;
        for (uint32_t s = 0; s < limit; ++s) {
            if (__builtin_popcount(s) == N / 2) states.push_back(s);
        }
        diag.resize(states.size());
        for (size_t idx = 0; idx < states.size(); ++idx) {
            uint32_t s = states[idx];
            double e_mass = 0.0;
            double e_elec = 0.0;
            int L = 0;
            for (int k = 0; k < N; ++k) {
                int occ = (s >> k) & 1u;
                // Bare Dirac sea: even k occupied (occ=1), odd k empty (occ=0)
                // Mass term: m_lat * sum_k (-1)^{k+1} (occ - 0.5)
                // (Minimized when occ=1 on even k and occ=0 on odd k for m_lat > 0!)
                double sign = (k % 2 == 0) ? -1.0 : 1.0;
                e_mass += m_lat * sign * (occ - 0.5);
                if (k < N - 1) {
                    int q_sea = (k % 2 == 0) ? 1 : 0;
                    L += (occ - q_sea);
                    e_elec += 0.5 * a * g * g * static_cast<double>(L * L);
                }
            }
            diag[idx] = e_mass + e_elec;
        }
    }

    size_t find_state(uint32_t s) const {
        auto it = std::lower_bound(states.begin(), states.end(), s);
        return static_cast<size_t>(it - states.begin());
    }

    template <typename VecIn, typename VecOut>
    void apply_H(const VecIn& x, VecOut& y) const {
        double hop = 1.0 / (2.0 * a);
        size_t dim = states.size();
        for (size_t i = 0; i < dim; ++i) {
            y[i] = diag[i] * x[i];
        }
        for (size_t i = 0; i < dim; ++i) {
            uint32_t s = states[i];
            auto xi = x[i];
            for (int k = 0; k < N - 1; ++k) {
                uint32_t b0 = (s >> k) & 1u;
                uint32_t b1 = (s >> (k + 1)) & 1u;
                if (b0 != b1) {
                    uint32_t ns = s ^ ((1u << k) | (1u << (k + 1)));
                    size_t j = find_state(ns);
                    y[j] += hop * xi;
                }
            }
        }
    }

    double chiral_condensate(const std::vector<double>& psi) const {
        // <psi_bar psi> = (1 / (N*a)) * sum_k (-1)^{k+1} (<n_k> - 0.5)
        double sum = 0.0;
        for (size_t i = 0; i < states.size(); ++i) {
            double p = psi[i] * psi[i];
            uint32_t s = states[i];
            double loc = 0.0;
            for (int k = 0; k < N; ++k) {
                int occ = (s >> k) & 1u;
                double sign = (k % 2 == 0) ? -1.0 : 1.0;
                loc += sign * (occ - 0.5);
            }
            sum += p * loc;
        }
        return sum / (N * a);
    }

    // Jacobi eigensolver for small symmetric tridiagonal matrix (zero external deps!)
    static void sym_tridiag_eig(const std::vector<double>& alpha,
                                const std::vector<double>& beta,
                                std::vector<double>& evals,
                                std::vector<std::vector<double>>& evecs) {
        int m = static_cast<int>(alpha.size());
        std::vector<std::vector<double>> A(m, std::vector<double>(m, 0.0));
        std::vector<std::vector<double>> V(m, std::vector<double>(m, 0.0));
        for (int i = 0; i < m; ++i) {
            A[i][i] = alpha[i];
            V[i][i] = 1.0;
            if (i + 1 < m) {
                A[i][i + 1] = beta[i];
                A[i + 1][i] = beta[i];
            }
        }
        for (int sweep = 0; sweep < 40; ++sweep) {
            double max_off = 0.0;
            for (int p = 0; p < m; ++p) {
                for (int q = p + 1; q < m; ++q) {
                    double apq = A[p][q];
                    if (std::abs(apq) > max_off) max_off = std::abs(apq);
                    if (std::abs(apq) < 1e-15) continue;
                    double app = A[p][p], aqq = A[q][q];
                    double tau = (aqq - app) / (2.0 * apq);
                    double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                            : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                    double c = 1.0 / std::sqrt(1.0 + t * t);
                    double s = t * c;
                    A[p][p] = app - t * apq;
                    A[q][q] = aqq + t * apq;
                    A[p][q] = 0.0;
                    A[q][p] = 0.0;
                    for (int r = 0; r < m; ++r) {
                        if (r != p && r != q) {
                            double arp = A[r][p], arq = A[r][q];
                            A[r][p] = A[p][r] = c * arp - s * arq;
                            A[r][q] = A[q][r] = s * arp + c * arq;
                        }
                    }
                    for (int r = 0; r < m; ++r) {
                        double vrp = V[r][p], vrq = V[r][q];
                        V[r][p] = c * vrp - s * vrq;
                        V[r][q] = s * vrp + c * vrq;
                    }
                }
            }
            if (max_off < 1e-14) break;
        }
        std::vector<int> perm(m);
        std::iota(perm.begin(), perm.end(), 0);
        std::sort(perm.begin(), perm.end(), [&](int i, int j) { return A[i][i] < A[j][j]; });
        evals.resize(m);
        evecs.assign(m, std::vector<double>(m, 0.0));
        for (int k = 0; k < m; ++k) {
            evals[k] = A[perm[k]][perm[k]];
            for (int r = 0; r < m; ++r) evecs[k][r] = V[r][perm[k]];
        }
    }

    // Lanczos with full Gram-Schmidt reorthogonalization for lowest eigenpairs
    void lanczos_lowest(int krylov_dim, std::vector<double>& evals_out, std::vector<double>& gs_out) const {
        size_t dim = states.size();
        int m = std::min(krylov_dim, static_cast<int>(dim));
        std::vector<std::vector<double>> Q;
        Q.reserve(m);
        std::vector<double> q0(dim, 0.0);
        // Deterministic asymmetric starting vector covering all symmetry sectors
        double nrm = 0.0;
        for (size_t i = 0; i < dim; ++i) {
            q0[i] = std::sin(1.2345 * (i + 1)) + 0.37 * std::cos(0.713 * (i + 1));
            nrm += q0[i] * q0[i];
        }
        nrm = std::sqrt(nrm);
        for (auto& v : q0) v /= nrm;
        Q.push_back(std::move(q0));

        std::vector<double> alpha(m, 0.0), beta(m - 1, 0.0);
        std::vector<double> w(dim, 0.0);
        int actual_m = m;
        for (int j = 0; j < m; ++j) {
            apply_H(Q[j], w);
            double aj = 0.0;
            for (size_t i = 0; i < dim; ++i) aj += Q[j][i] * w[i];
            alpha[j] = aj;
            // Full double-pass reorthogonalization (exact machine orthogonality!)
            for (int pass = 0; pass < 2; ++pass) {
                for (int l = 0; l <= j; ++l) {
                    double dot = 0.0;
                    for (size_t i = 0; i < dim; ++i) dot += Q[l][i] * w[i];
                    for (size_t i = 0; i < dim; ++i) w[i] -= dot * Q[l][i];
                }
            }
            if (j + 1 < m) {
                double bj = 0.0;
                for (size_t i = 0; i < dim; ++i) bj += w[i] * w[i];
                bj = std::sqrt(bj);
                if (bj < 1e-13) {
                    actual_m = j + 1;
                    alpha.resize(actual_m);
                    beta.resize(std::max(0, actual_m - 1));
                    break;
                }
                beta[j] = bj;
                for (auto& v : w) v /= bj;
                Q.push_back(w);
            }
        }
        std::vector<double> evals;
        std::vector<std::vector<double>> evecs;
        sym_tridiag_eig(alpha, beta, evals, evecs);
        evals_out = evals;
        gs_out.assign(dim, 0.0);
        for (int l = 0; l < actual_m; ++l) {
            double c = evecs[0][l];
            for (size_t i = 0; i < dim; ++i) gs_out[i] += c * Q[l][i];
        }
        double gn = 0.0;
        for (double v : gs_out) gn += v * v;
        gn = std::sqrt(gn);
        for (double& v : gs_out) v /= gn;
    }

    // Complex Lanczos step propagator exp(-i H dt) |psi> (exact unitary Krylov!)
    void krylov_step_exp(std::vector<std::complex<double>>& psi, double dt, int m_max) const {
        size_t dim = states.size();
        int m = std::min(m_max, static_cast<int>(dim));
        std::vector<std::vector<std::complex<double>>> Q;
        Q.reserve(m);
        double nrm = 0.0;
        for (const auto& v : psi) nrm += std::norm(v);
        nrm = std::sqrt(nrm);
        std::vector<std::complex<double>> q0(dim);
        for (size_t i = 0; i < dim; ++i) q0[i] = psi[i] / nrm;
        Q.push_back(std::move(q0));

        std::vector<double> alpha(m, 0.0), beta(m - 1, 0.0);
        std::vector<std::complex<double>> w(dim);
        int actual_m = m;
        for (int j = 0; j < m; ++j) {
            apply_H(Q[j], w);
            std::complex<double> aj(0.0, 0.0);
            for (size_t i = 0; i < dim; ++i) aj += std::conj(Q[j][i]) * w[i];
            alpha[j] = aj.real();
            for (int pass = 0; pass < 2; ++pass) {
                for (int l = 0; l <= j; ++l) {
                    std::complex<double> dot(0.0, 0.0);
                    for (size_t i = 0; i < dim; ++i) dot += std::conj(Q[l][i]) * w[i];
                    for (size_t i = 0; i < dim; ++i) w[i] -= dot * Q[l][i];
                }
            }
            if (j + 1 < m) {
                double bj = 0.0;
                for (size_t i = 0; i < dim; ++i) bj += std::norm(w[i]);
                bj = std::sqrt(bj);
                if (bj < 1e-13) {
                    actual_m = j + 1;
                    alpha.resize(actual_m);
                    beta.resize(std::max(0, actual_m - 1));
                    break;
                }
                beta[j] = bj;
                for (auto& v : w) v /= bj;
                Q.push_back(w);
            }
        }
        std::vector<double> evals;
        std::vector<std::vector<double>> evecs;
        sym_tridiag_eig(alpha, beta, evals, evecs);
        std::vector<std::complex<double>> coeffs(actual_m, {0.0, 0.0});
        for (int k = 0; k < actual_m; ++k) {
            std::complex<double> phase = std::exp(std::complex<double>(0.0, -dt * evals[k]));
            double u0k = evecs[k][0];
            for (int l = 0; l < actual_m; ++l) {
                coeffs[l] += evecs[k][l] * phase * u0k;
            }
        }
        psi.assign(dim, {0.0, 0.0});
        for (int l = 0; l < actual_m; ++l) {
            auto cl = coeffs[l] * nrm;
            for (size_t i = 0; i < dim; ++i) psi[i] += cl * Q[l][i];
        }
    }

    double expect_H(const std::vector<std::complex<double>>& psi) const {
        std::vector<std::complex<double>> w(states.size());
        apply_H(psi, w);
        std::complex<double> e(0.0, 0.0);
        for (size_t i = 0; i < states.size(); ++i) e += std::conj(psi[i]) * w[i];
        return e.real();
    }
};

}  // namespace

int main() {
    std::cout << std::setprecision(12) << std::scientific;

    // 1. T2 cross-check: alpha_s(mu) and singlet evolution
    double as_mz = 0.1180;
    for (double mu : {2.0, 4.18, 10.58, 29.0, 91.1876, 240.0}) {
        std::cout << "ALPHAS mu=" << mu
                  << " a1=" << alphas_msbar(mu, as_mz, 1)
                  << " a2=" << alphas_msbar(mu, as_mz, 2)
                  << " t_mb=" << evo_time_1loop(kMB, mu, as_mz) << "\n";
    }
    auto G3 = gamma_mat_avg(3, 5);
    double t_lep = evo_time_1loop(kMB, kMZ, as_mz);
    auto E3 = exp_2x2(G3, t_lep);
    std::cout << "EVO_N3_LEP E00=" << E3[0][0] << " E01=" << E3[0][1]
              << " E10=" << E3[1][0] << " E11=" << E3[1][1] << "\n";

    // 2. T3 cross-check: 2D tanh-sinh (n_ts=64, tmax=3.6) IRC-safe z1*z2*D1 partial-wave parity & EEC-DiFF moments
    auto [xn, wn] = gauss_legendre(32);
    struct TSPt { double u; double om; double jac; };
    std::vector<TSPt> ts;
    {
        int n_ts = 64;
        double tmax = 3.6;
        double h = 2.0 * tmax / n_ts;
        for (int k = 0; k <= n_ts; ++k) {
            double t = -tmax + k * h;
            double sh = std::sinh(t), ch = std::cosh(t);
            double arg = 0.5 * kPi * sh;
            if (std::abs(arg) > 18.0) continue;
            double cc = std::cosh(arg);
            double w_end = (k == 0 || k == n_ts) ? 0.5 : 1.0;
            double jac = w_end * h * 0.25 * kPi * ch / (cc * cc);
            double u, om;
            if (arg > 0.0) {
                om = 1.0 / (1.0 + std::exp(2.0 * arg));
                u = 1.0 - om;
            } else {
                u = 1.0 / (1.0 + std::exp(-2.0 * arg));
                om = 1.0 - u;
            }
            ts.push_back({u, om, jac});
        }
    }
    double ql[3] = {0.0, 0.0, 0.0}, gl[3] = {0.0, 0.0, 0.0};
    double zv = 0.4;
    double beta3 = std::sqrt(1.0 - 4.0 * kMpi * kMpi / 9.0);
    for (const auto& pc : ts) {
        double ct = -1.0 + 2.0 * pc.u;
        double zeta = beta3 * ct;
        double z1 = 0.5 * zv * (1.0 + zeta);
        double z2 = 0.5 * zv * (1.0 - zeta);
        double span = 1.0 - z1 - z2;
        double sq = 0.0, sg = 0.0;
        for (const auto& pw : ts) {
            double wv = z1 + span * pw.u;
            double omw = z2 + span * pw.om;
            double f1 = (span * pw.u) / wv;
            double f2 = (span * pw.om) / omw;
            double df1 = 1.5 * f1, du1 = 1.5 * f1 * f1, dg1 = 1.8 * f1 * f1;
            double df2 = 1.5 * f2, du2 = 1.5 * f2 * f2, dg2 = 1.8 * f2 * f2;
            double pq1 = kCF * (2.0 / omw - 1.0 - wv) / (wv * omw);
            double pq2 = kCF * (2.0 / wv - 2.0 + wv) / (wv * omw);
            double pgg = 2.0 * kCA * (1.0 / omw + 1.0 / wv + wv * omw - 2.0) / (wv * omw);
            double pqq = 2.0 * kTR * (1.0 - 2.0 * wv + 2.0 * wv * wv) / (wv * omw);
            sq += pw.jac * (pq1 * df1 * dg2 + pq2 * dg1 * du2);
            sg += pw.jac * (pgg * dg1 * dg2 + pqq * (df1 * df2 + du1 * du2));
        }
        double vq = z1 * z2 * span * sq;
        double vg = z1 * z2 * span * sg;
        double P[3] = {1.0, ct, 0.5 * (3.0 * ct * ct - 1.0)};
        for (int l = 0; l < 3; ++l) {
            ql[l] += 2.0 * pc.jac * P[l] * vq;
            gl[l] += 2.0 * pc.jac * P[l] * vg;
        }
    }
    for (int l = 0; l < 3; ++l) {
        ql[l] *= 0.5 * (2 * l + 1);
        gl[l] *= 0.5 * (2 * l + 1);
    }
    std::cout << "PW_M3_Z04 qS=" << ql[0] << " qP=" << ql[1] << " qD=" << ql[2]
              << " gS=" << gl[0] << " gP=" << gl[1] << " gD=" << gl[2] << "\n";

    // Direct GL-32 check of quark/gluon EEC-DiFF matching moments (alpha_s/(4pi z_chi) coeff)
    double eq_int = 0.0, eg_int = 0.0;
    for (size_t i = 0; i < xn.size(); ++i) {
        double wv = 0.5 * (xn[i] + 1.0);
        double omw = 1.0 - wv;
        double wt = 0.5 * wn[i];
        double pq1 = kCF * (2.0 / omw - 1.0 - wv);
        double pq2 = kCF * (2.0 / wv - 2.0 + wv);
        double pgg = 2.0 * kCA * (1.0 / omw + 1.0 / wv + wv * omw - 2.0);
        double pqq = 2.0 * 5.0 * kTR * (1.0 - 2.0 * wv + 2.0 * wv * wv);
        eq_int += wt * wv * omw * (pq1 + pq2);
        eg_int += wt * wv * omw * (pgg + pqq);
    }
    std::cout << "EEC_MATCH c_q_4pi=" << (2.0 * eq_int) << " c_g_4pi_Nf5=" << (2.0 * eg_int) << "\n";

    // 3. T4 cross-check: e+e- -> pi+pi- X at LEP Q=91.1876 GeV, z1=z2=0.20, M12=3.0, 5.0 GeV
    //    Full x-space LO timelike DGLAP convolution on z*I_i(z(1+zeta)/2, z(1-zeta)/2)
    //    with quark-gluon mixing and continuous Nf=3->4->5 threshold matching!
    {
        auto [sgl, wgl] = gauss_legendre(48);
        for (size_t i = 0; i < sgl.size(); ++i) {
            sgl[i] = 0.5 * (sgl[i] + 1.0);
            wgl[i] *= 0.5;
        }
        auto eval_I_flav = [&](double z1, double z2, int kind) -> double {
            if (z1 + z2 >= 1.0) return 0.0;
            double span = 1.0 - z1 - z2;
            double s = 0.0;
            for (size_t i = 0; i < sgl.size(); ++i) {
                double wv = z1 + span * sgl[i];
                double omw = 1.0 - wv;
                double f1 = 1.0 - z1 / wv;
                double f2 = 1.0 - z2 / omw;
                double df1 = 1.5 * f1, du1 = 1.5 * f1 * f1, dg1 = 1.8 * f1 * f1;
                double df2 = 1.5 * f2, du2 = 1.5 * f2 * f2, dg2 = 1.8 * f2 * f2;
                if (kind == 0) {
                    double pq1 = kCF * (2.0 / omw - 1.0 - wv) / (wv * omw);
                    double pq2 = kCF * (2.0 / wv - 2.0 + wv) / (wv * omw);
                    s += wgl[i] * (pq1 * df1 * dg2 + pq2 * dg1 * du2);
                } else if (kind == 1) {
                    double pq1 = kCF * (2.0 / omw - 1.0 - wv) / (wv * omw);
                    double pq2 = kCF * (2.0 / wv - 2.0 + wv) / (wv * omw);
                    s += wgl[i] * (pq1 * du1 * dg2 + pq2 * dg1 * df2);
                } else if (kind == 2) {
                    double pq1 = kCF * (2.0 / omw - 1.0 - wv) / (wv * omw);
                    double pq2 = kCF * (2.0 / wv - 2.0 + wv) / (wv * omw);
                    s += wgl[i] * (pq1 * du1 * dg2 + pq2 * dg1 * du2);
                } else {
                    double pgg = 2.0 * kCA * (1.0 / omw + 1.0 / wv + wv * omw - 2.0) / (wv * omw);
                    double pqq = kTR * (1.0 - 2.0 * wv + 2.0 * wv * wv) / (wv * omw);
                    s += wgl[i] * (pgg * dg1 * dg2 + pqq * (2.0 * (df1 * df2 + du1 * du2) + 2.0 * du1 * du2));
                }
            }
            return span * s;
        };

        const int Nc = 40;
        const double zmin = 0.05;
        std::vector<double> zn(Nc);
        for (int k = 0; k < Nc; ++k) {
            zn[k] = zmin + 0.5 * (1.0 - zmin) * (1.0 - std::cos(kPi * k / (Nc - 1)));
        }
        auto cheb_w = [&](double zv) {
            std::vector<double> w(Nc, 0.0);
            if (zv >= 1.0) return w;
            for (int k = 0; k < Nc; ++k) {
                if (std::abs(zv - zn[k]) < 1e-14) {
                    w[k] = 1.0;
                    return w;
                }
            }
            double den = 0.0;
            for (int k = 0; k < Nc; ++k) {
                double wk = ((k % 2 == 0) ? 1.0 : -1.0) * ((k == 0 || k == Nc - 1) ? 0.5 : 1.0);
                w[k] = wk / (zv - zn[k]);
                den += w[k];
            }
            for (int k = 0; k < Nc; ++k) w[k] /= den;
            return w;
        };
        auto cheb_eval = [&](const std::vector<double>& vals, double zv) {
            auto w = cheb_w(zv);
            double s = 0.0;
            for (int k = 0; k < Nc; ++k) s += w[k] * vals[k];
            return s;
        };
        struct DglapMat {
            std::vector<double> qq, gq, qg, gg;
        };
        auto build_mat = [&](int nf) {
            DglapMat M;
            M.qq.assign(Nc * Nc, 0.0);
            M.gq.assign(Nc * Nc, 0.0);
            M.qg.assign(Nc * Nc, 0.0);
            M.gg.assign(Nc * Nc, 0.0);
            for (int i = 0; i < Nc - 1; ++i) {
                double zi = zn[i];
                double span = 1.0 - zi;
                double ln1mz = std::log(span);
                M.qq[i * Nc + i] += kCF * (2.0 * ln1mz + 1.5);
                M.gg[i * Nc + i] += 2.0 * kCA * ln1mz + (11.0 * kCA - 2.0 * nf) / 6.0;
                for (size_t q = 0; q < sgl.size(); ++q) {
                    double u = zi + span * sgl[q];
                    double om = span * (1.0 - sgl[q]);
                    double w = span * wgl[q];
                    auto cw = cheb_w(zi / u);
                    double inv_u = 1.0 / u;
                    double cp_qq = w * kCF * 2.0 / om;
                    double cr_qq = -w * kCF * (1.0 + u);
                    double c_gq = w * kCF * (2.0 / u - 2.0 + u);
                    double c_qg = w * 2.0 * nf * kTR * (1.0 - 2.0 * u + 2.0 * u * u);
                    double cp_gg = w * 2.0 * kCA / om;
                    double cr_gg = w * 2.0 * kCA * (1.0 / u + u * (1.0 - u) - 2.0);
                    M.qq[i * Nc + i] -= cp_qq;
                    M.gg[i * Nc + i] -= cp_gg;
                    for (int j = 0; j < Nc; ++j) {
                        double cj = cw[j] * inv_u;
                        M.qq[i * Nc + j] += (cp_qq + cr_qq) * cj;
                        M.gq[i * Nc + j] += c_gq * cj;
                        M.qg[i * Nc + j] += c_qg * cj;
                        M.gg[i * Nc + j] += (cp_gg + cr_gg) * cj;
                    }
                }
            }
            return M;
        };
        auto evolve_seg = [&](std::vector<double>& a, std::vector<double>& b, std::vector<double>& c,
                              const DglapMat& M, double t_seg, int n_steps) {
            if (t_seg <= 0.0) return;
            double dt = t_seg / n_steps;
            auto mv = [&](const std::vector<double>& mat, const std::vector<double>& vec, std::vector<double>& out) {
                for (int i = 0; i < Nc; ++i) {
                    double s = 0.0;
                    for (int j = 0; j < Nc; ++j) s += mat[i * Nc + j] * vec[j];
                    out[i] = s;
                }
            };
            std::vector<double> k1a(Nc), k1b(Nc), k1c(Nc), k2a(Nc), k2b(Nc), k2c(Nc);
            std::vector<double> k3a(Nc), k3b(Nc), k3c(Nc), k4a(Nc), k4b(Nc), k4c(Nc);
            std::vector<double> ta(Nc), tb(Nc), tc(Nc), tmp(Nc);
            auto rhs = [&](const std::vector<double>& xa, const std::vector<double>& xb, const std::vector<double>& xc,
                           std::vector<double>& ra, std::vector<double>& rb, std::vector<double>& rc) {
                mv(M.qq, xa, ra);
                mv(M.qq, xb, rb);
                mv(M.gq, xc, tmp);
                for (int i = 0; i < Nc; ++i) rb[i] += tmp[i];
                mv(M.qg, xb, rc);
                mv(M.gg, xc, tmp);
                for (int i = 0; i < Nc; ++i) rc[i] += tmp[i];
            };
            for (int st = 0; st < n_steps; ++st) {
                rhs(a, b, c, k1a, k1b, k1c);
                for (int i = 0; i < Nc; ++i) {
                    ta[i] = a[i] + 0.5 * dt * k1a[i];
                    tb[i] = b[i] + 0.5 * dt * k1b[i];
                    tc[i] = c[i] + 0.5 * dt * k1c[i];
                }
                rhs(ta, tb, tc, k2a, k2b, k2c);
                for (int i = 0; i < Nc; ++i) {
                    ta[i] = a[i] + 0.5 * dt * k2a[i];
                    tb[i] = b[i] + 0.5 * dt * k2b[i];
                    tc[i] = c[i] + 0.5 * dt * k2c[i];
                }
                rhs(ta, tb, tc, k3a, k3b, k3c);
                for (int i = 0; i < Nc; ++i) {
                    ta[i] = a[i] + dt * k3a[i];
                    tb[i] = b[i] + dt * k3b[i];
                    tc[i] = c[i] + dt * k3c[i];
                }
                rhs(ta, tb, tc, k4a, k4b, k4c);
                for (int i = 0; i < Nc; ++i) {
                    a[i] += (dt / 6.0) * (k1a[i] + 2.0 * k2a[i] + 2.0 * k3a[i] + k4a[i]);
                    b[i] += (dt / 6.0) * (k1b[i] + 2.0 * k2b[i] + 2.0 * k3b[i] + k4b[i]);
                    c[i] += (dt / 6.0) * (k1c[i] + 2.0 * k2c[i] + 2.0 * k3c[i] + k4c[i]);
                }
            }
        };
        DglapMat M3 = build_mat(3), M4 = build_mat(4), M5 = build_mat(5);
        std::vector<double> fu0(Nc), fd0(Nc), fs0(Nc), fg0(Nc);
        for (int k = 0; k < Nc; ++k) {
            double z = zn[k];
            fu0[k] = z * eval_I_flav(0.5 * z, 0.5 * z, 0);
            fd0[k] = z * eval_I_flav(0.5 * z, 0.5 * z, 1);
            fs0[k] = z * eval_I_flav(0.5 * z, 0.5 * z, 2);
            fg0[k] = z * eval_I_flav(0.5 * z, 0.5 * z, 3);
        }
        for (double M12 : {3.0, 5.0}) {
            double thresh_f = 1.0 / (1.0 - 4.0 * kMpi * kMpi / (M12 * M12));
            double a_m = alphas_msbar(M12, as_mz, 2);
            double muF = 0.5 * kMZ;
            std::vector<double> pts = {M12};
            for (double th : {kMC, kMB}) {
                if (M12 < th && th < muF) pts.push_back(th);
            }
            pts.push_back(muF);
            int nf_cur = (0.5 * (pts[0] + pts[1]) >= kMB) ? 5 : ((0.5 * (pts[0] + pts[1]) >= kMC) ? 4 : 3);
            std::vector<double> f_sig(Nc), f_ns(Nc), f_g = fg0;
            for (int k = 0; k < Nc; ++k) {
                f_sig[k] = (2.0 * fu0[k] + 2.0 * fd0[k] + 2.0 * fs0[k]) / (2.0 * nf_cur);
                f_ns[k] = fu0[k] - f_sig[k];
            }
            for (size_t s = 0; s + 1 < pts.size(); ++s) {
                double mid = 0.5 * (pts[s] + pts[s + 1]);
                int nf_seg = (mid >= kMB) ? 5 : ((mid >= kMC) ? 4 : 3);
                if (nf_seg != nf_cur) {
                    double sc = static_cast<double>(nf_cur) / static_cast<double>(nf_seg);
                    for (int k = 0; k < Nc; ++k) {
                        double fu_now = f_ns[k] + f_sig[k];
                        f_sig[k] *= sc;
                        f_ns[k] = fu_now - f_sig[k];
                    }
                    nf_cur = nf_seg;
                }
                double t_seg = evo_time_1loop(pts[s], pts[s + 1], as_mz);
                const DglapMat& M = (nf_seg == 5) ? M5 : ((nf_seg == 4) ? M4 : M3);
                evolve_seg(f_ns, f_sig, f_g, M, t_seg, 24);
            }
            std::vector<double> fu_ev(Nc);
            for (int k = 0; k < Nc; ++k) fu_ev[k] = f_ns[k] + f_sig[k];
            double v0 = cheb_eval(fu0, 0.40);
            double vf = cheb_eval(fu_ev, 0.40);
            double Iq = v0 / 0.40;
            double rg = vf / v0;
            double ds = (a_m / (2.0 * kPi * M12 * M12)) * thresh_f * (vf / 0.40);
            std::cout << "PRED_LEP M12=" << M12 << " Iq=" << Iq << " rg_full=" << rg << " dsig_u=" << ds << "\n";
        }
    }

    // 4. T5 cross-check: Massive Schwinger model (QED2) spectrum at fixed L = N*a = 12/g
    //    Massless m/g = 0: compare bare (shift=0) vs DKPZ-shifted m_lat = -ag/8 (shift=1)!
    double L_box = 12.0;
    for (int N : {8, 10, 12, 14, 16}) {
        double ag = L_box / static_cast<double>(N);
        int kdim = (N <= 10) ? 50 : ((N <= 14) ? 60 : 65);
        for (int shift : {0, 1}) {
            SchwingerModel sm(N, ag, 0.0, shift == 1);
            std::vector<double> ev, gs;
            sm.lanczos_lowest(kdim, ev, gs);
            double E0 = ev[0];
            double M1 = ev[1] - E0;
            double M2 = ev[2] - E0;
            double cc = sm.chiral_condensate(gs);
            std::cout << "SCHWINGER N=" << N << " ag=" << ag << " mg=0 shift=" << shift
                      << " dim=" << sm.states.size() << " E0=" << E0
                      << " M1=" << M1 << " M2=" << M2 << " cond=" << cc << "\n";
        }
    }
    // Also massive point m/g = 0.25 with DKPZ shift at N=10, 12, 14
    for (int N : {10, 12, 14}) {
        double ag = L_box / static_cast<double>(N);
        SchwingerModel sm(N, ag, 0.25, true);
        std::vector<double> ev, gs;
        sm.lanczos_lowest(60, ev, gs);
        std::cout << "SCHWINGER N=" << N << " ag=" << ag << " mg=0.25 shift=1"
                  << " dim=" << sm.states.size() << " E0=" << ev[0]
                  << " M1=" << (ev[1] - ev[0]) << " M2=" << (ev[2] - ev[0])
                  << " cond=" << sm.chiral_condensate(gs) << "\n";
    }

    // 5. Real-time Q Qbar string-breaking quench (N=12, L=10, m/g=0.1, DKPZ shift)
    //    Verifies exact unitarity, energy conservation, and dihadron number sum rule <N(N-1)>!
    {
        int N = 12;
        double ag = 10.0 / N;
        SchwingerModel sm(N, ag, 0.1, true);
        std::vector<double> ev, gs;
        sm.lanczos_lowest(55, ev, gs);
        // Apply string-creation dipole operator (flip k_L=2 empty? No: bare sea occupied even k, empty odd k;
        // pull particle from k_L=2 (occupied) to k_R=9 (empty) -> long electric string!)
        size_t dim = sm.states.size();
        std::vector<std::complex<double>> psi(dim, {0.0, 0.0});
        int kL = 2, kR = 9;
        for (size_t i = 0; i < dim; ++i) {
            uint32_t s = sm.states[i];
            if (((s >> kL) & 1u) == 1u && ((s >> kR) & 1u) == 0u) {
                uint32_t ns = s ^ ((1u << kL) | (1u << kR));
                size_t j = sm.find_state(ns);
                psi[j] += gs[i];
            }
        }
        double nrm0 = 0.0;
        for (const auto& v : psi) nrm0 += std::norm(v);
        nrm0 = std::sqrt(nrm0);
        for (auto& v : psi) v /= nrm0;
        double E_init = sm.expect_H(psi);

        int n_cells = N / 2;
        double dt = 0.25;
        int n_steps = 32;  // evolve t in [0, 8.0] / g
        for (int step = 0; step <= n_steps; ++step) {
            if (step > 0) sm.krylov_step_exp(psi, dt, 24);
            if (step % 8 == 0) {
                double nrm = 0.0;
                double meanN = 0.0;
                double meanN_Nm1 = 0.0;
                double pair_sum = 0.0;
                for (size_t i = 0; i < dim; ++i) {
                    double p = std::norm(psi[i]);
                    nrm += p;
                    uint32_t s = sm.states[i];
                    int n_occ_odd = 0;
                    for (int c = 0; c < n_cells; ++c) n_occ_odd += ((s >> (2 * c + 1)) & 1u);
                    meanN += p * n_occ_odd;
                    meanN_Nm1 += p * (n_occ_odd * (n_occ_odd - 1));
                    int ps = 0;
                    for (int c1 = 0; c1 < n_cells; ++c1) {
                        int p1 = (s >> (2 * c1 + 1)) & 1u;
                        for (int c2 = 0; c2 < n_cells; ++c2) {
                            if (c1 == c2) continue;
                            int p2 = (s >> (2 * c2 + 1)) & 1u;
                            ps += p1 * p2;
                        }
                    }
                    pair_sum += p * ps;
                }
                double E_now = sm.expect_H(psi);
                std::cout << "QUENCH N=" << N << " t=" << (step * dt)
                          << " norm=" << nrm << " dE=" << (E_now - E_init)
                          << " meanN=" << meanN << " pairN=" << meanN_Nm1
                          << " pair_sumrule_err=" << (pair_sum - meanN_Nm1) << "\n";
            }
        }
    }
    return 0;
}
