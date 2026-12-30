// Fast C++ solver for 7-variable concavity-constrained pseudo-Huber B-spline fitting
// and exact order-1 bilinear interpolation (matching scipy.ndimage.map_coordinates).
// Compile on Apple Silicon:
//   clang++ -arch arm64 -O3 -shared -fPIC fast_bspline_qp.cpp -o fast_bspline_qp.dylib

#include <cmath>
#include <cstring>
#include <algorithm>
#include <vector>

namespace {

constexpr int N = 7;

// Solve tiny dense linear system A x = b in-place (size m x m, m <= 14) via partial-pivoting Gaussian elimination.
bool solve_dense(int m, double* A, double* b, double* x) {
    for (int i = 0; i < m; ++i) {
        int piv = i;
        double max_v = std::fabs(A[i * m + i]);
        for (int r = i + 1; r < m; ++r) {
            double v = std::fabs(A[r * m + i]);
            if (v > max_v) {
                max_v = v;
                piv = r;
            }
        }
        if (max_v < 1e-14) return false;
        if (piv != i) {
            for (int c = i; c < m; ++c) std::swap(A[i * m + c], A[piv * m + c]);
            std::swap(b[i], b[piv]);
        }
        double inv_diag = 1.0 / A[i * m + i];
        for (int r = i + 1; r < m; ++r) {
            double f = A[r * m + i] * inv_diag;
            if (f == 0.0) continue;
            for (int c = i + 1; c < m; ++c) A[r * m + c] -= f * A[i * m + c];
            b[r] -= f * b[i];
        }
    }
    for (int i = m - 1; i >= 0; --i) {
        double s = b[i];
        for (int c = i + 1; c < m; ++c) s -= A[i * m + c] * x[c];
        x[i] = s / A[i * m + i];
    }
    return true;
}

// Primal active-set solver for strictly convex 7D QP:
//   min 0.5 x^T H x + q^T x   s.t.  M x <= b_con
// Starts from feasible point x.
bool solve_qp_7d(
    const double H[N][N],
    const double q[N],
    int n_total_con,
    const double* M,      // [n_total_con x 7]
    const double* b_con,  // [n_total_con]
    double x[N]
) {
    std::vector<int> W;
    W.reserve(N);
    std::vector<unsigned char> in_W(n_total_con, 0);

    // Initialize working set with any currently active constraints (up to N)
    for (int i = 0; i < n_total_con && (int)W.size() < N; ++i) {
        double val = 0.0;
        const double* row = M + i * N;
        for (int j = 0; j < N; ++j) val += row[j] * x[j];
        if (val >= b_con[i] - 1e-11) {
            W.push_back(i);
            in_W[i] = 1;
        }
    }

    double kkt[14 * 14];
    double rhs[14];
    double sol[14];

    for (int iter = 0; iter < 80; ++iter) {
        int nw = (int)W.size();
        int m = N + nw;
        std::memset(kkt, 0, sizeof(double) * m * m);

        // Top-left: H; rhs[0..N-1] = -(H x + q)
        for (int i = 0; i < N; ++i) {
            double hx = q[i];
            for (int j = 0; j < N; ++j) {
                kkt[i * m + j] = H[i][j];
                hx += H[i][j] * x[j];
            }
            rhs[i] = -hx;
        }
        // Off-diagonals: M_W and M_W^T
        for (int k = 0; k < nw; ++k) {
            const double* row = M + W[k] * N;
            for (int j = 0; j < N; ++j) {
                kkt[(N + k) * m + j] = row[j];
                kkt[j * m + (N + k)] = row[j];
            }
            rhs[N + k] = 0.0;
        }

        if (!solve_dense(m, kkt, rhs, sol)) {
            // Linearly dependent working set: drop the last added constraint
            if (nw == 0) return false;
            in_W[W.back()] = 0;
            W.pop_back();
            continue;
        }

        double p_norm = 0.0;
        for (int j = 0; j < N; ++j) p_norm = std::max(p_norm, std::fabs(sol[j]));

        if (p_norm < 1e-11) {
            // Check Lagrange multipliers: KKT requires H p + g + M_W^T lambda = 0, lambda >= 0
            int drop_idx = -1;
            double min_lam = -1e-10;
            for (int k = 0; k < nw; ++k) {
                if (sol[N + k] < min_lam) {
                    min_lam = sol[N + k];
                    drop_idx = k;
                }
            }
            if (drop_idx < 0) return true;  // Optimal!
            in_W[W[drop_idx]] = 0;
            W.erase(W.begin() + drop_idx);
        } else {
            double alpha = 1.0;
            int block_con = -1;
            for (int i = 0; i < n_total_con; ++i) {
                if (in_W[i]) continue;
                const double* row = M + i * N;
                double mp = 0.0;
                for (int j = 0; j < N; ++j) mp += row[j] * sol[j];
                if (mp > 1e-12) {
                    double mx = 0.0;
                    for (int j = 0; j < N; ++j) mx += row[j] * x[j];
                    double step = (b_con[i] - mx) / mp;
                    if (step < 0.0) step = 0.0;
                    if (step < alpha) {
                        alpha = step;
                        block_con = i;
                    }
                }
            }
            for (int j = 0; j < N; ++j) x[j] += alpha * sol[j];
            if (block_con >= 0 && (int)W.size() < N) {
                W.push_back(block_con);
                in_W[block_con] = 1;
            }
        }
    }
    return true;
}

double eval_huber(
    int n_obs,
    const double* A,
    const double* desired,
    const double* weight,
    double w_sum,
    const double c[N],
    double g[N],
    double H[N][N],
    bool need_deriv
) {
    constexpr double scale = 1.4;
    constexpr double inv_scale = 1.0 / scale;
    const double s2_w = (scale * scale) / w_sum;
    const double s_w = scale / w_sum;
    const double inv_w = 1.0 / w_sum;

    if (need_deriv) {
        for (int j = 0; j < N; ++j) {
            g[j] = 0.0;
            for (int k = 0; k < N; ++k) H[j][k] = 0.0;
        }
    }

    double val = 0.0;
    for (int i = 0; i < n_obs; ++i) {
        const double* ai = A + i * N;
        double ac = 0.0;
        for (int j = 0; j < N; ++j) ac += ai[j] * c[j];
        double r = (ac - desired[i]) * inv_scale;
        double r2 = r * r;
        double nrm = std::sqrt(1.0 + r2);
        double wi = weight[i];
        val += wi * (nrm - 1.0);
        if (need_deriv) {
            double gf = wi * (r / nrm) * s_w;
            double hf = wi / (nrm * nrm * nrm) * inv_w;
            for (int j = 0; j < N; ++j) {
                double aij = ai[j];
                g[j] += aij * gf;
                double aij_hf = aij * hf;
                for (int k = j; k < N; ++k) H[j][k] += aij_hf * ai[k];
            }
        }
    }
    if (need_deriv) {
        for (int j = 0; j < N; ++j) {
            H[j][j] += 1e-11;
            for (int k = 0; k < j; ++k) H[j][k] = H[k][j];
        }
    }
    return val * s2_w;
}

}  // namespace

extern "C" {

// Returns 0 on success, -1 on failure. c_io must be initialized with a feasible starting vector.
int solve_half_width_huber(
    int n_obs,
    const double* A,        // [n_obs x 7] row-major
    const double* desired,  // [n_obs]
    const double* weight,   // [n_obs]
    int n_con,              // e.g. 201
    const double* C,        // [n_con x 7] row-major (C c <= 0)
    double* c_io            // [7] input initial guess, output solution
) {
    double w_sum = 0.0;
    for (int i = 0; i < n_obs; ++i) w_sum += weight[i];
    if (w_sum <= 0.0) return -1;

    // Build combined constraints M x <= b_con:
    //   rows 0..6: -x_j <= -1.0
    //   rows 7..7+n_con-1: C x <= 0.0
    const int n_total = N + n_con;
    std::vector<double> M(n_total * N, 0.0);
    std::vector<double> b_con(n_total, 0.0);
    for (int j = 0; j < N; ++j) {
        M[j * N + j] = -1.0;
        b_con[j] = -1.0;
    }
    std::memcpy(M.data() + N * N, C, sizeof(double) * n_con * N);

    double c[N];
    for (int j = 0; j < N; ++j) c[j] = std::max(1.0, c_io[j]);

    // Verify initial feasibility; if violated, fail cleanly so caller can fall back
    for (int i = 0; i < n_con; ++i) {
        double v = 0.0;
        const double* row = C + i * N;
        for (int j = 0; j < N; ++j) v += row[j] * c[j];
        if (v > 1e-6) return -1;
    }

    double g[N], q[N], x_qp[N], c_try[N];
    double H[N][N];

    for (int outer = 0; outer < 35; ++outer) {
        double f0 = eval_huber(n_obs, A, desired, weight, w_sum, c, g, H, true);
        for (int i = 0; i < N; ++i) {
            double hc = 0.0;
            for (int j = 0; j < N; ++j) hc += H[i][j] * c[j];
            q[i] = g[i] - hc;
            x_qp[i] = c[i];
        }

        if (!solve_qp_7d(H, q, n_total, M.data(), b_con.data(), x_qp)) return -1;

        double d[N];
        double d_norm = 0.0;
        double gd = 0.0;
        for (int j = 0; j < N; ++j) {
            d[j] = x_qp[j] - c[j];
            d_norm = std::max(d_norm, std::fabs(d[j]));
            gd += g[j] * d[j];
        }
        if (d_norm < 1e-10) break;

        // Armijo backtracking line search (convex feasible set => c + t*d stays feasible for all t in [0,1])
        double t = 1.0;
        double f1 = f0;
        bool accepted = false;
        for (int ls = 0; ls < 12; ++ls) {
            for (int j = 0; j < N; ++j) c_try[j] = c[j] + t * d[j];
            f1 = eval_huber(n_obs, A, desired, weight, w_sum, c_try, g, H, false);
            if (f1 <= f0 + 1e-4 * t * gd + 1e-14) {
                accepted = true;
                break;
            }
            t *= 0.5;
        }
        if (!accepted) break;
        for (int j = 0; j < N; ++j) c[j] = c_try[j];
        if (std::fabs(f0 - f1) < 1e-13 && d_norm < 1e-7) break;
    }

    // Final feasibility check matching SLSQP check
    for (int j = 0; j < N; ++j) {
        if (!std::isfinite(c[j]) || c[j] < 1.0 - 1e-6) return -1;
    }
    for (int i = 0; i < n_con; ++i) {
        double v = 0.0;
        const double* row = C + i * N;
        for (int j = 0; j < N; ++j) v += row[j] * c[j];
        if (v > 1e-6) return -1;
    }
    for (int j = 0; j < N; ++j) c_io[j] = c[j];
    return 0;
}

// Fast exact order-1 bilinear interpolation matching scipy.ndimage.map_coordinates(..., order=1, mode='constant', cval=cval)
void bilinear_interp_2d(
    const double* img,
    int H,
    int W,
    const double* ys,
    const double* xs,
    int count,
    double cval,
    double* out
) {
    const double h_max = (double)(H - 1);
    const double w_max = (double)(W - 1);
    for (int i = 0; i < count; ++i) {
        double y = ys[i];
        double x = xs[i];
        if (y < 0.0 || y > h_max || x < 0.0 || x > w_max) {
            out[i] = cval;
            continue;
        }
        int y0 = (int)std::floor(y);
        int x0 = (int)std::floor(x);
        int y1 = (y0 + 1 < H) ? (y0 + 1) : y0;
        int x1 = (x0 + 1 < W) ? (x0 + 1) : x0;
        double wy = y - (double)y0;
        double wx = x - (double)x0;
        double v00 = img[y0 * W + x0];
        double v01 = img[y0 * W + x1];
        double v10 = img[y1 * W + x0];
        double v11 = img[y1 * W + x1];
        out[i] = (1.0 - wy) * ((1.0 - wx) * v00 + wx * v01)
               + wy * ((1.0 - wx) * v10 + wx * v11);
    }
}

}  // extern "C"
