#include "sparse_factor_internal.h"

namespace keel::sparse {

using detail::conj_t;
using detail::is_zero_f;
using detail::sort_col_pair;

template <typename T>
Result<LuResult<T>> lu(const SparseMatrix<T>& A, bool use_col_order, Allocator* alloc) {
    const usize m = A.rows;
    const usize n = A.cols;
    const usize r_lim = (m < n) ? m : n;

    LuResult<T> res;
    res.L = SparseMatrix<T>(m, r_lim, alloc);
    res.U = SparseMatrix<T>(r_lim, n, alloc);
    res.p.resize(m);
    res.q.resize(n);
    if (m == 0 || n == 0) {
        for (usize i = 0; i < m; ++i) res.p[i] = as<i64>(i);
        for (usize j = 0; j < n; ++j) res.q[j] = as<i64>(j);
        return res;
    }

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* salloc = scratch.allocator();

    // Column ordering: O(N + M) counting sort by column degree when requested, else natural order.
    if (use_col_order) {
        Array<usize> deg_cnt(m + 2, usize(0), salloc);
        for (usize j = 0; j < n; ++j) {
            usize d = as<usize>(A.col_ptr[j + 1] - A.col_ptr[j]);
            if (d > m) d = m;
            ++deg_cnt[d + 1];
        }
        for (usize d = 1; d <= m + 1; ++d) deg_cnt[d] += deg_cnt[d - 1];
        for (usize j = 0; j < n; ++j) {
            usize d = as<usize>(A.col_ptr[j + 1] - A.col_ptr[j]);
            if (d > m) d = m;
            res.q[deg_cnt[d]++] = as<i64>(j);
        }
    } else {
        for (usize j = 0; j < n; ++j) res.q[j] = as<i64>(j);
    }

    // Store L with original row indices temporarily; remap via pinv after factorization completes.
    SparseMatrix<T> L_raw(m, r_lim, salloc);
    L_raw.row_idx.reserve(A.values.size() * 2 + m);
    L_raw.values.reserve(A.values.size() * 2 + m);
    L_raw.col_ptr[0] = i64(0);

    res.U.row_idx.reserve(A.values.size() * 2 + n);
    res.U.values.reserve(A.values.size() * 2 + n);
    res.U.col_ptr[0] = i64(0);

    Array<i64> pinv(m, i64(-1), salloc);
    Array<T> x(m, T(0), salloc);
    Array<u8> in_x(m, u8(0), salloc);
    Array<i64> xi(m, i64(0), salloc);
    Array<i64> pstack(m, i64(0), salloc);
    Array<i64> dfs_stack(m, i64(0), salloc);
    Array<usize> dfs_pos(m, usize(0), salloc);
    Array<i64> mark(m, i64(-1), salloc);
    Array<i64> u_rows(salloc);
    Array<T> u_vals(salloc);

    for (usize k = 0; k < n; ++k) {
        const usize orig_col = as<usize>(res.q[k]);
        const usize sa = as<usize>(A.col_ptr[orig_col]);
        const usize ea = as<usize>(A.col_ptr[orig_col + 1]);

        usize xi_top = m;
        const i64 tag = as<i64>(k);
        for (usize pa = sa; pa < ea; ++pa) {
            const usize start_row = as<usize>(A.row_idx[pa]);
            if (pinv[start_row] >= i64(0) && mark[start_row] != tag) {
                usize sp = 0;
                dfs_stack[0] = as<i64>(start_row);
                dfs_pos[0] = as<usize>(L_raw.col_ptr[as<usize>(pinv[start_row])]);
                mark[start_row] = tag;
                for (;;) {
                    const usize u_row = as<usize>(dfs_stack[sp]);
                    const usize lcol = as<usize>(pinv[u_row]);
                    const usize end_p = as<usize>(L_raw.col_ptr[lcol + 1]);
                    usize q = dfs_pos[sp];
                    bool pushed = false;
                    while (q < end_p) {
                        const usize nb = as<usize>(L_raw.row_idx[q++]);
                        if (pinv[nb] >= i64(0) && mark[nb] != tag) {
                            dfs_pos[sp] = q;
                            ++sp;
                            dfs_stack[sp] = as<i64>(nb);
                            dfs_pos[sp] = as<usize>(L_raw.col_ptr[as<usize>(pinv[nb])]);
                            mark[nb] = tag;
                            pushed = true;
                            break;
                        }
                    }
                    if (!pushed) {
                        xi[--xi_top] = as<i64>(u_row);
                        if (sp == 0) break;
                        --sp;
                    }
                }
            }
        }

        pstack.clear();
        for (usize pa = sa; pa < ea; ++pa) {
            const usize r = as<usize>(A.row_idx[pa]);
            x[r] = A.values[pa];
            if (pinv[r] < i64(0) && in_x[r] == u8(0)) {
                in_x[r] = u8(1);
                pstack.push_back(as<i64>(r));
            }
        }

        u_rows.clear();
        u_vals.clear();
        for (usize px = xi_top; px < m; ++px) {
            const usize piv_r = as<usize>(xi[px]);
            const usize lcol = as<usize>(pinv[piv_r]);
            const T u_val = x[piv_r];
            x[piv_r] = T(0);
            if (is_zero_f(u_val)) continue;
            u_rows.push_back(as<i64>(lcol));
            u_vals.push_back(u_val);
            const usize ls = as<usize>(L_raw.col_ptr[lcol]);
            const usize le = as<usize>(L_raw.col_ptr[lcol + 1]);
            for (usize p = ls; p < le; ++p) {
                const usize r = as<usize>(L_raw.row_idx[p]);
                if (r == piv_r) continue;
                x[r] -= L_raw.values[p] * u_val;
                if (pinv[r] < i64(0) && in_x[r] == u8(0)) {
                    in_x[r] = u8(1);
                    pstack.push_back(as<i64>(r));
                }
            }
        }

        if (k < m) {
            i64 best_r = -1;
            f64 best_abs = -1.0;
            for (usize pi = 0; pi < pstack.size(); ++pi) {
                const i64 r = pstack[pi];
                const f64 av = keel::abs(x[as<usize>(r)]);
                if (av > best_abs) {
                    best_abs = av;
                    best_r = r;
                }
            }
            if (best_r < 0) {
                for (usize r = 0; r < m; ++r) {
                    if (pinv[r] < i64(0)) {
                        best_r = as<i64>(r);
                        break;
                    }
                }
            }
            const usize pr = as<usize>(best_r);
            const T piv_val = x[pr];
            pinv[pr] = as<i64>(k);
            res.p[k] = best_r;

            u_rows.push_back(as<i64>(k));
            u_vals.push_back(piv_val);

            L_raw.row_idx.push_back(best_r);
            L_raw.values.push_back(T(1));
            for (usize pi = 0; pi < pstack.size(); ++pi) {
                const usize r = as<usize>(pstack[pi]);
                const T xr = x[r];
                x[r] = T(0);
                in_x[r] = u8(0);
                if (r != pr && !is_zero_f(xr) && !is_zero_f(piv_val)) {
                    L_raw.row_idx.push_back(as<i64>(r));
                    L_raw.values.push_back(xr / piv_val);
                }
            }
            L_raw.col_ptr[k + 1] = as<i64>(L_raw.values.size());
        } else {
            for (usize pi = 0; pi < pstack.size(); ++pi) {
                const usize r = as<usize>(pstack[pi]);
                x[r] = T(0);
                in_x[r] = u8(0);
            }
        }

        sort_col_pair(u_rows.data(), u_vals.data(), u_rows.size());
        for (usize ui = 0; ui < u_rows.size(); ++ui) {
            if (!is_zero_f(u_vals[ui])) {
                res.U.row_idx.push_back(u_rows[ui]);
                res.U.values.push_back(u_vals[ui]);
            }
        }
        res.U.col_ptr[k + 1] = as<i64>(res.U.values.size());
    }

    usize tail_k = r_lim;
    for (usize r = 0; r < m; ++r) {
        if (pinv[r] < i64(0)) {
            pinv[r] = as<i64>(tail_k);
            res.p[tail_k++] = as<i64>(r);
        }
    }

    res.L.row_idx.resize(L_raw.values.size());
    res.L.values.resize(L_raw.values.size());
    res.L.col_ptr[0] = i64(0);
    for (usize j = 0; j < r_lim; ++j) {
        const usize s = as<usize>(L_raw.col_ptr[j]);
        const usize e = as<usize>(L_raw.col_ptr[j + 1]);
        res.L.col_ptr[j + 1] = L_raw.col_ptr[j + 1];
        for (usize idx = s; idx < e; ++idx) {
            res.L.row_idx[idx] = pinv[as<usize>(L_raw.row_idx[idx])];
            res.L.values[idx] = L_raw.values[idx];
        }
        sort_col_pair(res.L.row_idx.data() + s, res.L.values.data() + s, e - s);
    }
    return res;
}

template <typename T>
Result<QrResult<T>> qr(const SparseMatrix<T>& A, bool compute_q, Allocator* alloc) {
    const usize m = A.rows;
    const usize n = A.cols;
    const usize r_lim = (m < n) ? m : n;

    QrResult<T> out;
    out.R = SparseMatrix<T>(m, n, alloc);
    out.Q = compute_q ? SparseMatrix<T>(m, m, alloc) : SparseMatrix<T>(alloc);
    if (m == 0 || n == 0) {
        if (compute_q) out.Q = eye<T>(m, m, alloc);
        return out;
    }

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* salloc = scratch.allocator();

    struct Reflector {
        usize start = 0;
        T beta = T(0);
        Array<usize> idx;
        Array<T> v;
    };
    Array<Reflector> refs(salloc);
    refs.reserve(r_lim);

    Array<T> w(m, T(0), salloc);
    out.R.row_idx.reserve(A.values.size() * 2 + m);
    out.R.values.reserve(A.values.size() * 2 + m);
    out.R.col_ptr[0] = i64(0);

    for (usize j = 0; j < n; ++j) {
        for (usize i = 0; i < m; ++i) w[i] = T(0);
        const usize sa = as<usize>(A.col_ptr[j]);
        const usize ea = as<usize>(A.col_ptr[j + 1]);
        for (usize pa = sa; pa < ea; ++pa) {
            w[as<usize>(A.row_idx[pa])] = A.values[pa];
        }

        for (usize k = 0; k < refs.size(); ++k) {
            const Reflector& rf = refs[k];
            T dot = T(0);
            for (usize p = 0; p < rf.idx.size(); ++p) {
                dot += conj_t(rf.v[p]) * w[rf.idx[p]];
            }
            if (!is_zero_f(dot)) {
                const T scale_v = rf.beta * dot;
                for (usize p = 0; p < rf.idx.size(); ++p) {
                    w[rf.idx[p]] -= scale_v * rf.v[p];
                }
            }
        }

        if (j < m) {
            f64 tail_sq = 0.0;
            for (usize i = j + 1; i < m; ++i) {
                const f64 ai = keel::abs(w[i]);
                tail_sq += ai * ai;
            }
            if (tail_sq > 0.0) {
                const f64 alpha_abs = keel::abs(w[j]);
                const f64 norm = keel::sqrt(alpha_abs * alpha_abs + tail_sq);
                T alpha_target;
                if constexpr (IsSame<T, c64>) {
                    const f64 dir_re = (alpha_abs > 0.0) ? (-w[j].real() / alpha_abs) : -1.0;
                    const f64 dir_im = (alpha_abs > 0.0) ? (-w[j].imag() / alpha_abs) : 0.0;
                    alpha_target = c64(dir_re * norm, dir_im * norm);
                } else {
                    alpha_target = (w[j] >= 0.0) ? -norm : norm;
                }
                const T v0 = w[j] - alpha_target;
                const T inv_v0 = T(1) / v0;

                Reflector rf{j, T(0), Array<usize>(salloc), Array<T>(salloc)};
                rf.idx.push_back(j);
                rf.v.push_back(T(1));
                f64 v_norm2 = 1.0;
                for (usize i = j + 1; i < m; ++i) {
                    if (!is_zero_f(w[i])) {
                        const T vi = w[i] * inv_v0;
                        const f64 av = keel::abs(vi);
                        v_norm2 += av * av;
                        rf.idx.push_back(i);
                        rf.v.push_back(vi);
                    }
                }
                rf.beta = T(2.0 / v_norm2);
                w[j] = alpha_target;
                refs.push_back(keel::move(rf));
            }
        }

        const usize r_rows = (j < m) ? (j + 1) : m;
        for (usize i = 0; i < r_rows; ++i) {
            if (!is_zero_f(w[i])) {
                out.R.row_idx.push_back(as<i64>(i));
                out.R.values.push_back(w[i]);
            }
        }
        out.R.col_ptr[j + 1] = as<i64>(out.R.values.size());
    }

    if (compute_q) {
        out.Q.row_idx.reserve(m * 4);
        out.Q.values.reserve(m * 4);
        out.Q.col_ptr[0] = i64(0);
        for (usize j = 0; j < m; ++j) {
            for (usize i = 0; i < m; ++i) w[i] = T(0);
            w[j] = T(1);
            for (usize ki = refs.size(); ki-- > 0;) {
                const Reflector& rf = refs[ki];
                T dot = T(0);
                for (usize p = 0; p < rf.idx.size(); ++p) {
                    dot += conj_t(rf.v[p]) * w[rf.idx[p]];
                }
                if (!is_zero_f(dot)) {
                    const T scale_v = conj_t(rf.beta) * dot;
                    for (usize p = 0; p < rf.idx.size(); ++p) {
                        w[rf.idx[p]] -= scale_v * rf.v[p];
                    }
                }
            }
            for (usize i = 0; i < m; ++i) {
                if (keel::abs(w[i]) > 1e-300) {
                    out.Q.row_idx.push_back(as<i64>(i));
                    out.Q.values.push_back(w[i]);
                }
            }
            out.Q.col_ptr[j + 1] = as<i64>(out.Q.values.size());
        }
    }

    return out;
}

template Result<LuResult<f64>> lu<f64>(const SparseMatrix<f64>&, bool, Allocator*);
template Result<LuResult<c64>> lu<c64>(const SparseMatrix<c64>&, bool, Allocator*);
template Result<QrResult<f64>> qr<f64>(const SparseMatrix<f64>&, bool, Allocator*);
template Result<QrResult<c64>> qr<c64>(const SparseMatrix<c64>&, bool, Allocator*);

} // namespace keel::sparse
