#include "sparse_factor_internal.h"

namespace keel::sparse {

using detail::TriKind;
using detail::SupernodalLlt;
using detail::conj_t;
using detail::detect_tri_kind;
using detail::has_positive_real_diag;
using detail::is_zero_f;
using detail::real_part_t;
using detail::sort_i64_asc;

template <typename T>
Result<void> solve_lower(
    const SparseMatrix<T>& L, const T* B, usize rhs_cols, usize ldb,
    T* X, usize ldx, bool trans, bool conj, bool unit_diag) {
    if (L.rows != L.cols) return ErrorCode::InvalidArgument;
    const usize n = L.rows;
    if (n == 0 || rhs_cols == 0) return Error::ok();
    if (B == nullptr || X == nullptr || ldb < n || ldx < n) return ErrorCode::InvalidArgument;

    if (!trans) {
        for (usize rc = 0; rc < rhs_cols; ++rc) {
            T* xcol = X + rc * ldx;
            const T* bcol = B + rc * ldb;
            if (xcol != bcol) {
                for (usize i = 0; i < n; ++i) xcol[i] = bcol[i];
            }
            for (usize j = 0; j < n; ++j) {
                const usize s = as<usize>(L.col_ptr[j]);
                const usize e = as<usize>(L.col_ptr[j + 1]);
                if (!unit_diag) {
                    T diag = T(0);
                    bool found_diag = false;
                    if (s < e && L.row_idx[s] == as<i64>(j)) {
                        diag = conj ? conj_t(L.values[s]) : L.values[s];
                        found_diag = true;
                    } else {
                        for (usize p = s; p < e; ++p) {
                            if (L.row_idx[p] == as<i64>(j)) {
                                diag = conj ? conj_t(L.values[p]) : L.values[p];
                                found_diag = true;
                                break;
                            }
                        }
                    }
                    if (!found_diag || is_zero_f(diag)) return ErrorCode::InvalidData;
                    xcol[j] /= diag;
                }
                const T xj = xcol[j];
                if (is_zero_f(xj)) continue;
                for (usize p = s; p < e; ++p) {
                    const usize r = as<usize>(L.row_idx[p]);
                    if (r > j) {
                        const T lv = conj ? conj_t(L.values[p]) : L.values[p];
                        xcol[r] -= lv * xj;
                    }
                }
            }
        }
    } else {
        for (usize rc = 0; rc < rhs_cols; ++rc) {
            T* xcol = X + rc * ldx;
            const T* bcol = B + rc * ldb;
            if (xcol != bcol) {
                for (usize i = 0; i < n; ++i) xcol[i] = bcol[i];
            }
            for (usize jj = n; jj-- > 0;) {
                const usize s = as<usize>(L.col_ptr[jj]);
                const usize e = as<usize>(L.col_ptr[jj + 1]);
                T sum = xcol[jj];
                T diag = T(1);
                bool found_diag = unit_diag;
                for (usize p = s; p < e; ++p) {
                    const usize r = as<usize>(L.row_idx[p]);
                    const T lv = conj ? conj_t(L.values[p]) : L.values[p];
                    if (r == jj) {
                        if (!unit_diag) {
                            diag = lv;
                            found_diag = true;
                        }
                    } else if (r > jj) {
                        sum -= lv * xcol[r];
                    }
                }
                if (!found_diag || is_zero_f(diag)) return ErrorCode::InvalidData;
                xcol[jj] = unit_diag ? sum : (sum / diag);
            }
        }
    }
    return Error::ok();
}

template <typename T>
Result<void> solve_upper(
    const SparseMatrix<T>& U, const T* B, usize rhs_cols, usize ldb,
    T* X, usize ldx, bool trans, bool conj) {
    if (U.rows != U.cols) return ErrorCode::InvalidArgument;
    const usize n = U.rows;
    if (n == 0 || rhs_cols == 0) return Error::ok();
    if (B == nullptr || X == nullptr || ldb < n || ldx < n) return ErrorCode::InvalidArgument;

    if (!trans) {
        for (usize rc = 0; rc < rhs_cols; ++rc) {
            T* xcol = X + rc * ldx;
            const T* bcol = B + rc * ldb;
            if (xcol != bcol) {
                for (usize i = 0; i < n; ++i) xcol[i] = bcol[i];
            }
            for (usize jj = n; jj-- > 0;) {
                const usize s = as<usize>(U.col_ptr[jj]);
                const usize e = as<usize>(U.col_ptr[jj + 1]);
                T diag = T(0);
                bool found_diag = false;
                if (s < e && U.row_idx[e - 1] == as<i64>(jj)) {
                    diag = conj ? conj_t(U.values[e - 1]) : U.values[e - 1];
                    found_diag = true;
                } else {
                    for (usize p = s; p < e; ++p) {
                        if (U.row_idx[p] == as<i64>(jj)) {
                            diag = conj ? conj_t(U.values[p]) : U.values[p];
                            found_diag = true;
                            break;
                        }
                    }
                }
                if (!found_diag || is_zero_f(diag)) return ErrorCode::InvalidData;
                xcol[jj] /= diag;
                const T xj = xcol[jj];
                if (is_zero_f(xj)) continue;
                for (usize p = s; p < e; ++p) {
                    const usize r = as<usize>(U.row_idx[p]);
                    if (r < jj) {
                        const T uv = conj ? conj_t(U.values[p]) : U.values[p];
                        xcol[r] -= uv * xj;
                    }
                }
            }
        }
    } else {
        for (usize rc = 0; rc < rhs_cols; ++rc) {
            T* xcol = X + rc * ldx;
            const T* bcol = B + rc * ldb;
            if (xcol != bcol) {
                for (usize i = 0; i < n; ++i) xcol[i] = bcol[i];
            }
            for (usize j = 0; j < n; ++j) {
                const usize s = as<usize>(U.col_ptr[j]);
                const usize e = as<usize>(U.col_ptr[j + 1]);
                T sum = xcol[j];
                T diag = T(0);
                bool found_diag = false;
                for (usize p = s; p < e; ++p) {
                    const usize r = as<usize>(U.row_idx[p]);
                    const T uv = conj ? conj_t(U.values[p]) : U.values[p];
                    if (r == j) {
                        diag = uv;
                        found_diag = true;
                    } else if (r < j) {
                        sum -= uv * xcol[r];
                    }
                }
                if (!found_diag || is_zero_f(diag)) return ErrorCode::InvalidData;
                xcol[j] = sum / diag;
            }
        }
    }
    return Error::ok();
}

template <typename T>
Result<void> solve(
    const SparseMatrix<T>& A, const T* B, usize rhs_cols, usize ldb,
    T* X, usize ldx, Allocator* alloc) {
    const usize m = A.rows;
    const usize n = A.cols;
    if (rhs_cols == 0) return Error::ok();
    if (B == nullptr || X == nullptr || ldb < m || ldx < n) return ErrorCode::InvalidArgument;
    if (m == 0 || n == 0) return Error::ok();

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* salloc = scratch.allocator();

    if (m == n) {
        const TriKind tri = detect_tri_kind(A);
        if (tri == TriKind::Diag) {
            Array<T> diag(n, T(0), salloc);
            for (usize j = 0; j < n; ++j) {
                const usize s = as<usize>(A.col_ptr[j]);
                const usize e = as<usize>(A.col_ptr[j + 1]);
                for (usize p = s; p < e; ++p) diag[j] = A.values[p];
                if (is_zero_f(diag[j])) return ErrorCode::InvalidData;
            }
            for (usize rc = 0; rc < rhs_cols; ++rc) {
                for (usize i = 0; i < n; ++i) X[i + rc * ldx] = B[i + rc * ldb] / diag[i];
            }
            return Error::ok();
        }
        if (tri == TriKind::Upper) {
            return solve_upper(A, B, rhs_cols, ldb, X, ldx, false, false);
        }
        if (tri == TriKind::Lower) {
            return solve_lower(A, B, rhs_cols, ldb, X, ldx, false, false, false);
        }

        // Fast AMD + postordered supernodal Cholesky (or 1x1 LDL^H fallback) for Hermitian/symmetric systems.
        if (is_hermitian_or_symmetric(A, true)) {
            Array<i64> perm_amd(n, i64(0), salloc);
            sym_min_degree_order(A, perm_amd, salloc);

            Array<i64> parent(n, i64(-1), salloc);
            detail::compute_etree_from_perm(A, ArrayRef<i64>(perm_amd.data(), n), parent, salloc);
            Array<i64> post(n, i64(0), salloc);
            detail::compute_etree_postorder(n, parent, post, salloc);

            Array<i64> perm(n, i64(0), salloc);
            for (usize k = 0; k < n; ++k) perm[k] = perm_amd[as<usize>(post[k])];

            SparseMatrix<T> Ap = permute_sym(A, ArrayRef<i64>(perm.data(), n), salloc);

            bool solved_sym = false;
            if (has_positive_real_diag(A)) {
                SupernodalLlt<T> fac(salloc);
                detail::factor_supernodal_llt<T>(Ap, true, fac, salloc, salloc);
                if (fac.fail_pos == 0) {
                    Array<T> xp(n * rhs_cols, T(0), salloc);
                    for (usize rc = 0; rc < rhs_cols; ++rc) {
                        for (usize i = 0; i < n; ++i) {
                            xp[i + rc * n] = B[as<usize>(perm[i]) + rc * ldb];
                        }
                    }
                    detail::solve_supernodal_llt<T>(fac, xp.data(), rhs_cols, n);
                    for (usize rc = 0; rc < rhs_cols; ++rc) {
                        for (usize i = 0; i < n; ++i) {
                            X[as<usize>(perm[i]) + rc * ldx] = xp[i + rc * n];
                        }
                    }
                    solved_sym = true;
                }
            }
            if (solved_sym) return Error::ok();

            // 1x1 sparse LDL^H fallback on Ap for symmetric indefinite matrices.
            {
                SparseMatrix<T> U(n, n, salloc);
                U.row_idx.reserve(Ap.values.size() * 2 + n);
                U.values.reserve(Ap.values.size() * 2 + n);
                U.col_ptr[0] = i64(0);
                Array<T> diag_d(n, T(0), salloc);
                Array<i64> ldl_parent(n, i64(-1), salloc);
                Array<i64> ldl_mark(n, i64(-1), salloc);
                Array<T> lx(n, T(0), salloc);
                Array<i64> pat(salloc);
                bool ldl_ok = true;

                for (usize k = 0; k < n; ++k) {
                    pat.resize(0);
                    const i64 tag = as<i64>(k);
                    const usize sa = as<usize>(Ap.col_ptr[k]);
                    const usize ea = as<usize>(Ap.col_ptr[k + 1]);
                    T dval = T(0);
                    f64 col_norm = 0.0;
                    for (usize pa = sa; pa < ea; ++pa) {
                        col_norm += keel::abs(Ap.values[pa]);
                        const usize i = as<usize>(Ap.row_idx[pa]);
                        if (i > k) continue;
                        if (i == k) {
                            dval = Ap.values[pa];
                            continue;
                        }
                        lx[i] = Ap.values[pa];
                        i64 cur = as<i64>(i);
                        while (cur >= 0 && cur < tag && ldl_mark[as<usize>(cur)] != tag) {
                            const usize cu = as<usize>(cur);
                            ldl_mark[cu] = tag;
                            pat.push_back(cur);
                            cur = ldl_parent[cu];
                        }
                    }
                    sort_i64_asc(pat.data(), pat.size());

                    T pivot_sub = T(0);
                    for (usize qi = 0; qi < pat.size(); ++qi) {
                        const usize i = as<usize>(pat[qi]);
                        if (ldl_parent[i] < 0) ldl_parent[i] = tag;
                        const usize rs = as<usize>(U.col_ptr[i]);
                        const usize re = as<usize>(U.col_ptr[i + 1]);
                        T dot = lx[i];
                        for (usize q = rs; q < re; ++q) {
                            const usize p = as<usize>(U.row_idx[q]);
                            if (p < i) dot -= conj_t(U.values[q]) * lx[p];
                        }
                        const T r_ik = dot / diag_d[i];
                        lx[i] = r_ik;
                        pivot_sub += conj_t(r_ik) * dot;
                        if (!is_zero_f(r_ik)) {
                            U.row_idx.push_back(as<i64>(i));
                            U.values.push_back(r_ik);
                        }
                    }
                    for (usize qi = 0; qi < pat.size(); ++qi) lx[as<usize>(pat[qi])] = T(0);

                    const T dk = dval - pivot_sub;
                    if (keel::abs(dk) <= 1e-13 * (col_norm + 1.0) || !keel::is_finite(real_part_t(dk))) {
                        ldl_ok = false;
                        break;
                    }
                    diag_d[k] = dk;
                    U.row_idx.push_back(tag);
                    U.values.push_back(T(1));
                    U.col_ptr[k + 1] = as<i64>(U.values.size());
                }

                if (ldl_ok) {
                    Array<T> xp(n * rhs_cols, T(0), salloc);
                    for (usize rc = 0; rc < rhs_cols; ++rc) {
                        for (usize i = 0; i < n; ++i) xp[i + rc * n] = B[as<usize>(perm[i]) + rc * ldb];
                    }
                    KEEL_TRY(solve_upper<T>(U, xp.data(), rhs_cols, n, xp.data(), n, true, true));
                    for (usize rc = 0; rc < rhs_cols; ++rc) {
                        for (usize i = 0; i < n; ++i) xp[i + rc * n] /= diag_d[i];
                    }
                    KEEL_TRY(solve_upper<T>(U, xp.data(), rhs_cols, n, xp.data(), n, false, false));
                    for (usize rc = 0; rc < rhs_cols; ++rc) {
                        for (usize i = 0; i < n; ++i) X[as<usize>(perm[i]) + rc * ldx] = xp[i + rc * n];
                    }
                    return Error::ok();
                }
            }
        }

        // General square LU solve: P * A * Q = L * U -> L \ (U \ ...).
        auto luf_res = lu<T>(A, true, salloc);
        if (!luf_res.is_ok()) return luf_res.error();
        const LuResult<T>& luf = *luf_res;
        Array<T> tmp(n * rhs_cols, T(0), salloc);
        for (usize rc = 0; rc < rhs_cols; ++rc) {
            for (usize i = 0; i < n; ++i) {
                tmp[i + rc * n] = B[as<usize>(luf.p[i]) + rc * ldb];
            }
        }
        KEEL_TRY(solve_lower<T>(luf.L, tmp.data(), rhs_cols, n, tmp.data(), n, false, false, true));
        KEEL_TRY(solve_upper<T>(luf.U, tmp.data(), rhs_cols, n, tmp.data(), n, false, false));
        for (usize rc = 0; rc < rhs_cols; ++rc) {
            for (usize i = 0; i < n; ++i) {
                X[as<usize>(luf.q[i]) + rc * ldx] = tmp[i + rc * n];
            }
        }
        return Error::ok();
    }

    // Rectangular A (m != n): solve via sparse QR (Q^H * B then back-substitute top k x k R).
    auto qrf_res = qr<T>(A, true, salloc);
    if (!qrf_res.is_ok()) return qrf_res.error();
    const QrResult<T>& qrf = *qrf_res;
    Array<T> qb(m * rhs_cols, T(0), salloc);
    SparseMatrix<T> QH = transpose(qrf.Q, true, salloc);
    spmm_dense(QH, B, rhs_cols, ldb, qb.data(), m);

    const usize r_lim = (m < n) ? m : n;
    for (usize rc = 0; rc < rhs_cols; ++rc) {
        for (usize i = 0; i < n; ++i) X[i + rc * ldx] = T(0);
    }

    Array<T> R_row(r_lim, T(0), salloc);
    for (usize rc = 0; rc < rhs_cols; ++rc) {
        for (usize i = 0; i < r_lim; ++i) R_row[i] = qb[i + rc * m];
        for (usize jj = r_lim; jj-- > 0;) {
            const usize rs = as<usize>(qrf.R.col_ptr[jj]);
            const usize re = as<usize>(qrf.R.col_ptr[jj + 1]);
            T diag = T(0);
            for (usize p = rs; p < re; ++p) {
                if (qrf.R.row_idx[p] == as<i64>(jj)) {
                    diag = qrf.R.values[p];
                    break;
                }
            }
            if (is_zero_f(diag)) return ErrorCode::InvalidData;
            R_row[jj] /= diag;
            const T xj = R_row[jj];
            for (usize p = rs; p < re; ++p) {
                const usize r = as<usize>(qrf.R.row_idx[p]);
                if (r < jj) R_row[r] -= qrf.R.values[p] * xj;
            }
        }
        for (usize i = 0; i < r_lim; ++i) X[i + rc * ldx] = R_row[i];
    }
    return Error::ok();
}

template Result<void> solve_lower<f64>(const SparseMatrix<f64>&, const f64*, usize, usize, f64*, usize, bool, bool, bool);
template Result<void> solve_lower<c64>(const SparseMatrix<c64>&, const c64*, usize, usize, c64*, usize, bool, bool, bool);
template Result<void> solve_upper<f64>(const SparseMatrix<f64>&, const f64*, usize, usize, f64*, usize, bool, bool);
template Result<void> solve_upper<c64>(const SparseMatrix<c64>&, const c64*, usize, usize, c64*, usize, bool, bool);
template Result<void> solve<f64>(const SparseMatrix<f64>&, const f64*, usize, usize, f64*, usize, Allocator*);
template Result<void> solve<c64>(const SparseMatrix<c64>&, const c64*, usize, usize, c64*, usize, Allocator*);

} // namespace keel::sparse
