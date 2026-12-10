#include <keel/sparse.h>

#include <keel/arena.h>

namespace keel::sparse {

namespace {

template <typename T>
[[nodiscard]] f64 mag_val(const T& v) noexcept {
    if constexpr (IsSame<T, c64>) return keel::abs(v);
    else return keel::abs(v);
}

template <typename T>
[[nodiscard]] constexpr T one_val() noexcept {
    if constexpr (IsSame<T, c64>) return c64(1.0, 0.0);
    else return f64(1.0);
}

template <typename T>
[[nodiscard]] constexpr T zero_val() noexcept {
    if constexpr (IsSame<T, c64>) return c64(0.0, 0.0);
    else return f64(0.0);
}

template <typename T>
struct CsrRows {
    Array<i64> row_ptr;
    Array<i64> col_idx;
    Array<T>   values;
};

template <typename T>
CsrRows<T> to_csr_sorted(const SparseMatrix<T>& A, Allocator* alloc) {
    const usize n = A.rows;
    const usize nnz = A.values.size();
    CsrRows<T> csr{
        Array<i64>(n + 1, i64(0), alloc),
        Array<i64>(nnz, i64(0), alloc),
        Array<T>(nnz, zero_val<T>(), alloc)
    };
    for (usize p = 0; p < nnz; ++p) {
        csr.row_ptr[as<usize>(A.row_idx[p]) + 1] += 1;
    }
    for (usize i = 0; i < n; ++i) csr.row_ptr[i + 1] += csr.row_ptr[i];

    Array<i64> cur(n, i64(0), alloc);
    for (usize i = 0; i < n; ++i) cur[i] = csr.row_ptr[i];
    // Scanning columns j in ascending order inserts each row's column indices sorted.
    for (usize j = 0; j < n; ++j) {
        const usize sa = as<usize>(A.col_ptr[j]);
        const usize ea = as<usize>(A.col_ptr[j + 1]);
        for (usize p = sa; p < ea; ++p) {
            const usize r = as<usize>(A.row_idx[p]);
            const usize d = as<usize>(cur[r]);
            csr.col_idx[d] = as<i64>(j);
            csr.values[d] = A.values[p];
            cur[r] += 1;
        }
    }
    return csr;
}

void sort_i64_asc(i64* arr, usize len) noexcept {
    if (len <= 1) return;
    for (usize i = 1; i < len; ++i) {
        const i64 key = arr[i];
        usize j = i;
        while (j > 0 && arr[j - 1] > key) {
            arr[j] = arr[j - 1];
            --j;
        }
        arr[j] = key;
    }
}

template <typename T>
Result<IluResult<T>> ilu_row_ikj(
    const SparseMatrix<T>& A, const IluOptions& opts, Allocator* alloc) {
    const usize n = A.rows;
    ArenaTemp scratch = get_scratch(alloc);
    Allocator* salloc = scratch.allocator();

    CsrRows<T> csr = to_csr_sorted(A, salloc);
    Array<T> w(n, zero_val<T>(), salloc);
    Array<u8> in_w(n, u8(0), salloc);
    Array<u8> in_orig(n, u8(0), salloc);
    Array<i64> active(salloc);
    active.reserve(n);

    // Maintain row-wise U storage during IKJ elimination.
    Array<Array<i64>> u_cols(salloc);
    Array<Array<T>>   u_vals(salloc);
    u_cols.reserve(n);
    u_vals.reserve(n);

    Array<i64> lr(salloc), lc(salloc);
    Array<T>   lv(salloc);
    Array<i64> ur(salloc), uc(salloc);
    Array<T>   uv(salloc);
    lr.reserve(A.values.size() + n);
    lc.reserve(A.values.size() + n);
    lv.reserve(A.values.size() + n);
    ur.reserve(A.values.size() + n);
    uc.reserve(A.values.size() + n);
    uv.reserve(A.values.size() + n);

    const bool nofill = (opts.type == IluType::NoFill);
    for (usize i = 0; i < n; ++i) {
        const usize sa = as<usize>(csr.row_ptr[i]);
        const usize ea = as<usize>(csr.row_ptr[i + 1]);
        active.resize(0);
        f64 row_norm1 = 0.0;
        for (usize p = sa; p < ea; ++p) {
            const usize c = as<usize>(csr.col_idx[p]);
            w[c] = csr.values[p];
            in_w[c] = u8(1);
            in_orig[c] = u8(1);
            active.push_back(as<i64>(c));
            row_norm1 += mag_val(csr.values[p]);
        }
        if (in_w[i] == u8(0)) {
            w[i] = zero_val<T>();
            in_w[i] = u8(1);
            active.push_back(as<i64>(i));
        }

        const f64 row_tol = opts.droptol * row_norm1;
        T dropped = zero_val<T>();

        // Eliminate all active k < i in ascending column order.
        for (usize k = 0; k < i; ++k) {
            if (in_w[k] == u8(0)) continue;
            const T ukk = u_vals[k][0]; // diagonal stored at index 0 of u_vals[k]
            const T l_ik = w[k] / ukk;
            w[k] = l_ik;
            if (!nofill && mag_val(l_ik) < row_tol) {
                if (opts.milu == MiluMode::Row) dropped += w[k];
                w[k] = zero_val<T>();
                in_w[k] = u8(0);
                continue;
            }
            const auto& rk_cols = u_cols[k];
            const auto& rk_vals = u_vals[k];
            for (usize u_idx = 1; u_idx < rk_cols.size(); ++u_idx) {
                const usize j = as<usize>(rk_cols[u_idx]);
                const T fill_val = l_ik * rk_vals[u_idx];
                if (nofill && in_orig[j] == u8(0) && j != i) {
                    if (opts.milu == MiluMode::Row) dropped -= fill_val;
                    continue;
                }
                if (in_w[j] == u8(0)) {
                    w[j] = zero_val<T>();
                    in_w[j] = u8(1);
                    active.push_back(as<i64>(j));
                }
                w[j] -= fill_val;
            }
        }

        sort_i64_asc(active.data(), active.size());

        Array<i64> row_u_cols(salloc);
        Array<T>   row_u_vals(salloc);
        // Reserve diagonal slot at index 0 first.
        row_u_cols.push_back(as<i64>(i));
        row_u_vals.push_back(zero_val<T>());

        // Unit diagonal entry in L.
        lr.push_back(as<i64>(i));
        lc.push_back(as<i64>(i));
        lv.push_back(one_val<T>());

        T diag = w[i];
        for (usize idx = 0; idx < active.size(); ++idx) {
            const usize c = as<usize>(active[idx]);
            if (in_w[c] == u8(0)) continue;
            if (c < i) {
                if (mag_val(w[c]) > 0.0) {
                    lr.push_back(as<i64>(i));
                    lc.push_back(as<i64>(c));
                    lv.push_back(w[c]);
                }
            } else if (c > i) {
                if (!nofill && mag_val(w[c]) < row_tol) {
                    if (opts.milu == MiluMode::Row) dropped += w[c];
                } else if (mag_val(w[c]) > 0.0) {
                    row_u_cols.push_back(as<i64>(c));
                    row_u_vals.push_back(w[c]);
                    ur.push_back(as<i64>(i));
                    uc.push_back(as<i64>(c));
                    uv.push_back(w[c]);
                }
            }
        }

        if (opts.milu == MiluMode::Row) diag += dropped;
        if (mag_val(diag) == 0.0) {
            if (!opts.udiag) return Error{ErrorCode::Singular};
            diag = T(opts.droptol > 0.0 ? opts.droptol : 1e-12);
        }
        row_u_vals[0] = diag;
        ur.push_back(as<i64>(i));
        uc.push_back(as<i64>(i));
        uv.push_back(diag);
        u_cols.push_back(keel::move(row_u_cols));
        u_vals.push_back(keel::move(row_u_vals));

        // Reset row workspace in O(nnz_row).
        for (usize idx = 0; idx < active.size(); ++idx) {
            const usize c = as<usize>(active[idx]);
            in_w[c] = u8(0);
            in_orig[c] = u8(0);
        }
    }

    IluResult<T> res;
    auto l_mat = from_triplets<T>(
        n, n, ArrayRef<i64>(lr.data(), lr.size()),
        ArrayRef<i64>(lc.data(), lc.size()), ArrayRef<T>(lv.data(), lv.size()), true, alloc);
    if (!l_mat.is_ok()) return l_mat.error();
    auto u_mat = from_triplets<T>(
        n, n, ArrayRef<i64>(ur.data(), ur.size()),
        ArrayRef<i64>(uc.data(), uc.size()), ArrayRef<T>(uv.data(), uv.size()), true, alloc);
    if (!u_mat.is_ok()) return u_mat.error();

    res.L = keel::move(*l_mat);
    res.U = keel::move(*u_mat);
    res.p.resize(n);
    for (usize i = 0; i < n; ++i) res.p[i] = as<i64>(i);
    return res;
}

template <typename T>
Result<IluResult<T>> ilu_col_tp(
    const SparseMatrix<T>& A, const IluOptions& opts, Allocator* alloc) {
    const usize n = A.rows;
    ArenaTemp scratch = get_scratch(alloc);
    Allocator* salloc = scratch.allocator();

    // Left-looking sparse ILU with optional threshold pivoting and col MILU.
    Array<Array<i64>> l_rows(salloc);
    Array<Array<T>>   l_vals(salloc);
    l_rows.reserve(n);
    l_vals.reserve(n);

    Array<T> u_diag(n, zero_val<T>(), salloc);
    Array<i64> p_vec(n, i64(0), alloc);
    Array<i64> inv_p(n, i64(0), salloc);
    for (usize i = 0; i < n; ++i) {
        p_vec[i] = as<i64>(i);
        inv_p[i] = as<i64>(i);
    }

    Array<T> w(n, zero_val<T>(), salloc);
    Array<u8> in_w(n, u8(0), salloc);
    Array<u8> in_orig(n, u8(0), salloc);
    Array<i64> active(salloc);
    active.reserve(n);

    Array<i64> lr(salloc), lc(salloc), ur(salloc), uc(salloc);
    Array<T>   lv(salloc), uv(salloc);
    lr.reserve(A.values.size() + n);
    lc.reserve(A.values.size() + n);
    lv.reserve(A.values.size() + n);
    ur.reserve(A.values.size() + n);
    uc.reserve(A.values.size() + n);
    uv.reserve(A.values.size() + n);

    const bool pivot = (opts.type == IluType::Ilutp);
    const bool nofill = (opts.type == IluType::NoFill);
    const bool milu_col = (opts.milu == MiluMode::Col);

    for (usize j = 0; j < n; ++j) {
        active.resize(0);
        const usize sa = as<usize>(A.col_ptr[j]);
        const usize ea = as<usize>(A.col_ptr[j + 1]);
        f64 col_norm1 = 0.0;
        for (usize p = sa; p < ea; ++p) {
            const usize orig_r = as<usize>(A.row_idx[p]);
            const usize perm_r = as<usize>(inv_p[orig_r]);
            w[perm_r] = A.values[p];
            in_w[perm_r] = u8(1);
            in_orig[perm_r] = u8(1);
            active.push_back(as<i64>(perm_r));
            col_norm1 += mag_val(A.values[p]);
        }
        if (in_w[j] == u8(0)) {
            w[j] = zero_val<T>();
            in_w[j] = u8(1);
            active.push_back(as<i64>(j));
        }

        const f64 col_tol = opts.droptol * col_norm1;
        T dropped = zero_val<T>();

        for (usize k = 0; k < j; ++k) {
            if (in_w[k] == u8(0)) continue;
            const T ukj = w[k];
            if (mag_val(ukj) == 0.0) continue;
            const auto& ck_rows = l_rows[k];
            const auto& ck_vals = l_vals[k];
            for (usize p = 0; p < ck_rows.size(); ++p) {
                const usize r = as<usize>(ck_rows[p]);
                const T fill_v = ck_vals[p] * ukj;
                if (nofill && in_orig[r] == u8(0) && r != j) {
                    if (milu_col) dropped -= fill_v;
                    continue;
                }
                if (in_w[r] == u8(0)) {
                    w[r] = zero_val<T>();
                    in_w[r] = u8(1);
                    active.push_back(as<i64>(r));
                }
                w[r] -= fill_v;
            }
        }

        // Threshold partial pivoting on active rows >= j (updates row labels of prior L columns too).
        if (pivot) {
            f64 diag_mag = mag_val(w[j]);
            f64 max_mag = diag_mag;
            usize piv_r = j;
            for (usize idx = 0; idx < active.size(); ++idx) {
                const usize r = as<usize>(active[idx]);
                if (r > j && in_w[r] != u8(0)) {
                    const f64 vm = mag_val(w[r]);
                    if (vm > max_mag) {
                        max_mag = vm;
                        piv_r = r;
                    }
                }
            }
            if (piv_r != j && diag_mag < opts.thresh * max_mag) {
                const T tmp_w = w[j];
                w[j] = w[piv_r];
                w[piv_r] = tmp_w;
                if (in_w[j] == u8(0)) {
                    in_w[j] = u8(1);
                    active.push_back(as<i64>(j));
                }
                const i64 orig_j = p_vec[j];
                const i64 orig_piv = p_vec[piv_r];
                p_vec[j] = orig_piv;
                p_vec[piv_r] = orig_j;
                inv_p[as<usize>(orig_piv)] = as<i64>(j);
                inv_p[as<usize>(orig_j)] = as<i64>(piv_r);
                for (usize k = 0; k < j; ++k) {
                    auto& rows_k = l_rows[k];
                    for (usize q = 0; q < rows_k.size(); ++q) {
                        if (rows_k[q] == as<i64>(j)) rows_k[q] = as<i64>(piv_r);
                        else if (rows_k[q] == as<i64>(piv_r)) rows_k[q] = as<i64>(j);
                    }
                }
            }
        }

        T diag = w[j];
        if (milu_col) diag += dropped;
        if (mag_val(diag) == 0.0) {
            if (!opts.udiag) return Error{ErrorCode::Singular};
            diag = T(opts.droptol > 0.0 ? opts.droptol : 1e-12);
        }
        u_diag[j] = diag;

        sort_i64_asc(active.data(), active.size());
        Array<i64> col_l_rows(salloc);
        Array<T>   col_l_vals(salloc);

        for (usize idx = 0; idx < active.size(); ++idx) {
            const usize r = as<usize>(active[idx]);
            if (in_w[r] == u8(0)) continue;
            if (r < j) {
                if (!nofill && mag_val(w[r]) < col_tol) {
                    if (milu_col) u_diag[j] += w[r];
                } else if (mag_val(w[r]) > 0.0) {
                    ur.push_back(as<i64>(r));
                    uc.push_back(as<i64>(j));
                    uv.push_back(w[r]);
                }
            } else if (r > j) {
                const T lv_elem = w[r] / diag;
                if (!nofill && mag_val(lv_elem) < col_tol) {
                    if (milu_col) u_diag[j] += w[r];
                } else if (mag_val(lv_elem) > 0.0) {
                    col_l_rows.push_back(as<i64>(r));
                    col_l_vals.push_back(lv_elem);
                }
            }
        }
        ur.push_back(as<i64>(j));
        uc.push_back(as<i64>(j));
        uv.push_back(u_diag[j]);

        l_rows.push_back(keel::move(col_l_rows));
        l_vals.push_back(keel::move(col_l_vals));

        for (usize idx = 0; idx < active.size(); ++idx) {
            const usize r = as<usize>(active[idx]);
            in_w[r] = u8(0);
            in_orig[r] = u8(0);
        }
    }

    for (usize j = 0; j < n; ++j) {
        lr.push_back(as<i64>(j));
        lc.push_back(as<i64>(j));
        lv.push_back(one_val<T>());
        for (usize k = 0; k < l_rows[j].size(); ++k) {
            lr.push_back(l_rows[j][k]);
            lc.push_back(as<i64>(j));
            lv.push_back(l_vals[j][k]);
        }
    }

    IluResult<T> res;
    auto l_mat = from_triplets<T>(
        n, n, ArrayRef<i64>(lr.data(), lr.size()),
        ArrayRef<i64>(lc.data(), lc.size()), ArrayRef<T>(lv.data(), lv.size()), true, alloc);
    if (!l_mat.is_ok()) return l_mat.error();
    auto u_mat = from_triplets<T>(
        n, n, ArrayRef<i64>(ur.data(), ur.size()),
        ArrayRef<i64>(uc.data(), uc.size()), ArrayRef<T>(uv.data(), uv.size()), true, alloc);
    if (!u_mat.is_ok()) return u_mat.error();

    res.L = keel::move(*l_mat);
    res.U = keel::move(*u_mat);
    res.p = keel::move(p_vec);
    return res;
}

} // namespace

template <typename T>
Result<IluResult<T>> ilu(
    const SparseMatrix<T>& A, const IluOptions& opts, Allocator* alloc) {
    if (A.rows != A.cols) return Error{ErrorCode::InvalidArgument};
    if (A.rows == 0) {
        IluResult<T> res;
        res.L = SparseMatrix<T>(0, 0, alloc);
        res.U = SparseMatrix<T>(0, 0, alloc);
        return res;
    }
    if (opts.type == IluType::Ilutp || opts.milu == MiluMode::Col)
        return ilu_col_tp(A, opts, alloc);
    return ilu_row_ikj(A, opts, alloc);
}

#define KEEL_SPARSE_INST_ILU(T) \
    template Result<IluResult<T>> ilu<T>(const SparseMatrix<T>&, const IluOptions&, Allocator*)

KEEL_SPARSE_INST_ILU(f64);
KEEL_SPARSE_INST_ILU(c64);
#undef KEEL_SPARSE_INST_ILU

} // namespace keel::sparse
