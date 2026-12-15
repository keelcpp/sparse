#include "sparse_factor_internal.h"

namespace keel::sparse {

using detail::conj_t;
using detail::is_zero_f;
using detail::real_part_t;
using detail::imag_part_t;
using detail::sort_col_pair;
using detail::SupernodalLlt;

namespace {

template <typename T>
inline void gemm_lower_panel_sub(
    const T* __restrict L_d, usize m_d, usize w_d, usize p_start,
    usize r_d, usize k_d, T* __restrict C_temp) noexcept {
    for (usize idx = 0; idx < r_d * k_d; ++idx) C_temp[idx] = T(0);

    usize q = 0;
    for (; q + 4 <= k_d; q += 4) {
        T* __restrict c0 = C_temp + (q + 0) * r_d;
        T* __restrict c1 = C_temp + (q + 1) * r_d;
        T* __restrict c2 = C_temp + (q + 2) * r_d;
        T* __restrict c3 = C_temp + (q + 3) * r_d;
        for (usize j = 0; j < w_d; ++j) {
            const T* __restrict col_j = L_d + j * m_d + p_start;
            const T b0 = conj_t(col_j[q + 0]);
            const T b1 = conj_t(col_j[q + 1]);
            const T b2 = conj_t(col_j[q + 2]);
            const T b3 = conj_t(col_j[q + 3]);
            for (usize r = q; r < q + 3 && r < r_d; ++r) {
                const T s = col_j[r];
                if (r >= q + 0) c0[r] += s * b0;
                if (r >= q + 1) c1[r] += s * b1;
                if (r >= q + 2) c2[r] += s * b2;
            }
            for (usize r = q + 3; r < r_d; ++r) {
                const T s = col_j[r];
                c0[r] += s * b0;
                c1[r] += s * b1;
                c2[r] += s * b2;
                c3[r] += s * b3;
            }
        }
    }
    for (; q < k_d; ++q) {
        T* __restrict cq = C_temp + q * r_d;
        for (usize j = 0; j < w_d; ++j) {
            const T* __restrict col_j = L_d + j * m_d + p_start;
            const T bq = conj_t(col_j[q]);
            for (usize r = q; r < r_d; ++r) {
                cq[r] += col_j[r] * bq;
            }
        }
    }
}

} // namespace

namespace detail {

template <typename T>
void factor_supernodal_llt(
    const SparseMatrix<T>& A, bool read_lower_directly,
    SupernodalLlt<T>& fac, Allocator*, Allocator* salloc) {
    const usize n = A.rows;
    fac.n = n;
    fac.n_sup = 0;
    fac.fail_pos = 0;
    if (n == 0) return;

    SparseMatrix<T> A_low_storage(n, n, salloc);
    const SparseMatrix<T>* src_low = &A;
    if (!read_lower_directly) {
        Array<usize> lcnt(n, usize(0), salloc);
        usize total_l = 0;
        for (usize j = 0; j < n; ++j) {
            const usize sa = as<usize>(A.col_ptr[j]);
            const usize ea = as<usize>(A.col_ptr[j + 1]);
            for (usize p = sa; p < ea; ++p) {
                const usize r = as<usize>(A.row_idx[p]);
                if (r <= j) { ++lcnt[r]; ++total_l; }
            }
        }
        A_low_storage.row_idx.resize(total_l);
        A_low_storage.values.resize(total_l);
        A_low_storage.col_ptr[0] = i64(0);
        for (usize j = 0; j < n; ++j) {
            A_low_storage.col_ptr[j + 1] = A_low_storage.col_ptr[j] + as<i64>(lcnt[j]);
        }
        Array<usize> wp(n, usize(0), salloc);
        for (usize j = 0; j < n; ++j) wp[j] = as<usize>(A_low_storage.col_ptr[j]);
        for (usize j = 0; j < n; ++j) {
            const usize sa = as<usize>(A.col_ptr[j]);
            const usize ea = as<usize>(A.col_ptr[j + 1]);
            for (usize p = sa; p < ea; ++p) {
                const usize r = as<usize>(A.row_idx[p]);
                if (r <= j) {
                    const usize pos = wp[r]++;
                    A_low_storage.row_idx[pos] = as<i64>(j);
                    A_low_storage.values[pos] = conj_t(A.values[p]);
                }
            }
        }
        src_low = &A_low_storage;
    }

    Array<i64> parent(n, i64(-1), salloc);
    {
        Array<i64> ancestor(n, i64(-1), salloc);
        for (usize k = 0; k < n; ++k) {
            const usize sa = as<usize>(A.col_ptr[k]);
            const usize ea = as<usize>(A.col_ptr[k + 1]);
            for (usize p = sa; p < ea; ++p) {
                usize i = as<usize>(A.row_idx[p]);
                if (i >= k) break;
                while (i < k && i != n) {
                    const usize next_a = (ancestor[i] >= 0) ? as<usize>(ancestor[i]) : n;
                    ancestor[i] = as<i64>(k);
                    if (next_a == n) parent[i] = as<i64>(k);
                    i = next_a;
                }
            }
        }
    }

    Array<usize> col_cnt(n, usize(1), salloc);
    Array<i64> mark(n, i64(-1), salloc);
    for (usize k = 0; k < n; ++k) {
        const i64 tag = as<i64>(k);
        mark[k] = tag;
        const usize sa = as<usize>(A.col_ptr[k]);
        const usize ea = as<usize>(A.col_ptr[k + 1]);
        for (usize p = sa; p < ea; ++p) {
            const usize i = as<usize>(A.row_idx[p]);
            if (i >= k) break;
            i64 cur = as<i64>(i);
            while (cur >= 0 && cur < tag && mark[as<usize>(cur)] != tag) {
                const usize cu = as<usize>(cur);
                mark[cu] = tag;
                ++col_cnt[cu];
                cur = parent[cu];
            }
        }
    }

    fac.sup_start.resize(n + 1);
    Array<usize> col_to_sup(n, usize(0), salloc);
    usize n_sup = 0;
    fac.sup_start[0] = 0;
    usize cur_s = 0;
    usize acc_zeros = 0;
    for (usize k = 1; k < n; ++k) {
        const bool tree_edge = (parent[k - 1] == as<i64>(k));
        const usize width = k - cur_s;
        const usize zero_diff = (col_cnt[k] + 1 >= col_cnt[k - 1])
            ? (col_cnt[k] + 1 - col_cnt[k - 1])
            : usize(999);
        const bool can_merge = tree_edge && width < usize(48) && zero_diff <= usize(8)
                               && (acc_zeros + zero_diff <= usize(32));
        if (can_merge) {
            acc_zeros += zero_diff;
        } else {
            ++n_sup;
            fac.sup_start[n_sup] = k;
            cur_s = k;
            acc_zeros = 0;
        }
        col_to_sup[k] = n_sup;
    }
    ++n_sup;
    fac.sup_start[n_sup] = n;
    fac.n_sup = n_sup;

    Array<usize> s_len(n_sup, usize(0), salloc);
    Array<i64> last_row(n_sup, i64(-1), salloc);
    for (usize s = 0; s < n_sup; ++s) {
        const usize w_s = fac.sup_start[s + 1] - fac.sup_start[s];
        s_len[s] = w_s;
        last_row[s] = as<i64>(fac.sup_start[s + 1] - 1);
    }
    for (usize i = 0; i < n; ++i) mark[i] = i64(-1);
    for (usize k = 0; k < n; ++k) {
        const i64 tag = as<i64>(k);
        mark[k] = tag;
        const usize sa = as<usize>(A.col_ptr[k]);
        const usize ea = as<usize>(A.col_ptr[k + 1]);
        for (usize p = sa; p < ea; ++p) {
            const usize i = as<usize>(A.row_idx[p]);
            if (i >= k) break;
            i64 cur = as<i64>(i);
            while (cur >= 0 && cur < tag && mark[as<usize>(cur)] != tag) {
                const usize cu = as<usize>(cur);
                mark[cu] = tag;
                const usize s = col_to_sup[cu];
                if (k >= fac.sup_start[s + 1] && last_row[s] != tag) {
                    last_row[s] = tag;
                    ++s_len[s];
                }
                cur = parent[cu];
            }
        }
    }

    fac.s_rptr.resize(n_sup + 1);
    fac.val_off.resize(n_sup);
    fac.s_rptr[0] = 0;
    usize total_vals = 0;
    for (usize s = 0; s < n_sup; ++s) {
        fac.s_rptr[s + 1] = fac.s_rptr[s] + s_len[s];
        fac.val_off[s] = total_vals;
        const usize w_s = fac.sup_start[s + 1] - fac.sup_start[s];
        total_vals += s_len[s] * w_s;
    }

    fac.s_rows.resize(fac.s_rptr[n_sup]);
    Array<usize> s_wp(n_sup, usize(0), salloc);
    for (usize s = 0; s < n_sup; ++s) {
        const usize c0 = fac.sup_start[s];
        const usize c1 = fac.sup_start[s + 1];
        const usize rp = fac.s_rptr[s];
        for (usize j = c0; j < c1; ++j) fac.s_rows[rp + (j - c0)] = j;
        s_wp[s] = rp + (c1 - c0);
        last_row[s] = as<i64>(c1 - 1);
    }
    for (usize i = 0; i < n; ++i) mark[i] = i64(-1);
    for (usize k = 0; k < n; ++k) {
        const i64 tag = as<i64>(k);
        mark[k] = tag;
        const usize sa = as<usize>(A.col_ptr[k]);
        const usize ea = as<usize>(A.col_ptr[k + 1]);
        for (usize p = sa; p < ea; ++p) {
            const usize i = as<usize>(A.row_idx[p]);
            if (i >= k) break;
            i64 cur = as<i64>(i);
            while (cur >= 0 && cur < tag && mark[as<usize>(cur)] != tag) {
                const usize cu = as<usize>(cur);
                mark[cu] = tag;
                const usize s = col_to_sup[cu];
                if (k >= fac.sup_start[s + 1] && last_row[s] != tag) {
                    last_row[s] = tag;
                    fac.s_rows[s_wp[s]++] = k;
                }
                cur = parent[cu];
            }
        }
    }

    fac.l_val.resize(total_vals);
    for (usize i = 0; i < total_vals; ++i) fac.l_val[i] = T(0);

    Array<i64> head_desc(n_sup, i64(-1), salloc);
    Array<i64> next_desc(n_sup, i64(-1), salloc);
    Array<usize> cur_off(n_sup, usize(0), salloc);
    Array<i64> row_map(n, i64(-1), salloc);
    Array<T> upd_buf(salloc);
    Array<usize> local_r(salloc);

    for (usize s = 0; s < n_sup; ++s) {
        const usize c0 = fac.sup_start[s];
        const usize c1 = fac.sup_start[s + 1];
        const usize w_s = c1 - c0;
        const usize rp_s = fac.s_rptr[s];
        const usize m_s = fac.s_rptr[s + 1] - rp_s;
        T* __restrict Ls = fac.l_val.data() + fac.val_off[s];

        for (usize li = 0; li < m_s; ++li) {
            row_map[fac.s_rows[rp_s + li]] = as<i64>(li);
        }

        for (usize lj = 0; lj < w_s; ++lj) {
            const usize j = c0 + lj;
            const usize sa = as<usize>(src_low->col_ptr[j]);
            const usize ea = as<usize>(src_low->col_ptr[j + 1]);
            T* __restrict dst_col = Ls + lj * m_s;
            for (usize p = sa; p < ea; ++p) {
                const usize r = as<usize>(src_low->row_idx[p]);
                if (r >= j) {
                    const i64 lr = row_map[r];
                    if (lr >= 0) dst_col[as<usize>(lr)] = src_low->values[p];
                }
            }
        }

        i64 d_i = head_desc[s];
        head_desc[s] = i64(-1);
        while (d_i >= 0) {
            const usize d = as<usize>(d_i);
            d_i = next_desc[d];

            const usize p_start = cur_off[d];
            const usize rp_d = fac.s_rptr[d];
            const usize m_d = fac.s_rptr[d + 1] - rp_d;
            const usize w_d = fac.sup_start[d + 1] - fac.sup_start[d];

            usize p_end = p_start;
            while (p_end < m_d && fac.s_rows[rp_d + p_end] < c1) ++p_end;
            const usize k_d = p_end - p_start;
            const usize r_d = m_d - p_start;

            upd_buf.resize(r_d * k_d);
            const T* __restrict Ld = fac.l_val.data() + fac.val_off[d];
            gemm_lower_panel_sub<T>(Ld, m_d, w_d, p_start, r_d, k_d, upd_buf.data());

            local_r.resize(r_d);
            for (usize ri = 0; ri < r_d; ++ri) {
                local_r[ri] = as<usize>(row_map[fac.s_rows[rp_d + p_start + ri]]);
            }
            const bool contig_rows = (local_r[r_d - 1] - local_r[0] + 1 == r_d);
            const usize base_r = local_r[0];

            for (usize q = 0; q < k_d; ++q) {
                const usize lc = local_r[q];
                const T* __restrict c_src = upd_buf.data() + q * r_d;
                T* __restrict s_col = Ls + lc * m_s;
                if (contig_rows) {
                    T* __restrict s_dst = s_col + base_r;
                    for (usize ri = q; ri < r_d; ++ri) {
                        s_dst[ri] -= c_src[ri];
                    }
                } else {
                    for (usize ri = q; ri < r_d; ++ri) {
                        s_col[local_r[ri]] -= c_src[ri];
                    }
                }
            }

            cur_off[d] = p_end;
            if (p_end < m_d) {
                const usize next_s = col_to_sup[fac.s_rows[rp_d + p_end]];
                next_desc[d] = head_desc[next_s];
                head_desc[next_s] = as<i64>(d);
            }
        }

        for (usize lj = 0; lj < w_s; ++lj) {
            T* __restrict col_j = Ls + lj * m_s;
            const T d_val = col_j[lj];
            const f64 d_re = real_part_t(d_val);
            const f64 d_im = imag_part_t(d_val);
            if (!(d_re > 0.0) || !keel::is_finite(d_re) ||
                keel::abs(d_im) > 1e-10 * (keel::abs(d_re) + 1.0)) {
                for (usize li = 0; li < m_s; ++li) row_map[fac.s_rows[rp_s + li]] = i64(-1);
                fac.fail_pos = c0 + lj + 1;
                return;
            }
            const f64 l_jj = keel::sqrt(d_re);
            const f64 inv_d = 1.0 / l_jj;
            col_j[lj] = T(l_jj);
            for (usize r = lj + 1; r < m_s; ++r) {
                col_j[r] *= inv_d;
            }
            for (usize c = lj + 1; c < w_s; ++c) {
                const T scale = conj_t(col_j[c]);
                if (!is_zero_f(scale)) {
                    T* __restrict col_c = Ls + c * m_s;
                    for (usize r = c; r < m_s; ++r) {
                        col_c[r] -= col_j[r] * scale;
                    }
                }
            }
        }

        for (usize li = 0; li < m_s; ++li) {
            row_map[fac.s_rows[rp_s + li]] = i64(-1);
        }

        cur_off[s] = w_s;
        if (w_s < m_s) {
            const usize next_s = col_to_sup[fac.s_rows[rp_s + w_s]];
            next_desc[s] = head_desc[next_s];
            head_desc[next_s] = as<i64>(s);
        }
    }
}

template <typename T>
void solve_supernodal_llt(
    const SupernodalLlt<T>& fac, T* X, usize rhs_cols, usize ldx) noexcept {
    const usize n_sup = fac.n_sup;
    for (usize rc = 0; rc < rhs_cols; ++rc) {
        T* __restrict x = X + rc * ldx;
        for (usize s = 0; s < n_sup; ++s) {
            const usize c0 = fac.sup_start[s];
            const usize w_s = fac.sup_start[s + 1] - c0;
            const usize rp = fac.s_rptr[s];
            const usize m_s = fac.s_rptr[s + 1] - rp;
            const T* __restrict Ls = fac.l_val.data() + fac.val_off[s];
            const usize* __restrict sr = fac.s_rows.data() + rp;

            for (usize lj = 0; lj < w_s; ++lj) {
                const T* __restrict col_j = Ls + lj * m_s;
                const T xj = (x[c0 + lj] /= col_j[lj]);
                if (is_zero_f(xj)) continue;
                for (usize r = lj + 1; r < w_s; ++r) {
                    x[c0 + r] -= col_j[r] * xj;
                }
                for (usize r = w_s; r < m_s; ++r) {
                    x[sr[r]] -= col_j[r] * xj;
                }
            }
        }
        for (usize s = n_sup; s-- > 0;) {
            const usize c0 = fac.sup_start[s];
            const usize w_s = fac.sup_start[s + 1] - c0;
            const usize rp = fac.s_rptr[s];
            const usize m_s = fac.s_rptr[s + 1] - rp;
            const T* __restrict Ls = fac.l_val.data() + fac.val_off[s];
            const usize* __restrict sr = fac.s_rows.data() + rp;

            for (usize lj = w_s; lj-- > 0;) {
                const T* __restrict col_j = Ls + lj * m_s;
                T sum = x[c0 + lj];
                for (usize r = lj + 1; r < w_s; ++r) {
                    sum -= conj_t(col_j[r]) * x[c0 + r];
                }
                for (usize r = w_s; r < m_s; ++r) {
                    sum -= conj_t(col_j[r]) * x[sr[r]];
                }
                x[c0 + lj] = sum / col_j[lj];
            }
        }
    }
}

template void factor_supernodal_llt<f64>(
    const SparseMatrix<f64>&, bool, SupernodalLlt<f64>&, Allocator*, Allocator*);
template void factor_supernodal_llt<c64>(
    const SparseMatrix<c64>&, bool, SupernodalLlt<c64>&, Allocator*, Allocator*);
template void solve_supernodal_llt<f64>(
    const SupernodalLlt<f64>&, f64*, usize, usize) noexcept;
template void solve_supernodal_llt<c64>(
    const SupernodalLlt<c64>&, c64*, usize, usize) noexcept;

} // namespace detail

template <typename T>
Result<CholResult<T>> chol(const SparseMatrix<T>& A, bool lower, Allocator* alloc) {
    if (A.rows != A.cols) return ErrorCode::InvalidArgument;
    const usize n = A.rows;
    CholResult<T> out;
    out.R = SparseMatrix<T>(n, n, alloc);
    if (n == 0) return out;

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* salloc = scratch.allocator();

    SupernodalLlt<T> fac(salloc);
    detail::factor_supernodal_llt<T>(A, false, fac, alloc, salloc);
    if (fac.fail_pos != 0) {
        out.fail_pos = fac.fail_pos;
        out.R = SparseMatrix<T>(n, n, alloc);
        return out;
    }

    if (lower) {
        SparseMatrix<T> L(n, n, alloc);
        Array<usize> cnt(n, usize(0), salloc);
        usize nnz_l = 0;
        for (usize s = 0; s < fac.n_sup; ++s) {
            const usize c0 = fac.sup_start[s];
            const usize w_s = fac.sup_start[s + 1] - c0;
            const usize rp = fac.s_rptr[s];
            const usize m_s = fac.s_rptr[s + 1] - rp;
            const T* __restrict Ls = fac.l_val.data() + fac.val_off[s];
            for (usize lj = 0; lj < w_s; ++lj) {
                const T* __restrict col_j = Ls + lj * m_s;
                usize c_nnz = 0;
                for (usize r = lj; r < m_s; ++r) {
                    if (!is_zero_f(col_j[r])) ++c_nnz;
                }
                cnt[c0 + lj] = c_nnz;
                nnz_l += c_nnz;
            }
        }
        L.row_idx.resize(nnz_l);
        L.values.resize(nnz_l);
        L.col_ptr[0] = i64(0);
        for (usize j = 0; j < n; ++j) L.col_ptr[j + 1] = L.col_ptr[j] + as<i64>(cnt[j]);

        usize wp = 0;
        for (usize s = 0; s < fac.n_sup; ++s) {
            const usize c0 = fac.sup_start[s];
            const usize w_s = fac.sup_start[s + 1] - c0;
            const usize rp = fac.s_rptr[s];
            const usize m_s = fac.s_rptr[s + 1] - rp;
            const T* __restrict Ls = fac.l_val.data() + fac.val_off[s];
            const usize* __restrict sr = fac.s_rows.data() + rp;
            for (usize lj = 0; lj < w_s; ++lj) {
                const T* __restrict col_j = Ls + lj * m_s;
                for (usize r = lj; r < m_s; ++r) {
                    if (!is_zero_f(col_j[r])) {
                        L.row_idx[wp] = as<i64>(sr[r]);
                        L.values[wp] = col_j[r];
                        ++wp;
                    }
                }
            }
        }
        out.fail_pos = 0;
        out.R = keel::move(L);
        return out;
    }

    SparseMatrix<T> R(n, n, alloc);
    Array<usize> rcnt(n, usize(0), salloc);
    usize nnz_r = 0;
    for (usize s = 0; s < fac.n_sup; ++s) {
        const usize w_s = fac.sup_start[s + 1] - fac.sup_start[s];
        const usize rp = fac.s_rptr[s];
        const usize m_s = fac.s_rptr[s + 1] - rp;
        const T* __restrict Ls = fac.l_val.data() + fac.val_off[s];
        const usize* __restrict sr = fac.s_rows.data() + rp;
        for (usize lj = 0; lj < w_s; ++lj) {
            const T* __restrict col_j = Ls + lj * m_s;
            for (usize r = lj; r < m_s; ++r) {
                if (!is_zero_f(col_j[r])) {
                    ++rcnt[sr[r]];
                    ++nnz_r;
                }
            }
        }
    }
    R.row_idx.resize(nnz_r);
    R.values.resize(nnz_r);
    R.col_ptr[0] = i64(0);
    for (usize j = 0; j < n; ++j) R.col_ptr[j + 1] = R.col_ptr[j] + as<i64>(rcnt[j]);
    Array<usize> wp(n, usize(0), salloc);
    for (usize j = 0; j < n; ++j) wp[j] = as<usize>(R.col_ptr[j]);
    for (usize s = 0; s < fac.n_sup; ++s) {
        const usize c0 = fac.sup_start[s];
        const usize w_s = fac.sup_start[s + 1] - c0;
        const usize rp = fac.s_rptr[s];
        const usize m_s = fac.s_rptr[s + 1] - rp;
        const T* __restrict Ls = fac.l_val.data() + fac.val_off[s];
        const usize* __restrict sr = fac.s_rows.data() + rp;
        for (usize lj = 0; lj < w_s; ++lj) {
            const T* __restrict col_j = Ls + lj * m_s;
            const i64 r_out = as<i64>(c0 + lj);
            for (usize r = lj; r < m_s; ++r) {
                if (!is_zero_f(col_j[r])) {
                    const usize pos = wp[sr[r]]++;
                    R.row_idx[pos] = r_out;
                    R.values[pos] = conj_t(col_j[r]);
                }
            }
        }
    }
    out.fail_pos = 0;
    out.R = keel::move(R);
    return out;
}

template <typename T>
Result<SparseMatrix<T>> ichol(
    const SparseMatrix<T>& A, const IcholOptions& opts, Allocator* alloc) {
    if (A.rows != A.cols) return ErrorCode::InvalidArgument;
    if (opts.droptol < 0.0 || keel::is_nan(opts.droptol) || keel::is_nan(opts.diagcomp)) {
        return ErrorCode::InvalidArgument;
    }
    const usize n = A.rows;
    if (n == 0) return SparseMatrix<T>(0, 0, alloc);

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* salloc = scratch.allocator();

    SparseMatrix<T> trA = tril(A, i64(0), salloc);
    const bool ict = (opts.type == IcholType::Ict);

    Array<T> w(n, T(0), salloc);
    Array<T> comp_diag(n, T(0), salloc);
    Array<u8> in_w(n, u8(0), salloc);
    Array<u8> in_orig(n, u8(0), salloc);
    Array<usize> active(salloc);
    active.reserve(n);

    Array<Array<i64>> l_rows(salloc);
    Array<Array<T>> l_vals(salloc);
    l_rows.reserve(n);
    l_vals.reserve(n);

    Array<Array<usize>> row_cols(salloc);
    row_cols.reserve(n);
    for (usize i = 0; i < n; ++i) row_cols.push_back(Array<usize>(salloc));
    Array<usize> next_pos(n, usize(0), salloc);

    Array<i64> r_tri(salloc);
    Array<i64> c_tri(salloc);
    Array<T> v_tri(salloc);
    r_tri.reserve(trA.values.size() * 2 + n);
    c_tri.reserve(trA.values.size() * 2 + n);
    v_tri.reserve(trA.values.size() * 2 + n);

    for (usize j = 0; j < n; ++j) {
        active.resize(0);
        f64 col_norm = 0.0;
        const usize sa = as<usize>(trA.col_ptr[j]);
        const usize ea = as<usize>(trA.col_ptr[j + 1]);
        for (usize p = sa; p < ea; ++p) {
            const usize r = as<usize>(trA.row_idx[p]);
            w[r] = trA.values[p];
            in_w[r] = u8(1);
            in_orig[r] = u8(1);
            active.push_back(r);
            col_norm += keel::abs(trA.values[p]);
        }
        if (in_w[j] == u8(0)) {
            w[j] = T(0);
            in_w[j] = u8(1);
            active.push_back(j);
        }
        w[j] += T(opts.diagcomp);
        w[j] += comp_diag[j];

        const Array<usize>& rlist = row_cols[j];
        for (usize rk = 0; rk < rlist.size(); ++rk) {
            const usize k = rlist[rk];
            const usize lkp = next_pos[k];
            const T ljk_conj = conj_t(l_vals[k][lkp]);
            const Array<i64>& ck_rows = l_rows[k];
            const Array<T>& ck_vals = l_vals[k];
            for (usize p = lkp; p < ck_rows.size(); ++p) {
                const usize i = as<usize>(ck_rows[p]);
                if (in_w[i] == u8(0)) {
                    w[i] = T(0);
                    in_w[i] = u8(1);
                    active.push_back(i);
                }
                w[i] -= ck_vals[p] * ljk_conj;
            }
            next_pos[k] = lkp + 1;
        }

        const f64 drop_bound = opts.droptol * col_norm;
        for (usize idx = 0; idx < active.size(); ++idx) {
            const usize i = active[idx];
            if (i <= j) continue;
            const bool keep = ict ? (keel::abs(w[i]) >= drop_bound) : (in_orig[i] != u8(0));
            if (!keep) {
                if (opts.michol) {
                    w[j] += w[i];
                    comp_diag[i] += conj_t(w[i]);
                }
                in_w[i] = u8(0);
            }
        }

        const f64 diag_re = real_part_t(w[j]);
        if (!(diag_re > 0.0)) {
            return ErrorCode::InvalidData;
        }
        const f64 diag_sqrt = keel::sqrt(diag_re);

        Array<i64> col_rows(salloc);
        Array<T> col_vals(salloc);
        for (usize idx = 0; idx < active.size(); ++idx) {
            const usize i = active[idx];
            if (in_w[i] == u8(0)) continue;
            if (i == j) {
                col_rows.push_back(as<i64>(j));
                col_vals.push_back(T(diag_sqrt));
            } else if (i > j) {
                col_rows.push_back(as<i64>(i));
                col_vals.push_back(w[i] / diag_sqrt);
            }
        }
        sort_col_pair(col_rows.data(), col_vals.data(), col_rows.size());

        for (usize p = 0; p < col_rows.size(); ++p) {
            const usize r = as<usize>(col_rows[p]);
            r_tri.push_back(col_rows[p]);
            c_tri.push_back(as<i64>(j));
            v_tri.push_back(col_vals[p]);
            if (r > j) row_cols[r].push_back(j);
        }
        next_pos[j] = (col_rows.size() > 1) ? usize(1) : col_rows.size();
        l_rows.push_back(keel::move(col_rows));
        l_vals.push_back(keel::move(col_vals));

        for (usize idx = 0; idx < active.size(); ++idx) {
            in_w[active[idx]] = u8(0);
            in_orig[active[idx]] = u8(0);
        }
    }

    auto L_res = from_triplets<T>(
        n, n, ArrayRef<i64>(r_tri.data(), r_tri.size()),
        ArrayRef<i64>(c_tri.data(), c_tri.size()),
        ArrayRef<T>(v_tri.data(), v_tri.size()), true, opts.upper ? salloc : alloc);
    if (!L_res.is_ok()) return L_res.error();
    if (opts.upper) return transpose(*L_res, true, alloc);
    return keel::move(*L_res);
}

template Result<CholResult<f64>> chol<f64>(const SparseMatrix<f64>&, bool, Allocator*);
template Result<CholResult<c64>> chol<c64>(const SparseMatrix<c64>&, bool, Allocator*);
template Result<SparseMatrix<f64>> ichol<f64>(const SparseMatrix<f64>&, const IcholOptions&, Allocator*);
template Result<SparseMatrix<c64>> ichol<c64>(const SparseMatrix<c64>&, const IcholOptions&, Allocator*);

} // namespace keel::sparse
