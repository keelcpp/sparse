#include "sparse_factor_internal.h"

namespace keel::sparse {

using detail::conj_t;
using detail::elem_abs_t;
using detail::is_zero_f;
using detail::sort_col_pair;

template <typename T>
bool is_hermitian_or_symmetric(const SparseMatrix<T>& A, bool hermitian) noexcept {
    if (A.rows != A.cols) return false;
    const usize n = A.rows;
    if (n == 0) return true;

    ArenaTemp scratch = get_scratch(A.allocator());
    Allocator* salloc = scratch.allocator();

    bool sorted = true;
    for (usize j = 0; j < n && sorted; ++j) {
        const usize sa = as<usize>(A.col_ptr[j]);
        const usize ea = as<usize>(A.col_ptr[j + 1]);
        i64 prev = i64(-1);
        for (usize p = sa; p < ea; ++p) {
            const i64 r = A.row_idx[p];
            if (r <= prev) {
                sorted = false;
                break;
            }
            prev = r;
        }
    }

    if (sorted) {
        Array<usize> ptr(n, usize(0), salloc);
        for (usize j = 0; j < n; ++j) {
            ptr[j] = as<usize>(A.col_ptr[j]);
        }
        for (usize j = 0; j < n; ++j) {
            const i64 jc = as<i64>(j);
            const usize ea = as<usize>(A.col_ptr[j + 1]);
            if (ptr[j] < ea && A.row_idx[ptr[j]] < jc) return false;
            if (ptr[j] < ea && A.row_idx[ptr[j]] == jc) {
                if (hermitian && !(A.values[ptr[j]] == conj_t(A.values[ptr[j]]))) return false;
                ++ptr[j];
            }
            for (usize p = ptr[j]; p < ea; ++p) {
                const usize r = as<usize>(A.row_idx[p]);
                const usize q = ptr[r];
                if (q >= as<usize>(A.col_ptr[r + 1]) || A.row_idx[q] != jc) return false;
                const T expected = hermitian ? conj_t(A.values[p]) : A.values[p];
                if (!(A.values[q] == expected)) return false;
                ptr[r] = q + 1;
            }
            ptr[j] = ea;
        }
        return true;
    }

    SparseMatrix<T> AT = transpose(A, hermitian, salloc);
    if (A.values.size() != AT.values.size()) return false;
    for (usize j = 0; j <= n; ++j) {
        if (A.col_ptr[j] != AT.col_ptr[j]) return false;
    }
    for (usize p = 0; p < A.values.size(); ++p) {
        if (A.row_idx[p] != AT.row_idx[p]) return false;
        if (!(A.values[p] == AT.values[p])) return false;
    }
    return true;
}

template <typename T>
bool is_skew_hermitian_or_symmetric(const SparseMatrix<T>& A, bool hermitian) noexcept {
    if (A.rows != A.cols) return false;
    if constexpr (IsSame<T, u8>) {
        keel::unused(hermitian);
        for (usize p = 0; p < A.values.size(); ++p) {
            if (A.values[p] != u8(0)) return false;
        }
        return true;
    } else {
        ArenaTemp scratch = get_scratch(A.allocator());
        SparseMatrix<T> AT = transpose(A, hermitian, scratch.allocator());
        if (A.values.size() != AT.values.size()) return false;
        for (usize j = 0; j <= A.cols; ++j) {
            if (A.col_ptr[j] != AT.col_ptr[j]) return false;
        }
        for (usize p = 0; p < A.values.size(); ++p) {
            if (A.row_idx[p] != AT.row_idx[p]) return false;
            if (!(A.values[p] == -AT.values[p])) return false;
        }
        return true;
    }
}

template <typename T>
bool is_tril(const SparseMatrix<T>& A) noexcept {
    for (usize j = 0; j < A.cols; ++j) {
        const i64 jc = as<i64>(j);
        const usize sa = as<usize>(A.col_ptr[j]);
        const usize ea = as<usize>(A.col_ptr[j + 1]);
        for (usize p = sa; p < ea; ++p) {
            if (A.row_idx[p] < jc && !is_zero_f(A.values[p])) return false;
        }
    }
    return true;
}

template <typename T>
bool is_triu(const SparseMatrix<T>& A) noexcept {
    for (usize j = 0; j < A.cols; ++j) {
        const i64 jc = as<i64>(j);
        const usize sa = as<usize>(A.col_ptr[j]);
        const usize ea = as<usize>(A.col_ptr[j + 1]);
        for (usize p = sa; p < ea; ++p) {
            if (A.row_idx[p] > jc && !is_zero_f(A.values[p])) return false;
        }
    }
    return true;
}

template <typename T>
f64 norm(const SparseMatrix<T>& A, NormKind kind, f64 p, Allocator* alloc) {
    if (A.rows == 0 || A.cols == 0) return 0.0;

    if (kind == NormKind::Frobenius) {
        f64 ss = 0.0;
        for (usize idx = 0; idx < A.values.size(); ++idx) {
            const f64 av = elem_abs_t(A.values[idx]);
            ss += av * av;
        }
        return keel::sqrt(ss);
    }

    const bool is_vec = (A.rows == 1 || A.cols == 1);
    const bool is_pos_inf = (kind == NormKind::Inf) ||
                            (kind == NormKind::VectorP && keel::is_inf(p) && p > 0.0);
    const bool is_one = (kind == NormKind::One) || (kind == NormKind::VectorP && p == 1.0);

    if (is_vec) {
        if (is_pos_inf) {
            f64 acc = 0.0;
            for (usize idx = 0; idx < A.values.size(); ++idx) {
                const f64 av = elem_abs_t(A.values[idx]);
                if (av > acc || keel::is_nan(av)) acc = av;
            }
            return acc;
        }
        if (is_one) {
            f64 acc = 0.0;
            for (usize idx = 0; idx < A.values.size(); ++idx) {
                acc += elem_abs_t(A.values[idx]);
            }
            return acc;
        }
        if (kind == NormKind::VectorP && p == 2.0) {
            return norm(A, NormKind::Frobenius, 2.0, alloc);
        }
        f64 acc = 0.0;
        for (usize idx = 0; idx < A.values.size(); ++idx) {
            acc += keel::pow(elem_abs_t(A.values[idx]), p);
        }
        return keel::pow(acc, 1.0 / p);
    }

    if (is_one) {
        f64 mx = 0.0;
        for (usize j = 0; j < A.cols; ++j) {
            f64 col_sum = 0.0;
            const usize sa = as<usize>(A.col_ptr[j]);
            const usize ea = as<usize>(A.col_ptr[j + 1]);
            for (usize idx = sa; idx < ea; ++idx) {
                col_sum += elem_abs_t(A.values[idx]);
            }
            if (col_sum > mx || keel::is_nan(col_sum)) mx = col_sum;
        }
        return mx;
    }

    if (is_pos_inf) {
        ArenaTemp scratch = get_scratch(alloc);
        Array<f64> row_sum(A.rows, 0.0, scratch.allocator());
        for (usize j = 0; j < A.cols; ++j) {
            const usize sa = as<usize>(A.col_ptr[j]);
            const usize ea = as<usize>(A.col_ptr[j + 1]);
            for (usize idx = sa; idx < ea; ++idx) {
                row_sum[as<usize>(A.row_idx[idx])] += elem_abs_t(A.values[idx]);
            }
        }
        f64 mx = 0.0;
        for (usize i = 0; i < A.rows; ++i) {
            if (row_sum[i] > mx || keel::is_nan(row_sum[i])) mx = row_sum[i];
        }
        return mx;
    }

    return kNaN;
}

template <typename T>
SparseMatrix<T> permute_sym(
    const SparseMatrix<T>& A, ArrayRef<i64> perm, Allocator* alloc) {
    const usize n = A.rows;
    if (A.rows != A.cols || perm.size() != n) {
        return SparseMatrix<T>(A.rows, A.cols, alloc);
    }
    if (n == 0) return SparseMatrix<T>(0, 0, alloc);

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* salloc = scratch.allocator();

    Array<i64> inv_perm(n, i64(-1), salloc);
    for (usize i = 0; i < n; ++i) {
        if (perm[i] >= i64(0) && as<usize>(perm[i]) < n) {
            inv_perm[as<usize>(perm[i])] = as<i64>(i);
        }
    }

    Array<usize> col_cnt(n, usize(0), salloc);
    usize total = 0;
    for (usize j = 0; j < n; ++j) {
        const i64 pj = inv_perm[j];
        if (pj < i64(0)) continue;
        const usize sa = as<usize>(A.col_ptr[j]);
        const usize ea = as<usize>(A.col_ptr[j + 1]);
        usize cnt = 0;
        for (usize p = sa; p < ea; ++p) {
            if (inv_perm[as<usize>(A.row_idx[p])] >= i64(0)) ++cnt;
        }
        col_cnt[as<usize>(pj)] = cnt;
        total += cnt;
    }

    SparseMatrix<T> out(n, n, alloc);
    out.row_idx.resize(total);
    out.values.resize(total);
    out.col_ptr[0] = i64(0);
    for (usize j = 0; j < n; ++j) {
        out.col_ptr[j + 1] = out.col_ptr[j] + as<i64>(col_cnt[j]);
    }

    Array<usize> cur(n, usize(0), salloc);
    for (usize j = 0; j < n; ++j) cur[j] = as<usize>(out.col_ptr[j]);

    for (usize j = 0; j < n; ++j) {
        const i64 pj = inv_perm[j];
        if (pj < i64(0)) continue;
        const usize dst_c = as<usize>(pj);
        usize wp = cur[dst_c];
        const usize sa = as<usize>(A.col_ptr[j]);
        const usize ea = as<usize>(A.col_ptr[j + 1]);
        for (usize p = sa; p < ea; ++p) {
            const i64 pr = inv_perm[as<usize>(A.row_idx[p])];
            if (pr >= i64(0)) {
                out.row_idx[wp] = pr;
                out.values[wp] = A.values[p];
                ++wp;
            }
        }
        cur[dst_c] = wp;
    }

    for (usize j = 0; j < n; ++j) {
        const usize s = as<usize>(out.col_ptr[j]);
        const usize e = as<usize>(out.col_ptr[j + 1]);
        if (e > s + 1) {
            sort_col_pair(out.row_idx.data() + s, out.values.data() + s, e - s);
        }
    }
    return out;
}

template <typename T>
SparseMatrix<T> row_equilibrate(
    const SparseMatrix<T>& A, SparseMatrix<f64>& D_out, Allocator* alloc) {
    const usize m = A.rows;
    const usize n = A.cols;

    ArenaTemp scratch = get_scratch(alloc);
    Array<f64> row_scale(m, 0.0, scratch.allocator());
    for (usize j = 0; j < n; ++j) {
        const usize sa = as<usize>(A.col_ptr[j]);
        const usize ea = as<usize>(A.col_ptr[j + 1]);
        for (usize p = sa; p < ea; ++p) {
            const usize r = as<usize>(A.row_idx[p]);
            const f64 av = keel::abs(A.values[p]);
            if (av > row_scale[r] || keel::is_nan(av)) {
                row_scale[r] = av;
            }
        }
    }
    for (usize i = 0; i < m; ++i) {
        if (row_scale[i] == 0.0) row_scale[i] = 1.0;
    }

    D_out = SparseMatrix<f64>(m, m, alloc);
    D_out.row_idx.resize(m);
    D_out.values.resize(m);
    for (usize i = 0; i < m; ++i) {
        D_out.col_ptr[i] = as<i64>(i);
        D_out.row_idx[i] = as<i64>(i);
        D_out.values[i] = row_scale[i];
    }
    D_out.col_ptr[m] = as<i64>(m);

    SparseMatrix<T> out(m, n, alloc);
    out.row_idx.reserve(A.values.size());
    out.values.reserve(A.values.size());
    out.col_ptr[0] = i64(0);
    for (usize j = 0; j < n; ++j) {
        const usize sa = as<usize>(A.col_ptr[j]);
        const usize ea = as<usize>(A.col_ptr[j + 1]);
        for (usize p = sa; p < ea; ++p) {
            const i64 r = A.row_idx[p];
            const T scaled = A.values[p] / row_scale[as<usize>(r)];
            if (!is_zero_f(scaled)) {
                out.row_idx.push_back(r);
                out.values.push_back(scaled);
            }
        }
        out.col_ptr[j + 1] = as<i64>(out.values.size());
    }
    return out;
}

template <typename T>
SparseMatrix<T> slice_leading(
    const SparseMatrix<T>& A, usize max_rows, usize max_cols, Allocator* alloc) {
    const usize nr = keel::min(A.rows, max_rows);
    const usize nc = keel::min(A.cols, max_cols);
    SparseMatrix<T> out(nr, nc, alloc);
    out.col_ptr[0] = i64(0);
    for (usize j = 0; j < nc; ++j) {
        const usize sa = as<usize>(A.col_ptr[j]);
        const usize ea = as<usize>(A.col_ptr[j + 1]);
        for (usize p = sa; p < ea; ++p) {
            const i64 r = A.row_idx[p];
            if (as<usize>(r) < nr && !is_zero_f(A.values[p])) {
                out.row_idx.push_back(r);
                out.values.push_back(A.values[p]);
            }
        }
        out.col_ptr[j + 1] = as<i64>(out.values.size());
    }
    return out;
}

template <typename T>
SparseMatrix<T> perm_matrix(
    usize n, ArrayRef<i64> perm, bool rows_are_perm, Allocator* alloc) {
    if (n == 0 || perm.size() != n) {
        return SparseMatrix<T>(n, n, alloc);
    }
    for (usize k = 0; k < n; ++k) {
        if (perm[k] < i64(0) || as<usize>(perm[k]) >= n) {
            return SparseMatrix<T>(n, n, alloc);
        }
    }

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* salloc = scratch.allocator();
    Array<i64> r(n, i64(0), salloc);
    Array<i64> c(n, i64(0), salloc);
    Array<T> v(n, T(1), salloc);
    for (usize k = 0; k < n; ++k) {
        if (rows_are_perm) {
            r[k] = as<i64>(k);
            c[k] = perm[k];
        } else {
            r[k] = perm[k];
            c[k] = as<i64>(k);
        }
    }
    auto res = from_triplets<T>(
        n, n, ArrayRef<i64>(r.data(), n), ArrayRef<i64>(c.data(), n),
        ArrayRef<T>(v.data(), n), true, alloc);
    return res.is_ok() ? keel::move(*res) : SparseMatrix<T>(n, n, alloc);
}

template <typename T>
void sym_min_degree_order(const SparseMatrix<T>& A, Array<i64>& perm_out, Allocator* alloc) {
    const usize n = A.rows;
    perm_out.resize(n);
    if (n <= 2 || A.rows != A.cols) {
        for (usize i = 0; i < n; ++i) perm_out[i] = as<i64>(i);
        return;
    }

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* salloc = scratch.allocator();

    // Build symmetrized off-diagonal graph A + A^T in two counting passes (no triplets/inner Arrays).
    Array<i64> raw_deg(n, i64(0), salloc);
    for (usize j = 0; j < n; ++j) {
        const usize sa = as<usize>(A.col_ptr[j]);
        const usize ea = as<usize>(A.col_ptr[j + 1]);
        for (usize p = sa; p < ea; ++p) {
            const usize r = as<usize>(A.row_idx[p]);
            if (r != j && r < n) {
                ++raw_deg[j];
                ++raw_deg[r];
            }
        }
    }
    Array<usize> raw_off(n + 1, usize(0), salloc);
    for (usize j = 0; j < n; ++j) raw_off[j + 1] = raw_off[j] + as<usize>(raw_deg[j]);
    const usize m2 = raw_off[n];
    if (m2 == 0) {
        for (usize i = 0; i < n; ++i) perm_out[i] = as<i64>(i);
        return;
    }

    Array<i64> raw_adj(m2, i64(0), salloc);
    Array<usize> raw_cur(n, usize(0), salloc);
    for (usize j = 0; j < n; ++j) raw_cur[j] = raw_off[j];
    for (usize j = 0; j < n; ++j) {
        const usize sa = as<usize>(A.col_ptr[j]);
        const usize ea = as<usize>(A.col_ptr[j + 1]);
        for (usize p = sa; p < ea; ++p) {
            const usize r = as<usize>(A.row_idx[p]);
            if (r != j && r < n) {
                raw_adj[raw_cur[j]++] = as<i64>(r);
                raw_adj[raw_cur[r]++] = as<i64>(j);
            }
        }
    }

    Array<i64> pe(n, i64(-1), salloc);
    Array<i64> len(n, i64(0), salloc);
    Array<i64> elen(n, i64(0), salloc);
    Array<i64> nv(n, i64(1), salloc);
    Array<i64> degree(n, i64(0), salloc);
    Array<i64> elem_size(n, i64(0), salloc);
    Array<i64> elem_stamp(n, i64(0), salloc);
    Array<i64> elem_rem(n, i64(0), salloc);
    Array<i64> iw(m2 + m2 / 2 + 2 * n + 256, i64(0), salloc);

    Array<i64> mark(n, i64(-1), salloc);
    usize pfree = 0;
    for (usize u = 0; u < n; ++u) {
        const i64 mu = as<i64>(u);
        mark[u] = mu;
        const usize pstart = pfree;
        const usize rs = raw_off[u];
        const usize re = raw_off[u + 1];
        for (usize idx = rs; idx < re; ++idx) {
            const usize v = as<usize>(raw_adj[idx]);
            if (mark[v] != mu) {
                mark[v] = mu;
                iw[pfree++] = as<i64>(v);
            }
        }
        pe[u] = as<i64>(pstart);
        len[u] = as<i64>(pfree - pstart);
    }

    auto ensure_iw = [&](usize extra) {
        if (pfree + extra <= iw.size()) return;
        Array<i64> compacted(pfree + extra + n, i64(0), salloc);
        usize wp = 0;
        for (usize i = 0; i < n; ++i) {
            if ((nv[i] > 0 || elen[i] < 0) && pe[i] >= 0 && len[i] > 0) {
                const usize l = as<usize>(len[i]);
                const usize src_p = as<usize>(pe[i]);
                for (usize k = 0; k < l; ++k) compacted[wp + k] = iw[src_p + k];
                pe[i] = as<i64>(wp);
                wp += l;
            }
        }
        if (wp + extra > iw.size()) {
            iw.resize(wp + extra + iw.size() / 2 + 512);
        }
        for (usize k = 0; k < wp; ++k) iw[k] = compacted[k];
        pfree = wp;
    };

    // Supervariable constituent lists (guarantees O(n) exact bijection in perm_out).
    Array<i64> sv_head(n, i64(0), salloc);
    Array<i64> sv_tail(n, i64(0), salloc);
    Array<i64> sv_next(n, i64(-1), salloc);
    for (usize i = 0; i < n; ++i) {
        sv_head[i] = as<i64>(i);
        sv_tail[i] = as<i64>(i);
    }

    // Doubly-linked degree buckets [0 .. n].
    Array<i64> head(n + 1, i64(-1), salloc);
    Array<i64> next_v(n, i64(-1), salloc);
    Array<i64> prev_v(n, i64(-1), salloc);
    Array<u8> in_bucket(n, u8(0), salloc);

    auto bucket_insert = [&](usize v, i64 d_raw) {
        usize d = (d_raw < 0) ? usize(0) : ((d_raw > as<i64>(n)) ? n : as<usize>(d_raw));
        degree[v] = as<i64>(d);
        const i64 old_h = head[d];
        next_v[v] = old_h;
        prev_v[v] = i64(-1);
        if (old_h >= 0) prev_v[as<usize>(old_h)] = as<i64>(v);
        head[d] = as<i64>(v);
        in_bucket[v] = u8(1);
    };
    auto bucket_remove = [&](usize v) {
        if (in_bucket[v] == u8(0)) return;
        const usize d = as<usize>(degree[v]);
        const i64 pv = prev_v[v];
        const i64 nv_node = next_v[v];
        if (pv >= 0) next_v[as<usize>(pv)] = nv_node;
        else head[d] = nv_node;
        if (nv_node >= 0) prev_v[as<usize>(nv_node)] = pv;
        prev_v[v] = i64(-1);
        next_v[v] = i64(-1);
        in_bucket[v] = u8(0);
    };

    for (usize i = 0; i < n; ++i) bucket_insert(i, len[i]);

    Array<i64> w(n, i64(0), salloc);
    i64 wflg = 1;
    Array<i64> hhead(n, i64(-1), salloc);
    Array<i64> hnext(n, i64(-1), salloc);
    Array<u64> vhash(n, u64(0), salloc);
    Array<usize> touched_elems(salloc);
    Array<usize> touched_buckets(salloc);
    Array<i64> lp_tmp(salloc);
    Array<i64> ke_tmp(salloc);
    Array<i64> kv_tmp(salloc);

    usize mindeg = 0;
    usize nel = 0;
    usize step = 0;

    while (nel < n) {
        while (mindeg <= n && head[mindeg] < 0) ++mindeg;
        if (mindeg > n) break;
        const usize p = as<usize>(head[mindeg]);
        bucket_remove(p);

        for (i64 cur = sv_head[p]; cur >= 0; cur = sv_next[as<usize>(cur)]) {
            perm_out[nel++] = cur;
        }
        if (nel >= n) break;

        // Gather union L_p from p's adjacent elements (absorbed into p) and p's direct vars.
        ++wflg;
        const i64 wp_mark = wflg;
        w[p] = wp_mark;
        const i64 nv_p = nv[p];
        nv[p] = i64(0);
        lp_tmp.resize(0);
        i64 deg_lp = 0;

        const usize p_start = as<usize>(pe[p]);
        const usize p_el = as<usize>(elen[p]);
        const usize p_len = as<usize>(len[p]);
        for (usize ei = 0; ei < p_el; ++ei) {
            const usize e = as<usize>(iw[p_start + ei]);
            if (pe[e] < 0) continue;
            const usize es = as<usize>(pe[e]);
            const usize el = as<usize>(len[e]);
            for (usize k = 0; k < el; ++k) {
                const usize j = as<usize>(iw[es + k]);
                if (nv[j] > 0 && elen[j] >= 0 && w[j] != wp_mark) {
                    w[j] = wp_mark;
                    lp_tmp.push_back(as<i64>(j));
                    deg_lp += nv[j];
                }
            }
            pe[e] = i64(-1) - as<i64>(p);
            len[e] = i64(0);
        }
        for (usize vi = p_el; vi < p_len; ++vi) {
            const usize j = as<usize>(iw[p_start + vi]);
            if (nv[j] > 0 && elen[j] >= 0 && w[j] != wp_mark) {
                w[j] = wp_mark;
                lp_tmp.push_back(as<i64>(j));
                deg_lp += nv[j];
            }
        }

        ensure_iw(lp_tmp.size() + 1);
        const usize lp_start = pfree;
        for (usize i = 0; i < lp_tmp.size(); ++i) iw[pfree++] = lp_tmp[i];
        elen[p] = i64(-1) - as<i64>(step);
        pe[p] = as<i64>(lp_start);
        len[p] = as<i64>(lp_tmp.size());
        elem_size[p] = deg_lp;

        // Compute |L_e \ L_p| for every element e adjacent to any k in L_p.
        ++step;
        const i64 el_mark = as<i64>(step);
        touched_elems.resize(0);
        for (usize li = 0; li < lp_tmp.size(); ++li) {
            const usize k = as<usize>(lp_tmp[li]);
            const usize ks = as<usize>(pe[k]);
            const usize ke = as<usize>(elen[k]);
            usize wp_el = 0;
            for (usize ei = 0; ei < ke; ++ei) {
                const usize e = as<usize>(iw[ks + ei]);
                if (pe[e] < 0) continue;
                iw[ks + wp_el] = as<i64>(e);
                ++wp_el;
                if (elem_stamp[e] != el_mark) {
                    elem_stamp[e] = el_mark;
                    elem_rem[e] = elem_size[e];
                    touched_elems.push_back(e);
                }
                elem_rem[e] -= nv[k];
            }
            const usize klen = as<usize>(len[k]);
            const usize nv_k = klen - ke;
            if (wp_el < ke) {
                for (usize vi = 0; vi < nv_k; ++vi) iw[ks + wp_el + vi] = iw[ks + ke + vi];
                elen[k] = as<i64>(wp_el);
                len[k] = as<i64>(wp_el + nv_k);
            }
        }
        for (usize ti = 0; ti < touched_elems.size(); ++ti) {
            const usize e = touched_elems[ti];
            if (elem_rem[e] <= 0) {
                pe[e] = i64(-1) - as<i64>(p);
                len[e] = i64(0);
            }
        }

        // Prune & update each k in L_p, compute approximate external degree and hash.
        touched_buckets.resize(0);
        for (usize li = 0; li < lp_tmp.size(); ++li) {
            const usize k = as<usize>(lp_tmp[li]);
            bucket_remove(k);

            const usize old_ks = as<usize>(pe[k]);
            const usize old_ke = as<usize>(elen[k]);
            const usize old_klen = as<usize>(len[k]);

            ke_tmp.resize(0);
            kv_tmp.resize(0);
            i64 d_elems = 0;
            u64 hk = 0;
            for (usize ei = 0; ei < old_ke; ++ei) {
                const i64 e_id = iw[old_ks + ei];
                const usize e = as<usize>(e_id);
                if (pe[e] >= 0) {
                    ke_tmp.push_back(e_id);
                    d_elems += elem_rem[e];
                    hk += as<u64>(e) * u64{2654435761u} + u64{1};
                }
            }
            i64 d_vars = 0;
            for (usize vi = old_ke; vi < old_klen; ++vi) {
                const i64 j_id = iw[old_ks + vi];
                const usize j = as<usize>(j_id);
                if (nv[j] > 0 && elen[j] >= 0 && w[j] != wp_mark) {
                    kv_tmp.push_back(j_id);
                    d_vars += nv[j];
                    hk += as<u64>(j) * u64{2654435761u} + u64{1};
                }
            }
            hk += as<u64>(p) * u64{2654435761u} + u64{1};

            const usize req = ke_tmp.size() + 1 + kv_tmp.size();
            usize dst_s = old_ks;
            if (req > old_klen) {
                ensure_iw(req);
                dst_s = pfree;
                pfree += req;
            }
            usize wp_out = 0;
            for (usize ei = 0; ei < ke_tmp.size(); ++ei) {
                iw[dst_s + wp_out++] = ke_tmp[ei];
            }
            iw[dst_s + wp_out++] = as<i64>(p);
            for (usize vi = 0; vi < kv_tmp.size(); ++vi) {
                iw[dst_s + wp_out++] = kv_tmp[vi];
            }
            pe[k] = as<i64>(dst_s);
            elen[k] = as<i64>(ke_tmp.size() + 1);
            len[k] = as<i64>(req);

            i64 d_ext = (deg_lp - nv[k]) + d_elems + d_vars;
            const i64 d_prev = degree[k] + (deg_lp - nv[k]) - nv_p;
            if (d_prev >= 0 && d_prev < d_ext) d_ext = d_prev;
            const i64 d_cap = as<i64>(n - nel);
            if (d_ext > d_cap) d_ext = d_cap;
            degree[k] = d_ext;
            vhash[k] = hk;

            const usize hb = as<usize>(hk % as<u64>(n));
            if (hhead[hb] < 0) touched_buckets.push_back(hb);
            hnext[k] = hhead[hb];
            hhead[hb] = as<i64>(k);
        }

        // Hash-based indistinguishable supervariable absorption within L_p.
        for (usize bi = 0; bi < touched_buckets.size(); ++bi) {
            const usize hb = touched_buckets[bi];
            for (i64 k1i = hhead[hb]; k1i >= 0; k1i = hnext[as<usize>(k1i)]) {
                const usize k1 = as<usize>(k1i);
                if (nv[k1] == 0) continue;
                ++wflg;
                const i64 match_mark = wflg;
                const usize s1 = as<usize>(pe[k1]);
                const usize l1 = as<usize>(len[k1]);
                for (usize q = 0; q < l1; ++q) w[as<usize>(iw[s1 + q])] = match_mark;

                for (i64 k2i = hnext[k1]; k2i >= 0; k2i = hnext[as<usize>(k2i)]) {
                    const usize k2 = as<usize>(k2i);
                    if (nv[k2] == 0 || vhash[k1] != vhash[k2] || len[k1] != len[k2] ||
                        elen[k1] != elen[k2]) {
                        continue;
                    }
                    const usize s2 = as<usize>(pe[k2]);
                    bool identical = true;
                    for (usize q = 0; q < l1; ++q) {
                        if (w[as<usize>(iw[s2 + q])] != match_mark) {
                            identical = false;
                            break;
                        }
                    }
                    if (identical) {
                        sv_next[as<usize>(sv_tail[k1])] = sv_head[k2];
                        sv_tail[k1] = sv_tail[k2];
                        degree[k1] -= nv[k2];
                        nv[k1] += nv[k2];
                        nv[k2] = i64(0);
                        pe[k2] = i64(-1) - as<i64>(k1);
                        elen[k2] = i64(0);
                        len[k2] = i64(0);
                    }
                }
            }
            hhead[hb] = i64(-1);
        }

        for (usize li = 0; li < lp_tmp.size(); ++li) {
            const usize k = as<usize>(lp_tmp[li]);
            if (nv[k] > 0) {
                bucket_insert(k, degree[k]);
                const usize dk = as<usize>(degree[k]);
                if (dk < mindeg) mindeg = dk;
            }
        }
    }
}

namespace detail {

template <typename T>
void compute_etree_from_perm(
    const SparseMatrix<T>& A, ArrayRef<i64> perm, Array<i64>& parent, Allocator* salloc) {
    const usize n = A.rows;
    parent.resize(n);
    for (usize i = 0; i < n; ++i) parent[i] = i64(-1);
    Array<i64> inv_perm(n, i64(0), salloc);
    for (usize i = 0; i < n; ++i) inv_perm[as<usize>(perm[i])] = as<i64>(i);
    Array<i64> ancestor(n, i64(-1), salloc);

    for (usize k = 0; k < n; ++k) {
        const usize orig_k = as<usize>(perm[k]);
        const usize sa = as<usize>(A.col_ptr[orig_k]);
        const usize ea = as<usize>(A.col_ptr[orig_k + 1]);
        for (usize p = sa; p < ea; ++p) {
            usize i = as<usize>(inv_perm[as<usize>(A.row_idx[p])]);
            if (i >= k) continue;
            while (i < k && i != n) {
                const usize next_a = (ancestor[i] >= 0) ? as<usize>(ancestor[i]) : n;
                ancestor[i] = as<i64>(k);
                if (next_a == n) parent[i] = as<i64>(k);
                i = next_a;
            }
        }
    }
}

template void compute_etree_from_perm<f64>(
    const SparseMatrix<f64>&, ArrayRef<i64>, Array<i64>&, Allocator*);
template void compute_etree_from_perm<c64>(
    const SparseMatrix<c64>&, ArrayRef<i64>, Array<i64>&, Allocator*);

} // namespace detail

#define KEEL_SPARSE_INST_AMD(T) \
    template bool is_hermitian_or_symmetric<T>(const SparseMatrix<T>&, bool) noexcept; \
    template bool is_skew_hermitian_or_symmetric<T>(const SparseMatrix<T>&, bool) noexcept; \
    template bool is_tril<T>(const SparseMatrix<T>&) noexcept; \
    template bool is_triu<T>(const SparseMatrix<T>&) noexcept; \
    template f64 norm<T>(const SparseMatrix<T>&, NormKind, f64, Allocator*); \
    template SparseMatrix<T> permute_sym<T>(const SparseMatrix<T>&, ArrayRef<i64>, Allocator*); \
    template SparseMatrix<T> row_equilibrate<T>(const SparseMatrix<T>&, SparseMatrix<f64>&, Allocator*); \
    template SparseMatrix<T> slice_leading<T>(const SparseMatrix<T>&, usize, usize, Allocator*); \
    template SparseMatrix<T> perm_matrix<T>(usize, ArrayRef<i64>, bool, Allocator*); \
    template void sym_min_degree_order<T>(const SparseMatrix<T>&, Array<i64>&, Allocator*)

KEEL_SPARSE_INST_AMD(f64);
KEEL_SPARSE_INST_AMD(c64);
template void sym_min_degree_order<u8>(const SparseMatrix<u8>&, Array<i64>&, Allocator*);
template bool is_skew_hermitian_or_symmetric<u8>(const SparseMatrix<u8>&, bool) noexcept;
template bool is_tril<u8>(const SparseMatrix<u8>&) noexcept;
template bool is_triu<u8>(const SparseMatrix<u8>&) noexcept;
template f64 norm<u8>(const SparseMatrix<u8>&, NormKind, f64, Allocator*);
template SparseMatrix<u8> permute_sym<u8>(const SparseMatrix<u8>&, ArrayRef<i64>, Allocator*);
template SparseMatrix<u8> slice_leading<u8>(const SparseMatrix<u8>&, usize, usize, Allocator*);
template SparseMatrix<u8> perm_matrix<u8>(usize, ArrayRef<i64>, bool, Allocator*);
#undef KEEL_SPARSE_INST_AMD

} // namespace keel::sparse
