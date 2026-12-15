#include <keel/sparse.h>

#include <keel/arena.h>

namespace keel::sparse {

namespace {

template <typename T>
[[nodiscard]] constexpr bool is_zero_f(const T& v) noexcept {
    if constexpr (IsSame<T, c64>) {
        return v.real() == 0.0 && v.imag() == 0.0;
    } else {
        return v == T(0);
    }
}

template <typename T>
[[nodiscard]] constexpr T conj_t(const T& v) noexcept {
    if constexpr (IsSame<T, c64>) {
        return keel::conj(v);
    } else {
        return v;
    }
}

template <typename T>
[[nodiscard]] constexpr f64 real_part_t(const T& v) noexcept {
    if constexpr (IsSame<T, c64>) {
        return v.real();
    } else {
        return v;
    }
}

template <typename T>
[[nodiscard]] constexpr f64 imag_part_t(const T& v) noexcept {
    if constexpr (IsSame<T, c64>) {
        return v.imag();
    } else {
        keel::unused(v);
        return 0.0;
    }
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
void sort_col_pair(i64* rows, T* vals, usize len) noexcept {
    if (len <= 1) return;
    for (usize gap = len / 2; gap > 0; gap /= 2) {
        for (usize i = gap; i < len; ++i) {
            const i64 kr = rows[i];
            const T kv = vals[i];
            usize j = i;
            while (j >= gap && rows[j - gap] > kr) {
                rows[j] = rows[j - gap];
                vals[j] = vals[j - gap];
                j -= gap;
            }
            rows[j] = kr;
            vals[j] = kv;
        }
    }
}

template <typename T>
[[nodiscard]] f64 elem_abs_t(const T& v) noexcept {
    if constexpr (IsSame<T, u8>) {
        return (v != u8(0)) ? 1.0 : 0.0;
    } else {
        return keel::abs(v);
    }
}

enum class TriKind : u8 { None = 0, Diag, Upper, Lower };

template <typename T>
TriKind detect_tri_kind(const SparseMatrix<T>& A) noexcept {
    if (A.rows != A.cols) return TriKind::None;
    bool all_diag = true;
    bool all_upper = true;
    bool all_lower = true;
    for (usize j = 0; j < A.cols; ++j) {
        const i64 jc = as<i64>(j);
        const usize sa = as<usize>(A.col_ptr[j]);
        const usize ea = as<usize>(A.col_ptr[j + 1]);
        for (usize p = sa; p < ea; ++p) {
            const i64 r = A.row_idx[p];
            if (r != jc) all_diag = false;
            if (r > jc) all_upper = false;
            if (r < jc) all_lower = false;
        }
    }
    if (all_diag) return TriKind::Diag;
    if (all_upper) return TriKind::Upper;
    if (all_lower) return TriKind::Lower;
    return TriKind::None;
}

template <typename T>
bool has_positive_real_diag(const SparseMatrix<T>& A) noexcept {
    if (A.rows != A.cols) return false;
    for (usize j = 0; j < A.cols; ++j) {
        const i64 jc = as<i64>(j);
        const usize sa = as<usize>(A.col_ptr[j]);
        const usize ea = as<usize>(A.col_ptr[j + 1]);
        bool found = false;
        for (usize p = sa; p < ea; ++p) {
            if (A.row_idx[p] == jc) {
                const f64 re = real_part_t(A.values[p]);
                const f64 im = imag_part_t(A.values[p]);
                if (!(re > 0.0) || keel::abs(im) > 1e-12 * re) return false;
                found = true;
                break;
            }
        }
        if (!found) return false;
    }
    return true;
}

template <typename T>
void reach_dfs(
    usize k, const SparseMatrix<T>& G, const Array<i64>& col_head, const Array<i64>& pinv,
    Array<u8>& mark, Array<i64>& stack, Array<i64>& stack2, Array<i64>& xi, usize& top) {
    top = G.rows;
    usize head = 0;
    const usize sa = as<usize>(col_head[k]);
    const usize ea = as<usize>(col_head[k + 1]);
    keel::unused(sa, ea, G, pinv, mark, stack, stack2, xi, head);
}

} // namespace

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
            // Shift k's direct variables next to compacted live elements
            const usize klen = as<usize>(len[k]);
            const usize nv_k = klen - ke;
            if (wp_el < ke) {
                for (usize vi = 0; vi < nv_k; ++vi) iw[ks + wp_el + vi] = iw[ks + ke + vi];
                elen[k] = as<i64>(wp_el);
                len[k] = as<i64>(wp_el + nv_k);
            }
        }
        // Aggressive absorption of elements wholly contained in L_p.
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

template <typename T>
Result<void> solve_lower(
    const SparseMatrix<T>& L, const T* B, usize rhs_cols, usize ldb,
    T* X, usize ldx, bool trans, bool conj, bool unit_diag) {
    if (L.rows != L.cols) return ErrorCode::InvalidArgument;
    const usize n = L.rows;
    if (n == 0 || rhs_cols == 0) return Error::ok();
    if (B == nullptr || X == nullptr || ldb < n || ldx < n) return ErrorCode::InvalidArgument;

    if (!trans) {
        // Forward substitution with CSC lower-triangular matrix L.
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
        // Backward substitution with L^T (or L^H) where L is CSC lower triangular.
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
        // Backward substitution with CSC upper triangular U.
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
        // Forward substitution with U^T (or U^H) where U is CSC upper triangular.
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
struct SupernodalLlt {
    usize n = 0;
    usize n_sup = 0;
    Array<usize> sup_start;  // size n_sup + 1
    Array<usize> s_rptr;     // size n_sup + 1
    Array<usize> s_rows;     // global row indices per supernode (first w_S are diagonal block)
    Array<usize> val_off;    // offset into l_val per supernode (m_S * w_S)
    Array<T> l_val;          // column-major dense panel m_S x w_S per supernode
    usize fail_pos = 0;

    explicit SupernodalLlt(Allocator* a)
        : sup_start(a), s_rptr(a), s_rows(a), val_off(a), l_val(a) {}
};

inline void compute_etree_postorder(
    usize n, const Array<i64>& parent, Array<i64>& post, Allocator* salloc) {
    post.resize(n);
    Array<i64> first_child(n, i64(-1), salloc);
    Array<i64> next_sib(n, i64(-1), salloc);
    for (usize j = n; j-- > 0;) {
        const i64 p = parent[j];
        if (p >= 0 && as<usize>(p) < n) {
            next_sib[j] = first_child[as<usize>(p)];
            first_child[as<usize>(p)] = as<i64>(j);
        }
    }
    Array<i64> stk_node(n, i64(0), salloc);
    Array<i64> stk_child(n, i64(0), salloc);
    usize k_out = 0;
    for (usize root = 0; root < n; ++root) {
        if (parent[root] >= 0) continue;
        usize sp = 0;
        stk_node[0] = as<i64>(root);
        stk_child[0] = first_child[root];
        while (sp < n) {
            const usize u = as<usize>(stk_node[sp]);
            const i64 ch = stk_child[sp];
            if (ch >= 0) {
                stk_child[sp] = next_sib[as<usize>(ch)];
                ++sp;
                stk_node[sp] = ch;
                stk_child[sp] = first_child[as<usize>(ch)];
            } else {
                post[k_out++] = as<i64>(u);
                if (sp == 0) break;
                --sp;
            }
        }
    }
}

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

template <typename T>
inline void gemm_lower_panel_sub(
    const T* __restrict L_d, usize m_d, usize w_d, usize p_start,
    usize r_d, usize k_d, T* __restrict C_temp) noexcept {
    // Compute lower part (r >= q) of C_temp(r_d x k_d) = L_d[p_start.., 0..w_d-1] * L_d[p_start..p_start+k_d, 0..w_d-1]^H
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
            // Scalar tail for first 3 rows above q+3 diagonal, then full vectorized rows from q+3 downward.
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

template <typename T>
void factor_supernodal_llt(
    const SparseMatrix<T>& A, bool read_lower_directly,
    SupernodalLlt<T>& fac, Allocator*, Allocator* salloc) {
    const usize n = A.rows;
    fac.n = n;
    fac.n_sup = 0;
    fac.fail_pos = 0;
    if (n == 0) return;

    // If caller only guarantees upper triangle (`chol`), build lower = triu(A)^H in 2 O(nnz) passes.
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

    // 1. Elimination tree from symmetric lower entries (symmetric upper entries: r > j in col j -> edge (j, r)).
    // Walk upper pattern by reading col r <= col j (if read_lower_directly and symmetric, upper equals A.col(k) with i < k).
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

    // Build upper row-adjacency of src_low when !read_lower_directly, else A itself has col(k) with i < k sorted.
    // Even simpler: just count col_cnt via Gilbert-Ng-Peyton on A's sorted upper entries (both paths have A upper entries i <= k!).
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

    // 2. Supernode partition: fundamental + bounded relaxed amalgamation (w_S <= 48, extra zeros <= 8/col).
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

    // 3. Build strictly-ascending compressed row indices `s_rows` in 2 passes over row-reach.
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

    // 4. Numeric left-looking supernodal LL^H factorization.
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

        // Scatter lower-triangular entries (r >= j) from src_low columns c0..c1-1 into Ls.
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

        // Apply all queued descendant supernode updates D -> S.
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
                const usize lc = local_r[q]; // global row in [c0..c1) minus c0 == row_map value!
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

        // Factor dense w_s x w_s diagonal block + TRSM subdiagonal panel [w_s .. m_s) in place.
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
        // Forward substitution: L * y = x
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
        // Backward substitution: L^H * x_out = y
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
    factor_supernodal_llt<T>(A, false, fac, alloc, salloc);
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

    // Upper factor R = L^H directly in 2 O(nnz(L)) passes without intermediate L matrix.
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

        // Iterative DFS reach over L_raw columns for rows with pinv[row] >= 0.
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

        // Gather A(:, orig_col) and collect active unpivoted rows.
        pstack.clear();
        for (usize pa = sa; pa < ea; ++pa) {
            const usize r = as<usize>(A.row_idx[pa]);
            x[r] = A.values[pa];
            if (pinv[r] < i64(0) && in_x[r] == u8(0)) {
                in_x[r] = u8(1);
                pstack.push_back(as<i64>(r));
            }
        }

        // Sparse forward triangular solve on `L_raw * y = A(:, orig_col)`.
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
            // Pick largest-magnitude unpivoted entry.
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

            // Push column k of L_raw (unit diagonal + scaled strictly lower multipliers).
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

        // Emit sorted column k of U.
        sort_col_pair(u_rows.data(), u_vals.data(), u_rows.size());
        for (usize ui = 0; ui < u_rows.size(); ++ui) {
            if (!is_zero_f(u_vals[ui])) {
                res.U.row_idx.push_back(u_rows[ui]);
                res.U.values.push_back(u_vals[ui]);
            }
        }
        res.U.col_ptr[k + 1] = as<i64>(res.U.values.size());
    }

    // Complete permutation vector p for any unpivoted rows when m > n.
    usize tail_k = r_lim;
    for (usize r = 0; r < m; ++r) {
        if (pinv[r] < i64(0)) {
            pinv[r] = as<i64>(tail_k);
            res.p[tail_k++] = as<i64>(r);
        }
    }

    // Remap L_raw row indices into final permuted order and sort within each column.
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
                if constexpr (IsSame<T, c64>) {
                    // For general complex Householder H = I - beta v v^H restoring unitary H^H H = I:
                    // tau = (w[j] - alpha_target) / ... ; standard complex Householder uses tau = (norm_x*norm_x - alpha_conj*alpha_target)?
                    // Wait: v = (w[j:] - alpha_target e1)/v0 guarantees v^H w = v0^* (1 + tail_sq / |v0|^2)?
                    // H*w = w - beta*v*(v^H*w). Setting beta = (2 / v_norm2) works when Im(v0 * conj(w[j])) = 0 (real alpha_target aligned with -w[j]!).
                    rf.beta = T(2.0 / v_norm2);
                } else {
                    rf.beta = 2.0 / v_norm2;
                }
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
            compute_etree_from_perm(A, ArrayRef<i64>(perm_amd.data(), n), parent, salloc);
            Array<i64> post(n, i64(0), salloc);
            compute_etree_postorder(n, parent, post, salloc);

            Array<i64> perm(n, i64(0), salloc);
            for (usize k = 0; k < n; ++k) perm[k] = perm_amd[as<usize>(post[k])];

            SparseMatrix<T> Ap = permute_sym(A, ArrayRef<i64>(perm.data(), n), salloc);

            bool solved_sym = false;
            if (has_positive_real_diag(A)) {
                SupernodalLlt<T> fac(salloc);
                factor_supernodal_llt<T>(Ap, true, fac, salloc, salloc);
                if (fac.fail_pos == 0) {
                    Array<T> xp(n * rhs_cols, T(0), salloc);
                    for (usize rc = 0; rc < rhs_cols; ++rc) {
                        for (usize i = 0; i < n; ++i) {
                            xp[i + rc * n] = B[as<usize>(perm[i]) + rc * ldb];
                        }
                    }
                    solve_supernodal_llt<T>(fac, xp.data(), rhs_cols, n);
                    for (usize rc = 0; rc < rhs_cols; ++rc) {
                        for (usize i = 0; i < n; ++i) {
                            X[as<usize>(perm[i]) + rc * ldx] = xp[i + rc * n];
                        }
                    }
                    solved_sym = true;
                }
            }
            if (solved_sym) return Error::ok();

            // Try fast 1x1 sparse LDL^H factorization on Ap when symmetric indefinite.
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
                    // Solve U^H * D * U * xp = bp where U is unit upper-triangular (columns have L^H row entries).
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

        // Collect kept indices in ascending order so next_pos advances linearly.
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

#define KEEL_SPARSE_INST_FAC(T) \
    template bool is_hermitian_or_symmetric<T>(const SparseMatrix<T>&, bool) noexcept; \
    template bool is_skew_hermitian_or_symmetric<T>(const SparseMatrix<T>&, bool) noexcept; \
    template bool is_tril<T>(const SparseMatrix<T>&) noexcept; \
    template bool is_triu<T>(const SparseMatrix<T>&) noexcept; \
    template f64 norm<T>(const SparseMatrix<T>&, NormKind, f64, Allocator*); \
    template SparseMatrix<T> permute_sym<T>(const SparseMatrix<T>&, ArrayRef<i64>, Allocator*); \
    template SparseMatrix<T> row_equilibrate<T>(const SparseMatrix<T>&, SparseMatrix<f64>&, Allocator*); \
    template SparseMatrix<T> slice_leading<T>(const SparseMatrix<T>&, usize, usize, Allocator*); \
    template SparseMatrix<T> perm_matrix<T>(usize, ArrayRef<i64>, bool, Allocator*); \
    template void sym_min_degree_order<T>(const SparseMatrix<T>&, Array<i64>&, Allocator*); \
    template Result<void> solve_lower<T>(const SparseMatrix<T>&, const T*, usize, usize, T*, usize, bool, bool, bool); \
    template Result<void> solve_upper<T>(const SparseMatrix<T>&, const T*, usize, usize, T*, usize, bool, bool); \
    template Result<CholResult<T>> chol<T>(const SparseMatrix<T>&, bool, Allocator*); \
    template Result<LuResult<T>> lu<T>(const SparseMatrix<T>&, bool, Allocator*); \
    template Result<QrResult<T>> qr<T>(const SparseMatrix<T>&, bool, Allocator*); \
    template Result<void> solve<T>(const SparseMatrix<T>&, const T*, usize, usize, T*, usize, Allocator*); \
    template Result<SparseMatrix<T>> ichol<T>(const SparseMatrix<T>&, const IcholOptions&, Allocator*)

KEEL_SPARSE_INST_FAC(f64);
KEEL_SPARSE_INST_FAC(c64);
template void sym_min_degree_order<u8>(const SparseMatrix<u8>&, Array<i64>&, Allocator*);
template bool is_skew_hermitian_or_symmetric<u8>(const SparseMatrix<u8>&, bool) noexcept;
template bool is_tril<u8>(const SparseMatrix<u8>&) noexcept;
template bool is_triu<u8>(const SparseMatrix<u8>&) noexcept;
template f64 norm<u8>(const SparseMatrix<u8>&, NormKind, f64, Allocator*);
template SparseMatrix<u8> permute_sym<u8>(const SparseMatrix<u8>&, ArrayRef<i64>, Allocator*);
template SparseMatrix<u8> slice_leading<u8>(const SparseMatrix<u8>&, usize, usize, Allocator*);
template SparseMatrix<u8> perm_matrix<u8>(usize, ArrayRef<i64>, bool, Allocator*);
#undef KEEL_SPARSE_INST_FAC

} // namespace keel::sparse
