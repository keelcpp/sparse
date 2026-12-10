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
        (void)v;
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
SparseMatrix<T> permute_sym(
    const SparseMatrix<T>& A, ArrayRef<i64> inv_perm, Allocator* alloc) {
    const usize n = A.rows;
    Array<i64> rows(alloc);
    Array<i64> cols(alloc);
    Array<T> vals(alloc);
    rows.reserve(A.values.size());
    cols.reserve(A.values.size());
    vals.reserve(A.values.size());
    for (usize j = 0; j < n; ++j) {
        const i64 pj = inv_perm[j];
        const usize sa = as<usize>(A.col_ptr[j]);
        const usize ea = as<usize>(A.col_ptr[j + 1]);
        for (usize p = sa; p < ea; ++p) {
            rows.push_back(inv_perm[as<usize>(A.row_idx[p])]);
            cols.push_back(pj);
            vals.push_back(A.values[p]);
        }
    }
    auto res = from_triplets<T>(
        n, n, ArrayRef<i64>(rows.data(), rows.size()),
        ArrayRef<i64>(cols.data(), cols.size()),
        ArrayRef<T>(vals.data(), vals.size()), true, alloc);
    return res.is_ok() ? keel::move(*res) : SparseMatrix<T>(n, n, alloc);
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
    (void)sa;
    (void)ea;
    (void)G;
    (void)pinv;
    (void)mark;
    (void)stack;
    (void)stack2;
    (void)xi;
    (void)head;
}

} // namespace

template <typename T>
bool is_hermitian_or_symmetric(const SparseMatrix<T>& A, bool hermitian) noexcept {
    if (A.rows != A.cols) return false;
    ArenaTemp scratch = get_scratch(A.allocator());
    SparseMatrix<T> AT = transpose(A, hermitian, scratch.allocator());
    if (A.values.size() != AT.values.size()) return false;
    for (usize j = 0; j <= A.cols; ++j) {
        if (A.col_ptr[j] != AT.col_ptr[j]) return false;
    }
    for (usize p = 0; p < A.values.size(); ++p) {
        if (A.row_idx[p] != AT.row_idx[p]) return false;
        if (!(A.values[p] == AT.values[p])) return false;
    }
    return true;
}

template <typename T>
void sym_min_degree_order(const SparseMatrix<T>& A, Array<i64>& perm_out, Allocator* alloc) {
    const usize n = A.rows;
    perm_out.resize(n);
    if (n == 0 || A.rows != A.cols) {
        for (usize i = 0; i < n; ++i) perm_out[i] = as<i64>(i);
        return;
    }

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* salloc = scratch.allocator();

    // Build symmetric adjacency list of A + A^T without diagonal entries.
    Array<i64> r_list(salloc);
    Array<i64> c_list(salloc);
    Array<f64> v_list(salloc);
    r_list.reserve(A.values.size() * 2);
    c_list.reserve(A.values.size() * 2);
    v_list.reserve(A.values.size() * 2);
    for (usize j = 0; j < n; ++j) {
        const usize sa = as<usize>(A.col_ptr[j]);
        const usize ea = as<usize>(A.col_ptr[j + 1]);
        for (usize p = sa; p < ea; ++p) {
            const i64 r = A.row_idx[p];
            const i64 c = as<i64>(j);
            if (r != c) {
                r_list.push_back(r); c_list.push_back(c); v_list.push_back(1.0);
                r_list.push_back(c); c_list.push_back(r); v_list.push_back(1.0);
            }
        }
    }
    auto sym_res = from_triplets<f64>(
        n, n, ArrayRef<i64>(r_list.data(), r_list.size()),
        ArrayRef<i64>(c_list.data(), c_list.size()),
        ArrayRef<f64>(v_list.data(), v_list.size()), false, salloc);
    if (!sym_res.is_ok()) {
        for (usize i = 0; i < n; ++i) perm_out[i] = as<i64>(i);
        return;
    }
    const SparseMatrix<f64>& G = *sym_res;

    Array<Array<i64>> adj(salloc);
    adj.reserve(n);
    for (usize j = 0; j < n; ++j) {
        Array<i64> nb(salloc);
        const usize sg = as<usize>(G.col_ptr[j]);
        const usize eg = as<usize>(G.col_ptr[j + 1]);
        nb.reserve(eg - sg);
        for (usize p = sg; p < eg; ++p) nb.push_back(G.row_idx[p]);
        adj.push_back(keel::move(nb));
    }

    // Degree buckets for O(1) min-degree selection.
    Array<u8> elim(n, u8(0), salloc);
    Array<usize> deg(n, usize(0), salloc);
    Array<i64> deg_head(n + 1, i64(-1), salloc);
    Array<i64> prev_v(n, i64(-1), salloc);
    Array<i64> next_v(n, i64(-1), salloc);

    auto bucket_insert = [&](usize v, usize d) {
        if (d > n) d = n;
        deg[v] = d;
        const i64 old_h = deg_head[d];
        next_v[v] = old_h;
        prev_v[v] = i64(-1);
        if (old_h >= 0) prev_v[as<usize>(old_h)] = as<i64>(v);
        deg_head[d] = as<i64>(v);
    };
    auto bucket_remove = [&](usize v) {
        const usize d = deg[v];
        const i64 pv = prev_v[v];
        const i64 nv = next_v[v];
        if (pv >= 0) {
            next_v[as<usize>(pv)] = nv;
        } else {
            deg_head[d] = nv;
        }
        if (nv >= 0) prev_v[as<usize>(nv)] = pv;
        prev_v[v] = i64(-1);
        next_v[v] = i64(-1);
    };

    for (usize v = 0; v < n; ++v) bucket_insert(v, adj[v].size());

    usize min_d = 0;
    Array<i64> mark(n, i64(-1), salloc);
    Array<i64> active_u(salloc);

    for (usize step = 0; step < n; ++step) {
        while (min_d <= n && deg_head[min_d] < 0) ++min_d;
        const usize u = as<usize>(deg_head[min_d]);
        bucket_remove(u);
        elim[u] = u8(1);
        perm_out[step] = as<i64>(u);

        active_u.clear();
        const i64 tag_u = as<i64>(step * 2 + 1);
        for (usize idx = 0; idx < adj[u].size(); ++idx) {
            const usize w = as<usize>(adj[u][idx]);
            if (elim[w] == u8(0) && mark[w] != tag_u) {
                mark[w] = tag_u;
                active_u.push_back(as<i64>(w));
            }
        }

        const bool merge_clique = (active_u.size() <= 96);
        for (usize ai = 0; ai < active_u.size(); ++ai) {
            const usize w = as<usize>(active_u[ai]);
            bucket_remove(w);

            Array<i64> new_nb(salloc);
            const i64 tag_w = as<i64>(step * 2 + 2 + ai * 0) + as<i64>(n * 4) + as<i64>(w) +
                              as<i64>(step * n);
            // Compact active neighbors of w (skipping u & eliminated nodes), optionally merging active_u.
            for (usize wi = 0; wi < adj[w].size(); ++wi) {
                const usize z = as<usize>(adj[w][wi]);
                if (z != u && z != w && elim[z] == u8(0) && mark[z] != tag_w) {
                    mark[z] = tag_w;
                    new_nb.push_back(as<i64>(z));
                }
            }
            if (merge_clique) {
                for (usize aj = 0; aj < active_u.size(); ++aj) {
                    const usize z = as<usize>(active_u[aj]);
                    if (z != w && mark[z] != tag_w) {
                        mark[z] = tag_w;
                        new_nb.push_back(as<i64>(z));
                    }
                }
            }
            adj[w] = keel::move(new_nb);
            const usize nd = adj[w].size();
            bucket_insert(w, nd);
            if (nd < min_d) min_d = nd;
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
                    for (usize p = s; p < e; ++p) {
                        if (L.row_idx[p] == as<i64>(j)) {
                            diag = conj ? conj_t(L.values[p]) : L.values[p];
                            found_diag = true;
                            break;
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
                for (usize p = s; p < e; ++p) {
                    if (U.row_idx[p] == as<i64>(jj)) {
                        diag = conj ? conj_t(U.values[p]) : U.values[p];
                        found_diag = true;
                        break;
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
Result<CholResult<T>> chol(const SparseMatrix<T>& A, bool lower, Allocator* alloc) {
    if (A.rows != A.cols) return ErrorCode::InvalidArgument;
    const usize n = A.rows;
    CholResult<T> out;
    out.R = SparseMatrix<T>(n, n, alloc);
    if (n == 0) return out;

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* salloc = scratch.allocator();

    // Up-looking sparse Cholesky: compute CSC upper factor `R` column-by-column (`R^H * R = A`).
    SparseMatrix<T> R(n, n, alloc);
    R.row_idx.reserve(A.values.size() * 2 + n);
    R.values.reserve(A.values.size() * 2 + n);
    R.col_ptr[0] = i64(0);

    Array<i64> parent(n, i64(-1), salloc);
    Array<i64> mark(n, i64(-1), salloc);
    Array<T> x(n, T(0), salloc);
    Array<i64> pattern(salloc);

    for (usize k = 0; k < n; ++k) {
        pattern.clear();
        const i64 tag = as<i64>(k);
        const usize sa = as<usize>(A.col_ptr[k]);
        const usize ea = as<usize>(A.col_ptr[k + 1]);
        T diag_val = T(0);

        for (usize pa = sa; pa < ea; ++pa) {
            const usize i = as<usize>(A.row_idx[pa]);
            if (i > k) break;
            if (i == k) {
                diag_val = A.values[pa];
                continue;
            }
            x[i] = A.values[pa];
            // Walk elimination tree upward from i until reaching k or an already-marked node.
            i64 cur = as<i64>(i);
            while (cur >= 0 && cur < as<i64>(k) && mark[as<usize>(cur)] != tag) {
                const usize cu = as<usize>(cur);
                mark[cu] = tag;
                pattern.push_back(cur);
                if (x[cu] == T(0)) x[cu] = T(0);
                cur = parent[cu];
            }
        }

        // Ascending row order is a topological order because parent[p] > p strictly.
        sort_i64_asc(pattern.data(), pattern.size());

        f64 sum_sq = 0.0;
        for (usize qi = 0; qi < pattern.size(); ++qi) {
            const usize i = as<usize>(pattern[qi]);
            if (parent[i] < 0) parent[i] = as<i64>(k);

            const usize rs = as<usize>(R.col_ptr[i]);
            const usize re = as<usize>(R.col_ptr[i + 1]);
            T dot = x[i];
            T rii = T(0);
            for (usize q = rs; q < re; ++q) {
                const usize p = as<usize>(R.row_idx[q]);
                if (p < i) {
                    dot -= conj_t(R.values[q]) * x[p];
                } else if (p == i) {
                    rii = R.values[q];
                }
            }
            const T rik = dot / rii;
            x[i] = rik;
            const f64 abs_r = keel::abs(rik);
            sum_sq += abs_r * abs_r;
            if (!is_zero_f(rik)) {
                R.row_idx.push_back(as<i64>(i));
                R.values.push_back(rik);
            }
        }

        for (usize qi = 0; qi < pattern.size(); ++qi) {
            x[as<usize>(pattern[qi])] = T(0);
        }

        const f64 d_re = real_part_t(diag_val) - sum_sq;
        const f64 d_im = imag_part_t(diag_val);
        if (!(d_re > 0.0) || !keel::is_finite(d_re) ||
            keel::abs(d_im) > 1e-10 * (keel::abs(real_part_t(diag_val)) + 1.0)) {
            out.fail_pos = k + 1;
            out.R = SparseMatrix<T>(n, n, alloc);
            return out;
        }
        R.row_idx.push_back(as<i64>(k));
        R.values.push_back(T(keel::sqrt(d_re)));
        R.col_ptr[k + 1] = as<i64>(R.values.size());
    }

    out.fail_pos = 0;
    out.R = lower ? transpose(R, true, alloc) : keel::move(R);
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

    // Column ordering: ascending column degree when requested, else natural order.
    for (usize j = 0; j < n; ++j) res.q[j] = as<i64>(j);
    if (use_col_order) {
        for (usize j = 1; j < n; ++j) {
            const i64 key_c = res.q[j];
            const i64 key_deg = A.col_ptr[as<usize>(key_c) + 1] - A.col_ptr[as<usize>(key_c)];
            usize pos = j;
            while (pos > 0) {
                const i64 prev_c = res.q[pos - 1];
                const i64 prev_deg = A.col_ptr[as<usize>(prev_c) + 1] - A.col_ptr[as<usize>(prev_c)];
                if (prev_deg <= key_deg) break;
                res.q[pos] = prev_c;
                --pos;
            }
            res.q[pos] = key_c;
        }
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

        // Fast AMD-ordered Cholesky when A is Hermitian/symmetric positive definite.
        if (has_positive_real_diag(A) && is_hermitian_or_symmetric(A, true)) {
            Array<i64> perm(n, i64(0), salloc);
            sym_min_degree_order(A, perm, salloc);
            Array<i64> inv_perm(n, i64(0), salloc);
            for (usize i = 0; i < n; ++i) inv_perm[as<usize>(perm[i])] = as<i64>(i);

            SparseMatrix<T> Ap = permute_sym(A, ArrayRef<i64>(inv_perm.data(), n), salloc);
            auto ch_res = chol<T>(Ap, true, salloc);
            if (ch_res.is_ok() && ch_res->fail_pos == 0) {
                Array<T> xp(n * rhs_cols, T(0), salloc);
                for (usize rc = 0; rc < rhs_cols; ++rc) {
                    for (usize i = 0; i < n; ++i) {
                        xp[i + rc * n] = B[as<usize>(perm[i]) + rc * ldb];
                    }
                }
                KEEL_TRY(solve_lower<T>(ch_res->R, xp.data(), rhs_cols, n, xp.data(), n, false, false, false));
                KEEL_TRY(solve_lower<T>(ch_res->R, xp.data(), rhs_cols, n, xp.data(), n, true, true, false));
                for (usize rc = 0; rc < rhs_cols; ++rc) {
                    for (usize i = 0; i < n; ++i) {
                        X[as<usize>(perm[i]) + rc * ldx] = xp[i + rc * n];
                    }
                }
                return Error::ok();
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

#define KEEL_SPARSE_INST_FAC(T) \
    template bool is_hermitian_or_symmetric<T>(const SparseMatrix<T>&, bool) noexcept; \
    template void sym_min_degree_order<T>(const SparseMatrix<T>&, Array<i64>&, Allocator*); \
    template Result<void> solve_lower<T>(const SparseMatrix<T>&, const T*, usize, usize, T*, usize, bool, bool, bool); \
    template Result<void> solve_upper<T>(const SparseMatrix<T>&, const T*, usize, usize, T*, usize, bool, bool); \
    template Result<CholResult<T>> chol<T>(const SparseMatrix<T>&, bool, Allocator*); \
    template Result<LuResult<T>> lu<T>(const SparseMatrix<T>&, bool, Allocator*); \
    template Result<QrResult<T>> qr<T>(const SparseMatrix<T>&, bool, Allocator*); \
    template Result<void> solve<T>(const SparseMatrix<T>&, const T*, usize, usize, T*, usize, Allocator*)

KEEL_SPARSE_INST_FAC(f64);
KEEL_SPARSE_INST_FAC(c64);
template void sym_min_degree_order<u8>(const SparseMatrix<u8>&, Array<i64>&, Allocator*);
#undef KEEL_SPARSE_INST_FAC

} // namespace keel::sparse
