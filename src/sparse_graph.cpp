#include <keel/sparse.h>

#include <keel/arena.h>

namespace keel::sparse {

namespace {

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
SparseMatrix<f64> build_upper_pattern_source(
    const SparseMatrix<T>& A, SymbfactKind kind, Allocator* alloc) {
    if (kind == SymbfactKind::SymUpper || kind == SymbfactKind::SymLower) {
        const usize n = A.rows;
        Array<i64> r_list(alloc), c_list(alloc);
        Array<f64> v_list(alloc);
        r_list.reserve(A.values.size() + n);
        c_list.reserve(A.values.size() + n);
        v_list.reserve(A.values.size() + n);
        for (usize j = 0; j < n; ++j) {
            const usize sa = as<usize>(A.col_ptr[j]);
            const usize ea = as<usize>(A.col_ptr[j + 1]);
            for (usize p = sa; p < ea; ++p) {
                const i64 ri = A.row_idx[p];
                const i64 ci = as<i64>(j);
                if (kind == SymbfactKind::SymUpper && ri <= ci) {
                    r_list.push_back(ri);
                    c_list.push_back(ci);
                    v_list.push_back(1.0);
                } else if (kind == SymbfactKind::SymLower && ri >= ci) {
                    r_list.push_back(ci);
                    c_list.push_back(ri);
                    v_list.push_back(1.0);
                }
            }
        }
        auto res = from_triplets<f64>(
            n, n, ArrayRef<i64>(r_list.data(), r_list.size()),
            ArrayRef<i64>(c_list.data(), c_list.size()),
            ArrayRef<f64>(v_list.data(), v_list.size()), false, alloc);
        return res.is_ok() ? keel::move(*res) : SparseMatrix<f64>(n, n, alloc);
    }

    SparseMatrix<f64> P = ones_pattern(A, alloc);
    SparseMatrix<f64> Pt = transpose(P, false, alloc);
    auto gram = (kind == SymbfactKind::Col)
        ? spgemm(Pt, P, alloc)
        : spgemm(P, Pt, alloc);
    if (!gram.is_ok()) return SparseMatrix<f64>(0, 0, alloc);
    return triu(*gram, 0, alloc);
}

// Compute CSR row adjacency from CSC (indices only).
template <typename T>
void build_row_adj(const SparseMatrix<T>& A,
                   Array<i64>& row_ptr,
                   Array<i64>& col_idx,
                   Allocator* alloc) {
    const usize m = A.rows;
    const usize n = A.cols;
    const usize nnz = A.values.size();
    row_ptr.assign(m + 1, i64(0));
    for (usize p = 0; p < nnz; ++p) {
        row_ptr[as<usize>(A.row_idx[p]) + 1] += 1;
    }
    for (usize i = 0; i < m; ++i) row_ptr[i + 1] += row_ptr[i];

    col_idx.resize(nnz);
    Array<i64> cursor(m, i64(0), alloc);
    for (usize i = 0; i < m; ++i) cursor[i] = row_ptr[i];
    for (usize j = 0; j < n; ++j) {
        const usize sa = as<usize>(A.col_ptr[j]);
        const usize ea = as<usize>(A.col_ptr[j + 1]);
        for (usize p = sa; p < ea; ++p) {
            const usize r = as<usize>(A.row_idx[p]);
            const usize dst = as<usize>(cursor[r]);
            col_idx[dst] = as<i64>(j);
            cursor[r] += 1;
        }
    }
}

} // namespace

template <typename T>
void etree_sym(const SparseMatrix<T>& A, Array<i64>& parent_out, Allocator* alloc) {
    const usize n = A.rows;
    parent_out.assign(n, i64(-1));
    if (n == 0 || A.rows != A.cols) return;

    ArenaTemp scratch = get_scratch(alloc);
    Array<i64> ancestor(n, i64(-1), scratch.allocator());

    for (usize k = 0; k < n; ++k) {
        const usize sa = as<usize>(A.col_ptr[k]);
        const usize ea = as<usize>(A.col_ptr[k + 1]);
        for (usize p = sa; p < ea; ++p) {
            i64 i = A.row_idx[p];
            if (i < 0 || i >= as<i64>(k)) continue;
            while (i != i64(-1) && i < as<i64>(k)) {
                const i64 i_next = ancestor[as<usize>(i)];
                ancestor[as<usize>(i)] = as<i64>(k);
                if (i_next == i64(-1)) {
                    parent_out[as<usize>(i)] = as<i64>(k);
                    break;
                }
                i = i_next;
            }
        }
    }
}

template <typename T>
void etree_col(const SparseMatrix<T>& A, Array<i64>& parent_out, Allocator* alloc) {
    const usize m = A.rows;
    const usize n = A.cols;
    parent_out.assign(n, i64(-1));
    if (n == 0) return;

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* salloc = scratch.allocator();
    Array<i64> ancestor(n, i64(-1), salloc);
    Array<i64> prev_col(m, i64(-1), salloc);

    for (usize k = 0; k < n; ++k) {
        const usize sa = as<usize>(A.col_ptr[k]);
        const usize ea = as<usize>(A.col_ptr[k + 1]);
        for (usize p = sa; p < ea; ++p) {
            const usize r = as<usize>(A.row_idx[p]);
            i64 i = prev_col[r];
            while (i != i64(-1) && i < as<i64>(k)) {
                const i64 i_next = ancestor[as<usize>(i)];
                ancestor[as<usize>(i)] = as<i64>(k);
                if (i_next == i64(-1)) {
                    parent_out[as<usize>(i)] = as<i64>(k);
                    break;
                }
                i = i_next;
            }
            prev_col[r] = as<i64>(k);
        }
    }
}

void etree_postorder(ArrayRef<i64> parent, Array<i64>& post_out, Allocator* alloc) {
    const usize n = parent.size();
    post_out.resize(0);
    if (n == 0) return;
    post_out.reserve(n);

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* salloc = scratch.allocator();
    // Slot `n` is the virtual super-root connecting all tree roots (`parent[i] == -1`).
    Array<i64> first_child(n + 1, i64(-1), salloc);
    Array<i64> next_sib(n, i64(-1), salloc);
    for (usize v = n; v-- > 0;) {
        const i64 p = parent[v];
        const usize p_slot = (p >= 0 && as<usize>(p) < n) ? as<usize>(p) : n;
        next_sib[v] = first_child[p_slot];
        first_child[p_slot] = as<i64>(v);
    }

    Array<i64> stk_node(salloc);
    Array<u8> stk_done(salloc);
    stk_node.reserve(n + 1);
    stk_done.reserve(n + 1);
    stk_node.push_back(as<i64>(n));
    stk_done.push_back(u8(0));

    while (!stk_node.empty()) {
        const i64 u = stk_node.back();
        const u8 done = stk_done.back();
        if (done != u8(0)) {
            stk_node.pop_back();
            stk_done.pop_back();
            if (u < as<i64>(n)) post_out.push_back(u);
            continue;
        }
        stk_done.back() = u8(1);
        i64 c = first_child[as<usize>(u)];
        // Collect children in ascending order, then push in reverse so lowest pops first.
        Array<i64> ch(salloc);
        while (c != i64(-1)) {
            ch.push_back(c);
            c = next_sib[as<usize>(c)];
        }
        for (usize k = ch.size(); k-- > 0;) {
            stk_node.push_back(ch[k]);
            stk_done.push_back(u8(0));
        }
    }
}

template <typename T>
Result<SymbfactResult> symbfact(
    const SparseMatrix<T>& A, SymbfactKind kind, bool build_factor, Allocator* alloc) {
    if ((kind == SymbfactKind::SymUpper || kind == SymbfactKind::SymLower) && A.rows != A.cols) {
        return Error{ErrorCode::InvalidArgument};
    }

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* salloc = scratch.allocator();
    SparseMatrix<f64> U = build_upper_pattern_source(A, kind, salloc);
    const usize n = U.rows;

    SymbfactResult out;
    out.parent = Array<i64>(alloc);
    out.post = Array<i64>(alloc);
    out.count = Array<i64>(n, i64(0), alloc);
    out.R = SparseMatrix<f64>(n, n, alloc);

    etree_sym(U, out.parent, alloc);
    etree_postorder(ArrayRef<i64>(out.parent.data(), out.parent.size()), out.post, alloc);

    if (n == 0) {
        out.height = 0;
        return out;
    }

    Array<usize> depth(n, usize(1), salloc);
    usize max_h = 1;
    for (usize u = n; u-- > 0;) {
        const i64 p = out.parent[u];
        if (p >= 0 && as<usize>(p) < n) {
            depth[u] = depth[as<usize>(p)] + 1;
            if (depth[u] > max_h) max_h = depth[u];
        }
    }
    out.height = max_h;

    Array<i64> visited(n, i64(-1), salloc);
    Array<i64> col_rows(salloc);
    col_rows.reserve(64);

    if (build_factor) {
        out.R.col_ptr.resize(n + 1);
        out.R.col_ptr[0] = i64(0);
    }

    for (usize j = 0; j < n; ++j) {
        visited[j] = as<i64>(j);
        col_rows.resize(0);
        col_rows.push_back(as<i64>(j));

        const usize sa = as<usize>(U.col_ptr[j]);
        const usize ea = as<usize>(U.col_ptr[j + 1]);
        for (usize p = sa; p < ea; ++p) {
            i64 u = U.row_idx[p];
            while (u >= 0 && u < as<i64>(j) && visited[as<usize>(u)] != as<i64>(j)) {
                visited[as<usize>(u)] = as<i64>(j);
                col_rows.push_back(u);
                u = out.parent[as<usize>(u)];
            }
        }

        if (build_factor) sort_i64_asc(col_rows.data(), col_rows.size());
        for (usize k = 0; k < col_rows.size(); ++k) {
            const usize r = as<usize>(col_rows[k]);
            out.count[r] += 1;
            if (build_factor) {
                out.R.row_idx.push_back(col_rows[k]);
                out.R.values.push_back(1.0);
            }
        }
        if (build_factor) out.R.col_ptr[j + 1] = as<i64>(out.R.row_idx.size());
    }

    return out;
}

template <typename T>
void amd_order(const SparseMatrix<T>& A, Array<i64>& perm_out, Allocator* alloc) {
    sym_min_degree_order(A, perm_out, alloc);
}

template <typename T>
void symamd_order(const SparseMatrix<T>& A, Array<i64>& perm_out, Allocator* alloc) {
    const usize n = A.rows;
    if (n == 0 || A.rows != A.cols) {
        perm_out.resize(n);
        for (usize i = 0; i < n; ++i) perm_out[i] = as<i64>(i);
        return;
    }
    ArenaTemp scratch = get_scratch(alloc);
    SparseMatrix<T> L = tril(A, i64(-1), scratch.allocator());
    sym_min_degree_order(L, perm_out, alloc);
}

template <typename T>
void colamd_order(const SparseMatrix<T>& A, Array<i64>& perm_out,
                  i64 stats_out[20], Allocator* alloc) {
    for (usize i = 0; i < 20; ++i) stats_out[i] = i64(0);
    const usize m = A.rows;
    const usize n = A.cols;
    perm_out.resize(n);
    if (n == 0) return;

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* salloc = scratch.allocator();

    // Build A^T * A pattern excluding dense rows (> max(16, 10*sqrt(n))) and empty columns.
    const usize dense_thresh = keel::max<usize>(usize(16), as<usize>(10.0 * keel::sqrt(as<f64>(n))));
    Array<usize> row_deg(m, usize(0), salloc);
    for (usize p = 0; p < A.values.size(); ++p) {
        row_deg[as<usize>(A.row_idx[p])] += 1;
    }

    Array<usize> empty_cols(salloc);
    Array<usize> dense_cols(salloc);
    Array<usize> active_cols(salloc);
    Array<i64> r_list(salloc), c_list(salloc);
    Array<f64> v_list(salloc);

    for (usize j = 0; j < n; ++j) {
        const usize sa = as<usize>(A.col_ptr[j]);
        const usize ea = as<usize>(A.col_ptr[j + 1]);
        if (sa == ea) {
            empty_cols.push_back(j);
            continue;
        }
        bool has_sparse_row = false;
        for (usize p = sa; p < ea; ++p) {
            const usize r = as<usize>(A.row_idx[p]);
            if (row_deg[r] <= dense_thresh) {
                has_sparse_row = true;
                r_list.push_back(as<i64>(r));
                c_list.push_back(as<i64>(active_cols.size()));
                v_list.push_back(1.0);
            }
        }
        if (has_sparse_row) active_cols.push_back(j);
        else dense_cols.push_back(j);
    }

    const usize na = active_cols.size();
    usize pos = 0;
    for (usize k = 0; k < empty_cols.size(); ++k) perm_out[pos++] = as<i64>(empty_cols[k]);

    if (na > 0) {
        auto P_res = from_triplets<f64>(
            m, na, ArrayRef<i64>(r_list.data(), r_list.size()),
            ArrayRef<i64>(c_list.data(), c_list.size()),
            ArrayRef<f64>(v_list.data(), v_list.size()), false, salloc);
        if (P_res.is_ok()) {
            SparseMatrix<f64> Pt = transpose(*P_res, false, salloc);
            auto PtP = spgemm(Pt, *P_res, salloc);
            if (PtP.is_ok()) {
                Array<i64> sub_perm(salloc);
                sym_min_degree_order(*PtP, sub_perm, salloc);
                for (usize k = 0; k < na; ++k) perm_out[pos++] = as<i64>(active_cols[as<usize>(sub_perm[k])]);
            } else {
                for (usize k = 0; k < na; ++k) perm_out[pos++] = as<i64>(active_cols[k]);
            }
        } else {
            for (usize k = 0; k < na; ++k) perm_out[pos++] = as<i64>(active_cols[k]);
        }
    }
    for (usize k = 0; k < dense_cols.size(); ++k) perm_out[pos++] = as<i64>(dense_cols[k]);
    stats_out[3] = i64(0);
}

template <typename T>
DmpermResult dmperm(const SparseMatrix<T>& A, Allocator* alloc) {
    const usize m = A.rows;
    const usize n = A.cols;

    DmpermResult out;
    out.row_match = Array<i64>(m, i64(-1), alloc);
    out.p = Array<i64>(alloc);
    out.q = Array<i64>(alloc);
    out.r = Array<i64>(alloc);
    out.s = Array<i64>(alloc);

    if (m == 0 || n == 0) {
        out.p.resize(m);
        for (usize i = 0; i < m; ++i) out.p[i] = as<i64>(i);
        out.q.resize(n);
        for (usize j = 0; j < n; ++j) out.q[j] = as<i64>(j);
        out.r.push_back(i64(0));
        out.r.push_back(as<i64>(m));
        out.s.push_back(i64(0));
        out.s.push_back(as<i64>(n));
        out.sprank = 0;
        return out;
    }

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* salloc = scratch.allocator();

    // 1. Hopcroft-Karp maximum bipartite matching: match columns 0..n-1 to rows 0..m-1.
    Array<i64> col_match(n, i64(-1), salloc);
    Array<i64> dist_col(n, i64(-1), salloc);
    Array<i64> queue(salloc);
    queue.reserve(n);

    auto bfs = [&]() -> bool {
        queue.resize(0);
        bool found_free_row = false;
        for (usize c = 0; c < n; ++c) {
            if (col_match[c] == i64(-1)) {
                dist_col[c] = i64(0);
                queue.push_back(as<i64>(c));
            } else {
                dist_col[c] = i64(-1);
            }
        }
        usize qh = 0;
        while (qh < queue.size()) {
            const usize c = as<usize>(queue[qh++]);
            const usize sa = as<usize>(A.col_ptr[c]);
            const usize ea = as<usize>(A.col_ptr[c + 1]);
            for (usize p = sa; p < ea; ++p) {
                const usize r = as<usize>(A.row_idx[p]);
                const i64 next_c = out.row_match[r];
                if (next_c == i64(-1)) {
                    found_free_row = true;
                } else if (dist_col[as<usize>(next_c)] == i64(-1)) {
                    dist_col[as<usize>(next_c)] = dist_col[c] + 1;
                    queue.push_back(next_c);
                }
            }
        }
        return found_free_row;
    };

    // Iterative DFS via column iteration pointers for Hopcroft-Karp.
    Array<usize> iter_ptr(n, usize(0), salloc);
    Array<i64> path_col(salloc);
    Array<i64> path_row(salloc);
    auto dfs_hk = [&](usize start_c) -> bool {
        path_col.resize(0);
        path_row.resize(0);
        path_col.push_back(as<i64>(start_c));
        while (!path_col.empty()) {
            const usize c = as<usize>(path_col.back());
            const usize ea = as<usize>(A.col_ptr[c + 1]);
            if (iter_ptr[c] >= ea) {
                dist_col[c] = i64(-1);
                path_col.pop_back();
                if (!path_row.empty()) path_row.pop_back();
                continue;
            }
            const usize p = iter_ptr[c]++;
            const usize r = as<usize>(A.row_idx[p]);
            const i64 mc = out.row_match[r];
            if (mc == i64(-1)) {
                path_row.push_back(as<i64>(r));
                for (usize k = 0; k < path_col.size(); ++k) {
                    const usize cc = as<usize>(path_col[k]);
                    const usize rr = as<usize>(path_row[k]);
                    col_match[cc] = as<i64>(rr);
                    out.row_match[rr] = as<i64>(cc);
                }
                return true;
            }
            if (dist_col[as<usize>(mc)] == dist_col[c] + 1) {
                path_row.push_back(as<i64>(r));
                path_col.push_back(mc);
            }
        }
        return false;
    };

    usize matched = 0;
    while (bfs()) {
        for (usize c = 0; c < n; ++c) iter_ptr[c] = as<usize>(A.col_ptr[c]);
        for (usize c = 0; c < n; ++c) {
            if (col_match[c] == i64(-1) && dfs_hk(c)) ++matched;
        }
    }
    out.sprank = matched;

    // 2. Coarse Dulmage-Mendelsohn decomposition.
    Array<u8> vis_row(m, u8(0), salloc);
    Array<u8> vis_col(n, u8(0), salloc);

    // 2a. Horizontal block (R_H, C_H): alternating BFS from unmatched columns.
    Array<i64> r_h(salloc), c_h(salloc);
    queue.resize(0);
    for (usize c = 0; c < n; ++c) {
        if (col_match[c] == i64(-1)) {
            vis_col[c] = u8(1);
            queue.push_back(as<i64>(c));
        }
    }
    for (usize qh = 0; qh < queue.size(); ++qh) {
        const usize c = as<usize>(queue[qh]);
        c_h.push_back(as<i64>(c));
        const usize sa = as<usize>(A.col_ptr[c]);
        const usize ea = as<usize>(A.col_ptr[c + 1]);
        for (usize p = sa; p < ea; ++p) {
            const usize r = as<usize>(A.row_idx[p]);
            if (vis_row[r] == u8(0)) {
                vis_row[r] = u8(1);
                r_h.push_back(as<i64>(r));
                const i64 mc = out.row_match[r];
                if (mc != i64(-1) && vis_col[as<usize>(mc)] == u8(0)) {
                    vis_col[as<usize>(mc)] = u8(1);
                    queue.push_back(mc);
                }
            }
        }
    }

    // 2b. Vertical block (R_V, C_V): alternating BFS from unmatched rows.
    Array<i64> row_ptr(salloc), row_col_idx(salloc);
    build_row_adj(A, row_ptr, row_col_idx, salloc);

    Array<i64> r_v(salloc), c_v(salloc);
    queue.resize(0);
    for (usize r = 0; r < m; ++r) {
        if (out.row_match[r] == i64(-1)) {
            vis_row[r] = u8(2);
            queue.push_back(as<i64>(r));
        }
    }
    for (usize qh = 0; qh < queue.size(); ++qh) {
        const usize r = as<usize>(queue[qh]);
        r_v.push_back(as<i64>(r));
        const usize sa = as<usize>(row_ptr[r]);
        const usize ea = as<usize>(row_ptr[r + 1]);
        for (usize p = sa; p < ea; ++p) {
            const usize c = as<usize>(row_col_idx[p]);
            if (vis_col[c] == u8(0)) {
                vis_col[c] = u8(2);
                c_v.push_back(as<i64>(c));
                const i64 mr = col_match[c];
                if (mr != i64(-1) && vis_row[as<usize>(mr)] == u8(0)) {
                    vis_row[as<usize>(mr)] = u8(2);
                    queue.push_back(mr);
                }
            }
        }
    }

    // 3. Fine Tarjan SCC decomposition of square core (R_S, C_S).
    Array<i64> r_s(salloc);
    Array<i64> row_to_local(m, i64(-1), salloc);
    for (usize r = 0; r < m; ++r) {
        if (vis_row[r] == u8(0)) {
            row_to_local[r] = as<i64>(r_s.size());
            r_s.push_back(as<i64>(r));
        }
    }

    const usize ks = r_s.size();
    Array<Array<i64>> scc_rows(alloc);
    Array<Array<i64>> scc_cols(alloc);
    if (ks > 0) {
        Array<i64> dfn(ks, i64(-1), salloc);
        Array<i64> low(ks, i64(0), salloc);
        Array<u8> on_stk(ks, u8(0), salloc);
        Array<i64> tj_stk(salloc);
        Array<usize> dfs_u(salloc);
        Array<usize> dfs_edge(salloc);
        tj_stk.reserve(ks);
        dfs_u.reserve(ks);
        dfs_edge.reserve(ks);
        i64 timer = 0;

        for (usize root = 0; root < ks; ++root) {
            if (dfn[root] != i64(-1)) continue;
            dfn[root] = low[root] = timer++;
            tj_stk.push_back(as<i64>(root));
            on_stk[root] = u8(1);
            dfs_u.push_back(root);
            const usize col0 = as<usize>(out.row_match[as<usize>(r_s[root])]);
            dfs_edge.push_back(as<usize>(A.col_ptr[col0]));

            while (!dfs_u.empty()) {
                const usize u = dfs_u.back();
                const usize cu = as<usize>(out.row_match[as<usize>(r_s[u])]);
                const usize ea = as<usize>(A.col_ptr[cu + 1]);
                if (dfs_edge.back() < ea) {
                    const usize p = dfs_edge.back()++;
                    const i64 v_loc = row_to_local[as<usize>(A.row_idx[p])];
                    if (v_loc < 0) continue;
                    const usize v = as<usize>(v_loc);
                    if (dfn[v] == i64(-1)) {
                        dfn[v] = low[v] = timer++;
                        tj_stk.push_back(v_loc);
                        on_stk[v] = u8(1);
                        dfs_u.push_back(v);
                        const usize cv = as<usize>(out.row_match[as<usize>(r_s[v])]);
                        dfs_edge.push_back(as<usize>(A.col_ptr[cv]));
                    } else if (on_stk[v] != u8(0) && dfn[v] < low[u]) {
                        low[u] = dfn[v];
                    }
                } else {
                    if (low[u] == dfn[u]) {
                        Array<i64> br(salloc), bc(salloc);
                        while (true) {
                            const usize w = as<usize>(tj_stk.back());
                            tj_stk.pop_back();
                            on_stk[w] = u8(0);
                            br.push_back(r_s[w]);
                            bc.push_back(out.row_match[as<usize>(r_s[w])]);
                            if (w == u) break;
                        }
                        scc_rows.push_back(keel::move(br));
                        scc_cols.push_back(keel::move(bc));
                    }
                    dfs_u.pop_back();
                    dfs_edge.pop_back();
                    if (!dfs_u.empty()) {
                        const usize par = dfs_u.back();
                        if (low[u] < low[par]) low[par] = low[u];
                    }
                }
            }
        }
    }

    // 4. Assemble p, q, r, s: [H] -> [S blocks] -> [V].
    out.p.reserve(m);
    out.q.reserve(n);
    out.r.push_back(i64(0));
    out.s.push_back(i64(0));

    if (!r_h.empty() || !c_h.empty()) {
        for (usize k = 0; k < r_h.size(); ++k) out.p.push_back(r_h[k]);
        for (usize k = 0; k < c_h.size(); ++k) out.q.push_back(c_h[k]);
        out.r.push_back(as<i64>(out.p.size()));
        out.s.push_back(as<i64>(out.q.size()));
    }
    for (usize b = 0; b < scc_rows.size(); ++b) {
        const auto& br = scc_rows[b];
        const auto& bc = scc_cols[b];
        for (usize k = 0; k < br.size(); ++k) out.p.push_back(br[k]);
        for (usize k = 0; k < bc.size(); ++k) out.q.push_back(bc[k]);
        out.r.push_back(as<i64>(out.p.size()));
        out.s.push_back(as<i64>(out.q.size()));
    }
    if (!r_v.empty() || !c_v.empty()) {
        for (usize k = 0; k < r_v.size(); ++k) out.p.push_back(r_v[k]);
        for (usize k = 0; k < c_v.size(); ++k) out.q.push_back(c_v[k]);
        out.r.push_back(as<i64>(out.p.size()));
        out.s.push_back(as<i64>(out.q.size()));
    }

    return out;
}

#define KEEL_SPARSE_INST_GRAPH(T) \
    template void etree_sym<T>(const SparseMatrix<T>&, Array<i64>&, Allocator*); \
    template void etree_col<T>(const SparseMatrix<T>&, Array<i64>&, Allocator*); \
    template Result<SymbfactResult> symbfact<T>(const SparseMatrix<T>&, SymbfactKind, bool, Allocator*); \
    template void amd_order<T>(const SparseMatrix<T>&, Array<i64>&, Allocator*); \
    template void symamd_order<T>(const SparseMatrix<T>&, Array<i64>&, Allocator*); \
    template void colamd_order<T>(const SparseMatrix<T>&, Array<i64>&, i64[20], Allocator*); \
    template DmpermResult dmperm<T>(const SparseMatrix<T>&, Allocator*)

KEEL_SPARSE_INST_GRAPH(f64);
KEEL_SPARSE_INST_GRAPH(c64);
KEEL_SPARSE_INST_GRAPH(u8);
#undef KEEL_SPARSE_INST_GRAPH

} // namespace keel::sparse
