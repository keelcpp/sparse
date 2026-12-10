#include <keel/sparse.h>

#include <keel/algo.h>
#include <keel/arena.h>

namespace keel::sparse {

namespace {

template <typename T>
[[nodiscard]] constexpr bool is_zero_elem(const T& v) noexcept {
    if constexpr (IsSame<T, c64>) {
        return v.real() == 0.0 && v.imag() == 0.0;
    } else {
        return v == T(0);
    }
}

template <typename T>
[[nodiscard]] constexpr T combine_dup_elem(const T& a, const T& b) noexcept {
    if constexpr (IsSame<T, u8>) {
        return (a != u8(0) || b != u8(0)) ? u8(1) : u8(0);
    } else {
        return a + b;
    }
}

template <typename T>
[[nodiscard]] constexpr T normalize_elem(const T& v) noexcept {
    if constexpr (IsSame<T, u8>) {
        return (v != u8(0)) ? u8(1) : u8(0);
    } else {
        return v;
    }
}

template <typename T>
void sort_col_entries(i64* rows, T* vals, usize len) noexcept {
    if (len <= 1) return;
    // Shell sort / insertion sort hybrid (handles arbitrary column sizes cleanly with O(1) stack).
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

} // namespace

template <typename T>
Result<SparseMatrix<T>> from_triplets(
    usize m, usize n, ArrayRef<i64> rows, ArrayRef<i64> cols, ArrayRef<T> vals,
    bool drop_zeros, Allocator* alloc) {
    const usize k = rows.size();
    if (cols.size() != k || vals.size() != k) {
        return ErrorCode::InvalidArgument;
    }

    const i64 mi = as<i64>(m);
    const i64 ni = as<i64>(n);
    for (usize idx = 0; idx < k; ++idx) {
        if (rows[idx] < i64(0) || rows[idx] >= mi || cols[idx] < i64(0) || cols[idx] >= ni) {
            return ErrorCode::OutOfRange;
        }
    }

    SparseMatrix<T> out(m, n, alloc);
    if (k == 0 || n == 0 || m == 0) {
        return out;
    }

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* salloc = scratch.allocator();

    Array<i64> counts(n + 1, i64(0), salloc);
    for (usize idx = 0; idx < k; ++idx) {
        ++counts[as<usize>(cols[idx]) + 1];
    }
    for (usize j = 0; j < n; ++j) {
        counts[j + 1] += counts[j];
    }

    Array<i64> cursor(n, i64(0), salloc);
    for (usize j = 0; j < n; ++j) cursor[j] = counts[j];

    Array<i64> tmp_rows(k, i64(0), salloc);
    Array<T> tmp_vals(k, T(0), salloc);
    for (usize idx = 0; idx < k; ++idx) {
        const usize c = as<usize>(cols[idx]);
        const usize pos = as<usize>(cursor[c]++);
        tmp_rows[pos] = rows[idx];
        tmp_vals[pos] = normalize_elem(vals[idx]);
    }

    out.row_idx.reserve(k);
    out.values.reserve(k);
    out.col_ptr[0] = i64(0);
    for (usize j = 0; j < n; ++j) {
        const usize start = as<usize>(counts[j]);
        const usize end = as<usize>(counts[j + 1]);
        const usize clen = end - start;
        sort_col_entries(tmp_rows.data() + start, tmp_vals.data() + start, clen);

        usize p = start;
        while (p < end) {
            const i64 r = tmp_rows[p];
            T acc = tmp_vals[p];
            ++p;
            while (p < end && tmp_rows[p] == r) {
                acc = combine_dup_elem(acc, tmp_vals[p]);
                ++p;
            }
            if (!drop_zeros || !is_zero_elem(acc)) {
                out.row_idx.push_back(r);
                out.values.push_back(acc);
            }
        }
        out.col_ptr[j + 1] = as<i64>(out.values.size());
    }
    return out;
}

template <typename T>
Result<SparseMatrix<T>> from_csc(
    usize m, usize n, ArrayRef<i64> col_ptr, ArrayRef<i64> row_idx, ArrayRef<T> vals,
    bool canonicalize, Allocator* alloc) {
    if (col_ptr.size() != n + 1 || row_idx.size() != vals.size()) {
        return ErrorCode::InvalidArgument;
    }
    if (col_ptr[0] != i64(0)) {
        return ErrorCode::InvalidArgument;
    }
    const i64 total_nnz = col_ptr[n];
    if (total_nnz < i64(0) || as<usize>(total_nnz) > row_idx.size()) {
        return ErrorCode::InvalidArgument;
    }
    const i64 mi = as<i64>(m);
    for (usize j = 0; j < n; ++j) {
        if (col_ptr[j + 1] < col_ptr[j]) return ErrorCode::InvalidArgument;
    }
    const usize nnz = as<usize>(total_nnz);
    for (usize idx = 0; idx < nnz; ++idx) {
        if (row_idx[idx] < i64(0) || row_idx[idx] >= mi) return ErrorCode::OutOfRange;
    }

    if (!canonicalize) {
        SparseMatrix<T> out(m, n, alloc);
        for (usize j = 0; j <= n; ++j) out.col_ptr[j] = col_ptr[j];
        out.row_idx.resize(nnz);
        out.values.resize(nnz);
        for (usize idx = 0; idx < nnz; ++idx) {
            out.row_idx[idx] = row_idx[idx];
            out.values[idx] = normalize_elem(vals[idx]);
        }
        return out;
    }

    SparseMatrix<T> out(m, n, alloc);
    out.row_idx.reserve(nnz);
    out.values.reserve(nnz);

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* salloc = scratch.allocator();
    Array<i64> buf_rows(salloc);
    Array<T> buf_vals(salloc);

    out.col_ptr[0] = i64(0);
    for (usize j = 0; j < n; ++j) {
        const usize start = as<usize>(col_ptr[j]);
        const usize end = as<usize>(col_ptr[j + 1]);
        const usize clen = end - start;
        bool sorted = true;
        for (usize p = start + 1; p < end; ++p) {
            if (row_idx[p] <= row_idx[p - 1]) {
                sorted = false;
                break;
            }
        }
        if (sorted) {
            for (usize p = start; p < end; ++p) {
                const T v = normalize_elem(vals[p]);
                if (!is_zero_elem(v)) {
                    out.row_idx.push_back(row_idx[p]);
                    out.values.push_back(v);
                }
            }
        } else {
            buf_rows.resize(clen);
            buf_vals.resize(clen);
            for (usize q = 0; q < clen; ++q) {
                buf_rows[q] = row_idx[start + q];
                buf_vals[q] = normalize_elem(vals[start + q]);
            }
            sort_col_entries(buf_rows.data(), buf_vals.data(), clen);
            usize q = 0;
            while (q < clen) {
                const i64 r = buf_rows[q];
                T acc = buf_vals[q];
                ++q;
                while (q < clen && buf_rows[q] == r) {
                    acc = combine_dup_elem(acc, buf_vals[q]);
                    ++q;
                }
                if (!is_zero_elem(acc)) {
                    out.row_idx.push_back(r);
                    out.values.push_back(acc);
                }
            }
        }
        out.col_ptr[j + 1] = as<i64>(out.values.size());
    }
    return out;
}

template <typename T>
SparseMatrix<T> from_dense(const T* col_major, usize m, usize n, usize ld, Allocator* alloc) {
    SparseMatrix<T> out(m, n, alloc);
    if (m == 0 || n == 0 || col_major == nullptr) return out;
    out.col_ptr[0] = i64(0);
    for (usize j = 0; j < n; ++j) {
        const T* col = col_major + j * ld;
        for (usize i = 0; i < m; ++i) {
            const T v = normalize_elem(col[i]);
            if (!is_zero_elem(v)) {
                out.row_idx.push_back(as<i64>(i));
                out.values.push_back(v);
            }
        }
        out.col_ptr[j + 1] = as<i64>(out.values.size());
    }
    return out;
}

template <typename T>
void to_dense(const SparseMatrix<T>& A, T* out_col_major, usize ld) noexcept {
    if (out_col_major == nullptr || A.rows == 0 || A.cols == 0) return;
    for (usize j = 0; j < A.cols; ++j) {
        T* col = out_col_major + j * ld;
        for (usize i = 0; i < A.rows; ++i) col[i] = T(0);
        const usize start = as<usize>(A.col_ptr[j]);
        const usize end = as<usize>(A.col_ptr[j + 1]);
        for (usize p = start; p < end; ++p) {
            col[as<usize>(A.row_idx[p])] = A.values[p];
        }
    }
}

template <typename T>
SparseMatrix<T> eye(usize m, usize n, Allocator* alloc) {
    SparseMatrix<T> out(m, n, alloc);
    const usize d = (m < n) ? m : n;
    out.row_idx.resize(d);
    out.values.resize(d);
    for (usize j = 0; j < d; ++j) {
        out.col_ptr[j] = as<i64>(j);
        out.row_idx[j] = as<i64>(j);
        out.values[j] = T(1);
    }
    for (usize j = d; j <= n; ++j) {
        out.col_ptr[j] = as<i64>(d);
    }
    return out;
}

template <typename T>
SparseMatrix<f64> ones_pattern(const SparseMatrix<T>& A, Allocator* alloc) {
    SparseMatrix<f64> out(A.rows, A.cols, alloc);
    const usize nnz = A.values.size();
    out.row_idx.reserve(nnz);
    out.values.reserve(nnz);
    out.col_ptr[0] = i64(0);
    for (usize j = 0; j < A.cols; ++j) {
        const usize start = as<usize>(A.col_ptr[j]);
        const usize end = as<usize>(A.col_ptr[j + 1]);
        for (usize p = start; p < end; ++p) {
            if (!is_zero_elem(A.values[p])) {
                out.row_idx.push_back(A.row_idx[p]);
                out.values.push_back(1.0);
            }
        }
        out.col_ptr[j + 1] = as<i64>(out.values.size());
    }
    return out;
}

template <typename T>
Result<SparseMatrix<T>> from_diags(
    const T* B, usize bm, usize bn, ArrayRef<i64> diags, usize m, usize n, Allocator* alloc) {
    if (m == 0 || n == 0 || diags.empty() || bn == 0 || bm == 0 || B == nullptr) {
        return SparseMatrix<T>(m, n, alloc);
    }

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* salloc = scratch.allocator();

    const usize num_d = (diags.size() < bn) ? diags.size() : bn;
    Array<i64> rows(salloc);
    Array<i64> cols(salloc);
    Array<T> vals(salloc);
    const i64 mi = as<i64>(m);
    const i64 ni = as<i64>(n);
    const i64 bmi = as<i64>(bm);

    for (usize dc = 0; dc < num_d; ++dc) {
        const i64 k = diags[dc];
        const i64 i_start = (k < 0) ? -k : i64(0);
        const i64 i_end_a = mi - 1;
        const i64 i_end_b = ni - 1 - k;
        const i64 i_end = (i_end_a < i_end_b) ? i_end_a : i_end_b;
        for (i64 i = i_start; i <= i_end; ++i) {
            const i64 j = i + k;
            const i64 row_b = (mi >= ni) ? j : i;
            if (row_b >= i64(0) && row_b < bmi) {
                const T v = normalize_elem(B[as<usize>(row_b) + dc * bm]);
                if (!is_zero_elem(v)) {
                    rows.push_back(i);
                    cols.push_back(j);
                    vals.push_back(v);
                }
            }
        }
    }

    return from_triplets<T>(
        m, n, ArrayRef<i64>(rows.data(), rows.size()),
        ArrayRef<i64>(cols.data(), cols.size()),
        ArrayRef<T>(vals.data(), vals.size()), true, alloc);
}

template <typename T>
void find_triplets(const SparseMatrix<T>& A, Array<i64>& rows_out, Array<i64>& cols_out, Array<T>& vals_out) {
    const usize nnz = A.values.size();
    rows_out.reserve(nnz);
    cols_out.reserve(nnz);
    vals_out.reserve(nnz);
    rows_out.clear();
    cols_out.clear();
    vals_out.clear();

    for (usize j = 0; j < A.cols; ++j) {
        const usize start = as<usize>(A.col_ptr[j]);
        const usize end = as<usize>(A.col_ptr[j + 1]);
        for (usize p = start; p < end; ++p) {
            if (!is_zero_elem(A.values[p])) {
                rows_out.push_back(A.row_idx[p]);
                cols_out.push_back(as<i64>(j));
                vals_out.push_back(A.values[p]);
            }
        }
    }
}

template <typename Dst, typename Src>
SparseMatrix<Dst> cast(const SparseMatrix<Src>& A, Allocator* alloc) {
    SparseMatrix<Dst> out(A.rows, A.cols, alloc);
    out.row_idx.reserve(A.values.size());
    out.values.reserve(A.values.size());
    out.col_ptr[0] = i64(0);

    for (usize j = 0; j < A.cols; ++j) {
        const usize start = as<usize>(A.col_ptr[j]);
        const usize end = as<usize>(A.col_ptr[j + 1]);
        for (usize p = start; p < end; ++p) {
            const Src s = A.values[p];
            Dst d{};
            if constexpr (IsSame<Dst, Src>) {
                d = s;
            } else if constexpr (IsSame<Dst, c64>) {
                if constexpr (IsSame<Src, u8>) {
                    d = c64((s != u8(0)) ? 1.0 : 0.0, 0.0);
                } else {
                    d = c64(as<f64>(s), 0.0);
                }
            } else if constexpr (IsSame<Dst, f64>) {
                if constexpr (IsSame<Src, c64>) {
                    d = s.real();
                } else if constexpr (IsSame<Src, u8>) {
                    d = (s != u8(0)) ? 1.0 : 0.0;
                } else {
                    d = as<f64>(s);
                }
            } else { // Dst is u8
                if constexpr (IsSame<Src, c64>) {
                    d = (s.real() != 0.0 || s.imag() != 0.0) ? u8(1) : u8(0);
                } else {
                    d = (s != Src(0)) ? u8(1) : u8(0);
                }
            }
            if (!is_zero_elem(d)) {
                out.row_idx.push_back(A.row_idx[p]);
                out.values.push_back(d);
            }
        }
        out.col_ptr[j + 1] = as<i64>(out.values.size());
    }
    return out;
}

template <typename T>
Array<i64> nonzero_diags(const SparseMatrix<T>& A, Allocator* alloc) {
    Array<i64> out(alloc);
    if (A.rows == 0 || A.cols == 0 || A.values.empty()) return out;

    ArenaTemp scratch = get_scratch(alloc);
    Array<i64> tmp(scratch.allocator());
    tmp.reserve(A.values.size());
    for (usize j = 0; j < A.cols; ++j) {
        const i64 jc = as<i64>(j);
        const usize sa = as<usize>(A.col_ptr[j]);
        const usize ea = as<usize>(A.col_ptr[j + 1]);
        for (usize p = sa; p < ea; ++p) {
            if (!is_zero_elem(A.values[p])) {
                tmp.push_back(jc - A.row_idx[p]);
            }
        }
    }
    if (tmp.empty()) return out;

    keel::sort(tmp.data(), tmp.size());
    out.reserve(tmp.size());
    i64 prev = tmp[0];
    out.push_back(prev);
    for (usize k = 1; k < tmp.size(); ++k) {
        if (tmp[k] != prev) {
            prev = tmp[k];
            out.push_back(prev);
        }
    }
    return out;
}

template <typename T>
void extract_diags(
    const SparseMatrix<T>& A, ArrayRef<i64> diags, T* B_col_major, usize b_rows, Allocator* alloc) {
    if (B_col_major == nullptr || b_rows == 0 || diags.empty()) return;
    const usize nd = diags.size();
    for (usize dc = 0; dc < nd; ++dc) {
        T* bcol = B_col_major + dc * b_rows;
        for (usize r = 0; r < b_rows; ++r) bcol[r] = T(0);
    }
    if (A.rows == 0 || A.cols == 0 || A.values.empty()) return;

    struct DiagSlot {
        i64 d;
        usize col;
    };
    ArenaTemp scratch = get_scratch(alloc);
    Array<DiagSlot> d_slots(scratch.allocator());
    d_slots.reserve(nd);
    for (usize dc = 0; dc < nd; ++dc) {
        d_slots.push_back(DiagSlot{diags[dc], dc});
    }
    keel::sort(d_slots.data(), nd, [](const DiagSlot& a, const DiagSlot& b) { return a.d < b.d; });
    const ArrayRef<DiagSlot> d_ref(d_slots.data(), nd);

    for (usize j = 0; j < A.cols; ++j) {
        const i64 jc = as<i64>(j);
        const usize sa = as<usize>(A.col_ptr[j]);
        const usize ea = as<usize>(A.col_ptr[j + 1]);
        for (usize p = sa; p < ea; ++p) {
            if (is_zero_elem(A.values[p])) continue;
            const i64 r = A.row_idx[p];
            const usize rb = (A.rows >= A.cols) ? j : as<usize>(r);
            if (rb >= b_rows) continue;
            const i64 d = jc - r;
            usize pos = keel::lower_bound(d_ref, d, [](const DiagSlot& s, i64 key) { return s.d < key; });
            while (pos < nd && d_slots[pos].d == d) {
                B_col_major[rb + d_slots[pos].col * b_rows] = A.values[p];
                ++pos;
            }
        }
    }
}

template <typename T>
Result<SparseMatrix<T>> replace_diags(
    const SparseMatrix<T>& A, const T* B_col_major, usize bm, usize bn, ArrayRef<i64> diags,
    Allocator* alloc) {
    if (bn != diags.size() || (bm > 0 && bn > 0 && B_col_major == nullptr)) {
        return ErrorCode::InvalidArgument;
    }
    if (diags.empty() || A.rows == 0 || A.cols == 0) {
        SparseMatrix<T> out(alloc);
        out.rows = A.rows;
        out.cols = A.cols;
        out.col_ptr = A.col_ptr.clone(alloc);
        out.row_idx = A.row_idx.clone(alloc);
        out.values = A.values.clone(alloc);
        return out;
    }

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* salloc = scratch.allocator();

    auto d_res = from_diags<T>(B_col_major, bm, bn, diags, A.rows, A.cols, salloc);
    if (!d_res.is_ok()) return d_res.error();
    const SparseMatrix<T>& D = *d_res;

    Array<i64> sorted_d(diags, salloc);
    keel::sort(sorted_d.data(), sorted_d.size());
    const ArrayRef<i64> sd_ref(sorted_d.data(), sorted_d.size());

    SparseMatrix<T> out(A.rows, A.cols, alloc);
    out.row_idx.reserve(A.values.size() + D.values.size());
    out.values.reserve(A.values.size() + D.values.size());
    out.col_ptr[0] = i64(0);

    for (usize j = 0; j < A.cols; ++j) {
        const i64 jc = as<i64>(j);
        usize pa = as<usize>(A.col_ptr[j]);
        const usize ea = as<usize>(A.col_ptr[j + 1]);
        usize pd = as<usize>(D.col_ptr[j]);
        const usize ed = as<usize>(D.col_ptr[j + 1]);

        auto skip_a = [&]() {
            while (pa < ea) {
                if (is_zero_elem(A.values[pa]) ||
                    keel::binary_search(sd_ref, jc - A.row_idx[pa])) {
                    ++pa;
                } else {
                    break;
                }
            }
        };

        skip_a();
        while (pa < ea && pd < ed) {
            const i64 ra = A.row_idx[pa];
            const i64 rd = D.row_idx[pd];
            if (ra < rd) {
                out.row_idx.push_back(ra);
                out.values.push_back(A.values[pa++]);
                skip_a();
            } else if (rd < ra) {
                out.row_idx.push_back(rd);
                out.values.push_back(D.values[pd++]);
            } else {
                out.row_idx.push_back(rd);
                out.values.push_back(D.values[pd++]);
                ++pa;
                skip_a();
            }
        }
        while (pa < ea) {
            out.row_idx.push_back(A.row_idx[pa]);
            out.values.push_back(A.values[pa++]);
            skip_a();
        }
        while (pd < ed) {
            out.row_idx.push_back(D.row_idx[pd]);
            out.values.push_back(D.values[pd++]);
        }
        out.col_ptr[j + 1] = as<i64>(out.values.size());
    }
    return out;
}

template <typename T>
SparseMatrix<T> diag_from_vec(usize vec_len, const T* vals, i64 k, Allocator* alloc) {
    const usize col_off = (k > 0) ? as<usize>(k) : usize(0);
    const usize row_off = (k < 0) ? as<usize>(-k) : usize(0);
    const usize m = vec_len + col_off + row_off;
    SparseMatrix<T> out(m, m, alloc);
    if (vec_len == 0 || vals == nullptr) return out;

    out.row_idx.reserve(vec_len);
    out.values.reserve(vec_len);
    for (usize idx = 0; idx < vec_len; ++idx) {
        const usize col = idx + col_off;
        out.col_ptr[col] = as<i64>(out.values.size());
        const T v = normalize_elem(vals[idx]);
        if (!is_zero_elem(v)) {
            out.row_idx.push_back(as<i64>(idx + row_off));
            out.values.push_back(v);
        }
    }
    for (usize j = vec_len + col_off; j <= m; ++j) {
        out.col_ptr[j] = as<i64>(out.values.size());
    }
    return out;
}

template <typename T>
SparseMatrix<T> diag_from_sparse_vec(const SparseMatrix<T>& A, i64 k, Allocator* alloc) {
    if (A.rows == 0 && A.cols == 0) {
        return SparseMatrix<T>(0, 0, alloc);
    }
    if (A.rows > 1 && A.cols > 1) {
        return SparseMatrix<T>(0, 0, alloc);
    }
    const usize vec_len = (A.rows == 1) ? A.cols : A.rows;
    const usize col_off = (k > 0) ? as<usize>(k) : usize(0);
    const usize row_off = (k < 0) ? as<usize>(-k) : usize(0);
    const usize m = vec_len + col_off + row_off;
    SparseMatrix<T> out(m, m, alloc);
    if (vec_len == 0 || A.values.empty()) return out;

    out.row_idx.reserve(A.values.size());
    out.values.reserve(A.values.size());

    if (A.rows == 1) {
        for (usize j = 0; j < vec_len; ++j) {
            const usize dst_col = j + col_off;
            out.col_ptr[dst_col] = as<i64>(out.values.size());
            const usize sa = as<usize>(A.col_ptr[j]);
            const usize ea = as<usize>(A.col_ptr[j + 1]);
            for (usize p = sa; p < ea; ++p) {
                const T v = normalize_elem(A.values[p]);
                if (!is_zero_elem(v)) {
                    out.row_idx.push_back(as<i64>(j + row_off));
                    out.values.push_back(v);
                }
            }
        }
        for (usize j = vec_len + col_off; j <= m; ++j) {
            out.col_ptr[j] = as<i64>(out.values.size());
        }
    } else {
        usize cur_col = 0;
        const usize sa = as<usize>(A.col_ptr[0]);
        const usize ea = as<usize>(A.col_ptr[1]);
        for (usize p = sa; p < ea; ++p) {
            const T v = normalize_elem(A.values[p]);
            if (is_zero_elem(v)) continue;
            const usize idx = as<usize>(A.row_idx[p]);
            const usize dst_col = idx + col_off;
            while (cur_col <= dst_col) {
                out.col_ptr[cur_col++] = as<i64>(out.values.size());
            }
            out.row_idx.push_back(as<i64>(idx + row_off));
            out.values.push_back(v);
        }
        while (cur_col <= m) {
            out.col_ptr[cur_col++] = as<i64>(out.values.size());
        }
    }
    return out;
}

template <typename T>
SparseMatrix<T> diag_extract(const SparseMatrix<T>& A, i64 k, Allocator* alloc) {
    if (A.rows == 0 && A.cols == 0) {
        return SparseMatrix<T>(0, 0, alloc);
    }
    usize len = 0;
    if (k >= 0) {
        const usize uk = as<usize>(k);
        len = (uk < A.cols) ? keel::min(A.rows, A.cols - uk) : usize(0);
    } else {
        const usize uk = as<usize>(-k);
        len = (uk < A.rows) ? keel::min(A.rows - uk, A.cols) : usize(0);
    }

    SparseMatrix<T> out(len, 1, alloc);
    if (len == 0 || A.values.empty()) return out;

    const usize col_off = (k > 0) ? as<usize>(k) : usize(0);
    const usize row_off = (k < 0) ? as<usize>(-k) : usize(0);
    out.col_ptr[0] = i64(0);
    for (usize idx = 0; idx < len; ++idx) {
        const i64 rr = as<i64>(idx + row_off);
        const usize cc = idx + col_off;
        const usize sa = as<usize>(A.col_ptr[cc]);
        const usize ea = as<usize>(A.col_ptr[cc + 1]);
        if (sa < ea) {
            const ArrayRef<i64> col_rows(A.row_idx.data() + sa, ea - sa);
            const usize off = keel::lower_bound(col_rows, rr);
            if (off < col_rows.size() && col_rows[off] == rr) {
                const T v = normalize_elem(A.values[sa + off]);
                if (!is_zero_elem(v)) {
                    out.row_idx.push_back(as<i64>(idx));
                    out.values.push_back(v);
                }
            }
        }
    }
    out.col_ptr[1] = as<i64>(out.values.size());
    return out;
}

template <typename Dst, typename Src>
Result<SparseMatrix<Dst>> replace_nz_values(
    const SparseMatrix<Src>& pattern, ArrayRef<Dst> nz_vals, Allocator* alloc) {
    usize nnz_expected = 0;
    for (usize p = 0; p < pattern.values.size(); ++p) {
        if (!is_zero_elem(pattern.values[p])) ++nnz_expected;
    }
    if (nz_vals.size() != nnz_expected) {
        return ErrorCode::InvalidArgument;
    }

    SparseMatrix<Dst> out(pattern.rows, pattern.cols, alloc);
    out.row_idx.reserve(nnz_expected);
    out.values.reserve(nnz_expected);
    out.col_ptr[0] = i64(0);

    usize k = 0;
    for (usize j = 0; j < pattern.cols; ++j) {
        const usize sa = as<usize>(pattern.col_ptr[j]);
        const usize ea = as<usize>(pattern.col_ptr[j + 1]);
        for (usize p = sa; p < ea; ++p) {
            if (!is_zero_elem(pattern.values[p])) {
                const Dst v = normalize_elem(nz_vals[k++]);
                if (!is_zero_elem(v)) {
                    out.row_idx.push_back(pattern.row_idx[p]);
                    out.values.push_back(v);
                }
            }
        }
        out.col_ptr[j + 1] = as<i64>(out.values.size());
    }
    return out;
}

SparseMatrix<f64> accum_div_counts(
    const SparseMatrix<f64>& sum_mat, const SparseMatrix<f64>& count_mat, Allocator* alloc) {
    if (sum_mat.rows != count_mat.rows || sum_mat.cols != count_mat.cols) {
        return SparseMatrix<f64>(sum_mat.rows, sum_mat.cols, alloc);
    }
    SparseMatrix<f64> out(sum_mat.rows, sum_mat.cols, alloc);
    out.row_idx.reserve(sum_mat.values.size());
    out.values.reserve(sum_mat.values.size());
    out.col_ptr[0] = i64(0);

    for (usize j = 0; j < sum_mat.cols; ++j) {
        usize ps = as<usize>(sum_mat.col_ptr[j]);
        const usize es = as<usize>(sum_mat.col_ptr[j + 1]);
        usize pc = as<usize>(count_mat.col_ptr[j]);
        const usize ec = as<usize>(count_mat.col_ptr[j + 1]);
        while (ps < es && pc < ec) {
            const i64 rs = sum_mat.row_idx[ps];
            const i64 rc = count_mat.row_idx[pc];
            if (rs == rc) {
                const f64 cnt = count_mat.values[pc];
                const f64 v = (cnt != 0.0) ? (sum_mat.values[ps] / cnt) : sum_mat.values[ps];
                if (!is_zero_elem(v)) {
                    out.row_idx.push_back(rs);
                    out.values.push_back(v);
                }
                ++ps;
                ++pc;
            } else if (rs < rc) {
                if (!is_zero_elem(sum_mat.values[ps])) {
                    out.row_idx.push_back(rs);
                    out.values.push_back(sum_mat.values[ps]);
                }
                ++ps;
            } else {
                ++pc;
            }
        }
        while (ps < es) {
            if (!is_zero_elem(sum_mat.values[ps])) {
                out.row_idx.push_back(sum_mat.row_idx[ps]);
                out.values.push_back(sum_mat.values[ps]);
            }
            ++ps;
        }
        out.col_ptr[j + 1] = as<i64>(out.values.size());
    }
    return out;
}

#define KEEL_SPARSE_INST_CORE(T) \
    template Result<SparseMatrix<T>> from_triplets<T>(usize, usize, ArrayRef<i64>, ArrayRef<i64>, ArrayRef<T>, bool, Allocator*); \
    template Result<SparseMatrix<T>> from_csc<T>(usize, usize, ArrayRef<i64>, ArrayRef<i64>, ArrayRef<T>, bool, Allocator*); \
    template SparseMatrix<T> from_dense<T>(const T*, usize, usize, usize, Allocator*); \
    template void to_dense<T>(const SparseMatrix<T>&, T*, usize) noexcept; \
    template SparseMatrix<T> eye<T>(usize, usize, Allocator*); \
    template SparseMatrix<f64> ones_pattern<T>(const SparseMatrix<T>&, Allocator*); \
    template Result<SparseMatrix<T>> from_diags<T>(const T*, usize, usize, ArrayRef<i64>, usize, usize, Allocator*); \
    template void find_triplets<T>(const SparseMatrix<T>&, Array<i64>&, Array<i64>&, Array<T>&); \
    template Array<i64> nonzero_diags<T>(const SparseMatrix<T>&, Allocator*); \
    template void extract_diags<T>(const SparseMatrix<T>&, ArrayRef<i64>, T*, usize, Allocator*); \
    template Result<SparseMatrix<T>> replace_diags<T>(const SparseMatrix<T>&, const T*, usize, usize, ArrayRef<i64>, Allocator*); \
    template SparseMatrix<T> diag_from_vec<T>(usize, const T*, i64, Allocator*); \
    template SparseMatrix<T> diag_from_sparse_vec<T>(const SparseMatrix<T>&, i64, Allocator*); \
    template SparseMatrix<T> diag_extract<T>(const SparseMatrix<T>&, i64, Allocator*)

KEEL_SPARSE_INST_CORE(f64);
KEEL_SPARSE_INST_CORE(c64);
KEEL_SPARSE_INST_CORE(u8);
#undef KEEL_SPARSE_INST_CORE

template SparseMatrix<f64> cast<f64, f64>(const SparseMatrix<f64>&, Allocator*);
template SparseMatrix<f64> cast<f64, c64>(const SparseMatrix<c64>&, Allocator*);
template SparseMatrix<f64> cast<f64, u8>(const SparseMatrix<u8>&, Allocator*);
template SparseMatrix<c64> cast<c64, f64>(const SparseMatrix<f64>&, Allocator*);
template SparseMatrix<c64> cast<c64, c64>(const SparseMatrix<c64>&, Allocator*);
template SparseMatrix<c64> cast<c64, u8>(const SparseMatrix<u8>&, Allocator*);
template SparseMatrix<u8>  cast<u8, f64>(const SparseMatrix<f64>&, Allocator*);
template SparseMatrix<u8>  cast<u8, c64>(const SparseMatrix<c64>&, Allocator*);
template SparseMatrix<u8>  cast<u8, u8>(const SparseMatrix<u8>&, Allocator*);

template Result<SparseMatrix<f64>> replace_nz_values<f64, f64>(const SparseMatrix<f64>&, ArrayRef<f64>, Allocator*);
template Result<SparseMatrix<f64>> replace_nz_values<f64, c64>(const SparseMatrix<c64>&, ArrayRef<f64>, Allocator*);
template Result<SparseMatrix<f64>> replace_nz_values<f64, u8>(const SparseMatrix<u8>&, ArrayRef<f64>, Allocator*);
template Result<SparseMatrix<c64>> replace_nz_values<c64, f64>(const SparseMatrix<f64>&, ArrayRef<c64>, Allocator*);
template Result<SparseMatrix<c64>> replace_nz_values<c64, c64>(const SparseMatrix<c64>&, ArrayRef<c64>, Allocator*);
template Result<SparseMatrix<c64>> replace_nz_values<c64, u8>(const SparseMatrix<u8>&, ArrayRef<c64>, Allocator*);
template Result<SparseMatrix<u8>>  replace_nz_values<u8, f64>(const SparseMatrix<f64>&, ArrayRef<u8>, Allocator*);
template Result<SparseMatrix<u8>>  replace_nz_values<u8, c64>(const SparseMatrix<c64>&, ArrayRef<u8>, Allocator*);
template Result<SparseMatrix<u8>>  replace_nz_values<u8, u8>(const SparseMatrix<u8>&, ArrayRef<u8>, Allocator*);

} // namespace keel::sparse
