#include <keel/sparse.h>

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

#define KEEL_SPARSE_INST_CORE(T) \
    template Result<SparseMatrix<T>> from_triplets<T>(usize, usize, ArrayRef<i64>, ArrayRef<i64>, ArrayRef<T>, bool, Allocator*); \
    template Result<SparseMatrix<T>> from_csc<T>(usize, usize, ArrayRef<i64>, ArrayRef<i64>, ArrayRef<T>, bool, Allocator*); \
    template SparseMatrix<T> from_dense<T>(const T*, usize, usize, usize, Allocator*); \
    template void to_dense<T>(const SparseMatrix<T>&, T*, usize) noexcept; \
    template SparseMatrix<T> eye<T>(usize, usize, Allocator*); \
    template SparseMatrix<f64> ones_pattern<T>(const SparseMatrix<T>&, Allocator*); \
    template Result<SparseMatrix<T>> from_diags<T>(const T*, usize, usize, ArrayRef<i64>, usize, usize, Allocator*); \
    template void find_triplets<T>(const SparseMatrix<T>&, Array<i64>&, Array<i64>&, Array<T>&)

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

} // namespace keel::sparse
