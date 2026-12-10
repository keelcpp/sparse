#include <keel/sparse.h>

#include <keel/arena.h>

namespace keel::sparse {

namespace {

template <typename T>
[[nodiscard]] constexpr bool is_zero_val(const T& v) noexcept {
    if constexpr (IsSame<T, c64>) {
        return v.real() == 0.0 && v.imag() == 0.0;
    } else {
        return v == T(0);
    }
}

template <typename T>
[[nodiscard]] constexpr T conj_if(const T& v, bool do_conj) noexcept {
    if constexpr (IsSame<T, c64>) {
        return do_conj ? keel::conj(v) : v;
    } else {
        (void)do_conj;
        return v;
    }
}

template <typename T>
[[nodiscard]] constexpr T elem_add(const T& a, const T& b) noexcept {
    if constexpr (IsSame<T, u8>) {
        return (a != u8(0) || b != u8(0)) ? u8(1) : u8(0);
    } else {
        return a + b;
    }
}

template <typename T>
[[nodiscard]] constexpr T elem_mul(const T& a, const T& b) noexcept {
    if constexpr (IsSame<T, u8>) {
        return (a != u8(0) && b != u8(0)) ? u8(1) : u8(0);
    } else {
        return a * b;
    }
}

template <typename T>
[[nodiscard]] constexpr bool val_is_finite(const T& v) noexcept {
    if constexpr (IsSame<T, c64>) {
        return keel::is_finite(v.real()) && keel::is_finite(v.imag());
    } else if constexpr (IsSame<T, f64>) {
        return keel::is_finite(v);
    } else {
        (void)v;
        return true;
    }
}

template <typename T>
void sort_col_idx_val(i64* rows, T* vals, usize len) noexcept {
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

} // namespace

template <typename T>
SparseMatrix<T> transpose(const SparseMatrix<T>& A, bool conj, Allocator* alloc) {
    SparseMatrix<T> out(A.cols, A.rows, alloc);
    const usize nnz = A.values.size();
    if (nnz == 0) return out;

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* salloc = scratch.allocator();

    Array<i64> counts(A.rows, i64(0), salloc);
    for (usize p = 0; p < nnz; ++p) {
        ++counts[as<usize>(A.row_idx[p])];
    }
    out.col_ptr[0] = i64(0);
    for (usize i = 0; i < A.rows; ++i) {
        out.col_ptr[i + 1] = out.col_ptr[i] + counts[i];
    }

    Array<i64> cursor(A.rows, i64(0), salloc);
    for (usize i = 0; i < A.rows; ++i) cursor[i] = out.col_ptr[i];

    out.row_idx.resize(nnz);
    out.values.resize(nnz);
    // Iterating columns j = 0 .. A.cols-1 in ascending order inserts row indices `j` naturally sorted!
    for (usize j = 0; j < A.cols; ++j) {
        const usize start = as<usize>(A.col_ptr[j]);
        const usize end = as<usize>(A.col_ptr[j + 1]);
        for (usize p = start; p < end; ++p) {
            const usize r = as<usize>(A.row_idx[p]);
            const usize dst = as<usize>(cursor[r]++);
            out.row_idx[dst] = as<i64>(j);
            out.values[dst] = conj_if(A.values[p], conj);
        }
    }
    return out;
}

template <typename T>
SparseMatrix<T> scale(const SparseMatrix<T>& A, T alpha, Allocator* alloc) {
    if (is_zero_val(alpha)) {
        return SparseMatrix<T>(A.rows, A.cols, alloc);
    }
    if constexpr (IsSame<T, u8>) {
        // Logical scaling by non-zero u8 (1) returns exact copy (dropping any zero entries).
        return cast<u8, u8>(A, alloc);
    } else {
        SparseMatrix<T> out(A.rows, A.cols, alloc);
        const usize nnz = A.values.size();
        out.row_idx.reserve(nnz);
        out.values.reserve(nnz);
        out.col_ptr[0] = i64(0);
        for (usize j = 0; j < A.cols; ++j) {
            const usize start = as<usize>(A.col_ptr[j]);
            const usize end = as<usize>(A.col_ptr[j + 1]);
            for (usize p = start; p < end; ++p) {
                const T v = A.values[p] * alpha;
                if (!is_zero_val(v)) {
                    out.row_idx.push_back(A.row_idx[p]);
                    out.values.push_back(v);
                }
            }
            out.col_ptr[j + 1] = as<i64>(out.values.size());
        }
        return out;
    }
}

template <typename T>
Result<SparseMatrix<T>> add(
    const SparseMatrix<T>& A, T alpha, const SparseMatrix<T>& B, T beta, Allocator* alloc) {
    if (A.rows != B.rows || A.cols != B.cols) {
        return ErrorCode::InvalidArgument;
    }
    SparseMatrix<T> out(A.rows, A.cols, alloc);
    out.row_idx.reserve(A.values.size() + B.values.size());
    out.values.reserve(A.values.size() + B.values.size());
    out.col_ptr[0] = i64(0);

    for (usize j = 0; j < A.cols; ++j) {
        usize pa = as<usize>(A.col_ptr[j]);
        const usize ea = as<usize>(A.col_ptr[j + 1]);
        usize pb = as<usize>(B.col_ptr[j]);
        const usize eb = as<usize>(B.col_ptr[j + 1]);

        while (pa < ea && pb < eb) {
            const i64 ra = A.row_idx[pa];
            const i64 rb = B.row_idx[pb];
            if (ra < rb) {
                const T v = elem_mul(alpha, A.values[pa++]);
                if (!is_zero_val(v)) {
                    out.row_idx.push_back(ra);
                    out.values.push_back(v);
                }
            } else if (rb < ra) {
                const T v = elem_mul(beta, B.values[pb++]);
                if (!is_zero_val(v)) {
                    out.row_idx.push_back(rb);
                    out.values.push_back(v);
                }
            } else {
                const T v = elem_add(elem_mul(alpha, A.values[pa++]), elem_mul(beta, B.values[pb++]));
                if (!is_zero_val(v)) {
                    out.row_idx.push_back(ra);
                    out.values.push_back(v);
                }
            }
        }
        while (pa < ea) {
            const i64 ra = A.row_idx[pa];
            const T v = elem_mul(alpha, A.values[pa++]);
            if (!is_zero_val(v)) {
                out.row_idx.push_back(ra);
                out.values.push_back(v);
            }
        }
        while (pb < eb) {
            const i64 rb = B.row_idx[pb];
            const T v = elem_mul(beta, B.values[pb++]);
            if (!is_zero_val(v)) {
                out.row_idx.push_back(rb);
                out.values.push_back(v);
            }
        }
        out.col_ptr[j + 1] = as<i64>(out.values.size());
    }
    return out;
}

template <typename T>
Result<SparseMatrix<T>> ewise_mul(
    const SparseMatrix<T>& A, const SparseMatrix<T>& B, Allocator* alloc) {
    if (A.rows != B.rows || A.cols != B.cols) {
        return ErrorCode::InvalidArgument;
    }
    SparseMatrix<T> out(A.rows, A.cols, alloc);
    const usize max_nz = (A.values.size() < B.values.size()) ? A.values.size() : B.values.size();
    out.row_idx.reserve(max_nz);
    out.values.reserve(max_nz);
    out.col_ptr[0] = i64(0);

    for (usize j = 0; j < A.cols; ++j) {
        usize pa = as<usize>(A.col_ptr[j]);
        const usize ea = as<usize>(A.col_ptr[j + 1]);
        usize pb = as<usize>(B.col_ptr[j]);
        const usize eb = as<usize>(B.col_ptr[j + 1]);
        while (pa < ea && pb < eb) {
            const i64 ra = A.row_idx[pa];
            const i64 rb = B.row_idx[pb];
            if (ra < rb) {
                ++pa;
            } else if (rb < ra) {
                ++pb;
            } else {
                const T v = elem_mul(A.values[pa++], B.values[pb++]);
                if (!is_zero_val(v)) {
                    out.row_idx.push_back(ra);
                    out.values.push_back(v);
                }
            }
        }
        out.col_ptr[j + 1] = as<i64>(out.values.size());
    }
    return out;
}

template <typename T>
Result<SparseMatrix<T>> ewise_mul_dense(
    const SparseMatrix<T>& A, const T* B, usize bm, usize bn, usize ld, Allocator* alloc) {
    if (A.rows != bm || A.cols != bn || (bm > 0 && bn > 0 && B == nullptr)) {
        return ErrorCode::InvalidArgument;
    }
    SparseMatrix<T> out(A.rows, A.cols, alloc);
    if (A.rows == 0 || A.cols == 0) return out;
    out.row_idx.reserve(A.values.size());
    out.values.reserve(A.values.size());
    out.col_ptr[0] = i64(0);

    if constexpr (IsSame<T, u8>) {
        for (usize j = 0; j < A.cols; ++j) {
            const u8* bcol = B + j * ld;
            const usize start = as<usize>(A.col_ptr[j]);
            const usize end = as<usize>(A.col_ptr[j + 1]);
            for (usize p = start; p < end; ++p) {
                const i64 r = A.row_idx[p];
                if (A.values[p] != u8(0) && bcol[as<usize>(r)] != u8(0)) {
                    out.row_idx.push_back(r);
                    out.values.push_back(u8(1));
                }
            }
            out.col_ptr[j + 1] = as<i64>(out.values.size());
        }
        return out;
    } else {
        for (usize j = 0; j < A.cols; ++j) {
            const T* bcol = B + j * ld;
            usize pa = as<usize>(A.col_ptr[j]);
            const usize ea = as<usize>(A.col_ptr[j + 1]);
            for (usize i = 0; i < A.rows; ++i) {
                const i64 ri = as<i64>(i);
                const T bv = bcol[i];
                if (pa < ea && A.row_idx[pa] == ri) {
                    const T prod = A.values[pa++] * bv;
                    if (!is_zero_val(prod)) {
                        out.row_idx.push_back(ri);
                        out.values.push_back(prod);
                    }
                } else if (!val_is_finite(bv)) {
                    out.row_idx.push_back(ri);
                    out.values.push_back(T(0) * bv);
                }
            }
            out.col_ptr[j + 1] = as<i64>(out.values.size());
        }
        return out;
    }
}

template <typename T>
SparseMatrix<T> kron(const SparseMatrix<T>& A, const SparseMatrix<T>& B, Allocator* alloc) {
    const usize out_r = A.rows * B.rows;
    const usize out_c = A.cols * B.cols;
    SparseMatrix<T> out(out_r, out_c, alloc);
    const usize total_est = A.values.size() * B.values.size();
    out.row_idx.reserve(total_est);
    out.values.reserve(total_est);
    out.col_ptr[0] = i64(0);

    if (out_r == 0 || out_c == 0) return out;

    const i64 br = as<i64>(B.rows);
    for (usize ja = 0; ja < A.cols; ++ja) {
        const usize sa = as<usize>(A.col_ptr[ja]);
        const usize ea = as<usize>(A.col_ptr[ja + 1]);
        for (usize jb = 0; jb < B.cols; ++jb) {
            const usize col_out = ja * B.cols + jb;
            const usize sb = as<usize>(B.col_ptr[jb]);
            const usize eb = as<usize>(B.col_ptr[jb + 1]);
            for (usize pa = sa; pa < ea; ++pa) {
                const i64 r_base = A.row_idx[pa] * br;
                const T va = A.values[pa];
                for (usize pb = sb; pb < eb; ++pb) {
                    const T prod = elem_mul(va, B.values[pb]);
                    if (!is_zero_val(prod)) {
                        out.row_idx.push_back(r_base + B.row_idx[pb]);
                        out.values.push_back(prod);
                    }
                }
            }
            out.col_ptr[col_out + 1] = as<i64>(out.values.size());
        }
    }
    return out;
}

template <typename T>
SparseMatrix<T> tril(const SparseMatrix<T>& A, i64 k, Allocator* alloc) {
    SparseMatrix<T> out(A.rows, A.cols, alloc);
    out.row_idx.reserve(A.values.size());
    out.values.reserve(A.values.size());
    out.col_ptr[0] = i64(0);
    for (usize j = 0; j < A.cols; ++j) {
        const i64 max_col_row = as<i64>(j) - k;
        const usize start = as<usize>(A.col_ptr[j]);
        const usize end = as<usize>(A.col_ptr[j + 1]);
        for (usize p = start; p < end; ++p) {
            if (A.row_idx[p] >= max_col_row && !is_zero_val(A.values[p])) {
                out.row_idx.push_back(A.row_idx[p]);
                out.values.push_back(A.values[p]);
            }
        }
        out.col_ptr[j + 1] = as<i64>(out.values.size());
    }
    return out;
}

template <typename T>
SparseMatrix<T> triu(const SparseMatrix<T>& A, i64 k, Allocator* alloc) {
    SparseMatrix<T> out(A.rows, A.cols, alloc);
    out.row_idx.reserve(A.values.size());
    out.values.reserve(A.values.size());
    out.col_ptr[0] = i64(0);
    for (usize j = 0; j < A.cols; ++j) {
        const i64 max_row = as<i64>(j) - k;
        const usize start = as<usize>(A.col_ptr[j]);
        const usize end = as<usize>(A.col_ptr[j + 1]);
        for (usize p = start; p < end; ++p) {
            const i64 r = A.row_idx[p];
            if (r <= max_row && !is_zero_val(A.values[p])) {
                out.row_idx.push_back(r);
                out.values.push_back(A.values[p]);
            }
        }
        out.col_ptr[j + 1] = as<i64>(out.values.size());
    }
    return out;
}

template <typename T>
void spmv(const SparseMatrix<T>& A, const T* x, T* y) noexcept {
    if (y == nullptr || A.rows == 0) return;
    for (usize i = 0; i < A.rows; ++i) y[i] = T(0);
    if (x == nullptr || A.cols == 0) return;
    for (usize j = 0; j < A.cols; ++j) {
        const T xj = x[j];
        if (is_zero_val(xj)) continue;
        const usize start = as<usize>(A.col_ptr[j]);
        const usize end = as<usize>(A.col_ptr[j + 1]);
        for (usize p = start; p < end; ++p) {
            const usize ri = as<usize>(A.row_idx[p]);
            y[ri] = elem_add(y[ri], elem_mul(A.values[p], xj));
        }
    }
}

template <typename T>
void spmm_dense(
    const SparseMatrix<T>& A, const T* X, usize x_cols, usize ldx, T* Y, usize ldy) noexcept {
    if (Y == nullptr || A.rows == 0 || x_cols == 0) return;
    for (usize k = 0; k < x_cols; ++k) {
        spmv(A, X + k * ldx, Y + k * ldy);
    }
}

template <typename T>
Result<SparseMatrix<T>> spgemm(
    const SparseMatrix<T>& A, const SparseMatrix<T>& B, Allocator* alloc) {
    if (A.cols != B.rows) {
        return ErrorCode::InvalidArgument;
    }
    SparseMatrix<T> C(A.rows, B.cols, alloc);
    if (A.rows == 0 || B.cols == 0 || A.values.empty() || B.values.empty()) {
        return C;
    }

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* salloc = scratch.allocator();

    Array<i64> marker(A.rows, i64(-1), salloc);
    Array<T> acc(A.rows, T(0), salloc);
    Array<i64> col_rows(salloc);
    Array<T> col_vals(salloc);

    C.row_idx.reserve(A.values.size() + B.values.size());
    C.values.reserve(A.values.size() + B.values.size());
    C.col_ptr[0] = i64(0);

    for (usize j = 0; j < B.cols; ++j) {
        col_rows.clear();
        const i64 col_tag = as<i64>(j);
        const usize sb = as<usize>(B.col_ptr[j]);
        const usize eb = as<usize>(B.col_ptr[j + 1]);

        for (usize pb = sb; pb < eb; ++pb) {
            const usize k = as<usize>(B.row_idx[pb]);
            const T bkj = B.values[pb];
            if (is_zero_val(bkj)) continue;
            const usize sa = as<usize>(A.col_ptr[k]);
            const usize ea = as<usize>(A.col_ptr[k + 1]);
            for (usize pa = sa; pa < ea; ++pa) {
                const i64 i = A.row_idx[pa];
                const usize iu = as<usize>(i);
                if (marker[iu] != col_tag) {
                    marker[iu] = col_tag;
                    acc[iu] = elem_mul(A.values[pa], bkj);
                    col_rows.push_back(i);
                } else {
                    acc[iu] = elem_add(acc[iu], elem_mul(A.values[pa], bkj));
                }
            }
        }

        const usize clen = col_rows.size();
        col_vals.resize(clen);
        for (usize q = 0; q < clen; ++q) {
            col_vals[q] = acc[as<usize>(col_rows[q])];
        }
        sort_col_idx_val(col_rows.data(), col_vals.data(), clen);
        for (usize q = 0; q < clen; ++q) {
            if (!is_zero_val(col_vals[q])) {
                C.row_idx.push_back(col_rows[q]);
                C.values.push_back(col_vals[q]);
            }
        }
        C.col_ptr[j + 1] = as<i64>(C.values.size());
    }
    return C;
}

#define KEEL_SPARSE_INST_OPS(T) \
    template SparseMatrix<T> transpose<T>(const SparseMatrix<T>&, bool, Allocator*); \
    template SparseMatrix<T> scale<T>(const SparseMatrix<T>&, T, Allocator*); \
    template Result<SparseMatrix<T>> add<T>(const SparseMatrix<T>&, T, const SparseMatrix<T>&, T, Allocator*); \
    template Result<SparseMatrix<T>> ewise_mul<T>(const SparseMatrix<T>&, const SparseMatrix<T>&, Allocator*); \
    template Result<SparseMatrix<T>> ewise_mul_dense<T>(const SparseMatrix<T>&, const T*, usize, usize, usize, Allocator*); \
    template SparseMatrix<T> kron<T>(const SparseMatrix<T>&, const SparseMatrix<T>&, Allocator*); \
    template SparseMatrix<T> tril<T>(const SparseMatrix<T>&, i64, Allocator*); \
    template SparseMatrix<T> triu<T>(const SparseMatrix<T>&, i64, Allocator*); \
    template void spmv<T>(const SparseMatrix<T>&, const T*, T*) noexcept; \
    template void spmm_dense<T>(const SparseMatrix<T>&, const T*, usize, usize, T*, usize) noexcept; \
    template Result<SparseMatrix<T>> spgemm<T>(const SparseMatrix<T>&, const SparseMatrix<T>&, Allocator*)

KEEL_SPARSE_INST_OPS(f64);
KEEL_SPARSE_INST_OPS(c64);
KEEL_SPARSE_INST_OPS(u8);
#undef KEEL_SPARSE_INST_OPS

} // namespace keel::sparse
