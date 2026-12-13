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
        keel::unused(do_conj);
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
        keel::unused(v);
        return true;
    }
}

template <typename T>
SparseMatrix<T> clone_sparse_with_alloc(const SparseMatrix<T>& A, Allocator* alloc) {
    SparseMatrix<T> out(alloc);
    out.rows = A.rows;
    out.cols = A.cols;
    out.col_ptr = A.col_ptr.clone(alloc);
    out.row_idx = A.row_idx.clone(alloc);
    out.values = A.values.clone(alloc);
    return out;
}

template <typename T>
[[nodiscard]] f64 real_part_val(const T& v) noexcept {
    if constexpr (IsSame<T, c64>) return v.real();
    else if constexpr (IsSame<T, u8>) return (v != u8(0)) ? 1.0 : 0.0;
    else return v;
}

template <typename T>
[[nodiscard]] f64 imag_part_val(const T& v) noexcept {
    if constexpr (IsSame<T, c64>) return v.imag();
    else { keel::unused(v); return 0.0; }
}

template <typename T>
[[nodiscard]] f64 abs_part_val(const T& v) noexcept {
    if constexpr (IsSame<T, u8>) return (v != u8(0)) ? 1.0 : 0.0;
    else return keel::abs(v);
}

[[nodiscard]] bool eval_cmp_op(f64 x, f64 y, CmpOp op) noexcept {
    switch (op) {
    case CmpOp::Eq: return x == y;
    case CmpOp::Ne: return x != y;
    case CmpOp::Lt: return x < y;
    case CmpOp::Le: return x <= y;
    case CmpOp::Gt: return x > y;
    case CmpOp::Ge: return x >= y;
    case CmpOp::And: return (x != 0.0) && (y != 0.0);
    case CmpOp::Or: return (x != 0.0) || (y != 0.0);
    case CmpOp::Xor: return (x != 0.0) != (y != 0.0);
    }
    return false;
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

template <typename T>
Result<SparseMatrix<T>> ewise_mul_dense_broadcast(
    const SparseMatrix<T>& A, const T* B, usize bm, usize bn, usize ld, Allocator* alloc) {
    const usize sm = A.rows;
    const usize sn = A.cols;
    if ((sm != bm && sm != 1 && bm != 1) || (sn != bn && sn != 1 && bn != 1)) {
        return ErrorCode::InvalidArgument;
    }
    if (bm > 0 && bn > 0 && (B == nullptr || ld < bm)) {
        return ErrorCode::InvalidArgument;
    }

    const usize om = (sm == 0 || bm == 0) ? usize(0) : keel::max(sm, bm);
    const usize on = (sn == 0 || bn == 0) ? usize(0) : keel::max(sn, bn);
    if (om == 0 || on == 0) {
        return SparseMatrix<T>(om, on, alloc);
    }
    if (sm == bm && sn == bn) {
        return ewise_mul_dense(A, B, bm, bn, ld, alloc);
    }

    SparseMatrix<T> out(om, on, alloc);
    out.row_idx.reserve(A.values.size());
    out.values.reserve(A.values.size());
    out.col_ptr[0] = i64(0);

    for (usize j = 0; j < on; ++j) {
        const usize sj = (sn == 1) ? usize(0) : j;
        const usize fj = (bn == 1) ? usize(0) : j;
        const T* bcol = B + fj * ld;
        const usize sa = as<usize>(A.col_ptr[sj]);
        const usize ea = as<usize>(A.col_ptr[sj + 1]);

        if constexpr (IsSame<T, u8>) {
            if (sm == 1) {
                const bool has_a = (sa < ea && A.values[sa] != u8(0));
                if (has_a) {
                    for (usize i = 0; i < om; ++i) {
                        const usize fi = (bm == 1) ? usize(0) : i;
                        if (bcol[fi] != u8(0)) {
                            out.row_idx.push_back(as<i64>(i));
                            out.values.push_back(u8(1));
                        }
                    }
                }
            } else {
                for (usize p = sa; p < ea; ++p) {
                    const i64 r = A.row_idx[p];
                    const usize fi = (bm == 1) ? usize(0) : as<usize>(r);
                    if (A.values[p] != u8(0) && bcol[fi] != u8(0)) {
                        out.row_idx.push_back(r);
                        out.values.push_back(u8(1));
                    }
                }
            }
        } else {
            if (sm == 1) {
                const T sv = (sa < ea) ? A.values[sa] : T(0);
                if (is_zero_val(sv)) {
                    for (usize i = 0; i < om; ++i) {
                        const usize fi = (bm == 1) ? usize(0) : i;
                        const T bv = bcol[fi];
                        if (!val_is_finite(bv)) {
                            out.row_idx.push_back(as<i64>(i));
                            out.values.push_back(T(0) * bv);
                        }
                    }
                } else {
                    for (usize i = 0; i < om; ++i) {
                        const usize fi = (bm == 1) ? usize(0) : i;
                        const T prod = sv * bcol[fi];
                        if (!is_zero_val(prod)) {
                            out.row_idx.push_back(as<i64>(i));
                            out.values.push_back(prod);
                        }
                    }
                }
            } else if (bm == 1) {
                const T bv = bcol[0];
                if (!val_is_finite(bv)) {
                    usize pa = sa;
                    for (usize i = 0; i < om; ++i) {
                        const i64 ri = as<i64>(i);
                        const T av = (pa < ea && A.row_idx[pa] == ri) ? A.values[pa++] : T(0);
                        const T prod = av * bv;
                        if (!is_zero_val(prod)) {
                            out.row_idx.push_back(ri);
                            out.values.push_back(prod);
                        }
                    }
                } else if (!is_zero_val(bv)) {
                    for (usize p = sa; p < ea; ++p) {
                        const T prod = A.values[p] * bv;
                        if (!is_zero_val(prod)) {
                            out.row_idx.push_back(A.row_idx[p]);
                            out.values.push_back(prod);
                        }
                    }
                }
            } else {
                usize pa = sa;
                for (usize i = 0; i < om; ++i) {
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
            }
        }
        out.col_ptr[j + 1] = as<i64>(out.values.size());
    }
    return out;
}

template <typename T>
SparseMatrix<T> flip(const SparseMatrix<T>& A, i32 axis, Allocator* alloc) {
    if ((axis != 0 && axis != 1) || (axis == 0 && A.rows <= 1) || (axis == 1 && A.cols <= 1) ||
        A.values.empty()) {
        return clone_sparse_with_alloc(A, alloc);
    }

    SparseMatrix<T> out(A.rows, A.cols, alloc);
    out.row_idx.reserve(A.values.size());
    out.values.reserve(A.values.size());
    out.col_ptr[0] = i64(0);

    if (axis == 0) {
        const i64 mr1 = as<i64>(A.rows - 1);
        for (usize j = 0; j < A.cols; ++j) {
            const usize sa = as<usize>(A.col_ptr[j]);
            const usize ea = as<usize>(A.col_ptr[j + 1]);
            for (usize p = ea; p-- > sa;) {
                if (!is_zero_val(A.values[p])) {
                    out.row_idx.push_back(mr1 - A.row_idx[p]);
                    out.values.push_back(A.values[p]);
                }
            }
            out.col_ptr[j + 1] = as<i64>(out.values.size());
        }
    } else {
        for (usize j = 0; j < A.cols; ++j) {
            const usize src_j = A.cols - 1 - j;
            const usize sa = as<usize>(A.col_ptr[src_j]);
            const usize ea = as<usize>(A.col_ptr[src_j + 1]);
            for (usize p = sa; p < ea; ++p) {
                if (!is_zero_val(A.values[p])) {
                    out.row_idx.push_back(A.row_idx[p]);
                    out.values.push_back(A.values[p]);
                }
            }
            out.col_ptr[j + 1] = as<i64>(out.values.size());
        }
    }
    return out;
}

template <typename T>
SparseMatrix<T> rot90(const SparseMatrix<T>& A, i32 k_mod, Allocator* alloc) {
    i32 km = k_mod % 4;
    if (km < 0) km += 4;
    if (km == 0) return clone_sparse_with_alloc(A, alloc);

    const usize m = A.rows;
    const usize n = A.cols;
    if (km == 2) {
        SparseMatrix<T> out(m, n, alloc);
        if (A.values.empty()) return out;
        out.row_idx.reserve(A.values.size());
        out.values.reserve(A.values.size());
        out.col_ptr[0] = i64(0);
        const i64 mr1 = as<i64>(m - 1);
        for (usize j = 0; j < n; ++j) {
            const usize src_j = n - 1 - j;
            const usize sa = as<usize>(A.col_ptr[src_j]);
            const usize ea = as<usize>(A.col_ptr[src_j + 1]);
            for (usize p = ea; p-- > sa;) {
                if (!is_zero_val(A.values[p])) {
                    out.row_idx.push_back(mr1 - A.row_idx[p]);
                    out.values.push_back(A.values[p]);
                }
            }
            out.col_ptr[j + 1] = as<i64>(out.values.size());
        }
        return out;
    }

    SparseMatrix<T> out(n, m, alloc);
    const usize nnz = A.values.size();
    if (nnz == 0 || m == 0 || n == 0) return out;

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* salloc = scratch.allocator();

    Array<i64> counts(m, i64(0), salloc);
    usize valid_nnz = 0;
    for (usize p = 0; p < nnz; ++p) {
        if (!is_zero_val(A.values[p])) {
            const usize r = as<usize>(A.row_idx[p]);
            const usize out_col = (km == 1) ? r : (m - 1 - r);
            ++counts[out_col];
            ++valid_nnz;
        }
    }
    out.col_ptr[0] = i64(0);
    for (usize i = 0; i < m; ++i) {
        out.col_ptr[i + 1] = out.col_ptr[i] + counts[i];
    }

    Array<i64> cursor(m, i64(0), salloc);
    for (usize i = 0; i < m; ++i) cursor[i] = out.col_ptr[i];

    out.row_idx.resize(valid_nnz);
    out.values.resize(valid_nnz);

    if (km == 1) {
        for (usize c = n; c-- > 0;) {
            const i64 out_row = as<i64>(n - 1 - c);
            const usize sa = as<usize>(A.col_ptr[c]);
            const usize ea = as<usize>(A.col_ptr[c + 1]);
            for (usize p = sa; p < ea; ++p) {
                if (!is_zero_val(A.values[p])) {
                    const usize out_col = as<usize>(A.row_idx[p]);
                    const usize dst = as<usize>(cursor[out_col]++);
                    out.row_idx[dst] = out_row;
                    out.values[dst] = A.values[p];
                }
            }
        }
    } else {
        for (usize c = 0; c < n; ++c) {
            const i64 out_row = as<i64>(c);
            const usize sa = as<usize>(A.col_ptr[c]);
            const usize ea = as<usize>(A.col_ptr[c + 1]);
            for (usize p = sa; p < ea; ++p) {
                if (!is_zero_val(A.values[p])) {
                    const usize out_col = m - 1 - as<usize>(A.row_idx[p]);
                    const usize dst = as<usize>(cursor[out_col]++);
                    out.row_idx[dst] = out_row;
                    out.values[dst] = A.values[p];
                }
            }
        }
    }
    return out;
}

template <typename T>
SparseMatrix<T> repmat(const SparseMatrix<T>& A, usize tm, usize tn, Allocator* alloc) {
    const usize out_m = A.rows * tm;
    const usize out_n = A.cols * tn;
    SparseMatrix<T> out(out_m, out_n, alloc);
    if (tm == 0 || tn == 0 || A.rows == 0 || A.cols == 0 || A.values.empty()) {
        return out;
    }

    const usize tot = A.values.size() * tm * tn;
    out.row_idx.reserve(tot);
    out.values.reserve(tot);
    out.col_ptr[0] = i64(0);

    for (usize tj = 0; tj < tn; ++tj) {
        for (usize j = 0; j < A.cols; ++j) {
            const usize col_out = tj * A.cols + j;
            const usize sa = as<usize>(A.col_ptr[j]);
            const usize ea = as<usize>(A.col_ptr[j + 1]);
            for (usize ti = 0; ti < tm; ++ti) {
                const i64 r_off = as<i64>(ti * A.rows);
                for (usize p = sa; p < ea; ++p) {
                    if (!is_zero_val(A.values[p])) {
                        out.row_idx.push_back(A.row_idx[p] + r_off);
                        out.values.push_back(A.values[p]);
                    }
                }
            }
            out.col_ptr[col_out + 1] = as<i64>(out.values.size());
        }
    }
    return out;
}

template <typename T>
SparseMatrix<T> circshift(const SparseMatrix<T>& A, i64 k_row, i64 k_col, Allocator* alloc) {
    const usize m = A.rows;
    const usize n = A.cols;
    if (m == 0 || n == 0 || A.values.empty()) {
        return clone_sparse_with_alloc(A, alloc);
    }

    auto wrap = [](i64 k, usize dim) noexcept -> i64 {
        const i64 sd = as<i64>(dim);
        return ((k % sd) + sd) % sd;
    };
    const i64 sr = wrap(k_row, m);
    const i64 sc = wrap(k_col, n);
    if (sr == 0 && sc == 0) {
        return clone_sparse_with_alloc(A, alloc);
    }

    SparseMatrix<T> out(m, n, alloc);
    out.row_idx.reserve(A.values.size());
    out.values.reserve(A.values.size());
    out.col_ptr[0] = i64(0);

    const i64 sm = as<i64>(m);
    const i64 split_r = sm - sr;
    const usize sc_u = as<usize>(sc);
    for (usize jc = 0; jc < n; ++jc) {
        const usize src_j = (jc + n - sc_u) % n;
        const usize sa = as<usize>(A.col_ptr[src_j]);
        const usize ea = as<usize>(A.col_ptr[src_j + 1]);
        for (usize p = sa; p < ea; ++p) {
            if (A.row_idx[p] >= split_r && !is_zero_val(A.values[p])) {
                out.row_idx.push_back(A.row_idx[p] - split_r);
                out.values.push_back(A.values[p]);
            }
        }
        for (usize p = sa; p < ea; ++p) {
            if (A.row_idx[p] < split_r && !is_zero_val(A.values[p])) {
                out.row_idx.push_back(A.row_idx[p] + sr);
                out.values.push_back(A.values[p]);
            }
        }
        out.col_ptr[jc + 1] = as<i64>(out.values.size());
    }
    return out;
}

template <typename T>
SparseMatrix<T> repelem(
    const SparseMatrix<T>& A, ArrayRef<usize> row_map, ArrayRef<usize> col_map, Allocator* alloc) {
    const usize out_r = row_map.size();
    const usize out_c = col_map.size();
    SparseMatrix<T> out(out_r, out_c, alloc);
    if (out_r == 0 || out_c == 0 || A.rows == 0 || A.cols == 0 || A.values.empty()) {
        return out;
    }

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* salloc = scratch.allocator();

    Array<usize> r_start(A.rows + 1, usize(0), salloc);
    for (usize i = 0; i < out_r; ++i) {
        if (row_map[i] < A.rows) ++r_start[row_map[i] + 1];
    }
    for (usize r = 0; r < A.rows; ++r) r_start[r + 1] += r_start[r];

    Array<usize> r_cursor(A.rows, usize(0), salloc);
    for (usize r = 0; r < A.rows; ++r) r_cursor[r] = r_start[r];

    Array<i64> dst_rows(out_r, i64(0), salloc);
    bool row_map_mono = true;
    for (usize i = 0; i < out_r; ++i) {
        if (i > 0 && row_map[i] < row_map[i - 1]) row_map_mono = false;
        if (row_map[i] < A.rows) {
            dst_rows[r_cursor[row_map[i]]++] = as<i64>(i);
        }
    }

    out.col_ptr[0] = i64(0);
    for (usize jc = 0; jc < out_c; ++jc) {
        const usize src_c = col_map[jc];
        if (src_c < A.cols) {
            const usize col_start = out.values.size();
            const usize sa = as<usize>(A.col_ptr[src_c]);
            const usize ea = as<usize>(A.col_ptr[src_c + 1]);
            for (usize p = sa; p < ea; ++p) {
                if (is_zero_val(A.values[p])) continue;
                const usize r = as<usize>(A.row_idx[p]);
                const usize d_beg = r_start[r];
                const usize d_end = r_start[r + 1];
                for (usize q = d_beg; q < d_end; ++q) {
                    out.row_idx.push_back(dst_rows[q]);
                    out.values.push_back(A.values[p]);
                }
            }
            if (!row_map_mono) {
                sort_col_idx_val(
                    out.row_idx.data() + col_start, out.values.data() + col_start,
                    out.values.size() - col_start);
            }
        }
        out.col_ptr[jc + 1] = as<i64>(out.values.size());
    }
    return out;
}

template <typename T>
SparseMatrix<f64> unary_map_real(const SparseMatrix<T>& A, UnaryOp op, Allocator* alloc) {
    SparseMatrix<f64> out(A.rows, A.cols, alloc);
    out.row_idx.reserve(A.values.size());
    out.values.reserve(A.values.size());
    out.col_ptr[0] = i64(0);

    for (usize j = 0; j < A.cols; ++j) {
        const usize sa = as<usize>(A.col_ptr[j]);
        const usize ea = as<usize>(A.col_ptr[j + 1]);
        for (usize p = sa; p < ea; ++p) {
            const T& v = A.values[p];
            f64 res = 0.0;
            switch (op) {
            case UnaryOp::Abs: res = abs_part_val(v); break;
            case UnaryOp::Real:
            case UnaryOp::Conj: res = real_part_val(v); break;
            case UnaryOp::Imag: res = imag_part_val(v); break;
            case UnaryOp::Sin: res = keel::sin(real_part_val(v)); break;
            case UnaryOp::Tan: res = keel::tan(real_part_val(v)); break;
            case UnaryOp::Sign: {
                const f64 d = real_part_val(v);
                res = keel::is_nan(d) ? d : (d > 0.0 ? 1.0 : (d < 0.0 ? -1.0 : 0.0));
                break;
            }
            case UnaryOp::Floor: res = keel::floor(real_part_val(v)); break;
            case UnaryOp::Ceil: res = keel::ceil(real_part_val(v)); break;
            case UnaryOp::Round: res = keel::round(real_part_val(v)); break;
            case UnaryOp::Fix: res = keel::trunc(real_part_val(v)); break;
            case UnaryOp::Sqrt: res = keel::sqrt(real_part_val(v)); break;
            }
            if (res != 0.0) {
                out.row_idx.push_back(A.row_idx[p]);
                out.values.push_back(res);
            }
        }
        out.col_ptr[j + 1] = as<i64>(out.values.size());
    }
    return out;
}

template <typename T>
SparseMatrix<T> unary_map(const SparseMatrix<T>& A, UnaryOp op, Allocator* alloc) {
    SparseMatrix<T> out(A.rows, A.cols, alloc);
    out.row_idx.reserve(A.values.size());
    out.values.reserve(A.values.size());
    out.col_ptr[0] = i64(0);

    for (usize j = 0; j < A.cols; ++j) {
        const usize sa = as<usize>(A.col_ptr[j]);
        const usize ea = as<usize>(A.col_ptr[j + 1]);
        for (usize p = sa; p < ea; ++p) {
            const T v = A.values[p];
            T res = T(0);
            if constexpr (IsSame<T, c64>) {
                switch (op) {
                case UnaryOp::Abs: res = c64(keel::abs(v), 0.0); break;
                case UnaryOp::Real: res = c64(v.real(), 0.0); break;
                case UnaryOp::Imag: res = c64(v.imag(), 0.0); break;
                case UnaryOp::Conj: res = keel::conj(v); break;
                case UnaryOp::Sin: res = keel::sin(v); break;
                case UnaryOp::Tan: res = keel::tan(v); break;
                case UnaryOp::Sign: {
                    const f64 m = keel::abs(v);
                    res = (m == 0.0) ? c64(0.0, 0.0) : (v / m);
                    break;
                }
                case UnaryOp::Floor: res = c64(keel::floor(v.real()), keel::floor(v.imag())); break;
                case UnaryOp::Ceil: res = c64(keel::ceil(v.real()), keel::ceil(v.imag())); break;
                case UnaryOp::Round: res = c64(keel::round(v.real()), keel::round(v.imag())); break;
                case UnaryOp::Fix: res = c64(keel::trunc(v.real()), keel::trunc(v.imag())); break;
                case UnaryOp::Sqrt: res = keel::sqrt(v); break;
                }
            } else {
                switch (op) {
                case UnaryOp::Abs: res = keel::abs(v); break;
                case UnaryOp::Real:
                case UnaryOp::Conj: res = v; break;
                case UnaryOp::Imag: res = 0.0; break;
                case UnaryOp::Sin: res = keel::sin(v); break;
                case UnaryOp::Tan: res = keel::tan(v); break;
                case UnaryOp::Sign:
                    res = keel::is_nan(v) ? v : (v > 0.0 ? 1.0 : (v < 0.0 ? -1.0 : 0.0));
                    break;
                case UnaryOp::Floor: res = keel::floor(v); break;
                case UnaryOp::Ceil: res = keel::ceil(v); break;
                case UnaryOp::Round: res = keel::round(v); break;
                case UnaryOp::Fix: res = keel::trunc(v); break;
                case UnaryOp::Sqrt: res = keel::sqrt(v); break;
                }
            }
            if (!is_zero_val(res)) {
                out.row_idx.push_back(A.row_idx[p]);
                out.values.push_back(res);
            }
        }
        out.col_ptr[j + 1] = as<i64>(out.values.size());
    }
    return out;
}

SparseMatrix<c64> unary_sqrt_as_complex(const SparseMatrix<f64>& A, Allocator* alloc) {
    SparseMatrix<c64> out(A.rows, A.cols, alloc);
    out.row_idx.reserve(A.values.size());
    out.values.reserve(A.values.size());
    out.col_ptr[0] = i64(0);

    for (usize j = 0; j < A.cols; ++j) {
        const usize sa = as<usize>(A.col_ptr[j]);
        const usize ea = as<usize>(A.col_ptr[j + 1]);
        for (usize p = sa; p < ea; ++p) {
            const c64 z = keel::sqrt(c64(A.values[p], 0.0));
            if (!is_zero_val(z)) {
                out.row_idx.push_back(A.row_idx[p]);
                out.values.push_back(z);
            }
        }
        out.col_ptr[j + 1] = as<i64>(out.values.size());
    }
    return out;
}

template <typename T>
SparseMatrix<T> pow_scalar(const SparseMatrix<T>& A, f64 p, Allocator* alloc) {
    if (!keel::is_finite(p) || p <= 0.0) {
        return SparseMatrix<T>(A.rows, A.cols, alloc);
    }
    SparseMatrix<T> out(A.rows, A.cols, alloc);
    out.row_idx.reserve(A.values.size());
    out.values.reserve(A.values.size());
    out.col_ptr[0] = i64(0);

    for (usize j = 0; j < A.cols; ++j) {
        const usize sa = as<usize>(A.col_ptr[j]);
        const usize ea = as<usize>(A.col_ptr[j + 1]);
        for (usize idx = sa; idx < ea; ++idx) {
            const T res = keel::pow(A.values[idx], p);
            if (!is_zero_val(res)) {
                out.row_idx.push_back(A.row_idx[idx]);
                out.values.push_back(res);
            }
        }
        out.col_ptr[j + 1] = as<i64>(out.values.size());
    }
    return out;
}

SparseMatrix<u8> ewise_cmp_sparse(
    const SparseMatrix<f64>& A, const SparseMatrix<f64>& B, CmpOp op, Allocator* alloc) {
    if (A.rows != B.rows || A.cols != B.cols) {
        return SparseMatrix<u8>(A.rows, A.cols, alloc);
    }
    const usize m = A.rows;
    const usize n = A.cols;
    SparseMatrix<u8> out(m, n, alloc);
    if (m == 0 || n == 0) return out;

    const bool dense_when_zero = (op == CmpOp::Eq || op == CmpOp::Le || op == CmpOp::Ge);
    out.col_ptr[0] = i64(0);

    if (!dense_when_zero) {
        out.row_idx.reserve(A.values.size() + B.values.size());
        out.values.reserve(A.values.size() + B.values.size());
        const i64 mi = as<i64>(m);
        for (usize j = 0; j < n; ++j) {
            usize pa = as<usize>(A.col_ptr[j]);
            const usize ea = as<usize>(A.col_ptr[j + 1]);
            usize pb = as<usize>(B.col_ptr[j]);
            const usize eb = as<usize>(B.col_ptr[j + 1]);
            while (pa < ea || pb < eb) {
                const i64 ra = (pa < ea) ? A.row_idx[pa] : mi;
                const i64 rb = (pb < eb) ? B.row_idx[pb] : mi;
                const i64 r = (ra <= rb) ? ra : rb;
                const f64 xv = (ra <= rb) ? A.values[pa++] : 0.0;
                const f64 yv = (rb <= ra) ? B.values[pb++] : 0.0;
                if (eval_cmp_op(xv, yv, op)) {
                    out.row_idx.push_back(r);
                    out.values.push_back(u8(1));
                }
            }
            out.col_ptr[j + 1] = as<i64>(out.values.size());
        }
    } else {
        for (usize j = 0; j < n; ++j) {
            usize pa = as<usize>(A.col_ptr[j]);
            const usize ea = as<usize>(A.col_ptr[j + 1]);
            usize pb = as<usize>(B.col_ptr[j]);
            const usize eb = as<usize>(B.col_ptr[j + 1]);
            for (usize i = 0; i < m; ++i) {
                const i64 ri = as<i64>(i);
                const f64 xv = (pa < ea && A.row_idx[pa] == ri) ? A.values[pa++] : 0.0;
                const f64 yv = (pb < eb && B.row_idx[pb] == ri) ? B.values[pb++] : 0.0;
                if (eval_cmp_op(xv, yv, op)) {
                    out.row_idx.push_back(ri);
                    out.values.push_back(u8(1));
                }
            }
            out.col_ptr[j + 1] = as<i64>(out.values.size());
        }
    }
    return out;
}

template <typename T>
SparseMatrix<T> reduce_sum(const SparseMatrix<T>& A, i32 dim, Allocator* alloc) {
    const usize m = A.rows;
    const usize n = A.cols;
    if (dim == 0) dim = (m == 1 && n > 1) ? 2 : 1;

    if (dim == -1) {
        SparseMatrix<T> out(1, 1, alloc);
        T acc = T(0);
        for (usize p = 0; p < A.values.size(); ++p) {
            acc += A.values[p];
        }
        if (!is_zero_val(acc)) {
            out.row_idx.push_back(i64(0));
            out.values.push_back(acc);
            out.col_ptr[1] = i64(1);
        }
        return out;
    }

    if (dim == 1) {
        SparseMatrix<T> out(1, n, alloc);
        out.row_idx.reserve(n);
        out.values.reserve(n);
        out.col_ptr[0] = i64(0);
        for (usize j = 0; j < n; ++j) {
            T acc = T(0);
            const usize sa = as<usize>(A.col_ptr[j]);
            const usize ea = as<usize>(A.col_ptr[j + 1]);
            for (usize p = sa; p < ea; ++p) acc += A.values[p];
            if (!is_zero_val(acc)) {
                out.row_idx.push_back(i64(0));
                out.values.push_back(acc);
            }
            out.col_ptr[j + 1] = as<i64>(out.values.size());
        }
        return out;
    }

    if (dim == 2) {
        SparseMatrix<T> out(m, 1, alloc);
        if (m == 0 || A.values.empty()) return out;
        ArenaTemp scratch = get_scratch(alloc);
        Array<T> row_acc(m, T(0), scratch.allocator());
        for (usize j = 0; j < n; ++j) {
            const usize sa = as<usize>(A.col_ptr[j]);
            const usize ea = as<usize>(A.col_ptr[j + 1]);
            for (usize p = sa; p < ea; ++p) {
                row_acc[as<usize>(A.row_idx[p])] += A.values[p];
            }
        }
        out.row_idx.reserve(m);
        out.values.reserve(m);
        for (usize i = 0; i < m; ++i) {
            if (!is_zero_val(row_acc[i])) {
                out.row_idx.push_back(as<i64>(i));
                out.values.push_back(row_acc[i]);
            }
        }
        out.col_ptr[1] = as<i64>(out.values.size());
        return out;
    }

    return clone_sparse_with_alloc(A, alloc);
}

template <typename T>
SparseMatrix<T> reduce_prod(const SparseMatrix<T>& A, i32 dim, Allocator* alloc) {
    const usize m = A.rows;
    const usize n = A.cols;
    if (dim == 0) dim = (m == 1 && n > 1) ? 2 : 1;

    if (dim == -1) {
        SparseMatrix<T> out(1, 1, alloc);
        if (m == 0 || n == 0) {
            out.row_idx.push_back(i64(0));
            out.values.push_back(T(1));
            out.col_ptr[1] = i64(1);
            return out;
        }
        bool has_implicit_zero = false;
        for (usize j = 0; j < n; ++j) {
            if (as<usize>(A.col_ptr[j + 1] - A.col_ptr[j]) < m) {
                has_implicit_zero = true;
                break;
            }
        }
        if (has_implicit_zero) {
            for (usize p = 0; p < A.values.size(); ++p) {
                if (!val_is_finite(A.values[p])) {
                    out.row_idx.push_back(i64(0));
                    out.values.push_back(T(0) * A.values[p]);
                    out.col_ptr[1] = i64(1);
                    return out;
                }
            }
            return out;
        }
        T acc = T(1);
        for (usize p = 0; p < A.values.size(); ++p) {
            acc *= A.values[p];
        }
        if (!is_zero_val(acc)) {
            out.row_idx.push_back(i64(0));
            out.values.push_back(acc);
            out.col_ptr[1] = i64(1);
        }
        return out;
    }

    if (dim == 1) {
        SparseMatrix<T> out(1, n, alloc);
        out.row_idx.reserve(n);
        out.values.reserve(n);
        out.col_ptr[0] = i64(0);
        for (usize j = 0; j < n; ++j) {
            const usize sa = as<usize>(A.col_ptr[j]);
            const usize ea = as<usize>(A.col_ptr[j + 1]);
            if (ea - sa == m) {
                T acc = T(1);
                for (usize p = sa; p < ea; ++p) acc *= A.values[p];
                if (!is_zero_val(acc)) {
                    out.row_idx.push_back(i64(0));
                    out.values.push_back(acc);
                }
            } else {
                for (usize p = sa; p < ea; ++p) {
                    if (!val_is_finite(A.values[p])) {
                        out.row_idx.push_back(i64(0));
                        out.values.push_back(T(0) * A.values[p]);
                        break;
                    }
                }
            }
            out.col_ptr[j + 1] = as<i64>(out.values.size());
        }
        return out;
    }

    if (dim == 2) {
        SparseMatrix<T> out(m, 1, alloc);
        if (m == 0) return out;
        ArenaTemp scratch = get_scratch(alloc);
        Allocator* salloc = scratch.allocator();
        Array<T> row_prod(m, T(1), salloc);
        Array<usize> row_cnt(m, usize(0), salloc);
        Array<u8> row_nf(m, u8(0), salloc);
        Array<T> row_nf_val(m, T(0), salloc);

        for (usize j = 0; j < n; ++j) {
            const usize sa = as<usize>(A.col_ptr[j]);
            const usize ea = as<usize>(A.col_ptr[j + 1]);
            for (usize p = sa; p < ea; ++p) {
                const usize r = as<usize>(A.row_idx[p]);
                const T v = A.values[p];
                if (!is_zero_val(v)) {
                    row_prod[r] *= v;
                    ++row_cnt[r];
                    if (!val_is_finite(v) && row_nf[r] == u8(0)) {
                        row_nf[r] = u8(1);
                        row_nf_val[r] = v;
                    }
                }
            }
        }
        out.row_idx.reserve(m);
        out.values.reserve(m);
        for (usize i = 0; i < m; ++i) {
            if (row_cnt[i] == n) {
                if (!is_zero_val(row_prod[i])) {
                    out.row_idx.push_back(as<i64>(i));
                    out.values.push_back(row_prod[i]);
                }
            } else if (row_nf[i] != u8(0)) {
                out.row_idx.push_back(as<i64>(i));
                out.values.push_back(T(0) * row_nf_val[i]);
            }
        }
        out.col_ptr[1] = as<i64>(out.values.size());
        return out;
    }

    return clone_sparse_with_alloc(A, alloc);
}

#define KEEL_SPARSE_INST_OPS(T) \
    template SparseMatrix<T> transpose<T>(const SparseMatrix<T>&, bool, Allocator*); \
    template SparseMatrix<T> scale<T>(const SparseMatrix<T>&, T, Allocator*); \
    template Result<SparseMatrix<T>> add<T>(const SparseMatrix<T>&, T, const SparseMatrix<T>&, T, Allocator*); \
    template Result<SparseMatrix<T>> ewise_mul<T>(const SparseMatrix<T>&, const SparseMatrix<T>&, Allocator*); \
    template Result<SparseMatrix<T>> ewise_mul_dense<T>(const SparseMatrix<T>&, const T*, usize, usize, usize, Allocator*); \
    template Result<SparseMatrix<T>> ewise_mul_dense_broadcast<T>(const SparseMatrix<T>&, const T*, usize, usize, usize, Allocator*); \
    template SparseMatrix<T> kron<T>(const SparseMatrix<T>&, const SparseMatrix<T>&, Allocator*); \
    template SparseMatrix<T> tril<T>(const SparseMatrix<T>&, i64, Allocator*); \
    template SparseMatrix<T> triu<T>(const SparseMatrix<T>&, i64, Allocator*); \
    template void spmv<T>(const SparseMatrix<T>&, const T*, T*) noexcept; \
    template void spmm_dense<T>(const SparseMatrix<T>&, const T*, usize, usize, T*, usize) noexcept; \
    template Result<SparseMatrix<T>> spgemm<T>(const SparseMatrix<T>&, const SparseMatrix<T>&, Allocator*); \
    template SparseMatrix<T> flip<T>(const SparseMatrix<T>&, i32, Allocator*); \
    template SparseMatrix<T> rot90<T>(const SparseMatrix<T>&, i32, Allocator*); \
    template SparseMatrix<T> repmat<T>(const SparseMatrix<T>&, usize, usize, Allocator*); \
    template SparseMatrix<T> circshift<T>(const SparseMatrix<T>&, i64, i64, Allocator*); \
    template SparseMatrix<T> repelem<T>(const SparseMatrix<T>&, ArrayRef<usize>, ArrayRef<usize>, Allocator*); \
    template SparseMatrix<f64> unary_map_real<T>(const SparseMatrix<T>&, UnaryOp, Allocator*)

KEEL_SPARSE_INST_OPS(f64);
KEEL_SPARSE_INST_OPS(c64);
KEEL_SPARSE_INST_OPS(u8);
#undef KEEL_SPARSE_INST_OPS

template SparseMatrix<f64> unary_map<f64>(const SparseMatrix<f64>&, UnaryOp, Allocator*);
template SparseMatrix<c64> unary_map<c64>(const SparseMatrix<c64>&, UnaryOp, Allocator*);
template SparseMatrix<f64> pow_scalar<f64>(const SparseMatrix<f64>&, f64, Allocator*);
template SparseMatrix<c64> pow_scalar<c64>(const SparseMatrix<c64>&, f64, Allocator*);
template SparseMatrix<f64> reduce_sum<f64>(const SparseMatrix<f64>&, i32, Allocator*);
template SparseMatrix<c64> reduce_sum<c64>(const SparseMatrix<c64>&, i32, Allocator*);
template SparseMatrix<f64> reduce_prod<f64>(const SparseMatrix<f64>&, i32, Allocator*);
template SparseMatrix<c64> reduce_prod<c64>(const SparseMatrix<c64>&, i32, Allocator*);

} // namespace keel::sparse
