#pragma once

#include <keel/array.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/error.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/result.h>

namespace keel::sparse {

/// 64-bit Compressed Sparse Column (CSC) matrix.
/// `row_idx` is strictly ascending within each column; explicit zeros are omitted.
template <typename T>
struct SparseMatrix {
    usize rows = 0;
    usize cols = 0;
    Array<i64> col_ptr;
    Array<i64> row_idx;
    Array<T>   values;

    SparseMatrix() noexcept = default;
    explicit SparseMatrix(Allocator* alloc) noexcept
        : col_ptr(alloc), row_idx(alloc), values(alloc) {}
    SparseMatrix(usize r, usize c, Allocator* alloc = nullptr)
        : rows(r), cols(c), col_ptr(c + 1, i64(0), alloc), row_idx(alloc), values(alloc) {}

    [[nodiscard]] usize nnz() const noexcept { return values.size(); }
    [[nodiscard]] Allocator* allocator() const noexcept { return values.allocator(); }
};

template <typename T>
struct CholResult {
    SparseMatrix<T> R;
    usize fail_pos = 0;  ///< 0 on success; 1-based pivot index if not positive definite.
};

template <typename T>
struct LuResult {
    SparseMatrix<T> L;   ///< Unit lower triangular (or permuted) factor.
    SparseMatrix<T> U;   ///< Upper triangular factor.
    Array<i64> p;        ///< Row permutation (`P * A * Q = L * U`, row `i` is original row `p[i]`).
    Array<i64> q;        ///< Column permutation (`col j` is original col `q[j]`).
};

template <typename T>
struct QrResult {
    SparseMatrix<T> Q;
    SparseMatrix<T> R;
};

enum class SymbfactKind : u8 {
    SymUpper = 0,
    SymLower = 1,
    Col = 2,
    Row = 3,
};

struct SymbfactResult {
    Array<i64> count;
    usize height = 0;
    Array<i64> parent;
    Array<i64> post;
    SparseMatrix<f64> R;
};

struct DmpermResult {
    Array<i64> row_match;
    Array<i64> p;
    Array<i64> q;
    Array<i64> r;
    Array<i64> s;
    usize sprank = 0;
};

enum class IluType : u8 {
    NoFill = 0,
    Crout = 1,
    Ilutp = 2,
};

enum class MiluMode : u8 {
    Off = 0,
    Row = 1,
    Col = 2,
};

struct IluOptions {
    IluType type = IluType::NoFill;
    f64 droptol = 0.0;
    MiluMode milu = MiluMode::Off;
    bool udiag = false;
    f64 thresh = 1.0;
};

template <typename T>
struct IluResult {
    SparseMatrix<T> L;
    SparseMatrix<T> U;
    Array<i64> p;
};

// ── Construction & Conversion ────────────────────────────────────────────────

template <typename T>
[[nodiscard]] Result<SparseMatrix<T>> from_triplets(
    usize m, usize n, ArrayRef<i64> rows, ArrayRef<i64> cols, ArrayRef<T> vals,
    bool drop_zeros = true, Allocator* alloc = nullptr);

template <typename T>
[[nodiscard]] Result<SparseMatrix<T>> from_csc(
    usize m, usize n, ArrayRef<i64> col_ptr, ArrayRef<i64> row_idx, ArrayRef<T> vals,
    bool canonicalize = true, Allocator* alloc = nullptr);

template <typename T>
[[nodiscard]] SparseMatrix<T> from_dense(
    const T* col_major, usize m, usize n, usize ld, Allocator* alloc = nullptr);

template <typename T>
void to_dense(const SparseMatrix<T>& A, T* out_col_major, usize ld) noexcept;

template <typename T>
[[nodiscard]] SparseMatrix<T> eye(usize m, usize n, Allocator* alloc = nullptr);

template <typename T>
[[nodiscard]] SparseMatrix<f64> ones_pattern(const SparseMatrix<T>& A, Allocator* alloc = nullptr);

template <typename T>
[[nodiscard]] Result<SparseMatrix<T>> from_diags(
    const T* B, usize bm, usize bn, ArrayRef<i64> diags, usize m, usize n, Allocator* alloc = nullptr);

template <typename T>
void find_triplets(const SparseMatrix<T>& A, Array<i64>& rows_out, Array<i64>& cols_out, Array<T>& vals_out);

template <typename Dst, typename Src>
[[nodiscard]] SparseMatrix<Dst> cast(const SparseMatrix<Src>& A, Allocator* alloc = nullptr);

// ── Structural & Arithmetic Operations ───────────────────────────────────────

template <typename T>
[[nodiscard]] SparseMatrix<T> transpose(const SparseMatrix<T>& A, bool conj, Allocator* alloc = nullptr);

template <typename T>
[[nodiscard]] SparseMatrix<T> scale(const SparseMatrix<T>& A, T alpha, Allocator* alloc = nullptr);

template <typename T>
[[nodiscard]] Result<SparseMatrix<T>> add(
    const SparseMatrix<T>& A, T alpha, const SparseMatrix<T>& B, T beta, Allocator* alloc = nullptr);

template <typename T>
[[nodiscard]] Result<SparseMatrix<T>> ewise_mul(
    const SparseMatrix<T>& A, const SparseMatrix<T>& B, Allocator* alloc = nullptr);

template <typename T>
[[nodiscard]] Result<SparseMatrix<T>> ewise_mul_dense(
    const SparseMatrix<T>& A, const T* B, usize bm, usize bn, usize ld, Allocator* alloc = nullptr);

template <typename T>
[[nodiscard]] SparseMatrix<T> kron(
    const SparseMatrix<T>& A, const SparseMatrix<T>& B, Allocator* alloc = nullptr);

template <typename T>
[[nodiscard]] SparseMatrix<T> tril(const SparseMatrix<T>& A, i64 k = 0, Allocator* alloc = nullptr);

template <typename T>
[[nodiscard]] SparseMatrix<T> triu(const SparseMatrix<T>& A, i64 k = 0, Allocator* alloc = nullptr);

template <typename T>
void spmv(const SparseMatrix<T>& A, const T* x, T* y) noexcept;

template <typename T>
void spmm_dense(
    const SparseMatrix<T>& A, const T* X, usize x_cols, usize ldx, T* Y, usize ldy) noexcept;

template <typename T>
[[nodiscard]] Result<SparseMatrix<T>> spgemm(
    const SparseMatrix<T>& A, const SparseMatrix<T>& B, Allocator* alloc = nullptr);

// ── Orderings, Triangular Solves & Factorizations ────────────────────────────

template <typename T>
[[nodiscard]] bool is_hermitian_or_symmetric(const SparseMatrix<T>& A, bool hermitian = true) noexcept;

template <typename T>
void sym_min_degree_order(const SparseMatrix<T>& A, Array<i64>& perm_out, Allocator* alloc = nullptr);

template <typename T>
[[nodiscard]] Result<void> solve_lower(
    const SparseMatrix<T>& L, const T* B, usize rhs_cols, usize ldb,
    T* X, usize ldx, bool trans = false, bool conj = false, bool unit_diag = false);

template <typename T>
[[nodiscard]] Result<void> solve_upper(
    const SparseMatrix<T>& U, const T* B, usize rhs_cols, usize ldb,
    T* X, usize ldx, bool trans = false, bool conj = false);

template <typename T>
[[nodiscard]] Result<CholResult<T>> chol(
    const SparseMatrix<T>& A, bool lower = false, Allocator* alloc = nullptr);

template <typename T>
[[nodiscard]] Result<LuResult<T>> lu(
    const SparseMatrix<T>& A, bool use_col_order = true, Allocator* alloc = nullptr);

template <typename T>
[[nodiscard]] Result<QrResult<T>> qr(
    const SparseMatrix<T>& A, bool compute_q = true, Allocator* alloc = nullptr);

template <typename T>
[[nodiscard]] Result<void> solve(
    const SparseMatrix<T>& A, const T* B, usize rhs_cols, usize ldb,
    T* X, usize ldx, Allocator* alloc = nullptr);

// ── Graph, Ordering, Matching & Incomplete Factorizations ────────────────────

template <typename T>
void etree_sym(const SparseMatrix<T>& A, Array<i64>& parent_out, Allocator* alloc = nullptr);

template <typename T>
void etree_col(const SparseMatrix<T>& A, Array<i64>& parent_out, Allocator* alloc = nullptr);

void etree_postorder(ArrayRef<i64> parent, Array<i64>& post_out, Allocator* alloc = nullptr);

template <typename T>
[[nodiscard]] Result<SymbfactResult> symbfact(
    const SparseMatrix<T>& A, SymbfactKind kind = SymbfactKind::SymUpper,
    bool build_factor = false, Allocator* alloc = nullptr);

template <typename T>
void amd_order(const SparseMatrix<T>& A, Array<i64>& perm_out, Allocator* alloc = nullptr);

template <typename T>
void symamd_order(const SparseMatrix<T>& A, Array<i64>& perm_out, Allocator* alloc = nullptr);

template <typename T>
void colamd_order(const SparseMatrix<T>& A, Array<i64>& perm_out,
                  i64 stats_out[20], Allocator* alloc = nullptr);

template <typename T>
[[nodiscard]] DmpermResult dmperm(const SparseMatrix<T>& A, Allocator* alloc = nullptr);

template <typename T>
[[nodiscard]] Result<IluResult<T>> ilu(
    const SparseMatrix<T>& A, const IluOptions& opts = {}, Allocator* alloc = nullptr);

} // namespace keel::sparse
