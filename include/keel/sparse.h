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

enum class IcholType : u8 {
    NoFill = 0,
    Ict = 1,
};

struct IcholOptions {
    IcholType type = IcholType::NoFill;
    f64 droptol = 0.0;
    bool michol = false;
    bool upper = false;
    f64 diagcomp = 0.0;
};

enum class NormKind : u8 {
    One = 0,
    Inf = 1,
    Frobenius = 2,
    VectorP = 3,
};

enum class UnaryOp : u8 {
    Abs = 0,
    Real,
    Imag,
    Conj,
    Sin,
    Tan,
    Sign,
    Floor,
    Ceil,
    Round,
    Fix,
    Sqrt,
};

enum class CmpOp : u8 {
    Eq = 0,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    And,
    Or,
    Xor,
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

template <typename T>
[[nodiscard]] Array<i64> nonzero_diags(const SparseMatrix<T>& A, Allocator* alloc = nullptr);

template <typename T>
void extract_diags(
    const SparseMatrix<T>& A, ArrayRef<i64> diags, T* B_col_major, usize b_rows, Allocator* alloc = nullptr);

template <typename T>
[[nodiscard]] Result<SparseMatrix<T>> replace_diags(
    const SparseMatrix<T>& A, const T* B_col_major, usize bm, usize bn, ArrayRef<i64> diags,
    Allocator* alloc = nullptr);

template <typename T>
[[nodiscard]] SparseMatrix<T> diag_from_vec(
    usize vec_len, const T* vals, i64 k, Allocator* alloc = nullptr);

template <typename T>
[[nodiscard]] SparseMatrix<T> diag_from_sparse_vec(
    const SparseMatrix<T>& A, i64 k, Allocator* alloc = nullptr);

template <typename T>
[[nodiscard]] SparseMatrix<T> diag_extract(
    const SparseMatrix<T>& A, i64 k, Allocator* alloc = nullptr);

template <typename Dst, typename Src>
[[nodiscard]] Result<SparseMatrix<Dst>> replace_nz_values(
    const SparseMatrix<Src>& pattern, ArrayRef<Dst> nz_vals, Allocator* alloc = nullptr);

[[nodiscard]] SparseMatrix<f64> accum_div_counts(
    const SparseMatrix<f64>& sum_mat, const SparseMatrix<f64>& count_mat, Allocator* alloc = nullptr);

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
[[nodiscard]] Result<SparseMatrix<T>> ewise_mul_dense_broadcast(
    const SparseMatrix<T>& A, const T* B, usize bm, usize bn, usize ld, Allocator* alloc = nullptr);

template <typename T>
[[nodiscard]] SparseMatrix<T> flip(const SparseMatrix<T>& A, i32 axis, Allocator* alloc = nullptr);

template <typename T>
[[nodiscard]] SparseMatrix<T> rot90(const SparseMatrix<T>& A, i32 k_mod, Allocator* alloc = nullptr);

template <typename T>
[[nodiscard]] SparseMatrix<T> repmat(
    const SparseMatrix<T>& A, usize tm, usize tn, Allocator* alloc = nullptr);

template <typename T>
[[nodiscard]] SparseMatrix<T> circshift(
    const SparseMatrix<T>& A, i64 k_row, i64 k_col, Allocator* alloc = nullptr);

template <typename T>
[[nodiscard]] SparseMatrix<T> repelem(
    const SparseMatrix<T>& A, ArrayRef<usize> row_map, ArrayRef<usize> col_map, Allocator* alloc = nullptr);

template <typename T>
[[nodiscard]] SparseMatrix<f64> unary_map_real(
    const SparseMatrix<T>& A, UnaryOp op, Allocator* alloc = nullptr);

template <typename T>
[[nodiscard]] SparseMatrix<T> unary_map(
    const SparseMatrix<T>& A, UnaryOp op, Allocator* alloc = nullptr);

[[nodiscard]] SparseMatrix<c64> unary_sqrt_as_complex(
    const SparseMatrix<f64>& A, Allocator* alloc = nullptr);

template <typename T>
[[nodiscard]] SparseMatrix<T> pow_scalar(
    const SparseMatrix<T>& A, f64 p, Allocator* alloc = nullptr);

[[nodiscard]] SparseMatrix<u8> ewise_cmp_sparse(
    const SparseMatrix<f64>& A, const SparseMatrix<f64>& B, CmpOp op, Allocator* alloc = nullptr);

template <typename T>
[[nodiscard]] SparseMatrix<T> reduce_sum(
    const SparseMatrix<T>& A, i32 dim, Allocator* alloc = nullptr);

template <typename T>
[[nodiscard]] SparseMatrix<T> reduce_prod(
    const SparseMatrix<T>& A, i32 dim, Allocator* alloc = nullptr);

template <typename T>
[[nodiscard]] SparseMatrix<T> reduce_minmax(
    const SparseMatrix<T>& A, i32 dim, bool is_max, bool omit_nan,
    u8 cmp_mode = 0, Array<f64>* out_idx_1based = nullptr, Allocator* alloc = nullptr);

template <typename T>
[[nodiscard]] SparseMatrix<u8> reduce_any_all(
    const SparseMatrix<T>& A, i32 dim, bool is_any, Allocator* alloc = nullptr);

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
[[nodiscard]] bool is_skew_hermitian_or_symmetric(const SparseMatrix<T>& A, bool hermitian = true) noexcept;

template <typename T>
[[nodiscard]] bool is_tril(const SparseMatrix<T>& A) noexcept;

template <typename T>
[[nodiscard]] bool is_triu(const SparseMatrix<T>& A) noexcept;

template <typename T>
[[nodiscard]] f64 norm(
    const SparseMatrix<T>& A, NormKind kind, f64 p = 2.0, Allocator* alloc = nullptr);

template <typename T>
[[nodiscard]] SparseMatrix<T> permute_sym(
    const SparseMatrix<T>& A, ArrayRef<i64> perm, Allocator* alloc = nullptr);

template <typename T>
[[nodiscard]] SparseMatrix<T> row_equilibrate(
    const SparseMatrix<T>& A, SparseMatrix<f64>& D_out, Allocator* alloc = nullptr);

template <typename T>
[[nodiscard]] SparseMatrix<T> slice_leading(
    const SparseMatrix<T>& A, usize max_rows, usize max_cols, Allocator* alloc = nullptr);

template <typename T>
[[nodiscard]] SparseMatrix<T> perm_matrix(
    usize n, ArrayRef<i64> perm, bool rows_are_perm, Allocator* alloc = nullptr);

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

template <typename T>
[[nodiscard]] Result<SparseMatrix<T>> ichol(
    const SparseMatrix<T>& A, const IcholOptions& opts = {}, Allocator* alloc = nullptr);

} // namespace keel::sparse
