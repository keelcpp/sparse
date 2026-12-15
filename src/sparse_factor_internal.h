#pragma once

#include <keel/sparse.h>

#include <keel/arena.h>

namespace keel::sparse::detail {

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

template <typename T>
[[nodiscard]] inline f64 elem_abs_t(const T& v) noexcept {
    if constexpr (IsSame<T, u8>) {
        return (v != u8(0)) ? 1.0 : 0.0;
    } else {
        return keel::abs(v);
    }
}

inline void sort_i64_asc(i64* arr, usize len) noexcept {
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
inline void sort_col_pair(i64* rows, T* vals, usize len) noexcept {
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

enum class TriKind : u8 { None = 0, Diag, Upper, Lower };

template <typename T>
inline TriKind detect_tri_kind(const SparseMatrix<T>& A) noexcept {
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
inline bool has_positive_real_diag(const SparseMatrix<T>& A) noexcept {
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

template <typename T>
void compute_etree_from_perm(
    const SparseMatrix<T>& A, ArrayRef<i64> perm, Array<i64>& parent, Allocator* salloc);

template <typename T>
void factor_supernodal_llt(
    const SparseMatrix<T>& A, bool read_lower_directly,
    SupernodalLlt<T>& fac, Allocator* alloc, Allocator* salloc);

template <typename T>
void solve_supernodal_llt(
    const SupernodalLlt<T>& fac, T* X, usize rhs_cols, usize ldx) noexcept;

} // namespace keel::sparse::detail
