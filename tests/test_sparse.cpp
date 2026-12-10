#include <keel/sparse.h>
#include <keel/core.h>
#include <keel/math.h>
#include <keel/memory.h>

namespace {

using keel::Array;
using keel::c64;
using keel::f64;
using keel::i64;
using keel::u8;
using keel::usize;

void check_true(bool cond, const char* msg, keel::i32& fails) {
    (void)msg;
    if (!cond) {
        ++fails;
    }
}

} // namespace

int main() {
    keel::i32 fails = 0;

    // 1. Triplets accumulation, explicit zero pruning, find_triplets
    {
        i64 ii[5] = {0, 1, 0, 2, 1};
        i64 jj[5] = {0, 2, 0, 1, 2};
        f64 vv[5] = {10.0, 4.0, 25.0, -7.0, 6.0};
        auto res = keel::sparse::from_triplets<f64>(
            3, 4, {ii, 5}, {jj, 5}, {vv, 5});
        check_true(res.is_ok(), "from_triplets ok", fails);
        check_true(res->nnz() == 3, "dedup nnz == 3", fails);

        f64 dense[12] = {};
        keel::sparse::to_dense(*res, dense, 3);
        check_true(dense[0] == 35.0 && dense[5] == -7.0 && dense[7] == 10.0, "to_dense values", fails);

        Array<i64> r_out, c_out;
        Array<f64> v_out;
        keel::sparse::find_triplets(*res, r_out, c_out, v_out);
        check_true(r_out.size() == 3 && v_out[0] == 35.0 && v_out[1] == -7.0 && v_out[2] == 10.0,
                   "find_triplets", fails);
    }

    // 2. Logical sparse OR merge + zero dropping
    {
        i64 ii[4] = {0, 2, 1, 2};
        i64 jj[4] = {1, 0, 1, 2};
        u8 vv[4]  = {1, 1, 0, 1};
        auto lres = keel::sparse::from_triplets<u8>(3, 3, {ii, 4}, {jj, 4}, {vv, 4});
        check_true(lres.is_ok() && lres->nnz() == 3, "logical sparse nnz", fails);
    }

    // 3. 2D 5-point Laplacian + Cholesky + solve
    {
        const usize g = 15;
        const usize n = g * g;
        Array<f64> bdiag(g * 3, 0.0);
        for (usize r = 0; r < g; ++r) {
            bdiag[r] = -1.0;
            bdiag[r + g] = 2.0;
            bdiag[r + 2 * g] = -1.0;
        }
        i64 d_idx[3] = {-1, 0, 1};
        auto T = keel::sparse::from_diags<f64>(bdiag.data(), g, 3, {d_idx, 3}, g, g);
        check_true(T.is_ok(), "from_diags ok", fails);
        auto I = keel::sparse::eye<f64>(g, g);
        auto L1 = keel::sparse::kron(I, *T);
        auto L2 = keel::sparse::kron(*T, I);
        auto Lsum = keel::sparse::add(L1, 1.0, L2, 1.0);
        check_true(Lsum.is_ok() && Lsum->nnz() == 1065, "225x225 Laplacian nnz", fails);

        Array<f64> rhs(n, 0.0);
        for (usize i = 0; i < n; ++i) rhs[i] = keel::sin(keel::as<f64>(i + 1) * 0.37);

        Array<f64> sol(n, 0.0);
        check_true(keel::sparse::solve(*Lsum, rhs.data(), 1, n, sol.data(), n).is_ok(), "Laplacian solve", fails);

        Array<f64> ax(n, 0.0);
        keel::sparse::spmv(*Lsum, sol.data(), ax.data());
        f64 res_nrm = 0.0;
        for (usize i = 0; i < n; ++i) {
            const f64 df = ax[i] - rhs[i];
            res_nrm += df * df;
        }
        check_true(keel::sqrt(res_nrm) < 1e-12, "Laplacian residual < 1e-12", fails);

        auto ch = keel::sparse::chol(*Lsum, false);
        check_true(ch.is_ok() && ch->fail_pos == 0, "sparse chol ok", fails);
        auto Rt = keel::sparse::transpose(ch->R, true);
        auto RtR = keel::sparse::spgemm(Rt, ch->R);
        check_true(RtR.is_ok(), "R' * R spgemm", fails);
        auto diff = keel::sparse::add(*RtR, 1.0, *Lsum, -1.0);
        f64 err2 = 0.0;
        for (usize p = 0; p < diff->values.size(); ++p) err2 += diff->values[p] * diff->values[p];
        check_true(keel::sqrt(err2) < 1e-12, "chol reconstruction < 1e-12", fails);
    }

    // 4. Nonsymmetric LU and QR
    {
        const usize m = 16;
        Array<f64> B(m * 4, 0.0);
        for (usize i = 0; i < m; ++i) {
            B[i] = -0.7;
            B[i + m] = 3.2;
            B[i + 2 * m] = 0.4;
            B[i + 3 * m] = -0.5;
        }
        i64 d4[4] = {-2, 0, 1, 3};
        auto S = keel::sparse::from_diags<f64>(B.data(), m, 4, {d4, 4}, m, m);
        check_true(S.is_ok(), "S16 spdiags ok", fails);

        auto luf = keel::sparse::lu(*S, false);
        check_true(luf.is_ok(), "lu ok", fails);
        auto LU = keel::sparse::spgemm(luf->L, luf->U);
        Array<f64> dLU(m * m, 0.0), dS(m * m, 0.0);
        keel::sparse::to_dense(*LU, dLU.data(), m);
        keel::sparse::to_dense(*S, dS.data(), m);
        f64 lu_err = 0.0;
        for (usize col = 0; col < m; ++col) {
            for (usize r = 0; r < m; ++r) {
                const usize pr = keel::as<usize>(luf->p[r]);
                const f64 df = dS[pr + col * m] - dLU[r + col * m];
                lu_err += df * df;
            }
        }
        check_true(keel::sqrt(lu_err) < 1e-13, "LU reconstruction < 1e-13", fails);

        auto qrf = keel::sparse::qr(*S, true);
        check_true(qrf.is_ok(), "qr ok", fails);
        auto QR = keel::sparse::spgemm(qrf->Q, qrf->R);
        auto Qdiff = keel::sparse::add(*QR, 1.0, *S, -1.0);
        f64 qr_err = 0.0;
        for (usize p = 0; p < Qdiff->values.size(); ++p) qr_err += Qdiff->values[p] * Qdiff->values[p];
        check_true(keel::sqrt(qr_err) < 1e-13, "QR reconstruction < 1e-13", fails);
    }

    // 5. etree, symbfact, amd/colamd/symamd, dmperm, ilu
    {
        i64 rows_s[6] = {0, 2, 1, 3, 0, 3};
        i64 cols_s[6] = {0, 0, 1, 2, 3, 3};
        f64 vals_s[6] = {4.0, 1.0, 3.0, 2.5, 0.5, 5.0};
        auto A = keel::sparse::from_triplets<f64>(4, 4, {rows_s, 6}, {cols_s, 6}, {vals_s, 6});
        check_true(A.is_ok(), "graph A ok", fails);

        Array<i64> par, post;
        keel::sparse::etree_col(*A, par);
        keel::sparse::etree_postorder(keel::ArrayRef<i64>(par.data(), par.size()), post);
        check_true(par.size() == 4 && post.size() == 4, "etree sizes", fails);

        auto sf = keel::sparse::symbfact(*A, keel::sparse::SymbfactKind::Col, true);
        check_true(sf.is_ok(), "symbfact col ok", fails);
        usize sum_c = 0;
        for (usize k = 0; k < sf->count.size(); ++k) sum_c += keel::as<usize>(sf->count[k]);
        check_true(sum_c == sf->R.nnz(), "symbfact nnz(R) == sum(count)", fails);

        Array<i64> perm;
        i64 stats[20];
        keel::sparse::amd_order(*A, perm);
        check_true(perm.size() == 4, "amd_order size", fails);
        keel::sparse::symamd_order(*A, perm);
        check_true(perm.size() == 4, "symamd_order size", fails);
        keel::sparse::colamd_order(*A, perm, stats);
        check_true(perm.size() == 4 && stats[3] == 0, "colamd_order size/ok", fails);

        auto dm = keel::sparse::dmperm(*A);
        check_true(dm.sprank == 4 && dm.r.size() == dm.s.size(), "dmperm sprank==4", fails);
        Array<f64> dA(16, 0.0);
        keel::sparse::to_dense(*A, dA.data(), 4);
        bool btri_ok = true;
        const usize nb = dm.r.size() - 1;
        for (usize k = 0; k < nb; ++k) {
            for (i64 c = dm.s[k]; c < dm.s[k + 1]; ++c) {
                for (i64 r = dm.r[k + 1]; r < 4; ++r) {
                    const f64 v = dA[keel::as<usize>(dm.p[keel::as<usize>(r)])
                                     + keel::as<usize>(dm.q[keel::as<usize>(c)]) * 4];
                    if (v != 0.0) btri_ok = false;
                }
            }
        }
        check_true(btri_ok, "dmperm block upper triangular", fails);

        auto spd = keel::sparse::add(*A, 1.0, keel::sparse::transpose(*A, false), 1.0);
        check_true(spd.is_ok(), "spd ok", fails);
        auto ilu0 = keel::sparse::ilu(*spd);
        check_true(ilu0.is_ok(), "ilu0 ok", fails);
        keel::sparse::IluOptions ilu_opts;
        ilu_opts.type = keel::sparse::IluType::Ilutp;
        ilu_opts.droptol = 1e-3;
        auto ilutp = keel::sparse::ilu(*spd, ilu_opts);
        check_true(ilutp.is_ok(), "ilutp ok", fails);
    }

    return (fails == 0) ? 0 : 1;
}
