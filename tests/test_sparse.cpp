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
    keel::unused(msg);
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

    // 6. ichol (nofill, ict, michol, upper, diagcomp, c64, errors)
    {
        i64 r[9] = {0, 1, 2, 0, 1, 2, 0, 1, 2};
        i64 c[9] = {0, 0, 0, 1, 1, 1, 2, 2, 2};
        f64 v[9] = {4.0, 1.0, 0.2, 1.0, 5.0, 1.0, 0.2, 1.0, 6.0};
        auto A = keel::sparse::from_triplets<f64>(3, 3, {r, 9}, {c, 9}, {v, 9});
        check_true(A.is_ok(), "ichol A ok", fails);

        // Make sparse pattern missing (2,0) and (0,2)
        i64 rs[7] = {0, 1, 0, 1, 2, 1, 2};
        i64 cs[7] = {0, 0, 1, 1, 1, 2, 2};
        f64 vs[7] = {4.0, 1.0, 1.0, 5.0, 1.0, 1.0, 6.0};
        auto S = keel::sparse::from_triplets<f64>(3, 3, {rs, 7}, {cs, 7}, {vs, 7});
        check_true(S.is_ok(), "ichol S ok", fails);

        auto L_nf = keel::sparse::ichol(*S);
        check_true(L_nf.is_ok() && keel::sparse::is_tril(*L_nf), "ichol nofill tril", fails);
        auto Lt = keel::sparse::transpose(*L_nf, true);
        auto LLt = keel::sparse::spgemm(*L_nf, Lt);
        auto diff_nf = keel::sparse::add(*LLt, 1.0, *S, -1.0);
        f64 err_nf = keel::sparse::norm(*diff_nf, keel::sparse::NormKind::Frobenius);
        check_true(err_nf < 1e-12, "ichol nofill tridiag exact", fails);

        keel::sparse::IcholOptions ict_opts;
        ict_opts.type = keel::sparse::IcholType::Ict;
        ict_opts.droptol = 0.0;
        ict_opts.upper = true;
        auto R_ict = keel::sparse::ichol(*A, ict_opts);
        check_true(R_ict.is_ok() && keel::sparse::is_triu(*R_ict), "ichol ict upper triu", fails);
        auto RtR = keel::sparse::spgemm(keel::sparse::transpose(*R_ict, true), *R_ict);
        auto diff_ict = keel::sparse::add(*RtR, 1.0, *A, -1.0);
        check_true(keel::sparse::norm(*diff_ict, keel::sparse::NormKind::Frobenius) < 1e-12,
                   "ichol ict droptol=0 exact", fails);

        // ICT with droptol > 0 + michol preserves row sums on symmetric matrix
        keel::sparse::IcholOptions m_opts;
        m_opts.type = keel::sparse::IcholType::Ict;
        m_opts.droptol = 0.2;
        m_opts.michol = true;
        auto L_m = keel::sparse::ichol(*A, m_opts);
        check_true(L_m.is_ok(), "ichol michol ok", fails);
        auto LLt_m = keel::sparse::spgemm(*L_m, keel::sparse::transpose(*L_m, true));
        f64 ones3[3] = {1.0, 1.0, 1.0};
        f64 y_a[3] = {}, y_m[3] = {};
        keel::sparse::spmv(*A, ones3, y_a);
        keel::sparse::spmv(*LLt_m, ones3, y_m);
        check_true(keel::abs(y_a[0] - y_m[0]) < 1e-12 &&
                   keel::abs(y_a[1] - y_m[1]) < 1e-12 &&
                   keel::abs(y_a[2] - y_m[2]) < 1e-12, "ichol michol rowsum", fails);

        // Indefinite matrix fails without diagcomp, succeeds with diagcomp
        i64 ri[3] = {0, 1, 2};
        i64 ci[3] = {0, 1, 2};
        f64 vi[3] = {-1.0, 2.0, 3.0};
        auto Ind = keel::sparse::from_triplets<f64>(3, 3, {ri, 3}, {ci, 3}, {vi, 3});
        check_true(keel::sparse::ichol(*Ind).is_err(), "ichol nonpositive fails", fails);
        keel::sparse::IcholOptions dc_opts;
        dc_opts.diagcomp = 2.0;
        auto L_dc = keel::sparse::ichol(*Ind, dc_opts);
        check_true(L_dc.is_ok() && keel::abs(L_dc->values[0] - 1.0) < 1e-12, "ichol diagcomp", fails);

        // Complex Hermitian PD ichol
        i64 rc[4] = {0, 1, 0, 1};
        i64 cc[4] = {0, 0, 1, 1};
        c64 vc[4] = {c64(4.0, 0.0), c64(1.0, -1.0), c64(1.0, 1.0), c64(5.0, 0.0)};
        auto Ac = keel::sparse::from_triplets<c64>(2, 2, {rc, 4}, {cc, 4}, {vc, 4});
        auto Lc = keel::sparse::ichol(*Ac);
        check_true(Lc.is_ok(), "ichol c64 ok", fails);
        auto LcHc = keel::sparse::spgemm(*Lc, keel::sparse::transpose(*Lc, true));
        auto diff_c = keel::sparse::add(*LcHc, c64(1.0, 0.0), *Ac, c64(-1.0, 0.0));
        check_true(keel::sparse::norm(*diff_c, keel::sparse::NormKind::Frobenius) < 1e-12, "ichol c64 exact", fails);

        auto Rect = keel::sparse::eye<f64>(2, 3);
        check_true(keel::sparse::ichol(Rect).is_err(), "ichol nonsquare error", fails);
    }

    // 7. Factorization & Permutation helpers
    {
        i64 rp[4] = {0, 1, 2, 3};
        i64 cp[4] = {0, 2, 1, 3};
        f64 vp[4] = {10.0, 20.0, 30.0, 40.0};
        auto A = keel::sparse::from_triplets<f64>(4, 4, {rp, 4}, {cp, 4}, {vp, 4});
        i64 perm[4] = {2, 0, 3, 1};
        auto Ap = keel::sparse::permute_sym(*A, {perm, 4});
        auto P = keel::sparse::perm_matrix<f64>(4, {perm, 4}, false);
        auto Pt = keel::sparse::transpose(P, false);
        auto PtAP = keel::sparse::spgemm(*keel::sparse::spgemm(Pt, *A), P);
        auto diff_p = keel::sparse::add(Ap, 1.0, *PtAP, -1.0);
        check_true(keel::sparse::norm(*diff_p, keel::sparse::NormKind::Frobenius) < 1e-12, "permute_sym == P'*A*P", fails);

        auto Pr = keel::sparse::perm_matrix<f64>(4, {perm, 4}, true);
        auto PrPrT = keel::sparse::spgemm(Pr, keel::sparse::transpose(Pr, false));
        auto diff_eye = keel::sparse::add(*PrPrT, 1.0, keel::sparse::eye<f64>(4, 4), -1.0);
        check_true(keel::sparse::norm(*diff_eye, keel::sparse::NormKind::Frobenius) < 1e-12, "perm_matrix orthogonal", fails);

        // row_equilibrate with an empty row (row 1 empty)
        i64 re_r[3] = {0, 0, 2};
        i64 re_c[3] = {0, 2, 1};
        f64 re_v[3] = {2.0, -8.0, 5.0};
        auto Ae = keel::sparse::from_triplets<f64>(3, 3, {re_r, 3}, {re_c, 3}, {re_v, 3});
        keel::sparse::SparseMatrix<f64> D_out;
        auto Eq = keel::sparse::row_equilibrate(*Ae, D_out);
        check_true(D_out.rows == 3 && D_out.cols == 3 && D_out.nnz() == 3, "row_equilibrate D dims", fails);
        auto D_Eq = keel::sparse::spgemm(D_out, Eq);
        auto diff_eq = keel::sparse::add(*D_Eq, 1.0, *Ae, -1.0);
        check_true(keel::sparse::norm(*diff_eq, keel::sparse::NormKind::Frobenius) < 1e-12, "row_equilibrate D*Eq == A", fails);
        check_true(keel::abs(keel::sparse::norm(Eq, keel::sparse::NormKind::Inf) - 1.25) < 1e-12,
                   "row_equilibrate inf norm == 1.25", fails);

        auto Sl = keel::sparse::slice_leading(*Ae, 2, 2);
        check_true(Sl.rows == 2 && Sl.cols == 2 && Sl.nnz() == 1, "slice_leading", fails);
    }

    // 8. Norms & Predicates
    {
        auto E0 = keel::sparse::SparseMatrix<f64>(0, 3);
        check_true(keel::sparse::norm(E0, keel::sparse::NormKind::One) == 0.0, "empty norm", fails);

        i64 vr[3] = {0, 2, 3};
        i64 vc[3] = {0, 0, 0};
        f64 vv[3] = {3.0, -4.0, 0.0};
        auto V = keel::sparse::from_triplets<f64>(4, 1, {vr, 3}, {vc, 3}, {vv, 3});
        check_true(keel::abs(keel::sparse::norm(*V, keel::sparse::NormKind::One) - 7.0) < 1e-12, "vec 1-norm", fails);
        check_true(keel::abs(keel::sparse::norm(*V, keel::sparse::NormKind::Inf) - 4.0) < 1e-12, "vec inf-norm", fails);
        check_true(keel::abs(keel::sparse::norm(*V, keel::sparse::NormKind::VectorP, 2.0) - 5.0) < 1e-12, "vec 2-norm", fails);
        check_true(keel::abs(keel::sparse::norm(*V, keel::sparse::NormKind::VectorP, 3.0) - keel::pow(91.0, 1.0 / 3.0)) < 1e-12, "vec 3-norm", fails);

        i64 mr[4] = {0, 1, 0, 1};
        i64 mc[4] = {0, 0, 1, 1};
        f64 mv[4] = {1.0, -2.0, 3.0, 4.0};
        auto M = keel::sparse::from_triplets<f64>(2, 2, {mr, 4}, {mc, 4}, {mv, 4});
        check_true(keel::abs(keel::sparse::norm(*M, keel::sparse::NormKind::One) - 7.0) < 1e-12, "mat 1-norm", fails);
        check_true(keel::abs(keel::sparse::norm(*M, keel::sparse::NormKind::Inf) - 6.0) < 1e-12, "mat inf-norm", fails);
        check_true(keel::is_nan(keel::sparse::norm(*M, keel::sparse::NormKind::VectorP, 2.0)), "mat 2-norm NaN", fails);

        // NaN propagation
        i64 nr[2] = {0, 1};
        i64 nc[2] = {0, 1};
        f64 nv[2] = {10.0, keel::kNaN};
        auto MN = keel::sparse::from_triplets<f64>(2, 2, {nr, 2}, {nc, 2}, {nv, 2});
        check_true(keel::is_nan(keel::sparse::norm(*MN, keel::sparse::NormKind::One)), "mat 1-norm NaN prop", fails);
        check_true(keel::is_nan(keel::sparse::norm(*MN, keel::sparse::NormKind::Inf)), "mat inf-norm NaN prop", fails);

        // Skew-symmetric and skew-Hermitian
        i64 sr[2] = {1, 0};
        i64 sc[2] = {0, 1};
        f64 sv[2] = {3.5, -3.5};
        auto SkR = keel::sparse::from_triplets<f64>(2, 2, {sr, 2}, {sc, 2}, {sv, 2});
        check_true(keel::sparse::is_skew_hermitian_or_symmetric(*SkR, false), "skew symmetric f64", fails);

        i64 sh_r[3] = {0, 1, 0};
        i64 sh_c[3] = {0, 0, 1};
        c64 sh_v[3] = {c64(0.0, 2.0), c64(1.0, 3.0), c64(-1.0, 3.0)};
        auto SkH = keel::sparse::from_triplets<c64>(2, 2, {sh_r, 3}, {sh_c, 3}, {sh_v, 3});
        check_true(keel::sparse::is_skew_hermitian_or_symmetric(*SkH, true), "skew hermitian c64", fails);
        check_true(!keel::sparse::is_skew_hermitian_or_symmetric(*SkH, false), "not skew symmetric c64", fails);

        // is_tril / is_triu
        i64 lur[2] = {0, 1};
        i64 luc[2] = {0, 1};
        u8 luv[2] = {1, 1};
        auto DiagU8 = keel::sparse::from_triplets<u8>(2, 3, {lur, 2}, {luc, 2}, {luv, 2});
        check_true(keel::sparse::is_tril(*DiagU8) && keel::sparse::is_triu(*DiagU8), "u8 diag tril & triu", fails);
    }

    // 9. Diagonals & Structural Transforms
    {
        // Tall 4x3 matrix for spdiags orientation
        i64 dr[4] = {0, 1, 0, 3};
        i64 dc[4] = {0, 0, 2, 1};
        f64 dv[4] = {1.0, 2.0, 3.0, 4.0};
        auto A = keel::sparse::from_triplets<f64>(4, 3, {dr, 4}, {dc, 4}, {dv, 4});
        auto diags = keel::sparse::nonzero_diags(*A);
        check_true(diags.size() == 4 && diags[0] == -2 && diags[1] == -1 && diags[2] == 0 && diags[3] == 2,
                   "nonzero_diags", fails);

        Array<f64> B_ext(3 * 4, 0.0);
        keel::sparse::extract_diags(*A, diags.as_ref(), B_ext.data(), 3);
        // For m=4 >= n=3, row index in B is col: (3,1) is on diag -2 at col=1 -> B[1 + 0*3] = 4.0
        check_true(B_ext[1] == 4.0 && B_ext[0 + 3] == 2.0 && B_ext[0 + 6] == 1.0 && B_ext[2 + 9] == 3.0,
                   "extract_diags tall orientation", fails);

        // replace_diags: replace diag 0 with [10, 20, 30] and clear diag 2 with 0
        f64 B_rep[6] = {10.0, 20.0, 30.0, 0.0, 0.0, 0.0};
        i64 rep_d[2] = {0, 2};
        auto Rep = keel::sparse::replace_diags(*A, B_rep, 3, 2, {rep_d, 2});
        check_true(Rep.is_ok(), "replace_diags ok", fails);
        f64 dRep[12] = {};
        keel::sparse::to_dense(*Rep, dRep, 4);
        check_true(dRep[0] == 10.0 && dRep[1] == 2.0 && dRep[5] == 20.0 && dRep[7] == 4.0 &&
                   dRep[8] == 0.0 && dRep[10] == 30.0, "replace_diags values", fails);

        // diag_from_vec / diag_from_sparse_vec / diag_extract
        f64 v3[3] = {5.0, 0.0, 8.0};
        auto D1 = keel::sparse::diag_from_vec<f64>(3, v3, 1);
        check_true(D1.rows == 4 && D1.cols == 4 && D1.nnz() == 2, "diag_from_vec k=1", fails);
        auto Vcol = keel::sparse::diag_extract(D1, 1);
        check_true(Vcol.rows == 3 && Vcol.cols == 1 && Vcol.nnz() == 2, "diag_extract k=1", fails);
        auto D1b = keel::sparse::diag_from_sparse_vec(Vcol, -2);
        check_true(D1b.rows == 5 && D1b.cols == 5 && D1b.nnz() == 2, "diag_from_sparse_vec k=-2", fails);

        // flip, rot90, repmat, circshift, repelem
        auto F0 = keel::sparse::flip(*A, 0);
        auto F1 = keel::sparse::flip(*A, 1);
        auto R1 = keel::sparse::rot90(*A, 1);
        auto R2 = keel::sparse::rot90(*A, 2);
        auto R3 = keel::sparse::rot90(*A, -1);
        auto R4 = keel::sparse::rot90(R1, 3);
        check_true(F0.rows == 4 && F1.cols == 3 && R1.rows == 3 && R1.cols == 4 && R2.rows == 4, "flip/rot90 dims", fails);
        auto diff_r4 = keel::sparse::add(R4, 1.0, *A, -1.0);
        check_true(keel::sparse::norm(*diff_r4, keel::sparse::NormKind::Frobenius) < 1e-12, "rot90(rot90(A,1),3)==A", fails);
        auto diff_r3 = keel::sparse::add(R3, 1.0, keel::sparse::rot90(*A, 3), -1.0);
        check_true(keel::sparse::norm(*diff_r3, keel::sparse::NormKind::Frobenius) < 1e-12, "rot90(-1)==rot90(3)", fails);

        auto RM = keel::sparse::repmat(*A, 2, 3);
        check_true(RM.rows == 8 && RM.cols == 9 && RM.nnz() == A->nnz() * 6, "repmat", fails);

        auto CS = keel::sparse::circshift(*A, -1, 1);
        auto CS_back = keel::sparse::circshift(CS, 1, -1);
        auto diff_cs = keel::sparse::add(CS_back, 1.0, *A, -1.0);
        check_true(keel::sparse::norm(*diff_cs, keel::sparse::NormKind::Frobenius) < 1e-12, "circshift roundtrip", fails);

        usize rmap[5] = {0, 0, 2, 3, 3};
        usize cmap[4] = {0, 1, 1, 2};
        auto RE = keel::sparse::repelem(*A, {rmap, 5}, {cmap, 4});
        check_true(RE.rows == 5 && RE.cols == 4, "repelem dims", fails);
        f64 dRE[20] = {};
        keel::sparse::to_dense(RE, dRE, 5);
        check_true(dRE[0] == 1.0 && dRE[1] == 1.0 && dRE[8] == 4.0 && dRE[9] == 4.0 && dRE[15] == 3.0,
                   "repelem values", fails);

        // replace_nz_values + accum_div_counts
        f64 new_nz[4] = {10.0, 20.0, 30.0, 0.0};
        auto RNZ = keel::sparse::replace_nz_values<f64, f64>(*A, {new_nz, 4});
        check_true(RNZ.is_ok() && RNZ->nnz() == 3, "replace_nz_values drops zero", fails);
        f64 cnt_v[4] = {2.0, 4.0, 5.0, 1.0};
        auto Cnt = keel::sparse::replace_nz_values<f64, f64>(*A, {cnt_v, 4});
        auto Mean = keel::sparse::accum_div_counts(*RNZ, *Cnt);
        check_true(Mean.nnz() == 3 && keel::abs(Mean.values[0] - 5.0) < 1e-12 &&
                   keel::abs(Mean.values[1] - 5.0) < 1e-12 && keel::abs(Mean.values[2] - 6.0) < 1e-12,
                   "accum_div_counts", fails);
    }

    // 10. Elementwise, Comparisons, Broadcast & Reductions
    {
        i64 r[3] = {0, 1, 0};
        i64 c[3] = {0, 0, 1};
        f64 v[3] = {-4.0, 2.25, 0.0};
        auto A = keel::sparse::from_triplets<f64>(2, 2, {r, 3}, {c, 3}, {v, 3});
        auto AbsA = keel::sparse::unary_map_real(*A, keel::sparse::UnaryOp::Abs);
        check_true(AbsA.nnz() == 2 && AbsA.values[0] == 4.0 && AbsA.values[1] == 2.25, "unary_map_real abs", fails);
        auto FlrA = keel::sparse::unary_map(*A, keel::sparse::UnaryOp::Floor);
        check_true(FlrA.values[0] == -4.0 && FlrA.values[1] == 2.0, "unary_map floor", fails);
        auto SqrtC = keel::sparse::unary_sqrt_as_complex(*A);
        check_true(SqrtC.nnz() == 2 && keel::abs(SqrtC.values[0] - c64(0.0, 2.0)) < 1e-12 &&
                   keel::abs(SqrtC.values[1] - c64(1.5, 0.0)) < 1e-12, "unary_sqrt_as_complex", fails);
        auto PowA = keel::sparse::pow_scalar(*A, 2.0);
        check_true(PowA.values[0] == 16.0 && keel::abs(PowA.values[1] - 5.0625) < 1e-12, "pow_scalar", fails);

        // ewise_cmp_sparse
        i64 br[2] = {0, 1};
        i64 bc[2] = {0, 1};
        f64 bv[2] = {1.0, 3.0};
        auto B = keel::sparse::from_triplets<f64>(2, 2, {br, 2}, {bc, 2}, {bv, 2});
        auto Lt = keel::sparse::ewise_cmp_sparse(*A, *B, keel::sparse::CmpOp::Lt);
        check_true(Lt.nnz() == 2, "ewise_cmp_sparse Lt", fails);
        auto Eq = keel::sparse::ewise_cmp_sparse(*A, *B, keel::sparse::CmpOp::Eq);
        check_true(Eq.nnz() == 1, "ewise_cmp_sparse Eq (0==0 at (0,1))", fails);
        auto Or = keel::sparse::ewise_cmp_sparse(*A, *B, keel::sparse::CmpOp::Or);
        check_true(Or.nnz() == 3, "ewise_cmp_sparse Or", fails);

        // ewise_mul_dense_broadcast: 2x1 sparse * [10, 20; 0, Inf] (2x2 dense)
        f64 col_v[2] = {2.0, 0.0};
        i64 col_r[1] = {0};
        i64 col_c[1] = {0};
        auto S21 = keel::sparse::from_triplets<f64>(2, 1, {col_r, 1}, {col_c, 1}, {col_v, 1});
        f64 D22[4] = {10.0, 0.0, 20.0, keel::kInf};
        auto BMul = keel::sparse::ewise_mul_dense_broadcast(*S21, D22, 2, 2, 2);
        check_true(BMul.is_ok() && BMul->rows == 2 && BMul->cols == 2, "broadcast mul dims", fails);
        f64 dBM[4] = {};
        keel::sparse::to_dense(*BMul, dBM, 2);
        check_true(dBM[0] == 20.0 && dBM[1] == 0.0 && dBM[2] == 40.0 && keel::is_nan(dBM[3]),
                   "broadcast mul values + 0*Inf=NaN", fails);

        // reduce_sum & reduce_prod
        i64 rr[4] = {0, 1, 0, 1};
        i64 rc[4] = {0, 0, 1, 1};
        f64 rv[4] = {2.0, 3.0, -2.0, 4.0};
        auto R = keel::sparse::from_triplets<f64>(2, 2, {rr, 4}, {rc, 4}, {rv, 4});
        auto S_all = keel::sparse::reduce_sum(*R, -1);
        auto S_col = keel::sparse::reduce_sum(*R, 1);
        auto S_row = keel::sparse::reduce_sum(*R, 2);
        check_true(S_all.nnz() == 1 && S_all.values[0] == 7.0, "reduce_sum all", fails);
        check_true(S_col.rows == 1 && S_col.cols == 2 && S_col.values[0] == 5.0 && S_col.values[1] == 2.0,
                   "reduce_sum dim=1", fails);
        check_true(S_row.rows == 2 && S_row.cols == 1 && S_row.nnz() == 1 && S_row.values[0] == 7.0,
                   "reduce_sum dim=2 drops zero", fails);

        auto P_all = keel::sparse::reduce_prod(*R, -1);
        auto P_col = keel::sparse::reduce_prod(*R, 1);
        auto P_row = keel::sparse::reduce_prod(*R, 2);
        check_true(P_all.nnz() == 1 && P_all.values[0] == -48.0, "reduce_prod all", fails);
        check_true(P_col.values[0] == 6.0 && P_col.values[1] == -8.0, "reduce_prod dim=1", fails);
        check_true(P_row.values[0] == -4.0 && P_row.values[1] == 12.0, "reduce_prod dim=2", fails);

        auto R_sp = keel::sparse::from_triplets<f64>(2, 2, {rr, 2}, {rc, 2}, {rv, 2});
        check_true(keel::sparse::reduce_prod(*R_sp, -1).nnz() == 0, "reduce_prod implicit zero", fails);
        auto E03 = keel::sparse::SparseMatrix<f64>(0, 3);
        auto P_e = keel::sparse::reduce_prod(E03, 1);
        check_true(P_e.rows == 1 && P_e.cols == 3 && P_e.nnz() == 3 && P_e.values[0] == 1.0,
                   "reduce_prod 0x3 dim=1 ones", fails);
    }

    // 11. Complex (c64), Logical (u8), and edge-case coverage across all explicit instantiations
    {
        // c64 structural, diag, norm, equilibrate, permute, unary, reduce
        i64 cr[3] = {0, 1, 0};
        i64 cc[3] = {0, 0, 1};
        c64 cv[3] = {c64(3.0, 4.0), c64(0.0, -2.0), c64(-1.5, 2.5)};
        auto Ac = keel::sparse::from_triplets<c64>(2, 3, {cr, 3}, {cc, 3}, {cv, 3});
        check_true(Ac.is_ok(), "Ac ok", fails);

        keel::sparse::SparseMatrix<f64> Dc;
        auto Ac_eq = keel::sparse::row_equilibrate(*Ac, Dc);
        check_true(Dc.values[0] == 5.0 && Dc.values[1] == 2.0, "row_equilibrate c64 D", fails);
        auto DAc = keel::sparse::spgemm(keel::sparse::cast<c64>(Dc), Ac_eq);
        auto diff_dc = keel::sparse::add(*DAc, c64(1.0, 0.0), *Ac, c64(-1.0, 0.0));
        check_true(keel::sparse::norm(*diff_dc, keel::sparse::NormKind::Frobenius) < 1e-12, "row_equilibrate c64", fails);

        auto Slc = keel::sparse::slice_leading(*Ac, 2, 2);
        check_true(Slc.rows == 2 && Slc.cols == 2 && Slc.nnz() == 3, "slice_leading c64", fails);

        // Wide 2x3 extract_diags orientation (m < n => row_idx in B is row)
        auto d_c = keel::sparse::nonzero_diags(*Ac);
        check_true(d_c.size() == 3 && d_c[0] == -1 && d_c[1] == 0 && d_c[2] == 1, "nonzero_diags c64", fails);
        Array<c64> Bc(2 * 3, c64(0.0, 0.0));
        keel::sparse::extract_diags(*Ac, d_c.as_ref(), Bc.data(), 2);
        // (1,0) on diag -1 -> row=1 -> Bc[1 + 0*2] = (0,-2); (0,1) on diag 1 -> row=0 -> Bc[0 + 2*2] = (-1.5, 2.5)
        check_true(Bc[1] == c64(0.0, -2.0) && Bc[4] == c64(-1.5, 2.5), "extract_diags wide c64", fails);

        c64 Bc_rep[2] = {c64(7.0, 1.0), c64(8.0, -1.0)};
        i64 d0[1] = {0};
        auto RepC = keel::sparse::replace_diags(*Ac, Bc_rep, 2, 1, {d0, 1});
        check_true(RepC.is_ok() && RepC->nnz() == 4, "replace_diags c64", fails);

        auto Dc_vec = keel::sparse::diag_from_vec<c64>(2, Bc_rep, 0);
        auto Dc_ext = keel::sparse::diag_extract(Dc_vec, 0);
        auto Dc_row = keel::sparse::transpose(Dc_ext, false);
        auto Dc_from_row = keel::sparse::diag_from_sparse_vec(Dc_row, 1);
        check_true(Dc_from_row.rows == 3 && Dc_from_row.cols == 3 && Dc_from_row.nnz() == 2, "diag_from_sparse_vec c64 row", fails);

        auto Fc = keel::sparse::flip(*Ac, 0);
        auto Rc = keel::sparse::rot90(*Ac, 1);
        auto RMc = keel::sparse::repmat(*Ac, 1, 2);
        auto CSc = keel::sparse::circshift(*Ac, 1, 1);
        usize rmc[2] = {1, 0};
        usize cmc[3] = {0, 1, 1};
        auto REc = keel::sparse::repelem(*Ac, {rmc, 2}, {cmc, 3});
        check_true(Fc.nnz() == 3 && Rc.rows == 3 && Rc.cols == 2 && RMc.cols == 6 && CSc.nnz() == 3 && REc.nnz() == 4,
                   "c64 structural transforms", fails);

        auto Um_im = keel::sparse::unary_map_real(*Ac, keel::sparse::UnaryOp::Imag);
        auto Um_re = keel::sparse::unary_map_real(*Ac, keel::sparse::UnaryOp::Real);
        auto Um_cj = keel::sparse::unary_map(*Ac, keel::sparse::UnaryOp::Conj);
        auto Um_sg = keel::sparse::unary_map(*Ac, keel::sparse::UnaryOp::Sign);
        auto PowC = keel::sparse::pow_scalar(*Ac, 2.0);
        check_true(Um_im.nnz() == 3 && Um_re.nnz() == 2 && Um_cj.values[0] == c64(3.0, -4.0) &&
                   keel::abs(keel::abs(Um_sg.values[0]) - 1.0) < 1e-12 &&
                   keel::abs(PowC.values[0] - c64(-7.0, 24.0)) < 1e-12, "c64 unary & pow", fails);

        auto SumC = keel::sparse::reduce_sum(*Ac, -1);
        auto ProdC = keel::sparse::reduce_prod(*Ac, 1);
        check_true(SumC.values[0] == c64(1.5, 4.5) && ProdC.nnz() == 1, "c64 reduce", fails);

        // c64 permute_sym + perm_matrix
        i64 p2[2] = {1, 0};
        auto SqC = keel::sparse::slice_leading(*Ac, 2, 2);
        auto PSymC = keel::sparse::permute_sym(SqC, {p2, 2});
        auto PmC = keel::sparse::perm_matrix<c64>(2, {p2, 2}, false);
        check_true(PSymC.nnz() == 3 && PmC.nnz() == 2, "c64 perm", fails);

        // u8 instantiations
        i64 ur[2] = {0, 1};
        i64 uc[2] = {0, 1};
        u8 uv[2] = {1, 1};
        auto Au = keel::sparse::from_triplets<u8>(2, 2, {ur, 2}, {uc, 2}, {uv, 2});
        check_true(keel::sparse::norm(*Au, keel::sparse::NormKind::One) == 1.0 &&
                   keel::sparse::norm(*Au, keel::sparse::NormKind::Inf) == 1.0 &&
                   !keel::sparse::is_skew_hermitian_or_symmetric(*Au, false), "u8 norm/skew", fails);
        auto PSymU = keel::sparse::permute_sym(*Au, {p2, 2});
        auto SlU = keel::sparse::slice_leading(*Au, 1, 2);
        auto PmU = keel::sparse::perm_matrix<u8>(2, {p2, 2}, true);
        auto Du = keel::sparse::nonzero_diags(*Au);
        u8 Bu[2] = {};
        keel::sparse::extract_diags(*Au, Du.as_ref(), Bu, 2);
        u8 Bu_rep[2] = {1, 1};
        i64 d1[1] = {1};
        auto RepU = keel::sparse::replace_diags(*Au, Bu_rep, 2, 1, {d1, 1});
        auto Dvu = keel::sparse::diag_from_vec<u8>(2, Bu_rep, 0);
        auto Exu = keel::sparse::diag_extract(Dvu, 0);
        auto Dsu = keel::sparse::diag_from_sparse_vec(Exu, 0);
        auto Fu = keel::sparse::flip(*Au, 1);
        auto Ru = keel::sparse::rot90(*Au, 2);
        auto RMu = keel::sparse::repmat(*Au, 2, 2);
        auto CSu = keel::sparse::circshift(*Au, 1, 0);
        auto REu = keel::sparse::repelem(*Au, {rmc, 2}, {cmc, 3});
        auto UmU = keel::sparse::unary_map_real(*Au, keel::sparse::UnaryOp::Abs);
        f64 nz_f[2] = {2.5, 3.5};
        auto RnzFU = keel::sparse::replace_nz_values<f64, u8>(*Au, {nz_f, 2});
        u8 denseU[2] = {1, 0};
        auto BmulU = keel::sparse::ewise_mul_dense_broadcast(*Au, denseU, 2, 1, 2);
        check_true(PSymU.nnz() == 2 && SlU.nnz() == 1 && PmU.nnz() == 2 && Bu[0] == 1 &&
                   RepU.is_ok() && RepU->nnz() == 3 && Dsu.nnz() == 2 && Fu.nnz() == 2 &&
                   Ru.nnz() == 2 && RMu.nnz() == 8 && CSu.nnz() == 2 && REu.nnz() == 3 &&
                   UmU.nnz() == 2 && RnzFU.is_ok() && RnzFU->values[1] == 3.5 &&
                   BmulU.is_ok() && BmulU->nnz() == 1, "u8 all kernels", fails);

        // Remaining CmpOp + reduce_prod 0*Inf=NaN + row vector dim=0
        i64 r_inf[2] = {0, 0};
        i64 c_inf[2] = {0, 1};
        f64 v_inf[2] = {keel::kInf, 2.0};
        auto R_inf = keel::sparse::from_triplets<f64>(2, 2, {r_inf, 2}, {c_inf, 2}, {v_inf, 2});
        auto P_inf_all = keel::sparse::reduce_prod(*R_inf, -1);
        auto P_inf_col = keel::sparse::reduce_prod(*R_inf, 1);
        auto P_inf_row = keel::sparse::reduce_prod(*R_inf, 2);
        check_true(P_inf_all.nnz() == 1 && keel::is_nan(P_inf_all.values[0]) &&
                   P_inf_col.nnz() == 1 && keel::is_nan(P_inf_col.values[0]) &&
                   P_inf_row.nnz() == 1 && P_inf_row.values[0] == 2.0 * keel::kInf,
                   "reduce_prod 0*Inf=NaN", fails);

        auto Ne = keel::sparse::ewise_cmp_sparse(*R_inf, *R_inf, keel::sparse::CmpOp::Ne);
        auto Le = keel::sparse::ewise_cmp_sparse(*R_inf, *R_inf, keel::sparse::CmpOp::Le);
        auto Gt = keel::sparse::ewise_cmp_sparse(*R_inf, *R_inf, keel::sparse::CmpOp::Gt);
        auto Ge = keel::sparse::ewise_cmp_sparse(*R_inf, *R_inf, keel::sparse::CmpOp::Ge);
        auto And = keel::sparse::ewise_cmp_sparse(*R_inf, *R_inf, keel::sparse::CmpOp::And);
        auto Xor = keel::sparse::ewise_cmp_sparse(*R_inf, *R_inf, keel::sparse::CmpOp::Xor);
        check_true(Ne.nnz() == 0 && Le.nnz() == 4 && Gt.nnz() == 0 && Ge.nnz() == 4 &&
                   And.nnz() == 2 && Xor.nnz() == 0, "ewise_cmp_sparse remaining ops", fails);
    }

    return (fails == 0) ? 0 : 1;
}
