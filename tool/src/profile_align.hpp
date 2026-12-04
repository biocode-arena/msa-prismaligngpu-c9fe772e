#pragma once
#include "tables.cuh"
#include "struct_prop.cuh"
#include "gpu_posteriors.cuh"
#include "gpu_profile_dp.cuh"
#include "tree_weights.hpp"
#include <vector>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <numeric>
#include <cstdint>
#include <omp.h>

namespace prism {

struct AlignHyperParams {
    float alpha_gap      = 0.038f;  // posterior gap threshold preventing forced alignment of unalignable inserts
    float gap_open_core  = 0.085f;  // core-block position-specific short gap opening penalty
    float gap_ext_col    = 0.008f;  // short column gap extension penalty
    float long_open_mult = 2.80f;   // multiplier for long-insertion gap opening penalty (crossover ~24 cols)
    float gap_ext_long   = 0.0015f; // flat extension penalty for large internal insertions
    int   double_affine  = 1;       // 5-state double-affine profile-profile DP
};

struct Profile {
    std::vector<int> seq_ids;
    int length = 0;
    std::vector<std::vector<int32_t>> pos;
};

// Reusable host memory arena preventing repeated OS mmap/munmap page-fault churn on large families
struct AlignScratch {
    std::vector<float> score_mat;
    std::vector<uint16_t> tb;
    std::vector<float> dpM_prev, dpM_curr;
    std::vector<float> dpIX_prev, dpIX_curr;
    std::vector<float> dpIY_prev, dpIY_curr;
    std::vector<float> dpJX_prev, dpJX_curr;
    std::vector<float> dpJY_prev, dpJY_curr;

    std::vector<int32_t> col_cnt_A, col_cnt_B;
    std::vector<int32_t> col_ofs_A, col_ofs_B;
    std::vector<int32_t> col_cur_A, col_cur_B;
    std::vector<ColRes>  col_res_A, col_res_B;

    std::vector<float> occ_A, occ_B;
    std::vector<float> struct_order_A, struct_order_B;
    std::vector<float> gap_rew_A, gap_rew_B;
    std::vector<float> w_cont_A, w_cont_B;
    std::vector<float> open_in_A, open_in_B;
    std::vector<uint8_t> has_match_A, has_match_B;
    std::vector<SuperCol> scA, scB;
    std::vector<int32_t> orig_to_comp_B;
    std::vector<std::vector<int32_t>> col_in_B;
    std::vector<int2> gpu_steps;
};

inline Profile make_single_profile(int seq_id, int seq_len) {
    Profile p;
    p.seq_ids = {seq_id};
    p.length = seq_len;
    p.pos.resize(1);
    p.pos[0].resize(seq_len);
    for (int i = 0; i < seq_len; ++i) p.pos[0][i] = i;
    return p;
}

inline void strip_all_gap_columns(Profile& p) {
    int n = static_cast<int>(p.seq_ids.size());
    if (n == 0 || p.length == 0) {
        p.length = 0;
        for (auto& r : p.pos) r.clear();
        return;
    }
    int L = p.length;
    std::vector<uint8_t> has_any(L, 0);
    for (int r = 0; r < n; ++r) {
        const int32_t* row = p.pos[r].data();
        for (int c = 0; c < L; ++c) {
            if (row[c] >= 0) has_any[c] = 1;
        }
    }
    std::vector<int> keep;
    keep.reserve(L);
    for (int c = 0; c < L; ++c) {
        if (has_any[c]) keep.push_back(c);
    }
    int new_len = static_cast<int>(keep.size());
    if (new_len == L) return;
    for (int r = 0; r < n; ++r) {
        std::vector<int32_t> nr(new_len);
        const int32_t* src = p.pos[r].data();
        for (int k = 0; k < new_len; ++k) nr[k] = src[keep[k]];
        p.pos[r].swap(nr);
    }
    p.length = new_len;
}

inline void build_profile_csr_and_occ(
    const Profile& P,
    const std::vector<std::vector<SeqStructFeat>>& seq_structs,
    const std::vector<float>& weights,
    float W_total_P,
    float gap_open_core,
    float pair_w_scale,
    std::vector<int32_t>& col_cnt,
    std::vector<int32_t>& col_ofs,
    std::vector<int32_t>& col_cur,
    std::vector<ColRes>& col_res,
    std::vector<float>& occ,
    std::vector<float>& struct_order,
    std::vector<float>& w_cont,
    std::vector<float>& open_in)
{
    int nP = static_cast<int>(P.seq_ids.size());
    int LP = P.length;

    col_cnt.assign(LP, 0);
    occ.assign(LP, 0.0f);
    struct_order.assign(LP, 0.0f);
    w_cont.assign(LP, 0.0f);

    for (int r = 0; r < nP; ++r) {
        int s = P.seq_ids[r];
        float ws = weights[s];
        const auto& sf_vec = seq_structs[s];
        const int32_t* row = P.pos[r].data();
        int32_t prev_p = -1;
        for (int c = 0; c < LP; ++c) {
            int32_t p = row[c];
            if (p >= 0) {
                col_cnt[c]++;
                occ[c] += ws;
                const auto& sf = sf_vec[p];
                struct_order[c] += ws * (sf.pH + sf.pE);
                if (prev_p >= 0) w_cont[c] += ws;
            }
            prev_p = p;
        }
    }

    col_ofs.resize(LP + 1);
    col_ofs[0] = 0;
    for (int c = 0; c < LP; ++c) {
        col_ofs[c + 1] = col_ofs[c] + col_cnt[c];
        struct_order[c] = (occ[c] > 0.0f) ? (struct_order[c] / occ[c]) : 0.6f;
    }

    col_cur.assign(col_ofs.begin(), col_ofs.begin() + LP);
    col_res.resize(col_ofs[LP]);
    for (int r = 0; r < nP; ++r) {
        const int32_t* row = P.pos[r].data();
        for (int c = 0; c < LP; ++c) {
            int32_t p = row[c];
            if (p >= 0) {
                col_res[col_cur[c]++] = {r, p};
            }
        }
    }

    open_in.assign(LP + 1, 0.0f);
    float inv_W = 1.0f / std::max(1e-6f, W_total_P);
    for (int i = 1; i < LP; ++i) {
        float cont_frac = w_cont[i] * inv_W;
        float st_f = 0.65f + 0.60f * (0.5f * (struct_order[i - 1] + struct_order[i]));
        open_in[i] = gap_open_core * pair_w_scale * (cont_frac * cont_frac) * st_f;
    }
}

inline void build_super_cols(
    int L,
    const std::vector<uint8_t>& has_match,
    const std::vector<float>& occ,
    const std::vector<float>& w_cont,
    const std::vector<float>& gap_rew,
    const std::vector<float>& open_in,
    float W_other,
    const AlignHyperParams& hp,
    bool allow_compress,
    std::vector<SuperCol>& sc_out)
{
    sc_out.clear();
    sc_out.reserve(L);
    int c = 0;
    while (c < L) {
        float ext1  = gap_rew[c] - hp.gap_ext_col  * occ[c] * W_other;
        float extL1 = gap_rew[c] - hp.gap_ext_long * occ[c] * W_other;
        if (!allow_compress || has_match[c] || ext1 <= 0.0f) {
            sc_out.push_back({c, c, gap_rew[c], ext1, extL1, open_in[c + 1], 1});
            ++c;
            continue;
        }
        int end_c = c;
        while (end_c + 1 < L) {
            int nx = end_c + 1;
            float ext_nx = gap_rew[nx] - hp.gap_ext_col * occ[nx] * W_other;
            if (has_match[nx] || ext_nx <= 0.0f || w_cont[nx] < 0.95f * occ[nx]) break;
            end_c = nx;
        }
        if (end_c - c + 1 < 4) {
            for (int k = c; k <= end_c; ++k) {
                float ek  = gap_rew[k] - hp.gap_ext_col  * occ[k] * W_other;
                float eLk = gap_rew[k] - hp.gap_ext_long * occ[k] * W_other;
                sc_out.push_back({k, k, gap_rew[k], ek, eLk, open_in[k + 1], 1});
            }
        } else {
            // Keep first boundary column uncompressed
            sc_out.push_back({c, c, gap_rew[c], ext1, extL1, open_in[c + 1], 1});
            // Compress strictly interior insertion columns [c + 1 .. end_c - 1]
            float r_sum = 0.0f, e_sum = 0.0f, eL_sum = 0.0f;
            for (int k = c + 1; k <= end_c - 1; ++k) {
                r_sum  += gap_rew[k];
                e_sum  += (gap_rew[k] - hp.gap_ext_col  * occ[k] * W_other);
                eL_sum += (gap_rew[k] - hp.gap_ext_long * occ[k] * W_other);
            }
            sc_out.push_back({c + 1, end_c - 1, r_sum, e_sum, eL_sum, open_in[end_c], 0});
            // Keep last boundary column uncompressed
            float e_end  = gap_rew[end_c] - hp.gap_ext_col  * occ[end_c] * W_other;
            float eL_end = gap_rew[end_c] - hp.gap_ext_long * occ[end_c] * W_other;
            sc_out.push_back({end_c, end_c, gap_rew[end_c], e_end, eL_end, open_in[end_c + 1], 1});
        }
        c = end_c + 1;
    }
}

inline Profile align_two_profiles(
    const Profile& A,
    const Profile& B,
    const std::vector<std::vector<uint8_t>>& enc_seqs,
    const std::vector<std::vector<SeqStructFeat>>& seq_structs,
    const std::vector<float>& weights,
    const GpuPosteriorResult& post,
    const AlignHyperParams& hp,
    AlignScratch& sc,
    GpuProfileAligner* gpu_aligner,
    int num_threads)
{
    int nA = static_cast<int>(A.seq_ids.size());
    int nB = static_cast<int>(B.seq_ids.size());
    int LA = A.length;
    int LB = B.length;
    int N_total = post.N;

    Profile out;
    out.seq_ids.reserve(nA + nB);
    out.seq_ids.insert(out.seq_ids.end(), A.seq_ids.begin(), A.seq_ids.end());
    out.seq_ids.insert(out.seq_ids.end(), B.seq_ids.begin(), B.seq_ids.end());
    out.pos.resize(nA + nB);

    if (LA == 0) {
        out.length = LB;
        for (int r = 0; r < nA; ++r) out.pos[r].assign(LB, -1);
        for (int r = 0; r < nB; ++r) out.pos[nA + r] = B.pos[r];
        return out;
    }
    if (LB == 0) {
        out.length = LA;
        for (int r = 0; r < nA; ++r) out.pos[r] = A.pos[r];
        for (int r = 0; r < nB; ++r) out.pos[nA + r].assign(LA, -1);
        return out;
    }

    float W_total_A = 0.0f, W_total_B = 0.0f;
    for (int x : A.seq_ids) W_total_A += weights[x];
    for (int z : B.seq_ids) W_total_B += weights[z];
    float pair_w_scale = W_total_A * W_total_B;

    if (static_cast<int>(sc.col_in_B.size()) < nB) sc.col_in_B.resize(nB);
    for (int rb = 0; rb < nB; ++rb) {
        int z = B.seq_ids[rb];
        sc.col_in_B[rb].assign(enc_seqs[z].size(), -1);
        const int32_t* row = B.pos[rb].data();
        int32_t* dst = sc.col_in_B[rb].data();
        for (int cb = 0; cb < LB; ++cb) {
            int32_t kz = row[cb];
            if (kz >= 0) dst[kz] = cb;
        }
    }

    // 1. Build CSR of present residues per column + column occupancies & gap-opening penalties
    build_profile_csr_and_occ(
        A, seq_structs, weights, W_total_A, hp.gap_open_core, pair_w_scale,
        sc.col_cnt_A, sc.col_ofs_A, sc.col_cur_A, sc.col_res_A,
        sc.occ_A, sc.struct_order_A, sc.w_cont_A, sc.open_in_A
    );
    build_profile_csr_and_occ(
        B, seq_structs, weights, W_total_B, hp.gap_open_core, pair_w_scale,
        sc.col_cnt_B, sc.col_ofs_B, sc.col_cur_B, sc.col_res_B,
        sc.occ_B, sc.struct_order_B, sc.w_cont_B, sc.open_in_B
    );

    // 2. Compute posterior gap rewards and mark active match columns using CSR residue lists
    sc.gap_rew_A.resize(LA);
    sc.gap_rew_B.resize(LB);
    sc.has_match_A.assign(LA, 0);
    sc.has_match_B.assign(LB, 0);

    const int tot_res_A = sc.col_ofs_A[LA];
    const int tot_res_B = sc.col_ofs_B[LB];

    #pragma omp parallel for num_threads(num_threads) schedule(dynamic, 32) if (static_cast<int64_t>(tot_res_A) * nB >= 2048)
    for (int ca = 0; ca < LA; ++ca) {
        float g_acc  = 0.0f;
        float max_p  = 0.0f;
        float sum_wp = 0.0f;
        int beg = sc.col_ofs_A[ca];
        int end = sc.col_ofs_A[ca + 1];
        for (int idx = beg; idx < end; ++idx) {
            int ra = sc.col_res_A[idx].row;
            int ix = sc.col_res_A[idx].pos;
            int x  = A.seq_ids[ra];
            float wx = weights[x];
            int row_x = x * N_total;
            for (int rb = 0; rb < nB; ++rb) {
                int z = B.seq_ids[rb];
                float wxz = wx * weights[z];
                int base_row = post.pair_row_base[row_x + z] + ix;
                g_acc += wxz * post.gap_prob[base_row];
                int cnt = post.row_counts[base_row];
                if (cnt > 0) {
                    const SparseEntry* entries = post.entries.data() + static_cast<size_t>(base_row) * MAX_SPARSE_K;
                    const int32_t* z_map = sc.col_in_B[rb].data();
                    for (int m = 0; m < cnt; ++m) {
                        float pr = entries[m].prob;
                        sum_wp += wxz * pr;
                        if (pr > max_p) max_p = pr;
                        if (pr >= 0.18f) {
                            int32_t cb = z_map[entries[m].col];
                            if (cb >= 0) {
                                __atomic_store_n(&sc.has_match_B[cb], static_cast<uint8_t>(1), __ATOMIC_RELAXED);
                            }
                        }
                    }
                }
            }
        }
        float rew_ca = hp.alpha_gap * g_acc;
        float ext_ca = rew_ca - hp.gap_ext_col * sc.occ_A[ca] * W_total_B;
        sc.gap_rew_A[ca]   = rew_ca;
        sc.has_match_A[ca] = (max_p >= 0.18f || sum_wp >= 0.15f * std::max(0.0f, ext_ca)) ? 1 : 0;
    }

    #pragma omp parallel for num_threads(num_threads) schedule(dynamic, 32) if (static_cast<int64_t>(tot_res_B) * nA >= 2048)
    for (int cb = 0; cb < LB; ++cb) {
        float g_acc  = 0.0f;
        float max_p  = 0.0f;
        float sum_wp = 0.0f;
        int beg = sc.col_ofs_B[cb];
        int end = sc.col_ofs_B[cb + 1];
        for (int idx = beg; idx < end; ++idx) {
            int rb = sc.col_res_B[idx].row;
            int kz = sc.col_res_B[idx].pos;
            int z  = B.seq_ids[rb];
            float wz = weights[z];
            int row_z = z * N_total;
            for (int ra = 0; ra < nA; ++ra) {
                int x = A.seq_ids[ra];
                float wzx = wz * weights[x];
                int base_row = post.pair_row_base[row_z + x] + kz;
                g_acc += wzx * post.gap_prob[base_row];
                int cnt = post.row_counts[base_row];
                if (cnt > 0) {
                    const SparseEntry* entries = post.entries.data() + static_cast<size_t>(base_row) * MAX_SPARSE_K;
                    for (int m = 0; m < cnt; ++m) {
                        float pr = entries[m].prob;
                        sum_wp += wzx * pr;
                        if (pr > max_p) max_p = pr;
                    }
                }
            }
        }
        float rew_cb = hp.alpha_gap * g_acc;
        float ext_cb = rew_cb - hp.gap_ext_col * sc.occ_B[cb] * W_total_A;
        sc.gap_rew_B[cb] = rew_cb;
        if (max_p >= 0.18f || sum_wp >= 0.15f * std::max(0.0f, ext_cb)) {
            __atomic_store_n(&sc.has_match_B[cb], static_cast<uint8_t>(1), __ATOMIC_RELAXED);
        }
    }

    // 3. Compress contiguous zero-match unalignable insertion blocks into exact super-columns
    const bool allow_compress = (LA > 768 || LB > 768);
    build_super_cols(LA, sc.has_match_A, sc.occ_A, sc.w_cont_A, sc.gap_rew_A, sc.open_in_A, W_total_B, hp, allow_compress, sc.scA);
    build_super_cols(LB, sc.has_match_B, sc.occ_B, sc.w_cont_B, sc.gap_rew_B, sc.open_in_B, W_total_A, hp, allow_compress, sc.scB);

    const int LA_c = static_cast<int>(sc.scA.size());
    const int LB_c = static_cast<int>(sc.scB.size());

    sc.orig_to_comp_B.assign(LB, -1);
    for (int v = 0; v < LB_c; ++v) {
        if (sc.scB[v].can_match) {
            sc.orig_to_comp_B[sc.scB[v].start_col] = v;
        }
    }

    // Offload sparse matrix scatter + 5-state wavefront DP + traceback to GPU when active
    constexpr int64_t GPU_DP_MIN_CELLS = 2048;
    if (gpu_aligner != nullptr && static_cast<int64_t>(LA_c) * static_cast<int64_t>(LB_c) >= GPU_DP_MIN_CELLS) {
        gpu_aligner->run_gpu_dp(
            LA, LB, LA_c, LB_c,
            hp.long_open_mult, hp.double_affine,
            A.seq_ids, B.seq_ids,
            sc.scA, sc.scB, sc.col_ofs_A, sc.col_res_A,
            sc.col_in_B, sc.orig_to_comp_B, sc.gpu_steps
        );
        int L_out = static_cast<int>(sc.gpu_steps.size());
        out.length = L_out;
        for (int r = 0; r < nA; ++r) {
            out.pos[r].resize(L_out);
            const int32_t* src = A.pos[r].data();
            int32_t* dst = out.pos[r].data();
            for (int k = 0; k < L_out; ++k) {
                int ca = sc.gpu_steps[k].x;
                dst[k] = (ca >= 0) ? src[ca] : -1;
            }
        }
        for (int r = 0; r < nB; ++r) {
            out.pos[nA + r].resize(L_out);
            const int32_t* src = B.pos[r].data();
            int32_t* dst = out.pos[nA + r].data();
            for (int k = 0; k < L_out; ++k) {
                int cb = sc.gpu_steps[k].y;
                dst[k] = (cb >= 0) ? src[cb] : -1;
            }
        }
        return out;
    }

    // 4. Sparse scatter into compressed LA_c x LB_c score matrix (host fallback for small profiles)
    const size_t sm_size = static_cast<size_t>(LA_c) * LB_c;
    if (sc.score_mat.size() < sm_size) sc.score_mat.resize(sm_size);

    #pragma omp parallel for num_threads(num_threads) schedule(dynamic, 16) if (LA_c >= 48 && nA * nB >= 4)
    for (int u = 0; u < LA_c; ++u) {
        float* dst_row = sc.score_mat.data() + static_cast<size_t>(u) * LB_c;
        std::memset(dst_row, 0, static_cast<size_t>(LB_c) * sizeof(float));
        if (!sc.scA[u].can_match) continue;
        int ca = sc.scA[u].start_col;

        int beg = sc.col_ofs_A[ca];
        int end = sc.col_ofs_A[ca + 1];
        for (int idx = beg; idx < end; ++idx) {
            int ra = sc.col_res_A[idx].row;
            int ix = sc.col_res_A[idx].pos;
            int x  = A.seq_ids[ra];
            float wx = weights[x];
            int row_x = x * N_total;
            for (int rb = 0; rb < nB; ++rb) {
                int z = B.seq_ids[rb];
                int base_row = post.pair_row_base[row_x + z] + ix;
                int cnt = post.row_counts[base_row];
                if (cnt == 0) continue;
                float wxz = wx * weights[z];
                const SparseEntry* entries = post.entries.data() + static_cast<size_t>(base_row) * MAX_SPARSE_K;
                const int32_t* z_map = sc.col_in_B[rb].data();
                for (int m = 0; m < cnt; ++m) {
                    int32_t cb = z_map[entries[m].col];
                    int32_t v  = sc.orig_to_comp_B[cb];
                    if (v >= 0) {
                        dst_row[v] += wxz * entries[m].prob;
                    }
                }
            }
        }
    }

    // 5. Exact 5-state double-affine profile-profile DP with 16-bit packed traceback
    const size_t cols = static_cast<size_t>(LB_c + 1);
    const size_t tb_size = static_cast<size_t>(LA_c + 1) * cols;
    if (sc.tb.size() < tb_size) sc.tb.resize(tb_size);

    constexpr float DP_NEG_INF = -1.0e30f;
    auto init_row = [&](std::vector<float>& v) {
        if (v.size() < cols) v.resize(cols);
        std::fill_n(v.data(), cols, DP_NEG_INF);
    };
    init_row(sc.dpM_prev);  init_row(sc.dpM_curr);
    init_row(sc.dpIX_prev); init_row(sc.dpIX_curr);
    init_row(sc.dpIY_prev); init_row(sc.dpIY_curr);
    init_row(sc.dpJX_prev); init_row(sc.dpJX_curr);
    init_row(sc.dpJY_prev); init_row(sc.dpJY_curr);

    sc.dpM_prev[0] = 0.0f;
    sc.tb[0] = 0;
    for (int j = 1; j <= LB_c; ++j) {
        float step_b = sc.scB[j - 1].rew_sum;
        if (j == 1) {
            sc.dpIY_prev[j] = sc.dpM_prev[0] + step_b;
            sc.tb[j] = static_cast<uint16_t>(0u << 6);
        } else {
            sc.dpIY_prev[j] = sc.dpIY_prev[j - 1] + step_b;
            sc.tb[j] = static_cast<uint16_t>(2u << 6);
        }
    }

    const bool use_da = (hp.double_affine != 0);
    const SuperCol* __restrict__ scA_ptr = sc.scA.data();
    const SuperCol* __restrict__ scB_ptr = sc.scB.data();

    for (int i = 1; i <= LA_c; ++i) {
        float* __restrict__ dpM_p  = sc.dpM_prev.data();
        float* __restrict__ dpM_c  = sc.dpM_curr.data();
        float* __restrict__ dpIX_p = sc.dpIX_prev.data();
        float* __restrict__ dpIX_c = sc.dpIX_curr.data();
        float* __restrict__ dpIY_p = sc.dpIY_prev.data();
        float* __restrict__ dpIY_c = sc.dpIY_curr.data();
        float* __restrict__ dpJX_p = sc.dpJX_prev.data();
        float* __restrict__ dpJX_c = sc.dpJX_curr.data();
        float* __restrict__ dpJY_p = sc.dpJY_prev.data();
        float* __restrict__ dpJY_c = sc.dpJY_curr.data();

        dpM_c[0]  = DP_NEG_INF;
        dpIY_c[0] = DP_NEG_INF;
        if (use_da) {
            dpJX_c[0] = DP_NEG_INF;
            dpJY_c[0] = DP_NEG_INF;
        }

        uint16_t* __restrict__ tb_row = sc.tb.data() + static_cast<size_t>(i) * cols;
        const SuperCol& colA = scA_ptr[i - 1];

        {
            float step_a0 = colA.rew_sum;
            if (i == 1) {
                dpIX_c[0] = dpM_p[0] + step_a0;
                tb_row[0] = static_cast<uint16_t>(0u << 3);
            } else {
                dpIX_c[0] = dpIX_p[0] + step_a0;
                tb_row[0] = static_cast<uint16_t>(1u << 3);
            }
        }

        const float* __restrict__ sm_row = sc.score_mat.data() + static_cast<size_t>(i - 1) * LB_c;
        const float openA_i   = colA.open_after;
        const float openLA_i  = hp.long_open_mult * openA_i;
        const bool  is_last_i = (i == LA_c);
        const uint8_t can_m_i = colA.can_match;

        for (int j = 1; j <= LB_c; ++j) {
            const SuperCol& colB = scB_ptr[j - 1];
            const bool is_last_j = (j == LB_c);
            uint16_t tbits = 0;

            if (can_m_i & colB.can_match) {
                float best_m = dpM_p[j - 1];
                uint16_t src_m = 0;
                if (dpIX_p[j - 1] > best_m) { best_m = dpIX_p[j - 1]; src_m = 1; }
                if (dpIY_p[j - 1] > best_m) { best_m = dpIY_p[j - 1]; src_m = 2; }
                if (use_da) {
                    if (dpJX_p[j - 1] > best_m) { best_m = dpJX_p[j - 1]; src_m = 3; }
                    if (dpJY_p[j - 1] > best_m) { best_m = dpJY_p[j - 1]; src_m = 4; }
                }
                dpM_c[j] = (best_m <= -1.0e28f) ? DP_NEG_INF : (best_m + sm_row[j - 1]);
                tbits |= src_m;
            } else {
                dpM_c[j] = DP_NEG_INF;
            }

            const float openB_j = colB.open_after;
            const float step_a  = is_last_j ? colA.rew_sum : colA.ext_sum;
            float ix_from_m  = (dpM_p[j]  <= -1.0e28f) ? DP_NEG_INF : (dpM_p[j]  - openB_j + step_a);
            float ix_from_ix = (dpIX_p[j] <= -1.0e28f) ? DP_NEG_INF : (dpIX_p[j] + step_a);
            if (ix_from_m >= ix_from_ix) {
                dpIX_c[j] = ix_from_m;
            } else {
                dpIX_c[j] = ix_from_ix;
                tbits |= static_cast<uint16_t>(1u << 3);
            }

            if (use_da) {
                const float step_la  = is_last_j ? colA.rew_sum : colA.extL_sum;
                const float openLB_j = hp.long_open_mult * openB_j;
                float jx_from_m  = (dpM_p[j]  <= -1.0e28f) ? DP_NEG_INF : (dpM_p[j]  - openLB_j + step_la);
                float jx_from_jx = (dpJX_p[j] <= -1.0e28f) ? DP_NEG_INF : (dpJX_p[j] + step_la);
                if (jx_from_m >= jx_from_jx) {
                    dpJX_c[j] = jx_from_m;
                } else {
                    dpJX_c[j] = jx_from_jx;
                    tbits |= static_cast<uint16_t>(3u << 9);
                }
            }

            const float step_b = is_last_i ? colB.rew_sum : colB.ext_sum;
            float best_iy = (dpM_c[j - 1] <= -1.0e28f) ? DP_NEG_INF : (dpM_c[j - 1] - openA_i + step_b);
            uint16_t src_iy = 0;
            float iy_from_ix = (dpIX_c[j - 1] <= -1.0e28f) ? DP_NEG_INF : (dpIX_c[j - 1] - openA_i + step_b);
            if (iy_from_ix > best_iy) { best_iy = iy_from_ix; src_iy = 1; }
            float iy_from_iy = (dpIY_c[j - 1] <= -1.0e28f) ? DP_NEG_INF : (dpIY_c[j - 1] + step_b);
            if (iy_from_iy > best_iy) { best_iy = iy_from_iy; src_iy = 2; }
            if (use_da) {
                float iy_from_jx = (dpJX_c[j - 1] <= -1.0e28f) ? DP_NEG_INF : (dpJX_c[j - 1] - openA_i + step_b);
                if (iy_from_jx > best_iy) { best_iy = iy_from_jx; src_iy = 3; }
            }
            dpIY_c[j] = best_iy;
            tbits |= static_cast<uint16_t>(src_iy << 6);

            if (use_da) {
                const float step_lb = is_last_i ? colB.rew_sum : colB.extL_sum;
                float best_jy = (dpM_c[j - 1] <= -1.0e28f) ? DP_NEG_INF : (dpM_c[j - 1] - openLA_i + step_lb);
                uint16_t src_jy = 0;
                float jy_from_ix = (dpIX_c[j - 1] <= -1.0e28f) ? DP_NEG_INF : (dpIX_c[j - 1] - openLA_i + step_lb);
                if (jy_from_ix > best_jy) { best_jy = jy_from_ix; src_jy = 1; }
                float jy_from_jx = (dpJX_c[j - 1] <= -1.0e28f) ? DP_NEG_INF : (dpJX_c[j - 1] - openLA_i + step_lb);
                if (jy_from_jx > best_jy) { best_jy = jy_from_jx; src_jy = 3; }
                float jy_from_jy = (dpJY_c[j - 1] <= -1.0e28f) ? DP_NEG_INF : (dpJY_c[j - 1] + step_lb);
                if (jy_from_jy > best_jy) { best_jy = jy_from_jy; src_jy = 4; }
                dpJY_c[j] = best_jy;
                tbits |= static_cast<uint16_t>(src_jy << 12);
            }

            tb_row[j] = tbits;
        }

        sc.dpM_prev.swap(sc.dpM_curr);
        sc.dpIX_prev.swap(sc.dpIX_curr);
        sc.dpIY_prev.swap(sc.dpIY_curr);
        if (use_da) {
            sc.dpJX_prev.swap(sc.dpJX_curr);
            sc.dpJY_prev.swap(sc.dpJY_curr);
        }
    }

    int state = 0;
    float best_final = sc.dpM_prev[LB_c];
    if (sc.dpIX_prev[LB_c] > best_final) { best_final = sc.dpIX_prev[LB_c]; state = 1; }
    if (sc.dpIY_prev[LB_c] > best_final) { best_final = sc.dpIY_prev[LB_c]; state = 2; }
    if (use_da) {
        if (sc.dpJX_prev[LB_c] > best_final) { best_final = sc.dpJX_prev[LB_c]; state = 3; }
        if (sc.dpJY_prev[LB_c] > best_final) { best_final = sc.dpJY_prev[LB_c]; state = 4; }
    }

    struct Step { int ca; int cb; };
    std::vector<Step> steps;
    steps.reserve(LA + LB);

    int ci = LA_c, cj = LB_c;
    while (ci > 0 || cj > 0) {
        uint16_t tbits = sc.tb[static_cast<size_t>(ci) * cols + cj];
        if (state == 0) {
            steps.push_back({scA_ptr[ci - 1].start_col, scB_ptr[cj - 1].start_col});
            state = static_cast<int>(tbits & 7u);
            --ci;
            --cj;
        } else if (state == 1 || state == 3) {
            int shift = (state == 1) ? 3 : 9;
            for (int c = scA_ptr[ci - 1].end_col; c >= scA_ptr[ci - 1].start_col; --c) {
                steps.push_back({c, -1});
            }
            state = static_cast<int>((tbits >> shift) & 7u);
            --ci;
        } else {
            int shift = (state == 2) ? 6 : 12;
            for (int c = scB_ptr[cj - 1].end_col; c >= scB_ptr[cj - 1].start_col; --c) {
                steps.push_back({-1, c});
            }
            state = static_cast<int>((tbits >> shift) & 7u);
            --cj;
        }
    }
    std::reverse(steps.begin(), steps.end());

    int L_out = static_cast<int>(steps.size());
    out.length = L_out;
    for (int r = 0; r < nA; ++r) {
        out.pos[r].resize(L_out);
        const int32_t* src = A.pos[r].data();
        int32_t* dst = out.pos[r].data();
        for (int k = 0; k < L_out; ++k) {
            int ca = steps[k].ca;
            dst[k] = (ca >= 0) ? src[ca] : -1;
        }
    }
    for (int r = 0; r < nB; ++r) {
        out.pos[nA + r].resize(L_out);
        const int32_t* src = B.pos[r].data();
        int32_t* dst = out.pos[nA + r].data();
        for (int k = 0; k < L_out; ++k) {
            int cb = steps[k].cb;
            dst[k] = (cb >= 0) ? src[cb] : -1;
        }
    }
    return out;
}

// O(Lx + Lz) width-independent two-pointer merge-walk pairwise consistency + double-affine gap objective
inline double eval_pair_objective(
    int x, int Lx, const int32_t* __restrict__ col_x,
    int z, int Lz, const int32_t* __restrict__ col_z,
    double wxz,
    const GpuPosteriorResult& post,
    const AlignHyperParams& hp)
{
    if (x > z) {
        std::swap(x, z);
        std::swap(Lx, Lz);
        std::swap(col_x, col_z);
    }
    int N_total = post.N;
    int pair_xz = post.pair_row_base[x * N_total + z];
    int pair_zx = post.pair_row_base[z * N_total + x];

    double pos_score = 0.0;
    double pair_gap_pen = 0.0;
    double pending_pen = 0.0;
    int cur_run = 0;
    int state_gap = 0;
    bool seen_any = false;

    auto eval_run = [&](int run_len) -> double {
        if (run_len <= 0) return 0.0;
        if (!hp.double_affine) return 0.45 * hp.gap_open_core;
        double s_pen = 0.45 * (hp.gap_open_core + hp.gap_ext_col * static_cast<double>(run_len));
        double l_pen = 0.45 * (hp.long_open_mult * hp.gap_open_core + hp.gap_ext_long * static_cast<double>(run_len));
        return std::min(s_pen, l_pen);
    };

    int ix = 0, kz = 0;
    while (ix < Lx && kz < Lz) {
        int32_t cx = col_x[ix];
        int32_t cz = col_z[kz];
        if (cx == cz) {
            int base_row = pair_xz + ix;
            int cnt = post.row_counts[base_row];
            const SparseEntry* entries = post.entries.data() + static_cast<size_t>(base_row) * MAX_SPARSE_K;
            int lo = 0, hi = cnt - 1;
            while (lo <= hi) {
                int mid = (lo + hi) >> 1;
                int32_t mc = entries[mid].col;
                if (mc == kz) {
                    pos_score += entries[mid].prob;
                    break;
                } else if (mc < kz) {
                    lo = mid + 1;
                } else {
                    hi = mid - 1;
                }
            }
            if (seen_any) {
                pending_pen += eval_run(cur_run);
                pair_gap_pen += pending_pen;
            }
            pending_pen = 0.0;
            cur_run = 0;
            seen_any = true;
            state_gap = 0;
            ++ix;
            ++kz;
        } else if (cx < cz) {
            pos_score += hp.alpha_gap * post.gap_prob[pair_xz + ix];
            if (seen_any) {
                if (state_gap == 1) cur_run++;
                else { pending_pen += eval_run(cur_run); cur_run = 1; }
            }
            state_gap = 1;
            ++ix;
        } else {
            pos_score += hp.alpha_gap * post.gap_prob[pair_zx + kz];
            if (seen_any) {
                if (state_gap == 2) cur_run++;
                else { pending_pen += eval_run(cur_run); cur_run = 1; }
            }
            state_gap = 2;
            ++kz;
        }
    }
    while (ix < Lx) {
        pos_score += hp.alpha_gap * post.gap_prob[pair_xz + ix];
        ++ix;
    }
    while (kz < Lz) {
        pos_score += hp.alpha_gap * post.gap_prob[pair_zx + kz];
        ++kz;
    }
    return wxz * (pos_score - pair_gap_pen);
}

inline void build_res_to_col_by_seq(
    const Profile& msa,
    const std::vector<std::vector<uint8_t>>& enc_seqs,
    std::vector<std::vector<int32_t>>& res_to_col,
    int num_threads)
{
    int N_total = static_cast<int>(enc_seqs.size());
    if (static_cast<int>(res_to_col.size()) < N_total) {
        res_to_col.resize(N_total);
    }
    int n = static_cast<int>(msa.seq_ids.size());
    int L = msa.length;
    #pragma omp parallel for num_threads(num_threads) schedule(static) if (static_cast<int64_t>(n) * L >= 16384)
    for (int r = 0; r < n; ++r) {
        int s = msa.seq_ids[r];
        res_to_col[s].resize(enc_seqs[s].size());
        int32_t* dst = res_to_col[s].data();
        const int32_t* src = msa.pos[r].data();
        for (int c = 0; c < L; ++c) {
            int32_t p = src[c];
            if (p >= 0) dst[p] = c;
        }
    }
}

// Exact cross-bipartition objective evaluation: intra-group pairs are invariant under profile re-alignment
inline double compute_cross_objective(
    const std::vector<int>& group_A,
    const std::vector<int>& group_B,
    const std::vector<std::vector<int32_t>>& res_to_col,
    const std::vector<std::vector<uint8_t>>& enc_seqs,
    const std::vector<float>& weights,
    const GpuPosteriorResult& post,
    const AlignHyperParams& hp,
    int num_threads)
{
    int nA = static_cast<int>(group_A.size());
    int nB = static_cast<int>(group_B.size());
    int total_pairs = nA * nB;
    double cross_sum = 0.0;

    #pragma omp parallel for num_threads(num_threads) schedule(dynamic, 8) reduction(+:cross_sum) if (total_pairs >= 16)
    for (int idx = 0; idx < total_pairs; ++idx) {
        int x = group_A[idx / nB];
        int z = group_B[idx % nB];
        double wxz = static_cast<double>(weights[x]) * static_cast<double>(weights[z]);
        cross_sum += eval_pair_objective(
            x, static_cast<int>(enc_seqs[x].size()), res_to_col[x].data(),
            z, static_cast<int>(enc_seqs[z].size()), res_to_col[z].data(),
            wxz, post, hp
        );
    }
    return cross_sum;
}

inline void split_profile_by_seq_flag(
    const Profile& msa,
    const std::vector<uint8_t>& in_group_A,
    Profile& A,
    Profile& B)
{
    A = Profile{};
    B = Profile{};
    A.length = msa.length;
    B.length = msa.length;
    int n = static_cast<int>(msa.seq_ids.size());
    for (int r = 0; r < n; ++r) {
        int s = msa.seq_ids[r];
        if (in_group_A[s]) {
            A.seq_ids.push_back(s);
            A.pos.push_back(msa.pos[r]);
        } else {
            B.seq_ids.push_back(s);
            B.pos.push_back(msa.pos[r]);
        }
    }
    strip_all_gap_columns(A);
    strip_all_gap_columns(B);
}

inline Profile run_progressive_and_refinement(
    int N,
    const std::vector<TreeMerge>& merges,
    const std::vector<std::vector<uint8_t>>& enc_seqs,
    const std::vector<std::vector<SeqStructFeat>>& seq_structs,
    const std::vector<float>& weights,
    const GpuPosteriorResult& post,
    const AlignHyperParams& hp,
    GpuProfileAligner* gpu_aligner,
    int num_threads)
{
    if (N == 1) {
        return make_single_profile(0, static_cast<int>(enc_seqs[0].size()));
    }

    AlignScratch scratch;
    std::vector<Profile> node_profiles(2 * N - 1);
    std::vector<std::vector<int>> subtree_seqs(2 * N - 1);
    for (int i = 0; i < N; ++i) {
        node_profiles[i] = make_single_profile(i, static_cast<int>(enc_seqs[i].size()));
        subtree_seqs[i] = {i};
    }

    for (const auto& m : merges) {
        node_profiles[m.parent] = align_two_profiles(
            node_profiles[m.left], node_profiles[m.right],
            enc_seqs, seq_structs, weights, post, hp, scratch, gpu_aligner, num_threads
        );
        subtree_seqs[m.parent] = subtree_seqs[m.left];
        subtree_seqs[m.parent].insert(
            subtree_seqs[m.parent].end(),
            subtree_seqs[m.right].begin(),
            subtree_seqs[m.right].end()
        );
        node_profiles[m.left] = Profile{};
        node_profiles[m.right] = Profile{};
    }

    Profile msa = std::move(node_profiles[2 * N - 2]);
    strip_all_gap_columns(msa);
    if (N <= 2) return msa;

    std::vector<std::vector<int32_t>> msa_res_to_col, cand_res_to_col;
    build_res_to_col_by_seq(msa, enc_seqs, msa_res_to_col, num_threads);

    // Order single-sequence refinement from most divergent (orphans) to closest homologs
    std::vector<int> seq_order(N);
    std::iota(seq_order.begin(), seq_order.end(), 0);
    std::vector<float> avg_sim(N, 0.0f);
    for (int i = 0; i < N; ++i) {
        float s = 0.0f;
        for (int j = 0; j < N; ++j) if (i != j) s += post.pair_sim[i * N + j];
        avg_sim[i] = s / static_cast<float>(N - 1);
    }
    std::sort(seq_order.begin(), seq_order.end(), [&](int a, int b) {
        return avg_sim[a] < avg_sim[b];
    });

    int outer_iters = (N <= 50) ? 2 : 1;
    std::vector<uint8_t> flag_A(N, 0);
    std::vector<int> grp_A, grp_B;
    grp_A.reserve(N);
    grp_B.reserve(N);

    for (int outer = 0; outer < outer_iters; ++outer) {
        bool any_change = false;

        // 1. Single-sequence leave-one-out refinement
        for (int target_seq : seq_order) {
            std::fill(flag_A.begin(), flag_A.end(), 0);
            flag_A[target_seq] = 1;
            grp_A.assign(1, target_seq);
            grp_B.clear();
            for (int s = 0; s < N; ++s) if (s != target_seq) grp_B.push_back(s);

            Profile pA, pB;
            split_profile_by_seq_flag(msa, flag_A, pA, pB);
            Profile cand = align_two_profiles(pB, pA, enc_seqs, seq_structs, weights, post, hp, scratch, gpu_aligner, num_threads);
            strip_all_gap_columns(cand);
            build_res_to_col_by_seq(cand, enc_seqs, cand_res_to_col, num_threads);

            double old_cross = compute_cross_objective(grp_A, grp_B, msa_res_to_col, enc_seqs, weights, post, hp, num_threads);
            double new_cross = compute_cross_objective(grp_A, grp_B, cand_res_to_col, enc_seqs, weights, post, hp, num_threads);
            if (new_cross > old_cross + 1e-6) {
                msa = std::move(cand);
                msa_res_to_col.swap(cand_res_to_col);
                any_change = true;
            }
        }

        // 2. Tree-bipartition 2-cut refinement across internal tree edges
        for (int idx = static_cast<int>(merges.size()) - 2; idx >= 0; --idx) {
            int sub_node = merges[idx].parent;
            const auto& grp = subtree_seqs[sub_node];
            int gsz = static_cast<int>(grp.size());
            if (gsz <= 1 || gsz >= N - 1) continue;

            std::fill(flag_A.begin(), flag_A.end(), 0);
            for (int s : grp) flag_A[s] = 1;
            grp_A = grp;
            grp_B.clear();
            for (int s = 0; s < N; ++s) if (!flag_A[s]) grp_B.push_back(s);

            Profile pA, pB;
            split_profile_by_seq_flag(msa, flag_A, pA, pB);
            Profile cand = align_two_profiles(pA, pB, enc_seqs, seq_structs, weights, post, hp, scratch, gpu_aligner, num_threads);
            strip_all_gap_columns(cand);
            build_res_to_col_by_seq(cand, enc_seqs, cand_res_to_col, num_threads);

            double old_cross = compute_cross_objective(grp_A, grp_B, msa_res_to_col, enc_seqs, weights, post, hp, num_threads);
            double new_cross = compute_cross_objective(grp_A, grp_B, cand_res_to_col, enc_seqs, weights, post, hp, num_threads);
            if (new_cross > old_cross + 1e-6) {
                msa = std::move(cand);
                msa_res_to_col.swap(cand_res_to_col);
                any_change = true;
            }
        }

        if (!any_change) break;
    }

    return msa;
}

} // namespace prism
