#pragma once
#include "tables.cuh"
#include "struct_prop.cuh"
#include <vector>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <cuda_runtime.h>

namespace prism {

constexpr int MAX_SPARSE_K = 24;
constexpr float SPARSE_TAU = 0.008f;
constexpr float NEG_INF_F = -1.0e30f;
constexpr int SMEM_MAX_LB = 880;

struct SparseEntry {
    int32_t col;
    float prob;
};

#define PRISM_CUDA_CHECK(call) do { \
    cudaError_t err__ = (call); \
    if (err__ != cudaSuccess) { \
        std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err__)); \
        std::exit(1); \
    } \
} while (0)

__device__ __forceinline__ float lse2(float a, float b) {
    float mx = fmaxf(a, b);
    if (mx <= -1.0e29f) return NEG_INF_F;
    float diff = fminf(a, b) - mx;
    return (diff < -18.0f) ? mx : (mx + __logf(1.0f + __expf(diff)));
}

__device__ __forceinline__ float lse3(float a, float b, float c) {
    float mx = fmaxf(a, fmaxf(b, c));
    if (mx <= -1.0e29f) return NEG_INF_F;
    float s = __expf(a - mx) + __expf(b - mx) + __expf(c - mx);
    return mx + __logf(s);
}

__device__ __forceinline__ float lse5(float a, float b, float c, float d, float e) {
    float mx = fmaxf(a, fmaxf(b, fmaxf(c, fmaxf(d, e))));
    if (mx <= -1.0e29f) return NEG_INF_F;
    float s = __expf(a - mx) + __expf(b - mx) + __expf(c - mx) + __expf(d - mx) + __expf(e - mx);
    return mx + __logf(s);
}

__device__ __forceinline__ float lse6(float a, float b, float c, float d, float e, float f) {
    float mx = fmaxf(fmaxf(a, b), fmaxf(fmaxf(c, d), fmaxf(e, f)));
    if (mx <= -1.0e29f) return NEG_INF_F;
    float s = __expf(a - mx) + __expf(b - mx) + __expf(c - mx)
            + __expf(d - mx) + __expf(e - mx) + __expf(f - mx);
    return mx + __logf(s);
}

__device__ __forceinline__ float block_lse_reduce(float val, float* smem_red) {
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    for (int offset = 16; offset > 0; offset >>= 1) {
        float other = __shfl_down_sync(0xffffffffu, val, offset);
        val = lse2(val, other);
    }
    if (lane == 0) smem_red[wid] = val;
    __syncthreads();
    int num_warps = blockDim.x >> 5;
    if (wid == 0) {
        float v = (lane < num_warps) ? smem_red[lane] : NEG_INF_F;
        for (int offset = 16; offset > 0; offset >>= 1) {
            float other = __shfl_down_sync(0xffffffffu, v, offset);
            v = lse2(v, other);
        }
        if (lane == 0) smem_red[0] = v;
    }
    __syncthreads();
    return smem_red[0];
}

__device__ __forceinline__ float eval_struct_bonus(
    const SeqStructFeat& fa,
    const SeqStructFeat& fb,
    float w_struct,
    float w_burial)
{
    if (w_struct == 0.0f && w_burial == 0.0f) return 0.0f;
    float ratio = fa.pH * fb.pH * (1.0f / 0.36f)
                + fa.pE * fb.pE * (1.0f / 0.24f)
                + fa.pC * fb.pC * (1.0f / 0.40f);
    return w_struct * __logf(fmaxf(0.15f, ratio)) + w_burial * (fa.burial * fb.burial);
}

__device__ __forceinline__ float eval_prof_dot20(
    const float4* __restrict__ fA,
    const float4* __restrict__ sB)
{
    float acc = 0.0f;
    #pragma unroll
    for (int q = 0; q < 5; ++q) {
        float4 a = fA[q];
        float4 b = sB[q];
        acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    return acc;
}

__device__ __forceinline__ void accum_aa_vec(float (&raw)[20], uint8_t aa, float w) {
    if (aa < 20) raw[aa] += w;
    else if (aa == 20) { raw[3] += 0.5f * w; raw[2] += 0.5f * w; }
    else if (aa == 21) { raw[6] += 0.5f * w; raw[5] += 0.5f * w; }
    else if (aa == 22) { raw[9] += 0.5f * w; raw[10] += 0.5f * w; }
    else {
        float share = w * 0.05f;
        for (int a = 0; a < 20; ++a) raw[a] += share;
    }
}

__device__ __forceinline__ float prof_homolog_weight(float wy, float sim_uy, float prob) {
    return (prob >= 0.05f) ? (wy * (0.20f + 0.80f * sim_uy) * prob) : 0.0f;
}

template <bool USE_PROFILE>
__device__ inline void run_forward_backward_engine(
    const uint8_t* __restrict__ seqA,
    const float4* __restrict__ prof_freq_A,
    const SeqStructFeat* __restrict__ stA,
    const float* __restrict__ gapA,
    int LA,
    const uint8_t* __restrict__ seqB,
    const float4* __restrict__ prof_score_B,
    const SeqStructFeat* __restrict__ stB,
    const float* __restrict__ gapB,
    int LB,
    const float sub_mat[ALPHABET_SIZE][ALPHABET_SIZE],
    const ModelParams& mp,
    float* __restrict__ diag_base,
    float* __restrict__ ws_FM,
    uint16_t* __restrict__ ws_P1,
    float* __restrict__ smem_red,
    int mode,
    float fuse_w1)
{
    const int stride = LB + 2;
    float* Diag2_buf[3] = { diag_base + 0 * stride, diag_base + 1 * stride, diag_base + 2 * stride };
    float* M_buf[2]     = { diag_base + 3 * stride, diag_base + 4 * stride };
    float* Ix_buf[2]    = { diag_base + 5 * stride, diag_base + 6 * stride };
    float* Iy_buf[2]    = { diag_base + 7 * stride, diag_base + 8 * stride };
    float* Jx_buf[2]    = { diag_base + 9 * stride, diag_base + 10 * stride };
    float* Jy_buf[2]    = { diag_base + 11 * stride, diag_base + 12 * stride };

    for (int idx = threadIdx.x; idx < 13 * stride; idx += blockDim.x) {
        diag_base[idx] = NEG_INF_F;
    }
    __syncthreads();

    float thread_logZ = NEG_INF_F;

    auto match_emit = [&](int i0, int j0) -> float {
        float sub_s = USE_PROFILE
            ? eval_prof_dot20(prof_freq_A + static_cast<size_t>(i0) * 5, prof_score_B + static_cast<size_t>(j0) * 5)
            : sub_mat[seqA[i0]][seqB[j0]];
        float st_s = eval_struct_bonus(stA[i0], stB[j0], mp.w_struct, mp.w_burial);
        return sub_s + st_s + mp.match_shift;
    };

    // 1. Forward anti-diagonal wavefront sweep
    for (int d = 2; d <= LA + LB; ++d) {
        int j_min = max(1, d - LA);
        int j_max = min(LB, d - 1);

        const float* toM_prev2 = Diag2_buf[(d - 2) % 3];
        const float* m_prev1   = M_buf[(d - 1) & 1];
        const float* ix_prev1  = Ix_buf[(d - 1) & 1];
        const float* iy_prev1  = Iy_buf[(d - 1) & 1];
        const float* jx_prev1  = Jx_buf[(d - 1) & 1];
        const float* jy_prev1  = Jy_buf[(d - 1) & 1];

        float* toM_curr = Diag2_buf[d % 3];
        float* m_curr   = M_buf[d & 1];
        float* ix_curr  = Ix_buf[d & 1];
        float* iy_curr  = Iy_buf[d & 1];
        float* jx_curr  = Jx_buf[d & 1];
        float* jy_curr  = Jy_buf[d & 1];

        for (int j = j_min + threadIdx.x; j <= j_max; j += blockDim.x) {
            int i = d - j;

            float gB_open = mp.w_gap_mod * gapB[j - 1];
            float gA_open = mp.w_gap_mod * gapA[i - 1];

            float f_ix = (i > 1) ? lse2(m_prev1[j] + mp.t_MI + gB_open, ix_prev1[j] + mp.t_II) : NEG_INF_F;
            float f_jx = (i > 1) ? lse2(m_prev1[j] + mp.t_MJ, jx_prev1[j] + mp.t_JJ) : NEG_INF_F;
            float f_iy = (j > 1) ? lse3(m_prev1[j - 1] + mp.t_MI + gA_open, iy_prev1[j - 1] + mp.t_II, ix_prev1[j - 1] + mp.t_IxIy) : NEG_INF_F;
            float f_jy = (j > 1) ? lse3(m_prev1[j - 1] + mp.t_MJ, jy_prev1[j - 1] + mp.t_JJ, jx_prev1[j - 1] + mp.t_JxJy) : NEG_INF_F;

            int u_pre = i - 1;
            int v_pre = j - 1;
            int diff_pre = (u_pre >= v_pre) ? (u_pre - v_pre) : (v_pre - u_pre);
            int both_pre = min(u_pre, v_pre);
            int cap_pre  = min(both_pre, mp.both_cap);
            int ext_pre  = diff_pre + 2 * (both_pre - cap_pre);
            float from_start = mp.tau_start
                             + mp.tau_ext  * static_cast<float>(ext_pre)
                             + mp.tau_both * static_cast<float>(cap_pre);
            float from_prev  = (i > 1 && j > 1) ? toM_prev2[j - 1] : NEG_INF_F;
            float s_ij       = match_emit(i - 1, j - 1);
            float f_m        = s_ij + lse2(from_start, from_prev);

            m_curr[j]   = f_m;
            ix_curr[j]  = f_ix;
            iy_curr[j]  = f_iy;
            jx_curr[j]  = f_jx;
            jy_curr[j]  = f_jy;
            toM_curr[j] = lse5(f_m + mp.t_MM, f_ix + mp.t_IM, f_iy + mp.t_IM, f_jx + mp.t_JM, f_jy + mp.t_JM);

            ws_FM[static_cast<size_t>(i - 1) * LB + (j - 1)] = f_m;

            int u_suf = LA - i;
            int v_suf = LB - j;
            int diff_suf = (u_suf >= v_suf) ? (u_suf - v_suf) : (v_suf - u_suf);
            int both_suf = min(u_suf, v_suf);
            int cap_suf  = min(both_suf, mp.both_cap);
            int ext_suf  = diff_suf + 2 * (both_suf - cap_suf);
            float to_end = f_m + mp.tau_end
                         + mp.tau_ext  * static_cast<float>(ext_suf)
                         + mp.tau_both * static_cast<float>(cap_suf);
            thread_logZ = lse2(thread_logZ, to_end);
        }
        __syncthreads();
    }

    float logZ = block_lse_reduce(thread_logZ, smem_red);

    for (int idx = threadIdx.x; idx < 13 * stride; idx += blockDim.x) {
        diag_base[idx] = NEG_INF_F;
    }
    __syncthreads();

    // 2. Backward anti-diagonal wavefront sweep (exact adjoint of Forward)
    for (int d = LA + LB; d >= 2; --d) {
        int j_min = max(1, d - LA);
        int j_max = min(LB, d - 1);

        const float* bm_emit_next2 = Diag2_buf[(d + 2) % 3];
        const float* ix_next1      = Ix_buf[(d + 1) & 1];
        const float* iy_next1      = Iy_buf[(d + 1) & 1];
        const float* jx_next1      = Jx_buf[(d + 1) & 1];
        const float* jy_next1      = Jy_buf[(d + 1) & 1];

        float* bm_emit_curr = Diag2_buf[d % 3];
        float* ix_curr      = Ix_buf[d & 1];
        float* iy_curr      = Iy_buf[d & 1];
        float* jx_curr      = Jx_buf[d & 1];
        float* jy_curr      = Jy_buf[d & 1];

        for (int j = j_min + threadIdx.x; j <= j_max; j += blockDim.x) {
            int i = d - j;
            float b_m_diag = (i < LA && j < LB) ? bm_emit_next2[j + 1] : NEG_INF_F;

            float gB_open = mp.w_gap_mod * gapB[j - 1];
            float gA_open = mp.w_gap_mod * gapA[i - 1];

            float b_iy = lse2((j < LB) ? (iy_next1[j + 1] + mp.t_II) : NEG_INF_F, b_m_diag + mp.t_IM);
            float b_jy = lse2((j < LB) ? (jy_next1[j + 1] + mp.t_JJ) : NEG_INF_F, b_m_diag + mp.t_JM);
            float b_ix = lse3(
                (i < LA) ? (ix_next1[j] + mp.t_II) : NEG_INF_F,
                (j < LB) ? (iy_next1[j + 1] + mp.t_IxIy) : NEG_INF_F,
                b_m_diag + mp.t_IM
            );
            float b_jx = lse3(
                (i < LA) ? (jx_next1[j] + mp.t_JJ) : NEG_INF_F,
                (j < LB) ? (jy_next1[j + 1] + mp.t_JxJy) : NEG_INF_F,
                b_m_diag + mp.t_JM
            );

            int u_suf = LA - i;
            int v_suf = LB - j;
            int diff_suf = (u_suf >= v_suf) ? (u_suf - v_suf) : (v_suf - u_suf);
            int both_suf = min(u_suf, v_suf);
            int cap_suf  = min(both_suf, mp.both_cap);
            int ext_suf  = diff_suf + 2 * (both_suf - cap_suf);
            float to_end = mp.tau_end
                         + mp.tau_ext  * static_cast<float>(ext_suf)
                         + mp.tau_both * static_cast<float>(cap_suf);
            float b_m = lse6(
                to_end,
                b_m_diag + mp.t_MM,
                (i < LA) ? (ix_next1[j] + mp.t_MI + gB_open) : NEG_INF_F,
                (j < LB) ? (iy_next1[j + 1] + mp.t_MI + gA_open) : NEG_INF_F,
                (i < LA) ? (jx_next1[j] + mp.t_MJ) : NEG_INF_F,
                (j < LB) ? (jy_next1[j + 1] + mp.t_MJ) : NEG_INF_F
            );

            float s_ij = match_emit(i - 1, j - 1);
            bm_emit_curr[j] = b_m + s_ij;
            ix_curr[j]      = b_ix;
            iy_curr[j]      = b_iy;
            jx_curr[j]      = b_jx;
            jy_curr[j]      = b_jy;

            size_t cell_idx = static_cast<size_t>(i - 1) * LB + (j - 1);
            float f_m = ws_FM[cell_idx];
            float p = __expf(f_m + b_m - logZ);
            p = fminf(1.0f, fmaxf(0.0f, p));

            if (mode == 0) {
                ws_P1[cell_idx] = static_cast<uint16_t>(__float2uint_rn(p * 65535.0f));
            } else if (mode == 1) {
                float p1 = static_cast<float>(ws_P1[cell_idx]) * (1.0f / 65535.0f);
                ws_FM[cell_idx] = sqrtf(0.5f * (p1 * p1 + p * p));
            } else {
                float p1 = static_cast<float>(ws_P1[cell_idx]) * (1.0f / 65535.0f);
                ws_FM[cell_idx] = sqrtf(fuse_w1 * (p1 * p1) + (1.0f - fuse_w1) * (p * p));
            }
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void insert_top_k(SparseEntry (&top)[MAX_SPARSE_K], int& cnt, int32_t col, float prob) {
    if (cnt < MAX_SPARSE_K) {
        top[cnt++] = {col, prob};
    } else {
        int min_idx = 0;
        float min_p = top[0].prob;
        for (int m = 1; m < MAX_SPARSE_K; ++m) {
            if (top[m].prob < min_p) {
                min_p = top[m].prob;
                min_idx = m;
            }
        }
        if (prob > min_p) {
            top[min_idx] = {col, prob};
        }
    }
}

__device__ __forceinline__ void sort_entries_by_col(SparseEntry (&top)[MAX_SPARSE_K], int cnt) {
    for (int a = 1; a < cnt; ++a) {
        SparseEntry key = top[a];
        int b = a - 1;
        while (b >= 0 && top[b].col > key.col) {
            top[b + 1] = top[b];
            --b;
        }
        top[b + 1] = key;
    }
}

__device__ inline void extract_mea_and_sparse(
    int N, int u, int v, int idxA, int idxB, int LA, int LB,
    float* __restrict__ diag_ptr,
    const float* __restrict__ my_ws_FM,
    const int* __restrict__ d_pair_row_base,
    SparseEntry* __restrict__ d_sparse_entries,
    int* __restrict__ d_row_counts,
    float* __restrict__ d_sparse_rsums,
    float* __restrict__ d_full_rsums,
    float* __restrict__ d_pair_sim)
{
    int stride = LB + 2;
    float* mea_buf[3] = { diag_ptr + 0 * stride, diag_ptr + 1 * stride, diag_ptr + 2 * stride };
    for (int idx = threadIdx.x; idx < 3 * stride; idx += blockDim.x) {
        diag_ptr[idx] = 0.0f;
    }
    __syncthreads();

    for (int d = 2; d <= LA + LB; ++d) {
        int j_min = max(1, d - LA);
        int j_max = min(LB, d - 1);
        const float* mp2 = mea_buf[(d - 2) % 3];
        const float* mp1 = mea_buf[(d - 1) % 3];
        float* mc        = mea_buf[d % 3];
        for (int j = j_min + threadIdx.x; j <= j_max; j += blockDim.x) {
            int i = d - j;
            float p_ij = my_ws_FM[static_cast<size_t>(i - 1) * LB + (j - 1)];
            float diag_v = ((i > 1 && j > 1) ? mp2[j - 1] : 0.0f) + p_ij;
            float up_v   = (i > 1) ? mp1[j] : 0.0f;
            float left_v = (j > 1) ? mp1[j - 1] : 0.0f;
            mc[j] = fmaxf(diag_v, fmaxf(up_v, left_v));
        }
        __syncthreads();
    }
    if (threadIdx.x == 0 && d_pair_sim != nullptr) {
        float mea_score = mea_buf[(LA + LB) % 3][LB];
        float sim_min  = mea_score / static_cast<float>(LB);
        float sim_mean = (2.0f * mea_score) / static_cast<float>(LA + LB);
        float sim = fminf(1.0f, 0.80f * sim_min + 0.20f * sim_mean);
        d_pair_sim[u * N + v] = sim;
        d_pair_sim[v * N + u] = sim;
    }

    int base_AB = d_pair_row_base[idxA * N + idxB];
    for (int i = threadIdx.x; i < LA; i += blockDim.x) {
        SparseEntry top[MAX_SPARSE_K];
        int cnt = 0;
        float rsum_full = 0.0f;
        const float* row_ptr = my_ws_FM + static_cast<size_t>(i) * LB;
        for (int j = 0; j < LB; ++j) {
            float p = row_ptr[j];
            rsum_full += p;
            if (p >= SPARSE_TAU) {
                insert_top_k(top, cnt, j, p);
            }
        }
        sort_entries_by_col(top, cnt);
        float rsum_sp = 0.0f;
        SparseEntry* dst = d_sparse_entries + static_cast<size_t>(base_AB + i) * MAX_SPARSE_K;
        for (int m = 0; m < cnt; ++m) {
            dst[m] = top[m];
            rsum_sp += top[m].prob;
        }
        d_row_counts[base_AB + i]   = cnt;
        d_sparse_rsums[base_AB + i] = fminf(1.0f, rsum_sp);
        d_full_rsums[base_AB + i]   = fminf(1.0f, rsum_full);
    }

    int base_BA = d_pair_row_base[idxB * N + idxA];
    for (int j = threadIdx.x; j < LB; j += blockDim.x) {
        SparseEntry top[MAX_SPARSE_K];
        int cnt = 0;
        float csum_full = 0.0f;
        for (int i = 0; i < LA; ++i) {
            float p = my_ws_FM[static_cast<size_t>(i) * LB + j];
            csum_full += p;
            if (p >= SPARSE_TAU) {
                insert_top_k(top, cnt, i, p);
            }
        }
        sort_entries_by_col(top, cnt);
        float csum_sp = 0.0f;
        SparseEntry* dst = d_sparse_entries + static_cast<size_t>(base_BA + j) * MAX_SPARSE_K;
        for (int m = 0; m < cnt; ++m) {
            dst[m] = top[m];
            csum_sp += top[m].prob;
        }
        d_row_counts[base_BA + j]   = cnt;
        d_sparse_rsums[base_BA + j] = fminf(1.0f, csum_sp);
        d_full_rsums[base_BA + j]   = fminf(1.0f, csum_full);
    }
    __syncthreads();
}

__global__ void fused_dual_posterior_and_mea_kernel(
    int N,
    int num_pairs,
    const int2* __restrict__ d_pairs,
    const uint8_t* __restrict__ d_seqs,
    const SeqStructFeat* __restrict__ d_struct_feats,
    const float* __restrict__ d_gap_mods,
    const int* __restrict__ d_seq_offsets,
    const int* __restrict__ d_seq_lens,
    const int* __restrict__ d_pair_row_base,
    float* __restrict__ d_ws_FM_all,
    uint16_t* __restrict__ d_ws_P1_all,
    float* __restrict__ d_ws_diag_all,
    size_t max_pair_cells,
    size_t max_diag_floats,
    SparseEntry* __restrict__ d_sparse_entries,
    int* __restrict__ d_row_counts,
    float* __restrict__ d_sparse_rsums,
    float* __restrict__ d_full_rsums,
    float* __restrict__ d_pair_sim)
{
    __shared__ float smem_diag[13 * (SMEM_MAX_LB + 2)];
    __shared__ float smem_red[32];

    float* my_ws_FM    = d_ws_FM_all   + static_cast<size_t>(blockIdx.x) * max_pair_cells;
    uint16_t* my_ws_P1 = d_ws_P1_all   + static_cast<size_t>(blockIdx.x) * max_pair_cells;
    float* my_ws_diag  = d_ws_diag_all + static_cast<size_t>(blockIdx.x) * max_diag_floats;

    for (int pid = blockIdx.x; pid < num_pairs; pid += gridDim.x) {
        int2 uv = d_pairs[pid];
        int u = uv.x;
        int v = uv.y;
        int Lu = d_seq_lens[u];
        int Lv = d_seq_lens[v];

        if (Lu == 0 || Lv == 0) {
            if (threadIdx.x == 0) {
                d_pair_sim[u * N + v] = 0.0f;
                d_pair_sim[v * N + u] = 0.0f;
            }
            int base_uv = d_pair_row_base[u * N + v];
            for (int i = threadIdx.x; i < Lu; i += blockDim.x) {
                d_row_counts[base_uv + i]   = 0;
                d_sparse_rsums[base_uv + i] = 0.0f;
                d_full_rsums[base_uv + i]   = 0.0f;
            }
            int base_vu = d_pair_row_base[v * N + u];
            for (int j = threadIdx.x; j < Lv; j += blockDim.x) {
                d_row_counts[base_vu + j]   = 0;
                d_sparse_rsums[base_vu + j] = 0.0f;
                d_full_rsums[base_vu + j]   = 0.0f;
            }
            __syncthreads();
            continue;
        }

        bool swapped = (Lu < Lv);
        int idxA = swapped ? v : u;
        int idxB = swapped ? u : v;
        int LA = swapped ? Lv : Lu;
        int LB = swapped ? Lu : Lv;
        int offA = d_seq_offsets[idxA];
        int offB = d_seq_offsets[idxB];

        float* diag_ptr = (LB <= SMEM_MAX_LB) ? smem_diag : my_ws_diag;

        run_forward_backward_engine<false>(
            d_seqs + offA, nullptr, d_struct_feats + offA, d_gap_mods + offA, LA,
            d_seqs + offB, nullptr, d_struct_feats + offB, d_gap_mods + offB, LB,
            c_sub1, c_params1, diag_ptr, my_ws_FM, my_ws_P1, smem_red, 0, 0.5f
        );
        run_forward_backward_engine<false>(
            d_seqs + offA, nullptr, d_struct_feats + offA, d_gap_mods + offA, LA,
            d_seqs + offB, nullptr, d_struct_feats + offB, d_gap_mods + offB, LB,
            c_sub2, c_params2, diag_ptr, my_ws_FM, my_ws_P1, smem_red, 1, 0.5f
        );

        extract_mea_and_sparse(
            N, u, v, idxA, idxB, LA, LB, diag_ptr, my_ws_FM,
            d_pair_row_base, d_sparse_entries, d_row_counts, d_sparse_rsums, d_full_rsums, d_pair_sim
        );
    }
}

// Accumulate unnormalized 20-AA posterior counts per residue on GPU
__global__ void build_posterior_profiles_kernel(
    int N,
    const uint8_t* __restrict__ d_seqs,
    const int* __restrict__ d_seq_offsets,
    const int* __restrict__ d_seq_lens,
    const int* __restrict__ d_pair_row_base,
    const float* __restrict__ d_weights,
    const float* __restrict__ d_pair_sim,
    const SparseEntry* __restrict__ d_entries,
    const int* __restrict__ d_row_counts,
    float4* __restrict__ d_prof_raw,
    float self_anchor_w)
{
    int u = blockIdx.x;
    if (u >= N) return;
    int Lu = d_seq_lens[u];
    int u_off = d_seq_offsets[u];
    float wu = d_weights[u];

    for (int i = threadIdx.x; i < Lu; i += blockDim.x) {
        float raw[20] = {};
        accum_aa_vec(raw, d_seqs[u_off + i], self_anchor_w * wu);

        for (int y = 0; y < N; ++y) {
            if (y == u) continue;
            int base_uy_i = d_pair_row_base[u * N + y] + i;
            int cnt = d_row_counts[base_uy_i];
            if (cnt == 0) continue;
            float sim_uy = d_pair_sim[u * N + y];
            float wy = d_weights[y];
            int y_off = d_seq_offsets[y];
            const SparseEntry* row = d_entries + static_cast<size_t>(base_uy_i) * MAX_SPARSE_K;
            for (int m = 0; m < cnt; ++m) {
                float w_hom = prof_homolog_weight(wy, sim_uy, row[m].prob);
                if (w_hom > 0.0f) {
                    accum_aa_vec(raw, d_seqs[y_off + row[m].col], w_hom);
                }
            }
        }

        size_t base4 = static_cast<size_t>(u_off + i) * 5;
        #pragma unroll
        for (int q = 0; q < 5; ++q) {
            d_prof_raw[base4 + q] = make_float4(raw[4 * q + 0], raw[4 * q + 1], raw[4 * q + 2], raw[4 * q + 3]);
        }
    }
}

// Pass-2 Leave-Target-Out Profile-Enriched Forward-Backward Posterior Kernel + RMS Fusion
__global__ void profile_posterior_and_mea_kernel(
    int N,
    int num_pairs,
    const int2* __restrict__ d_pairs,
    const uint8_t* __restrict__ d_seqs,
    const float4* __restrict__ d_prof_raw,
    const float* __restrict__ d_weights,
    const float* __restrict__ d_in_pair_sim,
    const SeqStructFeat* __restrict__ d_struct_feats,
    const float* __restrict__ d_gap_mods,
    const int* __restrict__ d_seq_offsets,
    const int* __restrict__ d_seq_lens,
    const int* __restrict__ d_pair_row_base,
    float* __restrict__ d_ws_FM_all,
    uint16_t* __restrict__ d_ws_P1_all,
    float* __restrict__ d_ws_diag_all,
    float4* __restrict__ d_ws_prof_all,
    size_t max_pair_cells,
    size_t max_diag_floats,
    size_t max_seq_len,
    const SparseEntry* __restrict__ d_cons1_entries,
    const int* __restrict__ d_cons1_counts,
    SparseEntry* __restrict__ d_out_entries,
    int* __restrict__ d_out_counts,
    float* __restrict__ d_out_sparse_rsums,
    float* __restrict__ d_out_full_rsums,
    float* __restrict__ d_out_pair_sim,
    float pseudo_alpha,
    float fuse_w1)
{
    __shared__ float smem_diag[13 * (SMEM_MAX_LB + 2)];
    __shared__ float smem_red[32];

    float* my_ws_FM    = d_ws_FM_all   + static_cast<size_t>(blockIdx.x) * max_pair_cells;
    uint16_t* my_ws_P1 = d_ws_P1_all   + static_cast<size_t>(blockIdx.x) * max_pair_cells;
    float* my_ws_diag  = d_ws_diag_all + static_cast<size_t>(blockIdx.x) * max_diag_floats;
    float4* my_prof_A  = d_ws_prof_all + static_cast<size_t>(blockIdx.x) * (2ULL * max_seq_len * 5ULL);
    float4* my_prof_B  = my_prof_A     + (max_seq_len * 5ULL);

    for (int pid = blockIdx.x; pid < num_pairs; pid += gridDim.x) {
        int2 uv = d_pairs[pid];
        int u = uv.x;
        int v = uv.y;
        int Lu = d_seq_lens[u];
        int Lv = d_seq_lens[v];
        if (Lu == 0 || Lv == 0) continue;

        bool swapped = (Lu < Lv);
        int idxA = swapped ? v : u;
        int idxB = swapped ? u : v;
        int LA = swapped ? Lv : Lu;
        int LB = swapped ? Lu : Lv;
        int offA = d_seq_offsets[idxA];
        int offB = d_seq_offsets[idxB];

        float sim_AB = d_in_pair_sim[idxA * N + idxB];
        float wA = d_weights[idxA];
        float wB = d_weights[idxB];
        int base_AB = d_pair_row_base[idxA * N + idxB];
        int base_BA = d_pair_row_base[idxB * N + idxA];

        size_t total_cells = static_cast<size_t>(LA) * LB;
        for (size_t idx = threadIdx.x; idx < total_cells; idx += blockDim.x) {
            my_ws_P1[idx] = 0;
        }
        __syncthreads();

        // Build leave-target-out frequency profile for A and unpack Pass-1 consistency posteriors
        for (int i = threadIdx.x; i < LA; i += blockDim.x) {
            float raw[20];
            size_t base4 = static_cast<size_t>(offA + i) * 5;
            #pragma unroll
            for (int q = 0; q < 5; ++q) {
                float4 v4 = d_prof_raw[base4 + q];
                raw[4 * q + 0] = v4.x; raw[4 * q + 1] = v4.y;
                raw[4 * q + 2] = v4.z; raw[4 * q + 3] = v4.w;
            }

            int cnt = d_cons1_counts[base_AB + i];
            const SparseEntry* src = d_cons1_entries + static_cast<size_t>(base_AB + i) * MAX_SPARSE_K;
            uint16_t* dst_row = my_ws_P1 + static_cast<size_t>(i) * LB;
            for (int m = 0; m < cnt; ++m) {
                float pr = src[m].prob;
                dst_row[src[m].col] = static_cast<uint16_t>(__float2uint_rn(fminf(1.0f, pr) * 65535.0f));
                float w_sub = prof_homolog_weight(wB, sim_AB, pr);
                if (w_sub > 0.0f) {
                    accum_aa_vec(raw, d_seqs[offB + src[m].col], -w_sub);
                }
            }

            float sum_raw = 0.0f;
            for (int a = 0; a < 20; ++a) {
                raw[a] = fmaxf(0.0f, raw[a]);
                sum_raw += raw[a];
            }
            float inv_sum = (sum_raw > 1e-8f) ? (1.0f / sum_raw) : 0.05f;
            float freq[20];
            for (int a = 0; a < 20; ++a) {
                freq[a] = (sum_raw > 1e-8f) ? (raw[a] * inv_sum) : 0.05f;
            }

            float eff[20];
            for (int b = 0; b < 20; ++b) {
                float ps = 0.0f;
                for (int a = 0; a < 20; ++a) ps += freq[a] * c_markov_trans[a][b];
                eff[b] = (1.0f - pseudo_alpha) * freq[b] + pseudo_alpha * ps;
            }

            size_t dst4 = static_cast<size_t>(i) * 5;
            #pragma unroll
            for (int q = 0; q < 5; ++q) {
                my_prof_A[dst4 + q] = make_float4(eff[4 * q + 0], eff[4 * q + 1], eff[4 * q + 2], eff[4 * q + 3]);
            }
        }

        // Build leave-target-out pre-multiplied score profile for B
        for (int j = threadIdx.x; j < LB; j += blockDim.x) {
            float raw[20];
            size_t base4 = static_cast<size_t>(offB + j) * 5;
            #pragma unroll
            for (int q = 0; q < 5; ++q) {
                float4 v4 = d_prof_raw[base4 + q];
                raw[4 * q + 0] = v4.x; raw[4 * q + 1] = v4.y;
                raw[4 * q + 2] = v4.z; raw[4 * q + 3] = v4.w;
            }

            int cnt = d_cons1_counts[base_BA + j];
            const SparseEntry* src = d_cons1_entries + static_cast<size_t>(base_BA + j) * MAX_SPARSE_K;
            for (int m = 0; m < cnt; ++m) {
                float w_sub = prof_homolog_weight(wA, sim_AB, src[m].prob);
                if (w_sub > 0.0f) {
                    accum_aa_vec(raw, d_seqs[offA + src[m].col], -w_sub);
                }
            }

            float sum_raw = 0.0f;
            for (int a = 0; a < 20; ++a) {
                raw[a] = fmaxf(0.0f, raw[a]);
                sum_raw += raw[a];
            }
            float inv_sum = (sum_raw > 1e-8f) ? (1.0f / sum_raw) : 0.05f;
            float freq[20];
            for (int a = 0; a < 20; ++a) {
                freq[a] = (sum_raw > 1e-8f) ? (raw[a] * inv_sum) : 0.05f;
            }

            float eff[20];
            for (int b = 0; b < 20; ++b) {
                float ps = 0.0f;
                for (int a = 0; a < 20; ++a) ps += freq[a] * c_markov_trans[a][b];
                eff[b] = (1.0f - pseudo_alpha) * freq[b] + pseudo_alpha * ps;
            }

            float svec[20];
            for (int b = 0; b < 20; ++b) {
                float acc = 0.0f;
                for (int a = 0; a < 20; ++a) acc += eff[a] * c_sub_prof[a][b];
                svec[b] = acc;
            }

            size_t dst4 = static_cast<size_t>(j) * 5;
            #pragma unroll
            for (int q = 0; q < 5; ++q) {
                my_prof_B[dst4 + q] = make_float4(svec[4 * q + 0], svec[4 * q + 1], svec[4 * q + 2], svec[4 * q + 3]);
            }
        }
        __syncthreads();

        float* diag_ptr = (LB <= SMEM_MAX_LB) ? smem_diag : my_ws_diag;

        run_forward_backward_engine<true>(
            nullptr, my_prof_A, d_struct_feats + offA, d_gap_mods + offA, LA,
            nullptr, my_prof_B, d_struct_feats + offB, d_gap_mods + offB, LB,
            c_sub1, c_params_prof, diag_ptr, my_ws_FM, my_ws_P1, smem_red, 2, fuse_w1
        );

        extract_mea_and_sparse(
            N, u, v, idxA, idxB, LA, LB, diag_ptr, my_ws_FM,
            d_pair_row_base, d_out_entries, d_out_counts, d_out_sparse_rsums, d_out_full_rsums, d_out_pair_sim
        );
    }
}

__device__ __forceinline__ float triplet_bridge_weight(float wy, float sim_uy, float sim_yv, float inv_sim_uv) {
    float m = fminf(sim_uy, sim_yv);
    if (m < 0.04f) return 0.0f;
    float r = m * inv_sim_uv;
    float factor = (r >= 0.65f) ? fminf(1.45f, r) : (r * r * (1.0f / 0.65f));
    return wy * factor;
}

constexpr int CONS_WARPS_PER_BLOCK = 4;
constexpr int CONS_SMEM_MAX_LV = 2200;

__global__ void consistency_round_kernel(
    int N,
    int num_dir_pairs,
    const int2* __restrict__ d_dir_pairs,
    const int* __restrict__ d_seq_lens,
    const int* __restrict__ d_pair_row_base,
    const float* __restrict__ d_weights,
    const float* __restrict__ d_pair_sim,
    const SparseEntry* __restrict__ d_entries_in,
    const int* __restrict__ d_row_counts_in,
    const float* __restrict__ d_row_sums_in,
    SparseEntry* __restrict__ d_entries_out,
    int* __restrict__ d_row_counts_out,
    float* __restrict__ d_row_sums_out,
    float* __restrict__ d_cons_ws_all,
    size_t max_seq_len,
    float w_self)
{
    __shared__ float smem_acc[(CONS_WARPS_PER_BLOCK + 1) * CONS_SMEM_MAX_LV];
    __shared__ float smem_red[CONS_WARPS_PER_BLOCK];

    int warp_in_block = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    size_t block_ws_base = static_cast<size_t>(blockIdx.x) * (CONS_WARPS_PER_BLOCK + 1) * max_seq_len;

    float* warp_ws = (max_seq_len <= CONS_SMEM_MAX_LV)
        ? (smem_acc + warp_in_block * CONS_SMEM_MAX_LV)
        : (d_cons_ws_all + block_ws_base + static_cast<size_t>(warp_in_block) * max_seq_len);

    float* den_v_buf = (max_seq_len <= CONS_SMEM_MAX_LV)
        ? (smem_acc + CONS_WARPS_PER_BLOCK * CONS_SMEM_MAX_LV)
        : (d_cons_ws_all + block_ws_base + static_cast<size_t>(CONS_WARPS_PER_BLOCK) * max_seq_len);

    for (int dpid = blockIdx.x; dpid < num_dir_pairs; dpid += gridDim.x) {
        int2 uv = d_dir_pairs[dpid];
        int u = uv.x;
        int v = uv.y;
        int Lu = d_seq_lens[u];
        int Lv = d_seq_lens[v];
        if (Lu == 0 || Lv == 0) continue;

        float wu = d_weights[u];
        float wv = d_weights[v];
        float inv_sim_uv = 1.0f / fmaxf(0.12f, d_pair_sim[u * N + v]);

        float local_wb = 0.0f;
        for (int y = threadIdx.x; y < N; y += blockDim.x) {
            if (y == u || y == v) continue;
            local_wb += triplet_bridge_weight(d_weights[y], d_pair_sim[u * N + y], d_pair_sim[y * N + v], inv_sim_uv);
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
            local_wb += __shfl_down_sync(0xffffffffu, local_wb, offset);
        }
        if (lane == 0) smem_red[warp_in_block] = local_wb;
        __syncthreads();
        if (threadIdx.x == 0) {
            float wb = 0.0f;
            for (int w = 0; w < CONS_WARPS_PER_BLOCK; ++w) wb += smem_red[w];
            smem_red[0] = w_self * fmaxf(wu + wv, 0.18f * wb);
        }
        __syncthreads();

        float w_direct = smem_red[0];
        int pair_uv_base = d_pair_row_base[u * N + v];

        for (int k = threadIdx.x; k < Lv; k += blockDim.x) {
            float dv = w_direct;
            for (int y = 0; y < N; ++y) {
                if (y == u || y == v) continue;
                float w_uyv = triplet_bridge_weight(d_weights[y], d_pair_sim[u * N + y], d_pair_sim[y * N + v], inv_sim_uv);
                if (w_uyv > 0.0f) {
                    int base_vy_k = d_pair_row_base[v * N + y] + k;
                    if (d_row_counts_in[base_vy_k] > 0) {
                        dv += w_uyv * d_row_sums_in[base_vy_k];
                    }
                }
            }
            den_v_buf[k] = dv;
        }
        __syncthreads();

        for (int i = warp_in_block; i < Lu; i += CONS_WARPS_PER_BLOCK) {
            for (int k = lane; k < Lv; k += 32) {
                warp_ws[k] = 0.0f;
            }
            __syncwarp();

            int base_uv_i = pair_uv_base + i;
            int cnt_uv = d_row_counts_in[base_uv_i];
            const SparseEntry* row_uv = d_entries_in + static_cast<size_t>(base_uv_i) * MAX_SPARSE_K;
            if (lane < cnt_uv) {
                warp_ws[row_uv[lane].col] = w_direct * row_uv[lane].prob;
            }
            __syncwarp();

            float den_u = w_direct;
            for (int y = 0; y < N; ++y) {
                if (y == u || y == v) continue;
                float w_uyv = triplet_bridge_weight(d_weights[y], d_pair_sim[u * N + y], d_pair_sim[y * N + v], inv_sim_uv);
                if (w_uyv <= 0.0f) continue;
                int base_uy_i = d_pair_row_base[u * N + y] + i;
                int cnt_uy = d_row_counts_in[base_uy_i];
                if (cnt_uy == 0) continue;
                den_u += w_uyv * d_row_sums_in[base_uy_i];
                const SparseEntry* row_uy = d_entries_in + static_cast<size_t>(base_uy_i) * MAX_SPARSE_K;
                int pair_yv_base = d_pair_row_base[y * N + v];

                for (int a = 0; a < cnt_uy; ++a) {
                    int j = row_uy[a].col;
                    float wp_ij = w_uyv * row_uy[a].prob;
                    int base_yv_j = pair_yv_base + j;
                    int cnt_yv = d_row_counts_in[base_yv_j];
                    const SparseEntry* row_yv = d_entries_in + static_cast<size_t>(base_yv_j) * MAX_SPARSE_K;
                    if (lane < cnt_yv) {
                        warp_ws[row_yv[lane].col] += wp_ij * row_yv[lane].prob;
                    }
                    __syncwarp();
                }
            }

            for (int k = lane; k < Lv; k += 32) {
                float num = warp_ws[k];
                if (num > 0.0f) {
                    float p = num / fmaxf(den_u, fmaxf(den_v_buf[k], 1e-6f));
                    warp_ws[k] = fminf(1.0f, p);
                }
            }
            __syncwarp();

            SparseEntry top[MAX_SPARSE_K];
            int cnt = 0;
            for (int k_base = 0; k_base < Lv; k_base += 32) {
                int k = k_base + lane;
                float p = (k < Lv) ? warp_ws[k] : 0.0f;
                unsigned mask = __ballot_sync(0xffffffffu, p >= SPARSE_TAU);
                while (mask != 0u) {
                    int src_lane = __ffs(mask) - 1;
                    int cand_col = k_base + src_lane;
                    float cand_p = __shfl_sync(0xffffffffu, p, src_lane);
                    if (lane == 0) {
                        insert_top_k(top, cnt, cand_col, cand_p);
                    }
                    mask &= (mask - 1u);
                }
            }
            if (lane == 0) {
                sort_entries_by_col(top, cnt);
                float rsum_sp = 0.0f;
                SparseEntry* dst = d_entries_out + static_cast<size_t>(base_uv_i) * MAX_SPARSE_K;
                for (int m = 0; m < cnt; ++m) {
                    dst[m] = top[m];
                    rsum_sp += top[m].prob;
                }
                d_row_counts_out[base_uv_i] = cnt;
                d_row_sums_out[base_uv_i]   = fminf(1.0f, rsum_sp);
            }
            __syncwarp();
        }
        __syncthreads();
    }
}

struct GpuPosteriorResult {
    int N = 0;
    std::vector<int> pair_row_base;
    std::vector<SparseEntry> entries;
    std::vector<int> row_counts;
    std::vector<float> init_row_sums;
    std::vector<float> cons_row_sums;
    std::vector<float> gap_prob;
    std::vector<float> pair_sim;
};

} // namespace prism
