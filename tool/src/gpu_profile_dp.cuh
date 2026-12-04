#pragma once
#include "gpu_posteriors.cuh"
#include <vector>
#include <cstring>
#include <cstdint>
#include <algorithm>
#include <cuda_runtime.h>

namespace prism {

struct ColRes {
    int32_t row;
    int32_t pos;
};

struct SuperCol {
    int32_t start_col;
    int32_t end_col;
    float rew_sum;
    float ext_sum;
    float extL_sum;
    float open_after;
    uint8_t can_match;
};

struct BoundState {
    float m;
    float ix;
    float iy;
    float jx;
    float jy;
};

__global__ void gpu_scatter_score_rows_kernel(
    int LA_c,
    int LB_c,
    int nB,
    int N_total,
    const SuperCol* __restrict__ d_scA,
    const int32_t* __restrict__ d_col_ofs_A,
    const ColRes* __restrict__ d_col_res_A,
    const int* __restrict__ d_seq_ids_A,
    const int* __restrict__ d_seq_ids_B,
    const int* __restrict__ d_b_map_ofs,
    const int32_t* __restrict__ d_flat_col_in_B,
    const int32_t* __restrict__ d_orig_to_comp_B,
    const float* __restrict__ d_weights,
    const int* __restrict__ d_pair_row_base,
    const SparseEntry* __restrict__ d_entries,
    const int* __restrict__ d_row_counts,
    float* __restrict__ d_score_mat)
{
    int u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= LA_c) return;
    if (!d_scA[u].can_match) return;

    int ca  = d_scA[u].start_col;
    int beg = d_col_ofs_A[ca];
    int end = d_col_ofs_A[ca + 1];
    if (beg >= end) return;

    float* dst_row = d_score_mat + static_cast<size_t>(u) * LB_c;
    for (int idx = beg; idx < end; ++idx) {
        int ra = d_col_res_A[idx].row;
        int ix = d_col_res_A[idx].pos;
        int x  = d_seq_ids_A[ra];
        float wx = d_weights[x];
        int row_x = x * N_total;
        for (int rb = 0; rb < nB; ++rb) {
            int z = d_seq_ids_B[rb];
            int base_row = d_pair_row_base[row_x + z] + ix;
            int cnt = d_row_counts[base_row];
            if (cnt == 0) continue;
            float wxz = wx * d_weights[z];
            const SparseEntry* entries = d_entries + static_cast<size_t>(base_row) * MAX_SPARSE_K;
            const int32_t* z_map = d_flat_col_in_B + d_b_map_ofs[rb];
            for (int m = 0; m < cnt; ++m) {
                int32_t cb = z_map[entries[m].col];
                if (cb >= 0) {
                    int32_t v = d_orig_to_comp_B[cb];
                    if (v >= 0) {
                        dst_row[v] += wxz * entries[m].prob;
                    }
                }
            }
        }
    }
}

__device__ __forceinline__ uint32_t gpu_load_acquire_u32(const uint32_t* ptr) {
    uint32_t val;
    asm volatile("ld.global.acquire.gpu.u32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
    return val;
}

__device__ __forceinline__ void gpu_store_release_u32(uint32_t* ptr, uint32_t val) {
    asm volatile("st.global.release.gpu.u32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
}

// Multi-SM 32x32 Tiled Coalesced 5-State Double-Affine Wavefront DP + In-Kernel Traceback
__global__ void __launch_bounds__(32, 4) gpu_tiled_wavefront_dp_kernel(
    int LA_c,
    int LB_c,
    int NT_A,
    int NT_B,
    float long_open_mult,
    int use_da,
    const SuperCol* __restrict__ d_scA,
    const SuperCol* __restrict__ d_scB,
    const float* __restrict__ d_pref_rew_A,
    const float* __restrict__ d_pref_rew_B,
    const int2* __restrict__ d_tile_order,
    const float* __restrict__ d_score_mat,
    BoundState* __restrict__ d_h_bound,
    BoundState* __restrict__ d_v_bound,
    uint32_t* __restrict__ d_tile_done,
    int* __restrict__ d_next_tile,
    uint16_t* __restrict__ d_tb,
    int2* __restrict__ d_steps_rev,
    int* __restrict__ d_num_steps)
{
    __shared__ float    s_score[32][33];
    __shared__ uint16_t s_tb[32][33];
    __shared__ SuperCol s_scA[32];
    __shared__ SuperCol s_scB[32];
    __shared__ float    s_M[33][33];
    __shared__ float    s_IX[33][33];
    __shared__ float    s_IY[33][33];
    __shared__ float    s_JX[33][33];
    __shared__ float    s_JY[33][33];
    __shared__ int      s_task_id;

    constexpr float DP_NEG_INF = -1.0e30f;
    const int lane = threadIdx.x;
    const int total_tiles = NT_A * NT_B;
    const size_t cols = static_cast<size_t>(LB_c + 1);

    while (true) {
        if (lane == 0) {
            s_task_id = atomicAdd(d_next_tile, 1);
        }
        __syncwarp();
        int task_id = s_task_id;
        if (task_id >= total_tiles) break;

        int2 tc = d_tile_order[task_id];
        int ti = tc.x;
        int tj = tc.y;
        int i0 = ti * 32;
        int j0 = tj * 32;
        int tile_h = min(32, LA_c - i0);
        int tile_w = min(32, LB_c - j0);

        if (lane == 0) {
            if (ti > 0) {
                const uint32_t* p_top = d_tile_done + (ti - 1) * NT_B + tj;
                while (gpu_load_acquire_u32(p_top) == 0u) {}
            }
            if (tj > 0) {
                const uint32_t* p_left = d_tile_done + ti * NT_B + (tj - 1);
                while (gpu_load_acquire_u32(p_left) == 0u) {}
            }
        }
        __syncwarp();

        if (lane < tile_h) s_scA[lane] = d_scA[i0 + lane];
        if (lane < tile_w) s_scB[lane] = d_scB[j0 + lane];

        // Load top boundary r = 0, c = 0 .. tile_w
        for (int c = lane; c <= tile_w; c += 32) {
            int j = j0 + c;
            if (ti == 0) {
                if (j == 0) {
                    s_M[0][0]  = 0.0f;
                    s_IX[0][0] = DP_NEG_INF;
                    s_IY[0][0] = DP_NEG_INF;
                    s_JX[0][0] = DP_NEG_INF;
                    s_JY[0][0] = DP_NEG_INF;
                    d_tb[0]    = 0u;
                } else {
                    s_M[0][c]  = DP_NEG_INF;
                    s_IX[0][c] = DP_NEG_INF;
                    s_IY[0][c] = d_pref_rew_B[j];
                    s_JX[0][c] = DP_NEG_INF;
                    s_JY[0][c] = DP_NEG_INF;
                    if (c >= 1) {
                        d_tb[j] = (j == 1) ? 0u : static_cast<uint16_t>(2u << 6);
                    }
                }
            } else {
                BoundState bs = d_h_bound[static_cast<size_t>(ti - 1) * (LB_c + 1) + j];
                s_M[0][c]  = bs.m;
                s_IX[0][c] = bs.ix;
                s_IY[0][c] = bs.iy;
                s_JX[0][c] = bs.jx;
                s_JY[0][c] = bs.jy;
            }
        }

        // Load left boundary c = 0, r = 1 .. tile_h
        if (lane < tile_h) {
            int r = lane + 1;
            int i = i0 + r;
            if (tj == 0) {
                s_M[r][0]  = DP_NEG_INF;
                s_IX[r][0] = d_pref_rew_A[i];
                s_IY[r][0] = DP_NEG_INF;
                s_JX[r][0] = DP_NEG_INF;
                s_JY[r][0] = DP_NEG_INF;
                d_tb[static_cast<size_t>(i) * cols] = (i == 1) ? 0u : static_cast<uint16_t>(1u << 3);
            } else {
                BoundState bs = d_v_bound[static_cast<size_t>(tj - 1) * (LA_c + 1) + i];
                s_M[r][0]  = bs.m;
                s_IX[r][0] = bs.ix;
                s_IY[r][0] = bs.iy;
                s_JX[r][0] = bs.jx;
                s_JY[r][0] = bs.jy;
            }
        }

        // Coalesced load of 32x32 score matrix patch
        for (int r = 0; r < tile_h; ++r) {
            if (lane < tile_w) {
                s_score[r][lane] = d_score_mat[static_cast<size_t>(i0 + r) * LB_c + (j0 + lane)];
            }
        }
        __syncwarp();

        // Intra-tile anti-diagonal wavefront in shared memory
        const int max_md = tile_h + tile_w;
        for (int md = 2; md <= max_md; ++md) {
            int c = lane + 1;
            int r = md - c;
            if (c <= tile_w && r >= 1 && r <= tile_h) {
                const SuperCol colA = s_scA[r - 1];
                const SuperCol colB = s_scB[c - 1];
                const bool is_last_i = (i0 + r == LA_c);
                const bool is_last_j = (j0 + c == LB_c);
                uint16_t tbits = 0;

                float val_m = DP_NEG_INF;
                if (colA.can_match & colB.can_match) {
                    float best_m = s_M[r - 1][c - 1];
                    uint16_t src_m = 0;
                    float v_ix = s_IX[r - 1][c - 1];
                    float v_iy = s_IY[r - 1][c - 1];
                    if (v_ix > best_m) { best_m = v_ix; src_m = 1; }
                    if (v_iy > best_m) { best_m = v_iy; src_m = 2; }
                    if (use_da) {
                        float v_jx = s_JX[r - 1][c - 1];
                        float v_jy = s_JY[r - 1][c - 1];
                        if (v_jx > best_m) { best_m = v_jx; src_m = 3; }
                        if (v_jy > best_m) { best_m = v_jy; src_m = 4; }
                    }
                    if (best_m > -1.0e28f) {
                        val_m = best_m + s_score[r - 1][c - 1];
                    }
                    tbits |= src_m;
                }
                s_M[r][c] = val_m;

                const float openB_j = colB.open_after;
                const float step_a  = is_last_j ? colA.rew_sum : colA.ext_sum;
                float m_up  = s_M[r - 1][c];
                float ix_up = s_IX[r - 1][c];
                float ix_from_m  = (m_up  <= -1.0e28f) ? DP_NEG_INF : (m_up  - openB_j + step_a);
                float ix_from_ix = (ix_up <= -1.0e28f) ? DP_NEG_INF : (ix_up + step_a);
                if (ix_from_m >= ix_from_ix) {
                    s_IX[r][c] = ix_from_m;
                } else {
                    s_IX[r][c] = ix_from_ix;
                    tbits |= static_cast<uint16_t>(1u << 3);
                }

                if (use_da) {
                    const float step_la  = is_last_j ? colA.rew_sum : colA.extL_sum;
                    const float openLB_j = long_open_mult * openB_j;
                    float jx_up = s_JX[r - 1][c];
                    float jx_from_m  = (m_up  <= -1.0e28f) ? DP_NEG_INF : (m_up  - openLB_j + step_la);
                    float jx_from_jx = (jx_up <= -1.0e28f) ? DP_NEG_INF : (jx_up + step_la);
                    if (jx_from_m >= jx_from_jx) {
                        s_JX[r][c] = jx_from_m;
                    } else {
                        s_JX[r][c] = jx_from_jx;
                        tbits |= static_cast<uint16_t>(3u << 9);
                    }
                } else {
                    s_JX[r][c] = DP_NEG_INF;
                }

                const float openA_i = colA.open_after;
                const float step_b  = is_last_i ? colB.rew_sum : colB.ext_sum;
                float m_lf  = s_M[r][c - 1];
                float ix_lf = s_IX[r][c - 1];
                float iy_lf = s_IY[r][c - 1];
                float jx_lf = s_JX[r][c - 1];

                float best_iy = (m_lf <= -1.0e28f) ? DP_NEG_INF : (m_lf - openA_i + step_b);
                uint16_t src_iy = 0;
                float iy_from_ix = (ix_lf <= -1.0e28f) ? DP_NEG_INF : (ix_lf - openA_i + step_b);
                if (iy_from_ix > best_iy) { best_iy = iy_from_ix; src_iy = 1; }
                float iy_from_iy = (iy_lf <= -1.0e28f) ? DP_NEG_INF : (iy_lf + step_b);
                if (iy_from_iy > best_iy) { best_iy = iy_from_iy; src_iy = 2; }
                if (use_da) {
                    float iy_from_jx = (jx_lf <= -1.0e28f) ? DP_NEG_INF : (jx_lf - openA_i + step_b);
                    if (iy_from_jx > best_iy) { best_iy = iy_from_jx; src_iy = 3; }
                }
                s_IY[r][c] = best_iy;
                tbits |= static_cast<uint16_t>(src_iy << 6);

                if (use_da) {
                    const float openLA_i = long_open_mult * openA_i;
                    const float step_lb  = is_last_i ? colB.rew_sum : colB.extL_sum;
                    float jy_lf = s_JY[r][c - 1];
                    float best_jy = (m_lf <= -1.0e28f) ? DP_NEG_INF : (m_lf - openLA_i + step_lb);
                    uint16_t src_jy = 0;
                    float jy_from_ix = (ix_lf <= -1.0e28f) ? DP_NEG_INF : (ix_lf - openLA_i + step_lb);
                    if (jy_from_ix > best_jy) { best_jy = jy_from_ix; src_jy = 1; }
                    float jy_from_jx = (jx_lf <= -1.0e28f) ? DP_NEG_INF : (jx_lf - openLA_i + step_lb);
                    if (jy_from_jx > best_jy) { best_jy = jy_from_jx; src_jy = 3; }
                    float jy_from_jy = (jy_lf <= -1.0e28f) ? DP_NEG_INF : (jy_lf + step_lb);
                    if (jy_from_jy > best_jy) { best_jy = jy_from_jy; src_jy = 4; }
                    s_JY[r][c] = best_jy;
                    tbits |= static_cast<uint16_t>(src_jy << 12);
                } else {
                    s_JY[r][c] = DP_NEG_INF;
                }

                s_tb[r - 1][c - 1] = tbits;
            }
            __syncwarp();
        }

        // Coalesced write of 32x32 traceback patch
        for (int r = 0; r < tile_h; ++r) {
            if (lane < tile_w) {
                d_tb[static_cast<size_t>(i0 + r + 1) * cols + (j0 + lane + 1)] = s_tb[r][lane];
            }
        }

        // Store bottom boundary for (ti + 1, *)
        if (ti < NT_A - 1) {
            if (tj == 0 && lane == 0) {
                d_h_bound[static_cast<size_t>(ti) * (LB_c + 1)] = {
                    s_M[tile_h][0], s_IX[tile_h][0], s_IY[tile_h][0], s_JX[tile_h][0], s_JY[tile_h][0]
                };
            }
            if (lane < tile_w) {
                int c = lane + 1;
                d_h_bound[static_cast<size_t>(ti) * (LB_c + 1) + (j0 + c)] = {
                    s_M[tile_h][c], s_IX[tile_h][c], s_IY[tile_h][c], s_JX[tile_h][c], s_JY[tile_h][c]
                };
            }
        }

        // Store right boundary for (*, tj + 1)
        if (tj < NT_B - 1) {
            if (lane < tile_h) {
                int r = lane + 1;
                d_v_bound[static_cast<size_t>(tj) * (LA_c + 1) + (i0 + r)] = {
                    s_M[r][tile_w], s_IX[r][tile_w], s_IY[r][tile_w], s_JX[r][tile_w], s_JY[r][tile_w]
                };
            }
        }

        __syncwarp();
        if (lane == 0) {
            gpu_store_release_u32(d_tile_done + ti * NT_B + tj, 1u);

            // Final bottom-right tile executes full traceback (all earlier tiles transitively acquired)
            if (ti == NT_A - 1 && tj == NT_B - 1) {
                int state = 0;
                float best_final = s_M[tile_h][tile_w];
                if (s_IX[tile_h][tile_w] > best_final) { best_final = s_IX[tile_h][tile_w]; state = 1; }
                if (s_IY[tile_h][tile_w] > best_final) { best_final = s_IY[tile_h][tile_w]; state = 2; }
                if (use_da) {
                    if (s_JX[tile_h][tile_w] > best_final) { best_final = s_JX[tile_h][tile_w]; state = 3; }
                    if (s_JY[tile_h][tile_w] > best_final) { best_final = s_JY[tile_h][tile_w]; state = 4; }
                }

                int step_cnt = 0;
                int ci = LA_c, cj = LB_c;
                while (ci > 0 || cj > 0) {
                    uint16_t tbits = d_tb[static_cast<size_t>(ci) * cols + cj];
                    if (state == 0) {
                        d_steps_rev[step_cnt++] = make_int2(d_scA[ci - 1].start_col, d_scB[cj - 1].start_col);
                        state = static_cast<int>(tbits & 7u);
                        --ci;
                        --cj;
                    } else if (state == 1 || state == 3) {
                        int shift = (state == 1) ? 3 : 9;
                        int s_c = d_scA[ci - 1].start_col;
                        int e_c = d_scA[ci - 1].end_col;
                        for (int c = e_c; c >= s_c; --c) {
                            d_steps_rev[step_cnt++] = make_int2(c, -1);
                        }
                        state = static_cast<int>((tbits >> shift) & 7u);
                        --ci;
                    } else {
                        int shift = (state == 2) ? 6 : 12;
                        int s_c = d_scB[cj - 1].start_col;
                        int e_c = d_scB[cj - 1].end_col;
                        for (int c = e_c; c >= s_c; --c) {
                            d_steps_rev[step_cnt++] = make_int2(-1, c);
                        }
                        state = static_cast<int>((tbits >> shift) & 7u);
                        --cj;
                    }
                }
                *d_num_steps = step_cnt;
            }
        }
        __syncwarp();
    }
}

struct GpuProfileAligner {
    int N_total = 0;
    const SparseEntry* d_entries = nullptr;
    const int* d_row_counts      = nullptr;
    const int* d_pair_row_base   = nullptr;
    const float* d_weights       = nullptr;

    float*      d_score_mat = nullptr; size_t cap_score_floats = 0;
    uint16_t*   d_tb        = nullptr; size_t cap_tb_elems     = 0;
    BoundState* d_h_bound   = nullptr; size_t cap_h_bound      = 0;
    BoundState* d_v_bound   = nullptr; size_t cap_v_bound      = 0;
    uint32_t*   d_tile_done = nullptr; size_t cap_tile_done    = 0;
    int2*       d_steps_rev = nullptr; size_t cap_steps        = 0;
    uint8_t*    d_meta      = nullptr; size_t cap_meta_bytes   = 0;
    int*        d_ctrl      = nullptr; // [0] = next_tile, [1] = num_steps

    std::vector<uint8_t> h_meta;
    std::vector<int2>    h_steps_rev;
    std::vector<int>     h_b_map_ofs;
    std::vector<int32_t> h_flat_col_in_B;
    std::vector<float>   h_pref_rew_A;
    std::vector<float>   h_pref_rew_B;
    std::vector<int2>    h_tile_order;

    void init(int N, const SparseEntry* entries, const int* counts, const int* pair_base, const float* weights) {
        N_total         = N;
        d_entries       = entries;
        d_row_counts    = counts;
        d_pair_row_base = pair_base;
        d_weights       = weights;
        PRISM_CUDA_CHECK(cudaMalloc(&d_ctrl, 2 * sizeof(int)));
    }

    void release() {
        if (d_score_mat) { cudaFree(d_score_mat); d_score_mat = nullptr; cap_score_floats = 0; }
        if (d_tb)        { cudaFree(d_tb);        d_tb        = nullptr; cap_tb_elems     = 0; }
        if (d_h_bound)   { cudaFree(d_h_bound);   d_h_bound   = nullptr; cap_h_bound      = 0; }
        if (d_v_bound)   { cudaFree(d_v_bound);   d_v_bound   = nullptr; cap_v_bound      = 0; }
        if (d_tile_done) { cudaFree(d_tile_done); d_tile_done = nullptr; cap_tile_done    = 0; }
        if (d_steps_rev) { cudaFree(d_steps_rev); d_steps_rev = nullptr; cap_steps        = 0; }
        if (d_meta)      { cudaFree(d_meta);      d_meta      = nullptr; cap_meta_bytes   = 0; }
        if (d_ctrl)      { cudaFree(d_ctrl);      d_ctrl      = nullptr; }
    }

    ~GpuProfileAligner() { release(); }

    template <typename T>
    static void ensure_gpu_buf(T*& ptr, size_t& cap, size_t req) {
        if (req <= cap) return;
        if (ptr) PRISM_CUDA_CHECK(cudaFree(ptr));
        size_t new_cap = std::max(req, cap * 2);
        PRISM_CUDA_CHECK(cudaMalloc(&ptr, new_cap * sizeof(T)));
        cap = new_cap;
    }

    static size_t align16(size_t x) { return (x + 15ULL) & ~15ULL; }

    void run_gpu_dp(
        int LA, int LB, int LA_c, int LB_c,
        float long_open_mult, int use_da,
        const std::vector<int>& seq_ids_A,
        const std::vector<int>& seq_ids_B,
        const std::vector<SuperCol>& scA,
        const std::vector<SuperCol>& scB,
        const std::vector<int32_t>& col_ofs_A,
        const std::vector<ColRes>& col_res_A,
        const std::vector<std::vector<int32_t>>& col_in_B,
        const std::vector<int32_t>& orig_to_comp_B,
        std::vector<int2>& out_steps)
    {
        int nA = static_cast<int>(seq_ids_A.size());
        int nB = static_cast<int>(seq_ids_B.size());
        int NT_A = (LA_c + 31) / 32;
        int NT_B = (LB_c + 31) / 32;
        int total_tiles = NT_A * NT_B;

        h_pref_rew_A.resize(LA_c + 1);
        h_pref_rew_A[0] = 0.0f;
        for (int i = 1; i <= LA_c; ++i) h_pref_rew_A[i] = h_pref_rew_A[i - 1] + scA[i - 1].rew_sum;

        h_pref_rew_B.resize(LB_c + 1);
        h_pref_rew_B[0] = 0.0f;
        for (int j = 1; j <= LB_c; ++j) h_pref_rew_B[j] = h_pref_rew_B[j - 1] + scB[j - 1].rew_sum;

        h_tile_order.resize(total_tiles);
        int t_idx = 0;
        for (int td = 0; td <= NT_A + NT_B - 2; ++td) {
            int ti_min = std::max(0, td - (NT_B - 1));
            int ti_max = std::min(NT_A - 1, td);
            for (int ti = ti_min; ti <= ti_max; ++ti) {
                h_tile_order[t_idx++] = make_int2(ti, td - ti);
            }
        }

        h_b_map_ofs.resize(nB);
        size_t tot_b_res = 0;
        for (int rb = 0; rb < nB; ++rb) {
            h_b_map_ofs[rb] = static_cast<int>(tot_b_res);
            tot_b_res += col_in_B[rb].size();
        }
        h_flat_col_in_B.resize(std::max<size_t>(1, tot_b_res));
        for (int rb = 0; rb < nB; ++rb) {
            if (!col_in_B[rb].empty()) {
                std::memcpy(h_flat_col_in_B.data() + h_b_map_ofs[rb], col_in_B[rb].data(), col_in_B[rb].size() * sizeof(int32_t));
            }
        }

        size_t sz_scA     = align16(LA_c * sizeof(SuperCol));
        size_t sz_scB     = align16(LB_c * sizeof(SuperCol));
        size_t sz_prefA   = align16((LA_c + 1) * sizeof(float));
        size_t sz_prefB   = align16((LB_c + 1) * sizeof(float));
        size_t sz_torder  = align16(total_tiles * sizeof(int2));
        size_t sz_ofsA    = align16((LA + 1) * sizeof(int32_t));
        size_t sz_resA    = align16(std::max<size_t>(1, col_res_A.size()) * sizeof(ColRes));
        size_t sz_idsA    = align16(nA * sizeof(int));
        size_t sz_idsB    = align16(nB * sizeof(int));
        size_t sz_bofs    = align16(nB * sizeof(int));
        size_t sz_bmap    = align16(h_flat_col_in_B.size() * sizeof(int32_t));
        size_t sz_o2cB    = align16(LB * sizeof(int32_t));
        size_t total_meta = sz_scA + sz_scB + sz_prefA + sz_prefB + sz_torder
                          + sz_ofsA + sz_resA + sz_idsA + sz_idsB + sz_bofs + sz_bmap + sz_o2cB;

        if (h_meta.size() < total_meta) h_meta.resize(total_meta);
        size_t cur = 0;
        auto pack = [&](const void* src, size_t nbytes) -> size_t {
            size_t off = cur;
            if (nbytes > 0) std::memcpy(h_meta.data() + off, src, nbytes);
            cur += align16(std::max<size_t>(1, nbytes));
            return off;
        };
        size_t off_scA    = pack(scA.data(), LA_c * sizeof(SuperCol));
        size_t off_scB    = pack(scB.data(), LB_c * sizeof(SuperCol));
        size_t off_prefA  = pack(h_pref_rew_A.data(), (LA_c + 1) * sizeof(float));
        size_t off_prefB  = pack(h_pref_rew_B.data(), (LB_c + 1) * sizeof(float));
        size_t off_torder = pack(h_tile_order.data(), total_tiles * sizeof(int2));
        size_t off_ofsA   = pack(col_ofs_A.data(), (LA + 1) * sizeof(int32_t));
        size_t off_resA   = cur;
        if (!col_res_A.empty()) std::memcpy(h_meta.data() + cur, col_res_A.data(), col_res_A.size() * sizeof(ColRes));
        cur += sz_resA;
        size_t off_idsA   = pack(seq_ids_A.data(), nA * sizeof(int));
        size_t off_idsB   = pack(seq_ids_B.data(), nB * sizeof(int));
        size_t off_bofs   = pack(h_b_map_ofs.data(), nB * sizeof(int));
        size_t off_bmap   = pack(h_flat_col_in_B.data(), h_flat_col_in_B.size() * sizeof(int32_t));
        size_t off_o2cB   = pack(orig_to_comp_B.data(), LB * sizeof(int32_t));

        ensure_gpu_buf(d_meta, cap_meta_bytes, total_meta);
        ensure_gpu_buf(d_score_mat, cap_score_floats, static_cast<size_t>(LA_c) * LB_c);
        ensure_gpu_buf(d_tb, cap_tb_elems, static_cast<size_t>(LA_c + 1) * (LB_c + 1));
        ensure_gpu_buf(d_h_bound, cap_h_bound, static_cast<size_t>(std::max(1, NT_A)) * (LB_c + 1));
        ensure_gpu_buf(d_v_bound, cap_v_bound, static_cast<size_t>(std::max(1, NT_B)) * (LA_c + 1));
        ensure_gpu_buf(d_tile_done, cap_tile_done, static_cast<size_t>(total_tiles));
        ensure_gpu_buf(d_steps_rev, cap_steps, static_cast<size_t>(LA + LB + 4));

        PRISM_CUDA_CHECK(cudaMemcpyAsync(d_meta, h_meta.data(), total_meta, cudaMemcpyHostToDevice));
        PRISM_CUDA_CHECK(cudaMemsetAsync(d_score_mat, 0, static_cast<size_t>(LA_c) * LB_c * sizeof(float)));
        PRISM_CUDA_CHECK(cudaMemsetAsync(d_tile_done, 0, static_cast<size_t>(total_tiles) * sizeof(uint32_t)));
        PRISM_CUDA_CHECK(cudaMemsetAsync(d_ctrl, 0, 2 * sizeof(int)));

        const auto* p_scA    = reinterpret_cast<const SuperCol*>(d_meta + off_scA);
        const auto* p_scB    = reinterpret_cast<const SuperCol*>(d_meta + off_scB);
        const auto* p_prefA  = reinterpret_cast<const float*>(d_meta + off_prefA);
        const auto* p_prefB  = reinterpret_cast<const float*>(d_meta + off_prefB);
        const auto* p_torder = reinterpret_cast<const int2*>(d_meta + off_torder);
        const auto* p_ofsA   = reinterpret_cast<const int32_t*>(d_meta + off_ofsA);
        const auto* p_resA   = reinterpret_cast<const ColRes*>(d_meta + off_resA);
        const auto* p_idsA   = reinterpret_cast<const int*>(d_meta + off_idsA);
        const auto* p_idsB   = reinterpret_cast<const int*>(d_meta + off_idsB);
        const auto* p_bofs   = reinterpret_cast<const int*>(d_meta + off_bofs);
        const auto* p_bmap   = reinterpret_cast<const int32_t*>(d_meta + off_bmap);
        const auto* p_o2cB   = reinterpret_cast<const int32_t*>(d_meta + off_o2cB);

        int scatter_blocks = (LA_c + 127) / 128;
        gpu_scatter_score_rows_kernel<<<scatter_blocks, 128>>>(
            LA_c, LB_c, nB, N_total,
            p_scA, p_ofsA, p_resA, p_idsA, p_idsB, p_bofs, p_bmap, p_o2cB,
            d_weights, d_pair_row_base, d_entries, d_row_counts, d_score_mat
        );

        int max_wave = std::min(NT_A, NT_B);
        int dp_blocks = std::min({total_tiles, std::max(1, max_wave), 512});
        gpu_tiled_wavefront_dp_kernel<<<dp_blocks, 32>>>(
            LA_c, LB_c, NT_A, NT_B, long_open_mult, use_da,
            p_scA, p_scB, p_prefA, p_prefB, p_torder, d_score_mat,
            d_h_bound, d_v_bound, d_tile_done,
            d_ctrl, d_tb, d_steps_rev, d_ctrl + 1
        );

        int num_steps = 0;
        PRISM_CUDA_CHECK(cudaMemcpy(&num_steps, d_ctrl + 1, sizeof(int), cudaMemcpyDeviceToHost));
        if (h_steps_rev.size() < static_cast<size_t>(num_steps)) {
            h_steps_rev.resize(num_steps);
        }
        PRISM_CUDA_CHECK(cudaMemcpy(h_steps_rev.data(), d_steps_rev, static_cast<size_t>(num_steps) * sizeof(int2), cudaMemcpyDeviceToHost));

        out_steps.resize(num_steps);
        for (int k = 0; k < num_steps; ++k) {
            out_steps[k] = h_steps_rev[num_steps - 1 - k];
        }
    }
};

} // namespace prism
