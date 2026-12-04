#include "tables.cuh"
#include "struct_prop.cuh"
#include "gpu_posteriors.cuh"
#include "tree_weights.hpp"
#include "profile_align.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <fstream>
#include <thread>
#include <algorithm>
#include <omp.h>

namespace prism {

struct FastaRecord {
    std::string header;
    std::string seq;
};

inline bool is_gap_char(char c) {
    return (c == '-' || c == '~' || c == '.' || c == '+' || c == '#');
}

inline std::vector<FastaRecord> read_fasta(const std::string& path) {
    std::ifstream in(path, std::ios::in | std::ios::binary);
    if (!in) {
        std::fprintf(stderr, "Error: cannot open input FASTA '%s'\n", path.c_str());
        std::exit(1);
    }
    std::vector<FastaRecord> records;
    std::string line;
    bool in_seq = false;
    while (std::getline(in, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ' || line.back() == '\t')) {
            line.pop_back();
        }
        size_t start = 0;
        while (start < line.size() && (line[start] == ' ' || line[start] == '\t')) start++;
        if (start >= line.size()) continue;

        if (line[start] == '>') {
            FastaRecord rec;
            rec.header = line.substr(start + 1);
            records.push_back(std::move(rec));
            in_seq = true;
        } else if (in_seq) {
            auto& dst = records.back().seq;
            for (size_t k = start; k < line.size(); ++k) {
                char c = line[k];
                if (c <= ' ' || is_gap_char(c)) continue;
                if (c >= 'a' && c <= 'z') c = static_cast<char>(c - ('a' - 'A'));
                dst.push_back(c);
            }
        }
    }
    if (records.empty()) {
        std::fprintf(stderr, "Error: no sequences found in '%s'\n", path.c_str());
        std::exit(1);
    }
    return records;
}

inline void write_aligned_fasta(
    const std::string& path,
    const std::vector<FastaRecord>& records,
    const std::vector<std::string>& aligned_rows)
{
    std::ofstream out(path, std::ios::out | std::ios::binary);
    if (!out) {
        std::fprintf(stderr, "Error: cannot open output FASTA '%s'\n", path.c_str());
        std::exit(1);
    }
    std::string buf;
    buf.reserve(65536);
    for (size_t i = 0; i < records.size(); ++i) {
        buf.push_back('>');
        buf.append(records[i].header);
        buf.push_back('\n');
        const std::string& row = aligned_rows[i];
        if (row.empty()) {
            buf.push_back('\n');
        } else {
            for (size_t pos = 0; pos < row.size(); pos += 80) {
                size_t chunk = std::min<size_t>(80, row.size() - pos);
                buf.append(row, pos, chunk);
                buf.push_back('\n');
            }
        }
        if (buf.size() >= 32768) {
            out.write(buf.data(), static_cast<std::streamsize>(buf.size()));
            buf.clear();
        }
    }
    if (!buf.empty()) {
        out.write(buf.data(), static_cast<std::streamsize>(buf.size()));
    }
    out.flush();
    if (!out) {
        std::fprintf(stderr, "Error: failed writing output FASTA '%s'\n", path.c_str());
        std::exit(1);
    }
}

inline size_t align256(size_t x) {
    return (x + 255ULL) & ~255ULL;
}

} // namespace prism

int main(int argc, char** argv) {
    using namespace prism;

    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s <in.fasta> <out.afa> [threads]\n", argv[0]);
        return 1;
    }
    std::string in_path  = argv[1];
    std::string out_path = argv[2];
    int num_threads = (argc >= 4) ? std::max(1, std::atoi(argv[3])) : 8;
    omp_set_num_threads(num_threads);

    auto records = read_fasta(in_path);
    int N = static_cast<int>(records.size());

    if (N == 1) {
        std::vector<std::string> rows = { records[0].seq };
        write_aligned_fasta(out_path, records, rows);
        return 0;
    }

    // Overlap CUDA context initialization on Device 0 with host spectral decomposition, k-mers, and secondary-structure propensities
    std::thread gpu_init_thread([]() {
        PRISM_CUDA_CHECK(cudaSetDevice(0));
        PRISM_CUDA_CHECK(cudaFree(nullptr));
    });

    HostTables ht;
    init_tables(ht);

    std::vector<std::vector<uint8_t>> enc_seqs(N);
    std::vector<std::vector<uint8_t>> kmer6_seqs(N);
    std::vector<std::vector<SeqStructFeat>> seq_structs(N);
    std::vector<std::vector<float>> seq_gap_mods(N);
    std::vector<int> seq_lens(N, 0);
    std::vector<int> seq_offsets(N, 0);
    int total_seq_len = 0;

    for (int i = 0; i < N; ++i) {
        int L = static_cast<int>(records[i].seq.size());
        seq_lens[i] = L;
        seq_offsets[i] = total_seq_len;
        total_seq_len += L;

        enc_seqs[i].resize(L);
        kmer6_seqs[i].resize(L);
        for (int p = 0; p < L; ++p) {
            uint8_t ch = static_cast<uint8_t>(records[i].seq[p]);
            enc_seqs[i][p]   = ht.char_to_aa[ch];
            kmer6_seqs[i][p] = ht.char_to_kmer6[ch];
        }
        compute_sequence_struct_features(enc_seqs[i], seq_structs[i], seq_gap_mods[i]);
    }

    int safe_tot_len = std::max(1, total_seq_len);
    std::vector<uint8_t> flat_seqs(safe_tot_len, 0);
    std::vector<SeqStructFeat> flat_structs(safe_tot_len, {0.36f, 0.24f, 0.40f, 0.0f});
    std::vector<float> flat_gap_mods(safe_tot_len, 0.0f);

    for (int i = 0; i < N; ++i) {
        int L = seq_lens[i];
        if (L > 0) {
            std::memcpy(flat_seqs.data()     + seq_offsets[i], enc_seqs[i].data(),     L * sizeof(uint8_t));
            std::memcpy(flat_structs.data()  + seq_offsets[i], seq_structs[i].data(),  L * sizeof(SeqStructFeat));
            std::memcpy(flat_gap_mods.data() + seq_offsets[i], seq_gap_mods[i].data(), L * sizeof(float));
        }
    }

    std::vector<float> kmer_sim;
    compute_kmer4_sim(kmer6_seqs, kmer_sim);

    int num_pairs = (N * (N - 1)) / 2;
    int num_dir_pairs = N * (N - 1);
    std::vector<int2> pairs;
    pairs.reserve(num_pairs);
    std::vector<int2> dir_pairs;
    dir_pairs.reserve(num_dir_pairs);

    std::vector<int> pair_row_base(N * N, 0);
    int total_dir_rows = 0;
    size_t max_pair_cells = 1;
    int max_short_len = 1;
    int max_seq_len = 1;

    for (int u = 0; u < N; ++u) {
        max_seq_len = std::max(max_seq_len, seq_lens[u]);
        for (int v = 0; v < N; ++v) {
            if (u == v) continue;
            pair_row_base[u * N + v] = total_dir_rows;
            total_dir_rows += seq_lens[u];
            dir_pairs.push_back({u, v});
            if (u < v) {
                pairs.push_back({u, v});
                size_t cells = static_cast<size_t>(seq_lens[u]) * static_cast<size_t>(seq_lens[v]);
                max_pair_cells = std::max(max_pair_cells, cells);
                max_short_len = std::max(max_short_len, std::min(seq_lens[u], seq_lens[v]));
            }
        }
    }

    gpu_init_thread.join();
    upload_gpu_models(ht);

    size_t max_diag_floats = (max_short_len > SMEM_MAX_LB) ? static_cast<size_t>(13 * (max_short_len + 2)) : 16ULL;
    size_t prof_ws_bytes_per_block = 2ULL * static_cast<size_t>(max_seq_len) * 5ULL * sizeof(float4);
    size_t ws_per_post_block = max_pair_cells * (sizeof(float) + sizeof(uint16_t))
                             + max_diag_floats * sizeof(float)
                             + prof_ws_bytes_per_block;
    constexpr size_t MAX_WS_BUDGET = 4ULL << 30;
    int max_blocks_mem = static_cast<int>(std::max<size_t>(1, MAX_WS_BUDGET / std::max<size_t>(1, ws_per_post_block)));
    int num_post_blocks = std::min({num_pairs, 512, max_blocks_mem});

    int num_cons_blocks = std::min(num_dir_pairs, 512);
    size_t cons_ws_floats_per_warp = (max_seq_len > CONS_SMEM_MAX_LV) ? static_cast<size_t>(max_seq_len) : 16ULL;

    size_t sz_seqs      = align256(safe_tot_len * sizeof(uint8_t));
    size_t sz_structs   = align256(safe_tot_len * sizeof(SeqStructFeat));
    size_t sz_gap_mods  = align256(safe_tot_len * sizeof(float));
    size_t sz_offsets   = align256(N * sizeof(int));
    size_t sz_lens      = align256(N * sizeof(int));
    size_t sz_pair_base = align256(N * N * sizeof(int));
    size_t sz_pairs     = align256(num_pairs * sizeof(int2));
    size_t sz_dir_pairs = align256(num_dir_pairs * sizeof(int2));
    size_t sz_ws_FM     = align256(static_cast<size_t>(num_post_blocks) * max_pair_cells * sizeof(float));
    size_t sz_ws_P1     = align256(static_cast<size_t>(num_post_blocks) * max_pair_cells * sizeof(uint16_t));
    size_t sz_ws_diag   = align256(static_cast<size_t>(num_post_blocks) * max_diag_floats * sizeof(float));
    size_t sz_ws_prof   = align256(static_cast<size_t>(num_post_blocks) * prof_ws_bytes_per_block);
    size_t sz_entries   = align256(std::max(1, total_dir_rows) * static_cast<size_t>(MAX_SPARSE_K) * sizeof(SparseEntry));
    size_t sz_counts    = align256(std::max(1, total_dir_rows) * sizeof(int));
    size_t sz_rsums     = align256(std::max(1, total_dir_rows) * sizeof(float));
    size_t sz_pair_sim  = align256(N * N * sizeof(float));
    size_t sz_weights   = align256(N * sizeof(float));
    size_t sz_cons_ws   = align256(static_cast<size_t>(num_cons_blocks) * (CONS_WARPS_PER_BLOCK + 1) * cons_ws_floats_per_warp * sizeof(float));
    size_t sz_prof_raw  = align256(static_cast<size_t>(safe_tot_len) * 5 * sizeof(float4));

    bool run_multi_seq = (N >= 3 && total_dir_rows > 0);
    size_t total_arena = sz_seqs + sz_structs + sz_gap_mods + sz_offsets + sz_lens + sz_pair_base + sz_pairs + sz_dir_pairs
                       + sz_ws_FM + sz_ws_P1 + sz_ws_diag
                       + sz_entries + sz_counts + 2 * sz_rsums + sz_pair_sim + sz_weights;
    if (run_multi_seq) {
        total_arena += sz_entries + sz_counts + sz_rsums
                     + sz_cons_ws + sz_prof_raw + sz_ws_prof + sz_pair_sim;
    }

    uint8_t* d_arena = nullptr;
    PRISM_CUDA_CHECK(cudaMalloc(&d_arena, total_arena));

    size_t cur = 0;
    auto alloc_sub = [&](size_t bytes) -> void* {
        void* p = d_arena + cur;
        cur += bytes;
        return p;
    };

    auto* d_seqs        = static_cast<uint8_t*>(alloc_sub(sz_seqs));
    auto* d_structs     = static_cast<SeqStructFeat*>(alloc_sub(sz_structs));
    auto* d_gap_mods    = static_cast<float*>(alloc_sub(sz_gap_mods));
    auto* d_seq_offsets = static_cast<int*>(alloc_sub(sz_offsets));
    auto* d_seq_lens    = static_cast<int*>(alloc_sub(sz_lens));
    auto* d_pair_base   = static_cast<int*>(alloc_sub(sz_pair_base));
    auto* d_pairs       = static_cast<int2*>(alloc_sub(sz_pairs));
    auto* d_dir_pairs   = static_cast<int2*>(alloc_sub(sz_dir_pairs));
    auto* d_ws_FM       = static_cast<float*>(alloc_sub(sz_ws_FM));
    auto* d_ws_P1       = static_cast<uint16_t*>(alloc_sub(sz_ws_P1));
    auto* d_ws_diag     = static_cast<float*>(alloc_sub(sz_ws_diag));
    auto* d_entries_A   = static_cast<SparseEntry*>(alloc_sub(sz_entries));
    auto* d_counts_A    = static_cast<int*>(alloc_sub(sz_counts));
    auto* d_rsums_A     = static_cast<float*>(alloc_sub(sz_rsums));
    auto* d_full_rsums  = static_cast<float*>(alloc_sub(sz_rsums));
    auto* d_pair_sim    = static_cast<float*>(alloc_sub(sz_pair_sim));
    auto* d_weights     = static_cast<float*>(alloc_sub(sz_weights));

    SparseEntry* d_entries_B = nullptr;
    int* d_counts_B          = nullptr;
    float* d_rsums_B         = nullptr;
    float* d_cons_ws         = nullptr;
    float4* d_prof_raw       = nullptr;
    float4* d_ws_prof        = nullptr;
    float* d_pair_sim_2      = nullptr;
    if (run_multi_seq) {
        d_entries_B   = static_cast<SparseEntry*>(alloc_sub(sz_entries));
        d_counts_B    = static_cast<int*>(alloc_sub(sz_counts));
        d_rsums_B     = static_cast<float*>(alloc_sub(sz_rsums));
        d_cons_ws     = static_cast<float*>(alloc_sub(sz_cons_ws));
        d_prof_raw    = static_cast<float4*>(alloc_sub(sz_prof_raw));
        d_ws_prof     = static_cast<float4*>(alloc_sub(sz_ws_prof));
        d_pair_sim_2  = static_cast<float*>(alloc_sub(sz_pair_sim));
    }

    PRISM_CUDA_CHECK(cudaMemcpy(d_seqs, flat_seqs.data(), safe_tot_len * sizeof(uint8_t), cudaMemcpyHostToDevice));
    PRISM_CUDA_CHECK(cudaMemcpy(d_structs, flat_structs.data(), safe_tot_len * sizeof(SeqStructFeat), cudaMemcpyHostToDevice));
    PRISM_CUDA_CHECK(cudaMemcpy(d_gap_mods, flat_gap_mods.data(), safe_tot_len * sizeof(float), cudaMemcpyHostToDevice));
    PRISM_CUDA_CHECK(cudaMemcpy(d_seq_offsets, seq_offsets.data(), N * sizeof(int), cudaMemcpyHostToDevice));
    PRISM_CUDA_CHECK(cudaMemcpy(d_seq_lens, seq_lens.data(), N * sizeof(int), cudaMemcpyHostToDevice));
    PRISM_CUDA_CHECK(cudaMemcpy(d_pair_base, pair_row_base.data(), N * N * sizeof(int), cudaMemcpyHostToDevice));
    PRISM_CUDA_CHECK(cudaMemcpy(d_pairs, pairs.data(), num_pairs * sizeof(int2), cudaMemcpyHostToDevice));
    PRISM_CUDA_CHECK(cudaMemcpy(d_dir_pairs, dir_pairs.data(), num_dir_pairs * sizeof(int2), cudaMemcpyHostToDevice));
    PRISM_CUDA_CHECK(cudaMemset(d_pair_sim, 0, N * N * sizeof(float)));

    int post_threads = (max_short_len <= 160) ? 128 : 256;

    // === PASS 1: Dual-Horizon GPU Forward-Backward + MEA ===
    fused_dual_posterior_and_mea_kernel<<<num_post_blocks, post_threads>>>(
        N, num_pairs, d_pairs, d_seqs, d_structs, d_gap_mods,
        d_seq_offsets, d_seq_lens, d_pair_base,
        d_ws_FM, d_ws_P1, d_ws_diag, max_pair_cells, max_diag_floats,
        d_entries_A, d_counts_A, d_rsums_A, d_full_rsums, d_pair_sim
    );
    PRISM_CUDA_CHECK(cudaGetLastError());

    GpuPosteriorResult post;
    post.N = N;
    post.pair_row_base = pair_row_base;
    post.pair_sim.resize(N * N, 0.0f);
    post.init_row_sums.resize(std::max(1, total_dir_rows), 0.0f);

    if (total_dir_rows > 0) {
        PRISM_CUDA_CHECK(cudaMemcpy(post.init_row_sums.data(), d_full_rsums, total_dir_rows * sizeof(float), cudaMemcpyDeviceToHost));
    }
    PRISM_CUDA_CHECK(cudaMemcpy(post.pair_sim.data(), d_pair_sim, N * N * sizeof(float), cudaMemcpyDeviceToHost));

    std::vector<TreeMerge> merges;
    std::vector<float> weights;
    build_guide_tree_and_weights(N, post.pair_sim, kmer_sim, merges, weights);
    PRISM_CUDA_CHECK(cudaMemcpy(d_weights, weights.data(), N * sizeof(float), cudaMemcpyHostToDevice));

    SparseEntry* d_final_entries = d_entries_A;
    int* d_final_counts          = d_counts_A;
    float* d_final_rsums         = d_rsums_A;

    if (run_multi_seq) {
        // Pass-1 GPU Affinity-Gated Abstaining Consistency (2 rounds: A -> B -> A)
        consistency_round_kernel<<<num_cons_blocks, CONS_WARPS_PER_BLOCK * 32>>>(
            N, num_dir_pairs, d_dir_pairs, d_seq_lens, d_pair_base,
            d_weights, d_pair_sim,
            d_entries_A, d_counts_A, d_rsums_A,
            d_entries_B, d_counts_B, d_rsums_B,
            d_cons_ws, static_cast<size_t>(max_seq_len), 1.0f
        );
        consistency_round_kernel<<<num_cons_blocks, CONS_WARPS_PER_BLOCK * 32>>>(
            N, num_dir_pairs, d_dir_pairs, d_seq_lens, d_pair_base,
            d_weights, d_pair_sim,
            d_entries_B, d_counts_B, d_rsums_B,
            d_entries_A, d_counts_A, d_rsums_A,
            d_cons_ws, static_cast<size_t>(max_seq_len), 1.0f
        );

        // === PASS 2: Leave-Target-Out Posterior-Profile Forward-Backward + Consistency ===
        const float self_anchor  = 1.20f * std::max(1.0f, 0.065f * static_cast<float>(N));
        const float pseudo_alpha = 0.10f;
        const float fuse_w1      = 0.40f;
        const float wself2       = 1.60f;

        PRISM_CUDA_CHECK(cudaMemset(d_pair_sim_2, 0, N * N * sizeof(float)));

        build_posterior_profiles_kernel<<<N, 128>>>(
            N, d_seqs, d_seq_offsets, d_seq_lens, d_pair_base,
            d_weights, d_pair_sim, d_entries_A, d_counts_A,
            d_prof_raw, self_anchor
        );

        profile_posterior_and_mea_kernel<<<num_post_blocks, post_threads>>>(
            N, num_pairs, d_pairs, d_seqs, d_prof_raw, d_weights, d_pair_sim,
            d_structs, d_gap_mods, d_seq_offsets, d_seq_lens, d_pair_base,
            d_ws_FM, d_ws_P1, d_ws_diag, d_ws_prof,
            max_pair_cells, max_diag_floats, static_cast<size_t>(max_seq_len),
            d_entries_A, d_counts_A,
            d_entries_B, d_counts_B, d_rsums_B, d_full_rsums, d_pair_sim_2,
            pseudo_alpha, fuse_w1
        );

        PRISM_CUDA_CHECK(cudaMemcpy(post.init_row_sums.data(), d_full_rsums, total_dir_rows * sizeof(float), cudaMemcpyDeviceToHost));
        PRISM_CUDA_CHECK(cudaMemcpy(post.pair_sim.data(), d_pair_sim_2, N * N * sizeof(float), cudaMemcpyDeviceToHost));
        build_guide_tree_and_weights(N, post.pair_sim, kmer_sim, merges, weights);
        PRISM_CUDA_CHECK(cudaMemcpy(d_weights, weights.data(), N * sizeof(float), cudaMemcpyHostToDevice));

        consistency_round_kernel<<<num_cons_blocks, CONS_WARPS_PER_BLOCK * 32>>>(
            N, num_dir_pairs, d_dir_pairs, d_seq_lens, d_pair_base,
            d_weights, d_pair_sim_2,
            d_entries_B, d_counts_B, d_rsums_B,
            d_entries_A, d_counts_A, d_rsums_A,
            d_cons_ws, static_cast<size_t>(max_seq_len), wself2
        );
        consistency_round_kernel<<<num_cons_blocks, CONS_WARPS_PER_BLOCK * 32>>>(
            N, num_dir_pairs, d_dir_pairs, d_seq_lens, d_pair_base,
            d_weights, d_pair_sim_2,
            d_entries_A, d_counts_A, d_rsums_A,
            d_entries_B, d_counts_B, d_rsums_B,
            d_cons_ws, static_cast<size_t>(max_seq_len), wself2
        );
        PRISM_CUDA_CHECK(cudaGetLastError());

        d_final_entries = d_entries_B;
        d_final_counts  = d_counts_B;
        d_final_rsums   = d_rsums_B;
    }

    int safe_rows = std::max(1, total_dir_rows);
    post.entries.resize(static_cast<size_t>(safe_rows) * MAX_SPARSE_K);
    post.row_counts.resize(safe_rows, 0);
    post.cons_row_sums.resize(safe_rows, 0.0f);
    post.gap_prob.resize(safe_rows, 1.0f);

    if (total_dir_rows > 0) {
        PRISM_CUDA_CHECK(cudaMemcpy(post.entries.data(), d_final_entries, static_cast<size_t>(total_dir_rows) * MAX_SPARSE_K * sizeof(SparseEntry), cudaMemcpyDeviceToHost));
        PRISM_CUDA_CHECK(cudaMemcpy(post.row_counts.data(), d_final_counts, total_dir_rows * sizeof(int), cudaMemcpyDeviceToHost));
        PRISM_CUDA_CHECK(cudaMemcpy(post.cons_row_sums.data(), d_final_rsums, total_dir_rows * sizeof(float), cudaMemcpyDeviceToHost));

        #pragma omp parallel for num_threads(num_threads) schedule(static) if (total_dir_rows >= 8192)
        for (int r = 0; r < total_dir_rows; ++r) {
            float rsum = 0.5f * (post.init_row_sums[r] + post.cons_row_sums[r]);
            post.gap_prob[r] = std::max(0.0f, 1.0f - rsum);
        }
    }

    GpuProfileAligner gpu_aligner;
    if (total_dir_rows > 0) {
        gpu_aligner.init(N, d_final_entries, d_final_counts, d_pair_base, d_weights);
    }

    AlignHyperParams hp;
    Profile final_msa = run_progressive_and_refinement(
        N, merges, enc_seqs, seq_structs, weights, post, hp,
        (total_dir_rows > 0) ? &gpu_aligner : nullptr, num_threads
    );

    gpu_aligner.release();
    PRISM_CUDA_CHECK(cudaFree(d_arena));

    std::vector<std::string> aligned_rows(N);
    int width = final_msa.length;
    for (int r = 0; r < N; ++r) {
        int s = final_msa.seq_ids[r];
        std::string row(width, '-');
        int check_pos = 0;
        for (int c = 0; c < width; ++c) {
            int32_t idx = final_msa.pos[r][c];
            if (idx >= 0) {
                if (idx != check_pos || idx >= static_cast<int>(records[s].seq.size())) {
                    std::fprintf(stderr, "Internal error: sequence residue order mismatch for seq %d\n", s);
                    return 1;
                }
                row[c] = records[s].seq[idx];
                check_pos++;
            }
        }
        if (check_pos != static_cast<int>(records[s].seq.size())) {
            std::fprintf(stderr, "Internal error: sequence length mismatch for seq %d\n", s);
            return 1;
        }
        aligned_rows[s] = std::move(row);
    }

    write_aligned_fasta(out_path, records, aligned_rows);
    return 0;
}
