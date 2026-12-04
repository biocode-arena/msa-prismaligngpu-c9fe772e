#pragma once
#include "tables.cuh"
#include <vector>
#include <cmath>
#include <algorithm>
#include <numeric>

namespace prism {

struct TreeMerge {
    int left;
    int right;
    int parent;
    float dist_left;
    float dist_right;
};

// Compute 6-mer compressed-alphabet (6^4 = 1296 bins) similarity matrix for deterministic tie-breaking
inline void compute_kmer4_sim(
    const std::vector<std::vector<uint8_t>>& kmer6_seqs,
    std::vector<float>& kmer_sim)
{
    int N = static_cast<int>(kmer6_seqs.size());
    kmer_sim.assign(N * N, 0.0f);
    constexpr int BINS = 1296; // 6^4
    std::vector<uint16_t> counts(static_cast<size_t>(N) * BINS, 0);
    std::vector<float> norms(N, 0.0f);

    for (int i = 0; i < N; ++i) {
        const auto& s = kmer6_seqs[i];
        int L = static_cast<int>(s.size());
        uint16_t* row = counts.data() + static_cast<size_t>(i) * BINS;
        if (L >= 4) {
            for (int p = 0; p <= L - 4; ++p) {
                int h = ((s[p] * 6 + s[p + 1]) * 6 + s[p + 2]) * 6 + s[p + 3];
                if (row[h] < 65535) row[h]++;
            }
            double sq = 0.0;
            for (int b = 0; b < BINS; ++b) {
                double v = static_cast<double>(row[b]);
                sq += v * v;
            }
            norms[i] = static_cast<float>(std::sqrt(sq));
        }
        kmer_sim[i * N + i] = 1.0f;
    }

    for (int i = 0; i < N; ++i) {
        const uint16_t* ri = counts.data() + static_cast<size_t>(i) * BINS;
        for (int j = i + 1; j < N; ++j) {
            float denom = norms[i] * norms[j];
            float sim = 0.0f;
            if (denom > 0.0f) {
                const uint16_t* rj = counts.data() + static_cast<size_t>(j) * BINS;
                uint64_t dot = 0;
                for (int b = 0; b < BINS; ++b) {
                    dot += static_cast<uint64_t>(ri[b]) * static_cast<uint64_t>(rj[b]);
                }
                sim = static_cast<float>(dot) / denom;
            }
            kmer_sim[i * N + j] = kmer_sim[j * N + i] = std::min(1.0f, sim);
        }
    }
}

// Build UPGMB guide tree and compute GSC branch-proportion phylogenetic weights
inline void build_guide_tree_and_weights(
    int N,
    const std::vector<float>& pair_sim,
    const std::vector<float>& kmer_sim,
    std::vector<TreeMerge>& merges,
    std::vector<float>& weights)
{
    merges.clear();
    if (N <= 0) return;
    if (N == 1) {
        weights.assign(1, 1.0f);
        return;
    }
    if (N == 2) {
        float d = std::max(0.01f, 1.0f - pair_sim[1]);
        merges.push_back({0, 1, 2, 0.5f * d, 0.5f * d});
        weights.assign(2, 1.0f);
        return;
    }

    int max_nodes = 2 * N - 1;
    std::vector<double> dist(static_cast<size_t>(max_nodes) * max_nodes, 0.0);
    std::vector<int> sz(max_nodes, 0);
    std::vector<double> height(max_nodes, 0.0);
    std::vector<bool> active(max_nodes, false);

    for (int i = 0; i < N; ++i) {
        sz[i] = 1;
        active[i] = true;
        for (int j = i + 1; j < N; ++j) {
            double s = 0.96 * static_cast<double>(pair_sim[i * N + j])
                     + 0.04 * static_cast<double>(kmer_sim[i * N + j]);
            double d = std::max(1e-4, 1.0 - std::min(1.0, s));
            dist[i * max_nodes + j] = dist[j * max_nodes + i] = d;
        }
    }

    // UPGMB linkage: blends UPGMA average linkage (0.85) with single/min linkage (0.15)
    // so bridge homologs attract distant members cleanly while subfamilies cluster first
    constexpr double ALPHA_MIN = 0.15;

    for (int step = 0; step < N - 1; ++step) {
        int best_a = -1, best_b = -1;
        double best_d = 1e30;
        for (int a = 0; a < N + step; ++a) {
            if (!active[a]) continue;
            for (int b = a + 1; b < N + step; ++b) {
                if (!active[b]) continue;
                double d = dist[a * max_nodes + b];
                if (d < best_d) {
                    best_d = d;
                    best_a = a;
                    best_b = b;
                }
            }
        }
        int parent = N + step;
        double h_new = std::max({0.5 * best_d, height[best_a] + 1e-4, height[best_b] + 1e-4});
        float bl_a = static_cast<float>(h_new - height[best_a]);
        float bl_b = static_cast<float>(h_new - height[best_b]);

        merges.push_back({best_a, best_b, parent, bl_a, bl_b});

        active[best_a] = false;
        active[best_b] = false;
        active[parent] = true;
        sz[parent] = sz[best_a] + sz[best_b];
        height[parent] = h_new;

        for (int c = 0; c < parent; ++c) {
            if (!active[c]) continue;
            double dac = dist[best_a * max_nodes + c];
            double dbc = dist[best_b * max_nodes + c];
            double d_avg = (sz[best_a] * dac + sz[best_b] * dbc) / static_cast<double>(sz[parent]);
            double d_min = std::min(dac, dbc);
            double d_new = (1.0 - ALPHA_MIN) * d_avg + ALPHA_MIN * d_min;
            dist[parent * max_nodes + c] = dist[c * max_nodes + parent] = d_new;
        }
    }

    // Compute Gerstein-Sonnhammer-Chothia (GSC) sequence weights bottom-up
    std::vector<std::vector<int>> leaves(max_nodes);
    for (int i = 0; i < N; ++i) leaves[i].push_back(i);

    std::vector<double> w_acc(N, 0.0);
    std::vector<double> subtree_sum(max_nodes, 0.0);

    for (const auto& m : merges) {
        int L = m.left;
        int R = m.right;
        int P = m.parent;

        auto add_branch = [&](int child, double bl) {
            double denom = subtree_sum[child];
            if (denom <= 1e-12) {
                double share = bl / static_cast<double>(leaves[child].size());
                for (int lf : leaves[child]) w_acc[lf] += share;
            } else {
                for (int lf : leaves[child]) {
                    w_acc[lf] += bl * (w_acc[lf] / denom);
                }
            }
            subtree_sum[P] += subtree_sum[child] + bl;
        };
        add_branch(L, static_cast<double>(m.dist_left));
        add_branch(R, static_cast<double>(m.dist_right));

        leaves[P] = leaves[L];
        leaves[P].insert(leaves[P].end(), leaves[R].begin(), leaves[R].end());
    }

    double total_w = 0.0;
    for (int i = 0; i < N; ++i) total_w += w_acc[i];

    weights.resize(N, 1.0f);
    if (total_w > 1e-12) {
        double scale = static_cast<double>(N) / total_w;
        double sum_clamped = 0.0;
        for (int i = 0; i < N; ++i) {
            double wi = std::max(0.15, w_acc[i] * scale);
            weights[i] = static_cast<float>(wi);
            sum_clamped += wi;
        }
        float norm = static_cast<float>(static_cast<double>(N) / sum_clamped);
        for (int i = 0; i < N; ++i) weights[i] *= norm;
    }
}

} // namespace prism
