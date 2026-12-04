#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <algorithm>
#include <cuda_runtime.h>

namespace prism {

constexpr int NUM_STD_AA = 20;
constexpr int ALPHABET_SIZE = 24; // 0..19 std AA, 20=B(D/N), 21=Z(E/Q), 22=J(I/L), 23=X/other

struct ModelParams {
    float match_shift;
    float w_struct;
    float w_burial;
    float w_gap_mod;
    float t_MM;
    float t_MI;
    float t_II;
    float t_IM;
    float t_IxIy;
    float t_MJ;
    float t_JJ;
    float t_JM;
    float t_JxJy;
    float tau_start;
    float tau_end;
    float tau_ext;
    float tau_both;
    int   both_cap;
};

__constant__ float c_sub1[ALPHABET_SIZE][ALPHABET_SIZE];
__constant__ float c_sub2[ALPHABET_SIZE][ALPHABET_SIZE];
__constant__ float c_sub_prof[NUM_STD_AA][NUM_STD_AA];
__constant__ float c_markov_trans[NUM_STD_AA][NUM_STD_AA];
__constant__ float c_bg_prob20[NUM_STD_AA];
__constant__ ModelParams c_params1;
__constant__ ModelParams c_params2;
__constant__ ModelParams c_params_prof;

struct HostTables {
    float bg_prob[ALPHABET_SIZE];
    float sub_med[ALPHABET_SIZE][ALPHABET_SIZE];   // t = 0.95 evolutionary horizon
    float sub_far[ALPHABET_SIZE][ALPHABET_SIZE];   // t = 1.40 twilight-zone horizon
    float sub_prof[NUM_STD_AA][NUM_STD_AA];        // symmetric profile-profile substitution matrix
    float markov_trans[NUM_STD_AA][NUM_STD_AA];    // P(b | a, t=1.0)
    uint8_t char_to_aa[256];
    uint8_t char_to_kmer6[256]; // Dayhoff/SE-B6 compressed alphabet 0..5 for k-mer tie-breaking
};

inline void jacobi_eigen_20(const double A_in[20][20], double eigvals[20], double V[20][20]) {
    double A[20][20];
    for (int i = 0; i < 20; ++i) {
        for (int j = 0; j < 20; ++j) {
            A[i][j] = A_in[i][j];
            V[i][j] = (i == j) ? 1.0 : 0.0;
        }
    }
    for (int sweep = 0; sweep < 60; ++sweep) {
        double off_norm = 0.0;
        for (int p = 0; p < 20; ++p)
            for (int q = p + 1; q < 20; ++q)
                off_norm += A[p][q] * A[p][q];
        if (off_norm < 1e-28) break;

        for (int p = 0; p < 20; ++p) {
            for (int q = p + 1; q < 20; ++q) {
                double apq = A[p][q];
                if (std::abs(apq) < 1e-16) continue;
                double app = A[p][p];
                double aqq = A[q][q];
                double tau = (aqq - app) / (2.0 * apq);
                double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                        : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                double c = 1.0 / std::sqrt(1.0 + t * t);
                double s = t * c;
                A[p][p] = app - t * apq;
                A[q][q] = aqq + t * apq;
                A[p][q] = A[q][p] = 0.0;
                for (int r = 0; r < 20; ++r) {
                    if (r != p && r != q) {
                        double arp = A[r][p];
                        double arq = A[r][q];
                        A[r][p] = A[p][r] = c * arp - s * arq;
                        A[r][q] = A[q][r] = s * arp + c * arq;
                    }
                    double vrp = V[r][p];
                    double vrq = V[r][q];
                    V[r][p] = c * vrp - s * vrq;
                    V[r][q] = s * vrp + c * vrq;
                }
            }
        }
    }
    for (int i = 0; i < 20; ++i) eigvals[i] = A[i][i];
}

inline void expand_ambiguous_matrix(const double M20[20][20], const double p[20], float out[ALPHABET_SIZE][ALPHABET_SIZE]) {
    double full[ALPHABET_SIZE][ALPHABET_SIZE] = {};
    for (int i = 0; i < 20; ++i)
        for (int j = 0; j < 20; ++j)
            full[i][j] = M20[i][j];

    auto set_ambig = [&](int idx, int a, int b) {
        double wa = p[a] / (p[a] + p[b]);
        double wb = p[b] / (p[a] + p[b]);
        for (int j = 0; j < 20; ++j) {
            double val = wa * full[a][j] + wb * full[b][j];
            full[idx][j] = full[j][idx] = val;
        }
    };
    set_ambig(20, 3, 2);   // B = D(3), N(2)
    set_ambig(21, 6, 5);   // Z = E(6), Q(5)
    set_ambig(22, 9, 10);  // J = I(9), L(10)

    int amb[3] = {20, 21, 22};
    int p1[3]  = {3, 6, 9};
    int p2[3]  = {2, 5, 10};
    for (int u = 0; u < 3; ++u) {
        double wu1 = p[p1[u]] / (p[p1[u]] + p[p2[u]]);
        double wu2 = p[p2[u]] / (p[p1[u]] + p[p2[u]]);
        for (int v = 0; v < 3; ++v) {
            double wv1 = p[p1[v]] / (p[p1[v]] + p[p2[v]]);
            double wv2 = p[p2[v]] / (p[p1[v]] + p[p2[v]]);
            full[amb[u]][amb[v]] = wu1 * wv1 * full[p1[u]][p1[v]]
                                 + wu1 * wv2 * full[p1[u]][p2[v]]
                                 + wu2 * wv1 * full[p2[u]][p1[v]]
                                 + wu2 * wv2 * full[p2[u]][p2[v]];
        }
    }
    for (int i = 0; i < ALPHABET_SIZE; ++i) {
        full[23][i] = full[i][23] = -0.10;
    }
    full[23][23] = -0.10;

    for (int i = 0; i < ALPHABET_SIZE; ++i)
        for (int j = 0; j < ALPHABET_SIZE; ++j)
            out[i][j] = static_cast<float>(full[i][j]);
}

inline void init_tables(HostTables& ht) {
    // Robinson & Robinson (1991) standard amino acid background counts (order: A R N D C Q E G H I L K M F P S T W Y V)
    static const int rr_counts[20] = {
        35155, 23105, 20212, 24161, 8669, 19208, 28354, 33229, 9906, 23161,
        40625, 25872, 10101, 17367, 23435, 32070, 26311, 5990, 14488, 29012
    };
    double p[20];
    double sum_counts = 0.0;
    for (int i = 0; i < 20; ++i) sum_counts += rr_counts[i];
    for (int i = 0; i < 20; ++i) {
        p[i] = rr_counts[i] / sum_counts;
        ht.bg_prob[i] = static_cast<float>(p[i]);
    }
    ht.bg_prob[20] = static_cast<float>(p[3] + p[2]);
    ht.bg_prob[21] = static_cast<float>(p[6] + p[5]);
    ht.bg_prob[22] = static_cast<float>(p[9] + p[10]);
    ht.bg_prob[23] = 0.05f;

    // Canonical BLOSUM62 lower triangle (Henikoff & Henikoff, 1992)
    static const int b62_lt[210] = {
         4,
        -1, 5,
        -2, 0, 6,
        -2,-2, 1, 6,
         0,-3,-3,-3, 9,
        -1, 1, 0, 0,-3, 5,
        -1, 0, 0, 2,-4, 2, 5,
         0,-2, 0,-1,-3,-2,-2, 6,
        -2, 0, 1,-1,-3, 0, 0,-2, 8,
        -1,-3,-3,-3,-1,-3,-3,-4,-3, 4,
        -1,-2,-3,-4,-1,-2,-3,-4,-3, 2, 4,
        -1, 2, 0,-1,-3, 1, 1,-2,-1,-3,-2, 5,
        -1,-1,-2,-3,-1, 0,-2,-3,-2, 1, 2,-1, 5,
        -2,-3,-3,-3,-2,-3,-3,-3,-1, 0, 0,-3, 0, 6,
        -1,-2,-2,-1,-3,-1,-1,-2,-2,-3,-3,-1,-2,-4, 7,
         1,-1, 1, 0,-1, 0, 0, 0,-1,-2,-2, 0,-1,-2,-1, 4,
         0,-1, 0,-1,-1,-1,-1,-2,-2,-1,-1,-1,-1,-2,-1, 1, 5,
        -3,-3,-4,-4,-2,-2,-3,-2,-2,-3,-2,-3,-1, 1,-4,-3,-2,11,
        -2,-2,-2,-3,-2,-1,-2,-3, 2,-1,-1,-2,-1, 3,-3,-2,-2, 2, 7,
         0,-3,-3,-3,-1,-2,-2,-3,-3, 3, 1,-2, 1,-1,-2,-2, 0,-3,-1, 4
    };
    double b62[20][20];
    int k = 0;
    for (int i = 0; i < 20; ++i) {
        for (int j = 0; j <= i; ++j) {
            b62[i][j] = b62[j][i] = static_cast<double>(b62_lt[k++]);
        }
    }

    // Solve Karlin-Altschul scale parameter: sum_{i,j} p_i p_j exp(lambda * s_ij) = 1
    double lam = 0.3176;
    for (int it = 0; it < 40; ++it) {
        double f = -1.0, df = 0.0;
        for (int i = 0; i < 20; ++i) {
            for (int j = 0; j < 20; ++j) {
                double e = p[i] * p[j] * std::exp(lam * b62[i][j]);
                f += e;
                df += e * b62[i][j];
            }
        }
        lam -= f / df;
    }

    double Q[20][20];
    for (int i = 0; i < 20; ++i)
        for (int j = 0; j < 20; ++j)
            Q[i][j] = p[i] * p[j] * std::exp(lam * b62[i][j]);

    // Iterative Sinkhorn-Knopp projection to exact marginal stationary distribution p
    for (int it = 0; it < 80; ++it) {
        for (int i = 0; i < 20; ++i) {
            double rsum = 0.0;
            for (int j = 0; j < 20; ++j) rsum += Q[i][j];
            double scale = p[i] / rsum;
            for (int j = 0; j < 20; ++j) Q[i][j] *= scale;
        }
        for (int j = 0; j < 20; ++j) {
            double csum = 0.0;
            for (int i = 0; i < 20; ++i) csum += Q[i][j];
            double scale = p[j] / csum;
            for (int i = 0; i < 20; ++i) Q[i][j] *= scale;
        }
    }
    for (int i = 0; i < 20; ++i)
        for (int j = i + 1; j < 20; ++j)
            Q[i][j] = Q[j][i] = 0.5 * (Q[i][j] + Q[j][i]);

    // Reversible Markov semigroup spectral decomposition: S_sym = Pi^{-1/2} Q Pi^{-1/2} = V Lambda V^T
    double S_sym[20][20];
    for (int i = 0; i < 20; ++i)
        for (int j = 0; j < 20; ++j)
            S_sym[i][j] = Q[i][j] / std::sqrt(p[i] * p[j]);

    double eigvals[20], V[20][20];
    jacobi_eigen_20(S_sym, eigvals, V);

    for (int i = 0; i < 20; ++i)
        for (int j = 0; j < 20; ++j)
            ht.markov_trans[i][j] = static_cast<float>(Q[i][j] / p[i]);

    auto build_horizon = [&](double t_horizon, double temp_scale, float out[ALPHABET_SIZE][ALPHABET_SIZE]) {
        double M20[20][20];
        double Qt[20][20] = {};
        double total_q = 0.0;
        for (int i = 0; i < 20; ++i) {
            for (int j = 0; j < 20; ++j) {
                double s = 0.0;
                for (int r = 0; r < 20; ++r) {
                    double ev = std::max(1e-6, eigvals[r]);
                    s += V[i][r] * std::pow(ev, t_horizon) * V[j][r];
                }
                Qt[i][j] = std::max(1e-12, s * std::sqrt(p[i] * p[j]));
                total_q += Qt[i][j];
            }
        }
        for (int i = 0; i < 20; ++i)
            for (int j = 0; j < 20; ++j)
                M20[i][j] = temp_scale * std::log((Qt[i][j] / total_q) / (p[i] * p[j]));
        expand_ambiguous_matrix(M20, p, out);
    };

    build_horizon(0.95, 1.00, ht.sub_med);
    build_horizon(1.40, 1.35, ht.sub_far);

    for (int i = 0; i < 20; ++i) {
        for (int j = 0; j < 20; ++j) {
            ht.sub_prof[i][j] = 0.50f * ht.sub_med[i][j] + 0.50f * ht.sub_far[i][j];
        }
    }

    std::memset(ht.char_to_aa, 23, sizeof(ht.char_to_aa));
    std::memset(ht.char_to_kmer6, 0, sizeof(ht.char_to_kmer6));
    const char* std_aa = "ARNDCQEGHILKMFPSTWYV";
    for (int i = 0; i < 20; ++i) {
        uint8_t u = static_cast<uint8_t>(std_aa[i]);
        uint8_t l = static_cast<uint8_t>(std_aa[i] + ('a' - 'A'));
        ht.char_to_aa[u] = ht.char_to_aa[l] = static_cast<uint8_t>(i);
    }
    ht.char_to_aa['U'] = ht.char_to_aa['u'] = 4;  // Selenocysteine -> C
    ht.char_to_aa['O'] = ht.char_to_aa['o'] = 11; // Pyrrolysine -> K
    ht.char_to_aa['B'] = ht.char_to_aa['b'] = 20; // D/N
    ht.char_to_aa['Z'] = ht.char_to_aa['z'] = 21; // E/Q
    ht.char_to_aa['J'] = ht.char_to_aa['j'] = 22; // I/L

    auto set_grp = [&](const char* chars, uint8_t g) {
        for (const char* c = chars; *c; ++c) {
            ht.char_to_kmer6[static_cast<uint8_t>(*c)] = g;
            ht.char_to_kmer6[static_cast<uint8_t>(*c + ('a' - 'A'))] = g;
        }
    };
    set_grp("ASTPGX", 0);
    set_grp("DNEQBZ", 1);
    set_grp("RKHO", 2);
    set_grp("MVILJ", 3);
    set_grp("FYW", 4);
    set_grp("CU", 5);
}

inline void upload_gpu_models(const HostTables& ht) {
    // Horizon 1: Medium evolutionary divergence Pair-HMM (t = 0.95)
    ModelParams p1;
    p1.match_shift =  0.42f;
    p1.w_struct    =  0.22f;
    p1.w_burial    =  0.14f;
    p1.w_gap_mod   =  0.80f;
    p1.t_MM        = -0.045f;
    p1.t_MI        = -3.15f;
    p1.t_II        = -0.25f;
    p1.t_IM        = -1.35f;
    p1.t_IxIy      = -3.40f;
    p1.t_MJ        = -5.20f;
    p1.t_JJ        = -0.070f;
    p1.t_JM        = -2.10f;
    p1.t_JxJy      = -5.40f;
    p1.tau_start   = -0.80f;
    p1.tau_end     = -0.80f;
    p1.tau_ext     = -0.025f;
    p1.tau_both    = -0.14f;
    p1.both_cap    =  18;

    // Horizon 2: Remote-homology / twilight-zone Pair-HMM (t = 1.40)
    ModelParams p2;
    p2.match_shift =  0.46f;
    p2.w_struct    =  0.22f;
    p2.w_burial    =  0.14f;
    p2.w_gap_mod   =  0.80f;
    p2.t_MM        = -0.050f;
    p2.t_MI        = -3.00f;
    p2.t_II        = -0.23f;
    p2.t_IM        = -1.25f;
    p2.t_IxIy      = -3.20f;
    p2.t_MJ        = -5.00f;
    p2.t_JJ        = -0.060f;
    p2.t_JM        = -2.00f;
    p2.t_JxJy      = -5.20f;
    p2.tau_start   = -0.70f;
    p2.tau_end     = -0.70f;
    p2.tau_ext     = -0.020f;
    p2.tau_both    = -0.14f;
    p2.both_cap    =  18;

    // Pass-2 Leave-Target-Out Profile-Profile Pair-HMM
    ModelParams pp;
    pp.match_shift =  0.44f;
    pp.w_struct    =  0.22f;
    pp.w_burial    =  0.14f;
    pp.w_gap_mod   =  0.80f;
    pp.t_MM        = -0.045f;
    pp.t_MI        = -3.15f;
    pp.t_II        = -0.24f;
    pp.t_IM        = -1.30f;
    pp.t_IxIy      = -3.30f;
    pp.t_MJ        = -5.15f;
    pp.t_JJ        = -0.065f;
    pp.t_JM        = -2.05f;
    pp.t_JxJy      = -5.30f;
    pp.tau_start   = -0.75f;
    pp.tau_end     = -0.75f;
    pp.tau_ext     = -0.022f;
    pp.tau_both    = -0.14f;
    pp.both_cap    =  18;

    cudaMemcpyToSymbol(c_sub1, ht.sub_med, sizeof(ht.sub_med));
    cudaMemcpyToSymbol(c_sub2, ht.sub_far, sizeof(ht.sub_far));
    cudaMemcpyToSymbol(c_sub_prof, ht.sub_prof, sizeof(ht.sub_prof));
    cudaMemcpyToSymbol(c_markov_trans, ht.markov_trans, sizeof(ht.markov_trans));
    cudaMemcpyToSymbol(c_bg_prob20, ht.bg_prob, NUM_STD_AA * sizeof(float));
    cudaMemcpyToSymbol(c_params1, &p1, sizeof(ModelParams));
    cudaMemcpyToSymbol(c_params2, &p2, sizeof(ModelParams));
    cudaMemcpyToSymbol(c_params_prof, &pp, sizeof(ModelParams));
}

} // namespace prism
