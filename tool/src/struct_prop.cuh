#pragma once
#include "tables.cuh"
#include <vector>
#include <cmath>
#include <algorithm>

namespace prism {

// 16-byte aligned structural feature vector per residue for fast GPU loads
struct alignas(16) SeqStructFeat {
    float pH;     // Helix probability
    float pE;     // Strand probability
    float pC;     // Coil/Turn probability
    float burial; // Smoothed normalized hydropathy [-1, +1]
};

inline void compute_sequence_struct_features(
    const std::vector<uint8_t>& enc_seq,
    std::vector<SeqStructFeat>& feats,
    std::vector<float>& gap_mod)
{
    // Standard order: A R N D C Q E G H I L K M F P S T W Y V
    // Chou-Fasman (1978) conformational propensities
    static const float cf_H[20] = {
        1.42f, 0.98f, 0.67f, 1.01f, 0.70f, 1.11f, 1.51f, 0.57f, 1.00f, 1.08f,
        1.21f, 1.16f, 1.45f, 1.13f, 0.57f, 0.77f, 0.83f, 1.08f, 0.69f, 1.06f
    };
    static const float cf_E[20] = {
        0.83f, 0.93f, 0.89f, 0.54f, 1.19f, 1.10f, 0.37f, 0.75f, 0.87f, 1.60f,
        1.30f, 0.74f, 1.05f, 1.38f, 0.55f, 0.75f, 1.19f, 1.37f, 1.47f, 1.70f
    };
    static const float cf_C[20] = {
        0.66f, 0.95f, 1.56f, 1.46f, 1.19f, 0.98f, 0.74f, 1.56f, 0.95f, 0.47f,
        0.59f, 1.01f, 0.60f, 0.60f, 1.52f, 1.43f, 0.96f, 0.96f, 1.14f, 0.50f
    };
    // Kyte-Doolittle (1982) hydropathy divided by 4.5 -> [-1, +1]
    static const float kd_hyd[20] = {
         0.400f, -1.000f, -0.778f, -0.778f,  0.556f, -0.778f, -0.778f, -0.089f, -0.711f,  1.000f,
         0.844f, -0.867f,  0.422f,  0.622f, -0.356f, -0.178f, -0.156f, -0.200f, -0.289f,  0.933f
    };

    int L = static_cast<int>(enc_seq.size());
    feats.resize(L);
    gap_mod.assign(L, 0.0f);
    if (L == 0) return;

    auto get_prop = [&](const float tbl[20], uint8_t aa, float def_v) -> float {
        if (aa < 20) return tbl[aa];
        if (aa == 20) return 0.5f * (tbl[3] + tbl[2]);
        if (aa == 21) return 0.5f * (tbl[6] + tbl[5]);
        if (aa == 22) return 0.5f * (tbl[9] + tbl[10]);
        return def_v;
    };

    std::vector<float> lH(L), lE(L), lC(L), hyd(L);
    for (int i = 0; i < L; ++i) {
        uint8_t aa = enc_seq[i];
        lH[i]  = std::log(std::max(0.2f, get_prop(cf_H, aa, 1.0f)));
        lE[i]  = std::log(std::max(0.2f, get_prop(cf_E, aa, 1.0f)));
        lC[i]  = std::log(std::max(0.2f, get_prop(cf_C, aa, 1.0f)));
        hyd[i] = get_prop(kd_hyd, aa, 0.0f);
    }

    for (int i = 0; i < L; ++i) {
        // Windowed log-propensities + Eisenberg amphipathic hydrophobic moments
        float sH = 0.0f, wH_sum = 0.0f;
        float momH_cos = 0.0f, momH_sin = 0.0f;
        for (int d = -4; d <= 4; ++d) {
            int p = std::clamp(i + d, 0, L - 1);
            float w = 1.0f - 0.14f * std::abs(d);
            sH += w * lH[p];
            wH_sum += w;
            // Proline at i+1..i+3 strongly breaks alpha-helix
            if (d >= 1 && d <= 3 && enc_seq[p] == 14) sH -= 0.35f;
            float ang = 1.74532925f * static_cast<float>(d); // 100 deg/residue
            momH_cos += hyd[p] * std::cos(ang);
            momH_sin += hyd[p] * std::sin(ang);
        }
        float mu_H = std::sqrt(momH_cos * momH_cos + momH_sin * momH_sin) / 9.0f;

        float sE = 0.0f, wE_sum = 0.0f;
        float momE = 0.0f;
        for (int d = -3; d <= 3; ++d) {
            int p = std::clamp(i + d, 0, L - 1);
            float w = 1.0f - 0.18f * std::abs(d);
            sE += w * lE[p];
            wE_sum += w;
            momE += ((d & 1) ? -1.0f : 1.0f) * hyd[p];
        }
        float mu_E = std::abs(momE) / 7.0f;

        float sC = 0.0f, wC_sum = 0.0f;
        for (int d = -2; d <= 2; ++d) {
            int p = std::clamp(i + d, 0, L - 1);
            float w = 1.0f - 0.22f * std::abs(d);
            sC += w * lC[p];
            wC_sum += w;
        }

        float b_acc = 0.0f, bw_sum = 0.0f;
        for (int d = -3; d <= 3; ++d) {
            int p = std::clamp(i + d, 0, L - 1);
            float w = 1.0f - 0.15f * std::abs(d);
            b_acc += w * hyd[p];
            bw_sum += w;
        }
        float burial = std::clamp(b_acc / bw_sum, -1.0f, 1.0f);

        // Calibrated 3-state logits around background priors (0.36 H, 0.24 E, 0.40 C)
        float zH = std::log(0.36f) + 2.4f * (sH / wH_sum) + 0.45f * mu_H;
        float zE = std::log(0.24f) + 2.4f * (sE / wE_sum) + 0.35f * mu_E + 0.25f * std::max(0.0f, burial);
        float zC = std::log(0.40f) + 2.2f * (sC / wC_sum) - 0.25f * burial;

        float zmax = std::max({zH, zE, zC});
        float eH = std::exp(zH - zmax);
        float eE = std::exp(zE - zmax);
        float eC = std::exp(zC - zmax);
        float invZ = 1.0f / (eH + eE + eC);

        float pH = eH * invZ;
        float pE = eE * invZ;
        float pC = eC * invZ;
        feats[i] = {pH, pE, pC, burial};
    }

    // Position-specific gap-opening modifier after residue i (boundary between i and i+1):
    // Negative = stiffer gap opening inside hydrophobic helices/strands;
    // Positive = easier gap opening in hydrophilic loops / G,P,S,N,D turns (ClustalW/MAFFT biophysical rule)
    for (int i = 0; i < L; ++i) {
        int inext = std::min(L - 1, i + 1);
        float pC_bnd  = 0.5f * (feats[i].pC + feats[inext].pC);
        float bur_bnd = 0.5f * (feats[i].burial + feats[inext].burial);
        bool gp_near  = (enc_seq[i] == 7 || enc_seq[i] == 14 || enc_seq[inext] == 7 || enc_seq[inext] == 14); // G or P
        float mod = 0.65f * (pC_bnd - 0.40f) - 0.35f * bur_bnd + (gp_near ? 0.18f : 0.0f);
        gap_mod[i] = std::clamp(mod, -0.45f, 0.45f);
    }
}

} // namespace prism
