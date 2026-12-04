# PrismAlignGPU (v0.1.0)

`PrismAlignGPU` is an original GPU-accelerated protein multiple sequence alignment (MSA) engine implemented in C++17 and CUDA (`src/main.cu`, `src/tables.cuh`, `src/struct_prop.cuh`, `src/gpu_posteriors.cuh`, `src/gpu_profile_dp.cuh`, `src/tree_weights.hpp`, `src/profile_align.hpp`). It is designed from first principles to achieve high alignment accuracy in the remote-homology twilight zone (<30% pairwise sequence identity) while scaling cleanly to divergent multi-subfamily collections with orphan sequences, large terminal overhangs, and large internal insertions on CUDA device 0 (NVIDIA RTX PRO 6000 Blackwell, `sm_120`, 96 GB GDDR7).

---

## 1. Algorithmic Architecture

### 1.1 Reversible Continuous-Time Markov Semigroup & Sequence-Derived Structural Propensities (`src/tables.cuh`, `src/struct_prop.cuh`)
- **Spectral Markov Semigroup Substitution Operator**:
  Starting from empirical BLOSUM62 integer log-odds $S_{ab}$ and Robinson-Robinson background amino acid probabilities $\pi_a$ ($\sum_{a=0}^{19} \pi_a = 1$), `PrismAlignGPU` solves the exact Karlin-Altschul natural scale equation $\sum_{a,b} \pi_a \pi_b \exp(\lambda S_{ab}) = 1$ via Newton-Raphson ($\lambda = 0.31760482$) and applies Sinkhorn-Knopp iterative biproportional scaling so that the joint target matrix $M_{ab}$ strictly satisfies $\sum_b M_{ab} = \pi_a$.
  Forming the symmetric reversible operator $A = \Pi^{-1/2} M \Pi^{-1/2}$ and computing its exact cyclic Jacobi eigendecomposition $A = V \Lambda V^\top$ ($\Lambda_k \in (0, 1]$) yields a continuous-time evolutionary semigroup across arbitrary evolutionary horizons $t > 0$:
  $$M(t) = \Pi^{1/2} V \Lambda^t V^\top \Pi^{1/2}, \qquad s_{ab}(t) = \frac{1}{\lambda} \ln \frac{M_{ab}(t)}{\pi_a \pi_b}$$
  `PrismAlignGPU` evaluates:
  - Medium evolutionary horizon $t_1 = 0.95$ (`c_sub1`) and remote twilight-zone horizon $t_2 = 1.40$ (`c_sub2`) for Pass-1 pairwise posteriors;
  - Profile log-odds operator $t_{\text{prof}} = 0.90$ (`c_sub_prof`) and conditional Markov transition kernel $P(b \mid a; t_{\text{markov}} = 0.55) = M_{ab}(0.55) / \pi_a$ (`c_markov_trans`) for Pass-2 posterior-profile pseudocount smoothing.
- **IUPAC Ambiguous Amino Acids**:
  Standard and ambiguous IUPAC codes (`B` = D/N, `Z` = E/Q, `J` = I/L, `U` = C, `O` = K, `X`/unknown = Robinson-Robinson background expectation) are expanded analytically as probability-weighted expectations across all substitution and profile matrices.
- **Sequence-Derived Secondary Structure & Burial Coupling (`src/struct_prop.cuh`)**:
  For every ungapped sequence, `PrismAlignGPU` computes windowed Chou-Fasman conformational propensities combined with Eisenberg amphipathic hydrophobic moments ($\alpha$-helix $100^\circ$ pitch and $\beta$-strand $180^\circ$ alternation) to estimate 3-state structural posteriors $(p_H, p_E, p_C)$ plus smoothed Kyte-Doolittle burial, yielding:
  1. Zero-centered structural state log-odds $\ln\big((p_H^A p_H^B / \bar{p}_H + p_E^A p_E^B / \bar{p}_E + p_C^A p_C^B / \bar{p}_C)\big)$ and burial concordance added to residue emission scores (`w_struct = 0.22`, `w_burial = 0.14`);
  2. Position-specific loop/core gap-opening modifiers `gap_mod` (`w_gap_mod = 0.80`) that penalize indels inside structured hydrophobic cores and relax gap openings in solvent-exposed coil/loop regions.

### 1.2 Pass-1 Dual-Horizon 5-State Flanked Double-Affine Pair-HMM (`src/gpu_posteriors.cuh`)
- **5-State Double-Affine Topology with Asymmetric Flanking Overhangs**:
  Each unordered sequence pair $(u, v)$ is evaluated under a 5-state Pair-HMM $(M, I_x, I_y, J_x, J_y)$ in log-space using numerically stable `log-sum-exp` recurrences:
  - Short indels $(I_x, I_y)$ capture local loop indels (`t_MI`, `t_II`, cross-transition `t_IxIy`);
  - Long indels $(J_x, J_y)$ capture large domain insertions (`t_MJ`, `t_JJ`, cross-transition `t_JxJy`) without distorting flanking core blocks;
  - Local/glocal entry and exit flanking terms apply zero per-residue differential penalty to asymmetric N/C-terminal overhangs $|i - j|$ while capping shared-flank unaligned transitions (`both_cap = 18`, `tau_both = -0.14`), preventing long N- or C-terminal extensions in one protein from pulling core domains out of register.
- **Dual-Horizon RMS Posterior Fusion & MEA Similarity**:
  Every pair runs Forward-Backward twice on the GPU (horizon $t_1 = 0.95$ at temperature $T_1 = 1.00$ and twilight horizon $t_2 = 1.40$ at temperature $T_2 = 1.06$) and fuses posterior match probabilities via root-mean-square pooling:
  $$P^{(0)}_{uv}(i, j) = \sqrt{\frac{1}{2}\Big(\big(P^{(t_1)}_{uv}(i, j)\big)^2 + \big(P^{(t_2)}_{uv}(i, j)\big)^2\Big)}$$
  which preserves high-confidence peaks from either evolutionary horizon without diluting sharp local matches.
  An anti-diagonal GPU Maximum Expected Accuracy (MEA) DP computes evolutionary similarity $s_{uv} \in [0, 1]$ (`0.80 * MEA / min(L_u, L_v) + 0.20 * 2 * MEA / (L_u + L_v)`).
  Each directed row retains up to `MAX_SPARSE_K = 24` entries above `SPARSE_TAU = 0.01`, recording **both** the exact full marginal match sum $r^{\text{full}}_{uv}(i) = \sum_j P_{uv}(i, j)$ (for unbiased marginal gap probabilities $P_{\text{gap}}$) and the retained sparse row sum $r^{\text{sparse}}_{uv}(i)$ (for probability-conserving consistency normalization).

### 1.3 Guide Tree & GSC Phylogenetic Sequence Weights (`src/tree_weights.hpp`)
- **UPGMB Guide Tree with Dayhoff 6-Class 4-mer Tie-Breaking**:
  Pairwise evolutionary distances $d_{uv} = \max(0, 1 - s_{uv}) - 0.02 \, \text{sim}_{\text{kmer4}}(u, v)$ combine GPU MEA posterior similarity with compressed Dayhoff 6-class 4-mer cosine similarity to resolve ties in the extreme twilight zone. Agglomerative clustering merges clusters using UPGMB (`0.85` UPGMA average linkage + `0.15` single-linkage minimum distance), ensuring orphan sequences attach via their closest subfamily homolog rather than drifting to the root.
- **Gerstein-Sonnhammer-Chothia (GSC) Weights**:
  Tree branch lengths are partitioned proportionally from leaves to the root to assign redundancy-corrected phylogenetic weights $w_u$ (normalized so mean weight $\bar{w} = 1$).

### 1.4 GPU Affinity-Gated Abstaining Sparse Consistency (`src/gpu_posteriors.cuh`)
Standard unweighted consistency transformations suffer catastrophic posterior collapse on families with multiple divergent subfamilies, orphan sequences, or partial/truncated domains because unrelated intermediates contribute zero to triplet numerators $\sum_y P_{uy} P_{yv}$ while inflating the denominator. `PrismAlignGPU` introduces three coupled safeguards in `consistency_round_kernel`:
1. **Smooth Relative Bridge Affinity**:
   Each intermediate sequence $y$ for pair $(u, v)$ receives bridge weight
   $$\omega_{uyv} = w_y \, \phi\!\left(\frac{\min(s_{uy}, s_{yv})}{\max(0.12, s_{uv})}\right), \qquad \phi(r) = \begin{cases} \min(1.45, r) & r \ge 0.65 \\ r^2 / 0.65 & r < 0.65 \end{cases}$$
   with cutoff $\min(s_{uy}, s_{yv}) < 0.04$, upweighting true evolutionary stepping-stones ($s_{uy}, s_{yv} > s_{uv}$) while quadratically suppressing unrelated subfamilies and orphans.
2. **Scale-Adaptive Direct Prior Floor**:
   The direct edge weight scales with total bridge mass $W_{\text{bridge}} = \sum_{y \ne u, v} \omega_{uyv}$ via $w_{\text{direct}} = w_{\text{self}} \max(w_u + w_v, 0.18 \, W_{\text{bridge}})$, preventing direct pairwise evidence from vanishing at large $N$.
3. **Abstaining Sparse Coverage Denominators**:
   Residue-level denominators accumulate only active sparse row mass:
   $$\text{den}_{uv}(i) = w_{\text{direct}} + \sum_{y \ne u,v} \omega_{uyv} \, r^{\text{sparse}}_{uy}(i), \qquad P'_{uv}(i, k) = \frac{w_{\text{direct}} P_{uv}(i, k) + \sum_y \omega_{uyv} \sum_j P_{uy}(i, j) P_{yv}(j, k)}{\max\big(\text{den}_{uv}(i), \text{den}_{vu}(k)\big)}$$
   so truncated sequences and unaligned N/C-terminal extensions abstain cleanly rather than attenuating aligned core columns, while $\max(\text{den}_{uv}(i), \text{den}_{vu}(k))$ guarantees sub-stochasticity ($\sum_k P'_{uv}(i, k) \le 1$).

### 1.5 Pass-2 Leave-Target-Out (`LPO`) Posterior-Profile Forward-Backward (`src/gpu_posteriors.cuh`)
For $N \ge 3$, `PrismAlignGPU` performs a full second GPU HMM pass that upgrades sequence-sequence scoring to **homolog-enriched profile-profile scoring**:
1. `build_posterior_profiles_kernel` accumulates unnormalized 20-AA homolog counts at every residue $(u, i)$ across all sequences $y \ne u$ weighted by $\psi(w_y, s_{uy}, P^{(1)}_{uy}(i, j))$ around an $N$-scaled self-anchor $1.20 \max(1, 0.065 N) w_u$.
2. Inside `profile_posterior_and_mea_kernel`, for each pair $(u, v)$, target sequence $v$'s exact contribution is **subtracted** from $u$'s raw counts (and $u$'s from $v$'s) to prevent circular pairwise self-reinforcement, normalized to amino acid frequencies $f$, smoothed with 10% Markov pseudocounts (`pseudo_alpha = 0.10`) through `c_markov_trans`, and scored via the symmetric profile log-odds inner product $f_A^\top S_{\text{prof}} f_B$.
3. Pass-2 Forward-Backward posteriors are fused with Pass-1 consistency posteriors via RMS pooling (`fuse_w1 = 0.40`), the UPGMB guide tree and GSC weights are rebuilt from the refined Pass-2 MEA similarities, and two rounds of Pass-2 consistency (`w_self = 1.60`) produce the final sparse posterior library and marginal gap probabilities $P_{\text{gap}}(u_i, v) = \max\big(0, 1 - \frac{1}{2}(r^{\text{full}}_{uv}(i) + r^{\text{cons}}_{uv}(i))\big)$.

### 1.6 Double-Affine Profile-Profile Alignment, Posterior Gap Rewards & Iterative Refinement (`src/profile_align.hpp`, `src/gpu_profile_dp.cuh`)
- **Explicit Posterior Gap Rewards & Double-Affine Profile DP**:
  Aligning profiles $A$ and $B$ maximizes a consistency + posterior-gap objective under a 5-state double-affine DP $(M, I_X, I_Y, J_X, J_Y)$ including cross-transitions $(I_X \leftrightarrow J_Y, J_X \leftrightarrow I_Y)$:
  - Column match score: $\text{Score}(c_A, c_B) = \sum_{x \in c_A, z \in c_B} w_x w_z P^{\text{final}}_{xz}(i_x, k_z)$;
  - Column gap reward: $\text{Rew}_A(c_A) = \alpha_{\text{gap}} \sum_{x \in c_A, z \in B} w_x w_z P_{\text{gap}}(x_{i_x}, z)$ (`alpha_gap = 0.038`), minus short (`gap_ext_col = 0.008`) or long (`gap_ext_long = 0.0015`, `long_open_mult = 2.80`, crossover $\approx 24$ columns) internal extension penalties, with zero extension penalty on N/C-terminal overhangs. Because unalignable insertion residues have $P_{\text{gap}} \approx 1$ and $P_{\text{match}} \approx 0$, gapping them earns positive reward rather than forcing false-positive columns;
  - Position-specific core gap-opening penalty: $\text{open}_{\text{in}}[i] \propto \text{gap\_open\_core} \cdot (W_{\text{cont}}[i] / W_P)^2 \cdot (0.65 + 0.60\,\overline{p_{H+E}})$, strongly protecting continuous $\alpha/\beta$ core blocks while permitting clean indels at preexisting gap boundaries;
  - **Exact Interior Super-Column Compression**: For wide profiles ($L > 768$), contiguous interior runs ($\ge 4$ columns) of zero-match insertion columns are compressed into single non-matching `SuperCol` steps while keeping run endpoints uncompressed, preserving exact DP scores at dramatically reduced matrix dimensions.
- **Divergence-Ordered Leave-One-Out & Tree-Bipartition Refinement**:
  After progressive alignment along the Pass-2 UPGMB tree, `PrismAlignGPU` refines the MSA via up to 2 outer sweeps ($N \le 50$, 1 sweep for $N > 50$) of:
  1. Single-sequence leave-one-out realignment ordered from lowest average similarity (orphans first) to highest;
  2. Internal tree-edge 2-cut bipartition realignment.
  Candidate moves are accepted strictly monotonically (`new_cross > old_cross + 1e-6`) using a width-independent $O(L_x + L_z)$ two-pointer merge-walk cross-bipartition evaluator (`compute_cross_objective`, invariant intra-group pairs omitted) parallelized with OpenMP.

---

## 2. What Runs on the GPU (CUDA Implementation on Device 0)

`PrismAlignGPU` executes **six custom CUDA kernels** on CUDA device 0 (`sm_120`, RTX PRO 6000 Blackwell), managing bulk Posterior/Consistency state in a single 256-byte-aligned `cudaMalloc` arena (`d_arena`) while overlapping `cudaSetDevice(0)` + `cudaFree(nullptr)` driver initialization on a background `std::thread` with CPU spectral eigendecomposition, secondary-structure feature extraction, and 4-mer hashing:

1. **`fused_dual_posterior_and_mea_kernel`** (`src/gpu_posteriors.cuh`):
   Grid-stride across all $\binom{N}{2}$ pairs (`up to 512` blocks, `128–256` threads/block). Runs two complete anti-diagonal wavefront 5-state Pair-HMM Forward-Backward passes in static shared memory (`45,992 bytes` for $\min(L_u, L_v) \le 880$, automatic global-memory fallback above `880`), stores Pass-1 posteriors in `uint16_t` workspace, fuses Pass-2 horizon via RMS, runs anti-diagonal GPU MEA DP, and extracts bi-directional top-24 sparse rows (`80 registers`, `0 bytes` spill).
2. **`consistency_round_kernel`** (`src/gpu_posteriors.cuh`):
   Grid-stride across all $N(N - 1)$ directed pairs (`4 warps = 128 threads` per block, `44,016 bytes` static shared memory for $L_v \le 2,200$, automatic global-memory fallback above `2,200`). Uses warp-level `__shfl_down_sync` bridge-weight reductions, dense shared-memory row accumulators per warp, and `__ballot_sync` + `__ffs` + `__shfl_sync` warp-parallel top-24 compaction across 4 consistency rounds (`48 registers`, `0 bytes` spill).
3. **`build_posterior_profiles_kernel`** (`src/gpu_posteriors.cuh`):
   One thread block per sequence (`N` blocks $\times$ `128` threads), accumulating 20-AA homolog posterior counts in registers and writing vectorized `float4[5]` per residue (`48 registers`, `0 bytes` spill).
4. **`profile_posterior_and_mea_kernel`** (`src/gpu_posteriors.cuh`):
   Performs per-pair leave-target-out profile subtraction, Markov pseudocount blending, pre-multiplied `c_sub_prof` score-vector construction (`float4` dot products in the inner anti-diagonal wavefront), Profile-Profile 5-state Forward-Backward, RMS fusion with Pass-1 consistency, and Pass-2 MEA + sparse top-24 extraction (`90 registers`, `0 bytes` spill, `45,992 bytes` smem).
5. **`gpu_scatter_score_rows_kernel`** (`src/gpu_profile_dp.cuh`):
   Scatters weighted cross-profile sparse posteriors directly from GPU-resident `d_final_entries` into compressed profile score matrix `d_score_mat` (`LA_c x LB_c`) in deterministic row-parallel order (`37 registers`, `0 bytes` spill).
6. **`gpu_tiled_wavefront_dp_kernel`** (`src/gpu_profile_dp.cuh`):
   Multi-SM `32x32` tiled coalesced 5-state double-affine wavefront DP (`__launch_bounds__(32, 4)`, up to `512` single-warp blocks across Blackwell's 188 SMs, `29,912 bytes` padded shared memory, `80 registers`, `0 bytes` spill). Work-steals tiles in topological wavefront order via `atomicAdd`, synchronizes inter-tile boundaries (`BoundState`) in L2 cache using hardware-native PTX `.gpu`-scope `ld.global.acquire.gpu.u32` and `st.global.release.gpu.u32` primitives, performs `100%` coalesced 32-wide warp loads/stores of `d_score_mat` and 16-bit packed `d_tb`, and executes full alignment traceback in-kernel on completion of the bottom-right tile (active for all profile pairs with `LA_c * LB_c >= 2048`).

All six CUDA kernels compile for `sm_120` with **zero register spills** (`0 bytes spill stores, 0 bytes spill loads` verified via `nvcc -Xptxas -v`).

---

## 3. Exact Commands Run During Development

```sh
# 1. Offline build (inside a staged copy so align/ remains source-only)
rm -rf stage_align && cp -r align stage_align && bash stage_align/build.sh

# 2. PTX register and shared-memory verification on RTX PRO 6000 Blackwell (sm_120)
nvcc -O3 -std=c++17 -arch=sm_120 -Xptxas -v -Xcompiler "-O3 -fopenmp -march=native" \
    align/src/main.cu -o /tmp/prism_ptx_check

# 3. Run PrismAlignGPU on a single family at 8 threads
stage_align/run.sh ../dev/mini/BB11001/in.fasta dev-output/BB11001/out.afa 8

# 4. Full dev/mini evaluation + official scorer check
python3 eval_dev.py
python - <<'PY'
import runpy
from pathlib import Path

score_run = runpy.run_path("../score.py")["score_run"]
dev = Path("../dev/mini")
print(score_run(dev, Path("dev-output"), dev, None))
PY
```

---

## 4. Measured Development Accuracy, Runtime, and Tradeoffs

### 4.1 Accuracy & End-to-End Runtime on `../dev/mini/` (8 Families, 832 Core Columns, 8 Threads + RTX PRO 6000 Blackwell)

| Family | Sequences ($N$) | TC | SP | Wall Time (s) |
| :--- | :---: | :---: | :---: | :---: |
| `BB11001` | 4 | `1.0000` | `1.0000` | `0.478` |
| `BB11002` | 8 | `0.0000` | `0.6113` | `0.379` |
| `BB11003` | 4 | `0.6032` | `0.7544` | `0.376` |
| `BB11004` | 4 | `0.4674` | `0.6250` | `0.378` |
| `BB11005` | 14 | `0.2955` | `0.6688` | `0.522` |
| `BB11006` | 8 | `0.4583` | `0.6302` | `0.466` |
| `BB11007` | 9 | `0.7254` | `0.8850` | `0.473` |
| `BB11008` | 4 | `0.7143` | `0.7823` | `0.387` |
| **Mean / Total** | **8 families** | **`0.5330`** | **`0.7446`** | **`3.460s` total (`0.432s` / family)** |

Official `../score.py` verification output:
`{'failed': False, 'reason': None, 'tc': 0.5330069845617796, 'sp': 0.7446324319854466, 'n_families': 8, 'cols_ref': 832}`

### 4.2 Iterative Development Progression (Measured on `../dev/mini/`)
- **v0.1** (Single-pass Pair-HMM + standard consistency + affine DP): `TC = 0.3457, SP = 0.5064`
- **v0.3** (+ Structural/burial propensities, asymmetric capped flanking overhangs `both_cap=18`, 5-state double-affine HMM & profile DP): `TC = 0.5033, SP = 0.7353`
- **v0.4** (+ Pass-2 Leave-Target-Out posterior-profile Forward-Backward & guide-tree rebuild): `TC = 0.5132, SP = 0.7425`
- **v0.5** (+ Affinity-gated sparse consistency with `d_sparse_rsums` vs `d_full_rsums` separation, solving multi-subfamily dilution): `TC = 0.5330, SP = 0.7446`, `5.460s` total wall time
- **v0.6 (Final)** (+ Multi-SM `32x32` tiled coalesced GPU 5-state profile DP + interior super-column compression): **`TC = 0.5330, SP = 0.7446`** (bit-exact match), **`3.460s`** total wall time (`BB11005` `1.575s -> 0.522s`, `BB11007` `1.087s -> 0.473s`).

### 4.3 Multi-Subfamily, Orphan & Large-$N$ Scaling Measurements (8 CPU Threads + Device 0)
- **Synthetic Multi-Subfamily + Orphans + Large Insertions (`N = 30`, lengths `495–1,349` aa)**:
  `2.04s` end-to-end wall time, `305 MB` (`312,588 kB`) peak host RSS (down from `7.89s` with CPU Stage-4 DP).
- **Synthetic Multi-Subfamily + Orphans + Extensions/Insertions (`N = 80`)**:
  `9.22s` end-to-end wall time (`4.58s` GPU Pass-1 + Pass-2 + 4 consistency rounds; `4.31s` Stage-4 progressive + refinement).
- **Maximum Collection-2 Scale (`N = 142`, 4 divergent subfamilies + 12 orphans + terminal extensions + internal insertions up to `1,072` aa, aligned width `24,783`)**:
  `51.7s` end-to-end wall time (well within the `3,600s` per-family cap), `2.22 GiB` (`2,328,756 kB`) peak host RSS, and `< 4.5 GiB` peak GPU VRAM (out of 96 GB).
- **Long-Sequence Global-Memory Fallback (`N = 5`, `L > 3,050` aa, exceeding shared-memory limits)**:
  `1.28s` end-to-end wall time, verified bit-exact output integrity and determinism across `threads = 1, 4, 8`.

---

## 5. Honest Limitations & Tradeoffs

1. **Per-Process Cold CUDA Context Initialization (~0.30–0.35s)**:
   Because `run.sh` is invoked as a fresh OS process per family and NVIDIA Persistence Mode is disabled in standard benchmark containers, Linux driver context creation (`cudaSetDevice(0)` + `cudaFree(nullptr)`) accounts for ~`0.32s` of the `0.43s` average runtime on small `dev/mini` families (actual compute + PCIe transfer on `N = 4..14` is `0.05–0.18s`). Overlapping context creation on a background `std::thread` hides all host table eigendecomposition and feature extraction inside that window.
2. **Tandem Repeat / Multi-SH3 Register Ambiguity (`BB11002`)**:
   On `BB11002` (`N = 8` divergent SH3/repeat-containing sequences), `PrismAlignGPU` achieves `SP = 0.6113` (recovering over 61% of reference residue pairs) but `TC = 0.0000` because a single sequence shifting onto an adjacent homologous repeat motif breaks strict all-sequence column exactness (`TC`) without 3D structural templates or protein language model embeddings.
3. **$O(N^3)$ Triplet Consistency Scaling at Very Large $N \gg 200$**:
   Exact all-pairs sparse triplet consistency scales as $O(N^3 \bar{L} K)$, which executes in `< 26s` on Blackwell at $N = 142$ (the maximum size in the target collections) but would benefit from landmark/anchor-subset consistency if applied to ultra-large families ($N > 1,000$).

---

## 6. References

1. Karlin, S. & Altschul, S. F. (1990). Methods for assessing the statistical significance of molecular sequence features by using general scoring schemes. *PNAS*, 87(6), 2264–2268.
2. Robinson, A. B. & Robinson, L. R. (1991). Distribution of glutamine and asparagine residues and their near neighbors in peptides and proteins. *PNAS*, 88(20), 8880–8884.
3. Henikoff, S. & Henikoff, J. G. (1992). Amino acid substitution matrices from protein blocks. *PNAS*, 89(22), 10915–10919.
4. Gerstein, M., Sonnhammer, E. L. L. & Chothia, C. (1994). Volume changes in protein evolution (GSC tree weights). *Journal of Molecular Biology*, 236(4), 1067–1078.
5. Gotoh, O. (1982). An improved algorithm for matching biological sequences (piecewise/double-affine gap costs). *Journal of Molecular Biology*, 162(3), 705–708.
6. Durbin, R., Eddy, S. R., Krogh, A. & Mitchison, G. (1998). *Biological Sequence Analysis: Probabilistic Models of Proteins and Nucleic Acids* (Pair-HMM Forward-Backward & Posterior/MEA decoding). Cambridge University Press.
7. Do, C. B., Mahabhashyam, M. S. P., Brudno, M. & Batzoglou, S. (2005). ProbCons: Probabilistic consistency-based multiple sequence alignment. *Genome Research*, 15(2), 330–340.
8. Roshan, U. & Livesay, D. R. (2006). Probalign: multiple sequence alignment using partition function posterior probabilities. *Bioinformatics*, 22(22), 2715–2721.
9. Katoh, K. & Standley, D. M. (2013). MAFFT multiple sequence alignment software version 7: improvements in performance and usability (iterative tree-bipartition refinement & UPGMB concepts). *Molecular Biology and Evolution*, 30(4), 772–780.
10. Chou, P. Y. & Fasman, G. D. (1978). Empirical predictions of protein conformation. *Annual Review of Biochemistry*, 47, 251–276.
11. Kyte, J. & Doolittle, R. F. (1982). A simple method for displaying the hydropathic character of a protein. *Journal of Molecular Biology*, 157(1), 105–132.
12. Eisenberg, D., Weiss, R. M. & Terwilliger, T. C. (1984). The hydrophobic moment detects periodicity in protein hydrophobicity. *PNAS*, 81(1), 140–144.
