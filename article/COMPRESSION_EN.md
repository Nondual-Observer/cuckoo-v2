# Spherical Weight Compression, KV-Cache Quantization, and SGNE-49 in Cuckoo v2

**Author:** Igor M. Zhuk ([ORCID 0009-0003-1670-8388](https://orcid.org/0009-0003-1670-8388))  
**Document:** Technical Article 1 (compression math and `.sph` container structure)  
**Related Articles:** [Main Release Article](ARTICLE_EN.md) · [Inference, CAT(0) v2 & MTP](INFERENCE_AND_CAT0_EN.md) · [Binary Reader Spec](../docs/SPH_V35_V40_READER_SPEC.md) · **Русская версия:** [COMPRESSION_RU.md](COMPRESSION_RU.md)  
**Theoretical Foundation (DOT):** *Distinction-Observable Theory* ([Part I: 2612.00140v1](https://hexagonmath.org/abs/2612.00140v1) · [Part II: 2612.00141v1](https://hexagonmath.org/abs/2612.00141v1) · [DOI: 10.5281/zenodo.23481643](https://doi.org/10.5281/zenodo.23481643))  
**Patent Applications (FIPS, RU):** No. 2026137954, No. 2026137952, No. 2026138012, No. 2026138010, No. 2026138007.

---

## 1. Introduction and Base Network Architecture

Standard 4-bit quantization of a 27B reasoning model hits three simultaneous bottlenecks: rare coordinate outliers distort linear projections, rounding noise inflates `<think>` self-verification loops, and an uncompressed 16-bit context cache exhausts RAM on long documents. This article explains how Cuckoo v2 resolves all three bottlenecks at the weight and cache representation level without fine-tuning or external calibration corpora. GPU runtime execution, the CAT(0) v2 hyperbolic index, and MTP acceleration are covered in [INFERENCE_AND_CAT0_EN.md](INFERENCE_AND_CAT0_EN.md), while benchmark outcomes against Bonsai 2.5 are summarized in [ARTICLE_EN.md](ARTICLE_EN.md).

Cuckoo v2 targets the text core of the hybrid Qwen3.8-27B model (the vision encoder is excluded during packing to minimize memory usage). The network has 64 layers following a periodic **3 + 1** pattern: every three linear-recurrent GatedDeltaNet layers (GDN [Yang et al., 2024]) are followed by one Full Attention layer (indices 3, 7, 11, ..., 63).

| Network Parameter | Value | Role in Compression and Memory |
| :--- | :---: | :--- |
| Layers (`n_layers`) | 64 (48 GDN + 16 FullAttn) | KV-cache grows only in 16 attention layers |
| Residual width (`d_model`) | 5120 ($20 \times 256$) | Non-dyadic width divisible by 64 and 256 |
| MLP width (`d_ffn`) | 17,408 ($272 \times 64$) | SwiGLU block (`wg`, `wu`, `wd`) |
| Vocabulary (`vocab_size`) | 248,320 | Separate `embed_tokens` and `lm_head` |
| Full Attention | 24 Q / 4 KV (GQA = 6, $d_h = 256$) | Grouped-query attention [Ainslie et al., 2023]; 64 RoPE + 192 semantic NoPE dims |
| GDN Recurrence | 16 K / 48 V (GQA = 3, $d_h = 128$) | Width-4 convolution, fixed-size FP32 state |
| Passport context | 262,144 tokens | Supported end-to-end in 4-bit KV-cache |

*Source: base model configuration and `Qwen38_27B_v35_148G_SGNE49.sph` binary header.*

This hybrid structure imposes two strict engineering constraints:
1. **Recurrent gates must remain unquantized.** Across the 48 GDN layers, recurrent state $S$ takes a constant 3 MiB per layer (144 MiB total regardless of context length). However, quantization noise in decay gates and short convolutions compounds multiplicatively with sequence length, so all norms and GDN recurrence parameters remain in FP32.
2. **FP16 KV-cache is still too heavy.** Even with only 16 full-attention layers, an FP16 KV-cache at 256K requires 16 GiB (17 GiB with the MTP layer), leaving too little room for weights on a 32 GB machine. Spherical 4-bit KV compression reduces this cache by 3.67x.

---

## 2. Data-Free Spherical 4-Bit Weight Compression

### 2.1. Orthogonal Operators and Outlier Equalization

Direct blockwise 4-bit quantization degrades on rare coordinate outliers: one large entry inflates the block scale and collapses small weights to zero. Rotating both the weight matrix and the input activation vector by an orthogonal operator spreads energy uniformly over the sphere $\mathbb{S}^{n-1}$ without changing the matrix product [Tseng et al., 2024; Ashkboos et al., 2024]:

$$(X Q^\top)(Q W^\top) = X W^\top, \qquad Q^\top Q = I,$$

where $X$ is the input activation matrix, $W$ is the weight matrix, and $Q$ is an orthogonal operator.

The codebase strictly separates three orthogonal operators by role:
- **Cuckoo v2 release weights (SPH v3.5):** all quantized weight matrices and activations use only the dyadic Fast Walsh-Hadamard Transform (FWHT64, $H_{64}$) in blocks of 64. On GPU it runs in registers in 6 butterfly stages with no extra global memory traffic.
- **Cuckoo v2 4-bit KV-cache:** the 192 semantic key coordinates (NoPE-192) use the non-dyadic Paley Type-II matrix $H_{12}$ over $\mathbb{F}_5$ [Paley, 1933] (formula and ablation in Section 4.1).
- **Standalone SPH v4.0 codec:** the [`codec/`](../codec/06_sph_v4_packer_transform.py) module additionally provides a global offline width-5120 rotation using Paley Type-II $H_{20}$ over $\mathbb{F}_9$ ($5120 = 20 \times 256$ without zero padding). This global rotation is not used in the released v3.5 weights file.

Layerwise profiling across six reference layers of Qwen3.8-27B confirms that blockwise FWHT64 cuts peak coherence by 2.63x, tightens scale dispersion by 2.50x, and yields the lowest 4-bit RMSE among the tested options:

| Input Rotation ($d = 5120$) | Peak Coherence $\mu$ ↓ | Kurtosis ↓ | Scale Ratio ↓ | 4-Bit RMSE ↓ |
| :--- | ---: | ---: | ---: | ---: |
| Unrotated (`NO_ROT`) | 23.77 | 3.96 | 9.24 | 0.08623 |
| Blockwise FWHT64 (v3.5 weights) | 9.05 | 3.23 | 3.70 | **0.08301** |
| Global Paley II $H_{20}$ (v4.0 branch) | 8.44 | 3.24 | 3.42 | 0.08355 |

*Setup: mean across 18 input matrices (`gate_proj`, `up_proj`, `qkv`/`q_proj`) in layers 0, 3, 16, 31, 52, 63; report [`results_02_qwen38_27b_layerwise_ablation.json`](../benchmarks/results_02_qwen38_27b_layerwise_ablation.json), library [`codec/01_hadamard_np2_lib.py`](../codec/01_hadamard_np2_lib.py).*

### 2.2. Lloyd-Max Grid and Data-Free Packing

After the $H_{64}$ rotation, coordinates within each 64-element group approach an isotropic distribution on the sphere $\mathbb{S}^{63}$. Each row is partitioned into groups of 64 elements storing one FP16 scale and 64 4-bit codes (two columns per byte), yielding an effective density of $4 + 16/64 = 4.25$ bits per weight.

Codes decode via an odd-symmetric 16-level Lloyd-Max codebook `lut16` on $\mathbb{S}^{63}$ (zero is intentionally excluded for angular resolution near the equator, satisfying `lut16[k] + lut16[15 - k] = 0`):

```text
idx  0..7 : [-1.00000, -0.76462, -0.60124, -0.46844, -0.35224, -0.24589, -0.14543, -0.04814]
idx  8..15: [+0.04814, +0.14543, +0.24589, +0.35224, +0.46844, +0.60124, +0.76462, +1.00000]
```

Container assembly runs in four steps with zero external text corpora (no WikiText, C4, or benchmark items; header flag `data_free = true`):
1. **Sensitivity allocation:** matrices with the largest logit impact (all 32 full-attention key/value projections, sensitive query/output projections, and upper MLP down-projections `wd` in layers 48..63) are assigned to 8 bits, while all norms and GDN gates stay in FP32.
2. **Orthogonal quantization:** rows of quantized matrices are rotated with FWHT64 and projected onto the 4-bit (`S63_FP16`) or 8-bit (`S255_FP16`) grid.
3. **Self-generated alignment:** fine quantization error balancing and attention-scale alignment (residual scale error below $2.4 \times 10^{-7}$) use only 64 short 384-token sequences generated by the base model itself.
4. **Weight correction and packing:** SGNE-49 geodesic rotations (Section 3) are applied to the 8-bit upper `wd` matrices, and all 851 tensors are written to a 64-byte-aligned container with SHA-256 verification.

### 2.3. Mixed Precision and `.sph` Container Layout

Uniform 4-bit compression degrades attention projections and upper MLP layers where reasoning closure is decided. Promoting 87 sensitive matrices to 8 bits adds 2.89 GiB to the file while holding logit fidelity at KLD = 0.00647 and Top-1 = 97.22% against 16-bit on the 12-document StillDeadcode slice (43,897 positions; [`v35_s1_kld12_dense.json`](../benchmarks/v35_s1_kld12_dense.json)).

| Storage Format | Tensors | Size, Bytes | Size, GiB | Share, % | Model Role |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `sph3_u4_fp16` (4-bit) | 315 | 12,675,809,280 | 11.805 | 79.80 | Embeddings, `lm_head`, core MLP (layers 0..47) and GDN projections |
| `sph3_i8_fp16` (8-bit) | 87 | 3,103,457,280 | 2.890 | 19.54 | All 32 `wk`/`wv`; key `wq`/`wo`/`wout`/`wz`; all 16 `wd` (layers 48..63) |
| `raw_fp32` (FP32) | 449 | 104,953,856 | 0.098 | 0.66 | 129 RMSNorm weights, 32 `qn`/`kn` norms, 288 GDN recurrence tensors |
| Prefix + JSON header | 0 | 134,080 | 0.0001 | < 0.01 | `SPH3V30` magic, `lut16`, `toc`, integrity hashes |
| **Container Total** | **851** | **15,884,354,496** | **14.793** | **100.00** | `SHA-256: cdb73b472a0a1426724af86cd3a4818d2842371facc73be33390f43cc349868d` |

*Source: binary header of `Qwen38_27B_v35_148G_SGNE49.sph` and [`SPH_V35_V40_READER_SPEC.md`](../docs/SPH_V35_V40_READER_SPEC.md).*

---

## 3. Localized Geodesic Weight Correction (SGNE-49)

During long `<think>...</think>` chains, reasoning models often continue re-checking an already-found answer or fall into repetition loops, and 4-bit quantization noise amplifies this behavior. To trim redundant verification without fine-tuning or disturbing the rest of the network, Cuckoo v2 applies a minimal localized edit called **SGNE-49**.

The edit leaves the first 56 layers (0..55), all 48 GDN layers, all attention matrices, embeddings, and `lm_head` completely untouched. Exactly **49 columns** of MLP down-projection matrices `wd` are adjusted across seven upper layers (layers 56..60 and 62..63). Each selected column $w_j \in \mathbb{R}^{5120}$ is rotated along a geodesic on the sphere with exact Euclidean norm preservation ($\|w'_j\|_2 = \|w_j\|_2$) toward a unit reasoning-closure direction $u_{\text{seam}}$ ($\|u_{\text{seam}}\|_2 = 1$):

$$w'_j = \|w_j\|_2 \cdot \frac{w_j + \beta_j \|w_j\|_2 \, u_{\text{seam}}}{\left\|w_j + \beta_j \|w_j\|_2 \, u_{\text{seam}}\right\|_2},$$

where $\beta_j$ sets the small per-column rotation step. Exact norm preservation keeps residual-stream variance intact, and storing upper `wd` matrices in 8 bits preserves the small rotation angle through quantization.

Post-packing verification of the same patch in 8-bit matrices confirms high geometric fidelity: minimum cosine similarity is 0.999981, maximum angular error is 0.35°, and maximum norm deviation is $2.06 \times 10^{-4}$ ([`28_stage3_sph_v34_sgne49_gate.json`](../benchmarks/28_stage3_sph_v34_sgne49_gate.json)). Practical benchmark impact across 600 paired and 773 full tasks (roughly 23% shorter responses and 0.26% real loop rate) is presented in [ARTICLE_EN.md](ARTICLE_EN.md).

---

## 4. 4-Bit Spherical KV-Cache

### 4.1. RoPE-Split Key Rotation

In the 16 full-attention layers, each 256-dimensional key vector is heterogeneous: the first 64 coordinates carry rotary positional phase RoPE [Su et al., 2021], while the remaining 192 coordinates (NoPE-192) carry semantic content. Mixing both subspaces with a single 256-dimensional rotation leaks high-frequency positional phase into semantic channels.

Cuckoo v2 rotates both key subspaces separately without cross-leakage, while rotating the value vector $v \in \mathbb{R}^{256}$ with a full 256-dimensional operator:

$$Q_K = H_{64} \oplus R_{192}, \qquad R_{192} = D_s \left(\frac{H_{12} \otimes H_{16}}{\sqrt{192}}\right) D_s, \qquad R_{256} = D_{s_V} \left(\frac{H_{256}}{16}\right) D_{s_V},$$

where $H_{64}$ and $H_{256}$ are Walsh-Hadamard matrices, $H_{12}$ is the non-dyadic symmetric Paley Type-II matrix over $\mathbb{F}_5$ ($H_{12}^2 = 12 I_{12}$ [Paley, 1933]), $\otimes$ denotes the Kronecker product, and $D_s, D_{s_V}$ are diagonal matrices of fixed Rademacher signs in $\{-1, +1\}$.

An ablation across five KV rotation schemes confirms that splitting the key and applying the full value rotation cuts mean logit KLD by **41.6%** relative to blockwise $H_{64}$:

| 4-Bit KV Rotation Scheme | Key $K$ | Value $V$ | Mean KLD ↓ | Max KLD ↓ | Top-1 ↑ |
| :--- | :---: | :---: | ---: | ---: | :---: |
| Baseline blockwise | $H_{64}$ | $H_{64}$ | 0.000161 | 0.000685 | 13/13 |
| Split key only | $H_{64} \oplus R_{192}$ | $H_{64}$ | 0.000127 | 0.000549 | 13/13 |
| Full value rotation | $H_{64}$ | $R_{256}$ | 0.000101 | 0.000602 | 13/13 |
| Blind 256D rotation | $R_{256}$ | $R_{256}$ | 0.000096 | 0.000322 | 13/13 |
| **Final (RoPE-Split)** | **$H_{64} \oplus R_{192}$** | **$R_{256}$** | **0.000094** | **0.000488** | **13/13** |

*Source: [`results_08_rope_split_h192_kv_27b.json`](../benchmarks/results_08_rope_split_h192_kv_27b.json) (2027-token prompt). On the full 12-document StillDeadcode slice (43,897 positions, [`v35_s1_kld12_k4v4_rope192_s63.json`](../benchmarks/v35_s1_kld12_k4v4_rope192_s63.json)), enabling 4-bit KV shifts total KLD by only +0.00018 (0.00647 to 0.00665, Top-1 = 97.18%).*

### 4.2. Three-Tier Context Storage (TieredKV)

Not all context positions are equally tolerant of quantization: initial prompt tokens act as attention sinks [Xiao et al., 2023], while the latest few hundred tokens participate directly in active reasoning. Each full-attention layer (and the MTP layer) splits context memory into three tiers:

1. **Sink tier (`sink`, FP16):** the first 64 prompt tokens in Julia (16 by default in MLX/CUDA) stay uncompressed.
2. **Recent ring (`recent`, FP16):** fresh history stays in an FP16 ring buffer (active window 256..319 tokens in Julia, 256 in MLX/CUDA).
3. **Far spherical tier (`far`, 4-bit):** all remaining history up to 262,144 tokens is compressed onto the `S63_FP16` grid (4.25 bits per value).

Raw far-tier compression is $16 / 4.25 = 3.76\text{x}$, and total three-tier compression including the FP16 tiers is **3.67x** (at 256K, the KV-cache itself takes **4.53 GiB** instead of 16.0 GiB in FP16). Hyperbolic block indexing over this far tier is covered in [INFERENCE_AND_CAT0_EN.md](INFERENCE_AND_CAT0_EN.md).

---

## 5. Comparison with Quantization Methods

| Method & Source | Core Idea | Practical Limitation | Difference in Cuckoo v2 |
| :--- | :--- | :--- | :--- |
| **QuIP#** [Tseng et al., 2024] | Random Hadamard + $E_8$ lattice codebook | Requires Hessian calibration on an external corpus and fine-tuning | Data-free setup (64 self-generated texts), 87 matrices in 8-bit, built-in 4-bit KV |
| **QuaRot** [Ashkboos et al., 2024] | Dyadic Hadamard rotation for weights, activations, and KV | Uniform 4-bit loses accuracy on sensitive layers | Separates FWHT64 in weights and Paley II $H_{12}$ in NoPE-192 KV + FP32 GDN gates |
| **SpinQuant** [Liu et al., 2024b] | Learned orthogonal rotations on the Stiefel manifold | Requires rotation optimization over external data | Fixed orthogonal operators with zero learned rotation matrices |
| **KIVI** [Liu et al., 2024a] | Asymmetric 2-bit KV per-channel keys and per-token values | No orthogonal equalization; linear scan over history | RoPE-Split $H_{64} \oplus R_{192}$ + symmetric 4-bit grid + CAT(0) v2 index |
| **PolarQuant / QJL** [Han et al., 2025; Zandieh et al., 2024] | Polar transform or 1-bit JL projection for KV | Still scans the entire cache without block indexing | 4-bit RoPE-Split KV (+0.00018 KLD shift) paired with CAT(0) v2 block selection |

### Verification and References

- Mathematical invariants (orthogonality of $H_{12}$ and $H_{20}$, `lut16` symmetry, 773-task certificate) verify offline on CPU in under 2 seconds via `python3 verification/verify_paley2_hadamard_and_gates_cpu.py`.
- License: **Cuckoo Non-Commercial Research License v1.0** ([`LICENSE`](../LICENSE)). **No patent license is granted for commercial use.**

1. R. E. A. C. Paley (1933). *On orthogonal matrices*. Journal of Mathematics and Physics, 12, 311-320. [DOI: 10.1002/sapm1933121311](https://doi.org/10.1002/sapm1933121311).
2. J. Su et al. (2021). *RoFormer: Enhanced Transformer with Rotary Position Embedding*. [arXiv:2104.09864](https://arxiv.org/abs/2104.09864).
3. J. Ainslie et al. (2023). *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints*. EMNLP 2023. [arXiv:2305.13245](https://arxiv.org/abs/2305.13245).
4. G. Xiao et al. (2023). *Efficient Streaming Language Models with Attention Sinks*. ICLR 2024. [arXiv:2309.17453](https://arxiv.org/abs/2309.17453).
5. Z. Liu et al. (2024a). *KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache*. ICML 2024. [arXiv:2402.02750](https://arxiv.org/abs/2402.02750).
6. A. Tseng et al. (2024). *QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks*. ICML 2024. [arXiv:2402.04396](https://arxiv.org/abs/2402.04396).
7. S. Ashkboos et al. (2024). *QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs*. NeurIPS 2024. [arXiv:2404.00456](https://arxiv.org/abs/2404.00456).
8. Z. Liu et al. (2024b). *SpinQuant: LLM Quantization with Learned Rotations*. ICLR 2025. [arXiv:2405.16406](https://arxiv.org/abs/2405.16406).
9. A. Zandieh, M. Daliri, I. Han (2024). *QJL: 1-Bit Quantized JL Transform for KV Cache Quantization with Zero Overhead*. [arXiv:2406.03482](https://arxiv.org/abs/2406.03482).
10. S. Yang et al. (2024). *Gated Delta Networks: Improving Mamba2 with Delta Rule*. ICLR 2025. [arXiv:2412.06464](https://arxiv.org/abs/2412.06464).
11. I. Han, P. Kacham, A. Karbasi, V. Mirrokni, A. Zandieh (2025). *PolarQuant: Quantizing KV Caches with Polar Transformation*. [arXiv:2502.02617](https://arxiv.org/abs/2502.02617).
