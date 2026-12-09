# Long-Context Inference in Cuckoo v2: CAT(0) v2 Index, MTP Acceleration, and Zero-Unpack Engines

**Author:** Igor M. Zhuk ([ORCID 0009-0003-1670-8388](https://orcid.org/0009-0003-1670-8388))  
**Document:** Technical Article 2 (long-context indexing, speculative decoding, and GPU runtimes)  
**Related Articles:** [Main Release Article](ARTICLE_EN.md) · [Compression & SGNE-49](COMPRESSION_EN.md) · [Binary Reader Spec](../docs/SPH_V35_V40_READER_SPEC.md) · **Русская версия:** [INFERENCE_AND_CAT0_RU.md](INFERENCE_AND_CAT0_RU.md)  
**Theoretical Foundation (DOT):** *Distinction-Observable Theory* ([Part I: 2612.00140v1](https://hexagonmath.org/abs/2612.00140v1) · [Part II: 2612.00141v1](https://hexagonmath.org/abs/2612.00141v1) · [DOI: 10.5281/zenodo.23481643](https://doi.org/10.5281/zenodo.23481643))  
**Patent Applications (FIPS, RU):** No. 2026137954, No. 2026137952, No. 2026138012, No. 2026138010, No. 2026138007.

---

## 1. Introduction and GPU Token Flow

Compressing weights and the KV-cache to 4 bits is not enough on its own to keep a 27B model fast on long documents. Even with a 4-bit cache, scanning 256K tokens linearly on every decode step saturates memory bandwidth, while speculative decoding (MTP) on a hybrid architecture collides with expensive state copies across 48 recurrent GatedDeltaNet layers. This article details the three runtime mechanisms that keep Cuckoo v2 fast up to 256K: the **CAT(0) v2** hyperbolic block index, zero-copy speculative verification (**M103 + `r_min`**), and standalone zero-unpack GPU engines.

Weight compression, 4-bit RoPE-Split KV quantization, and SGNE-49 weight rotations are covered in [COMPRESSION_EN.md](COMPRESSION_EN.md); overall benchmark comparisons are summarized in [ARTICLE_EN.md](ARTICLE_EN.md).

On each generation step, an input token (or a batch of 2..3 draft tokens from MTP) follows this execution route directly on the GPU without unpacking weights to FP16:

```text
Input token (or MTP draft batch)
  |
  +-> embed_tokens (4-bit, direct row lookup)
  |
  +-> 64 layers (16 cycles: 3 GDN layers + 1 Full Attention layer):
  |     [GDN Layer] RMSNorm(FP32) -> in-register FWHT64 -> zero-unpack matmul (u4/i8)
  |                 -> conv1d(FP32) -> state S recurrence (MTP verify: 0 B write, r_min)
  |                 -> zero-unpack wout -> SwiGLU MLP (layers 56..63 with SGNE-49)
  |
  |     [FullAttn]  RMSNorm(FP32) -> FWHT64 -> zero-unpack wq/wk/wv
  |                 -> RoPE (0..63) and NoPE (64..255)
  |                 -> TieredKV: sink (FP16) + recent (FP16) + far (4-bit RoPE-Split)
  |                 -> CAT(0) v2: select 64 blocks (4096 far tokens) via two poles
  |                 -> zero-unpack wo -> SwiGLU MLP (layers 56..63 with SGNE-49)
  |
  +-> final_ln (FP32) -> lm_head (4-bit) -> exact Leviathan-Chen MTP verification
  +-> single-pass commit of accepted m steps into state S and TieredKV
```

---

## 2. Two-Pole Hyperbolic Index CAT(0) v2

### 2.1. Hyperbolic Einstein Midpoint in the Beltrami-Klein Ball

At 256K context, linearly reading the entire far cache on every step slows decoding dramatically. Simple sparse indices such as Quest [Tang et al., 2024] summarize each block with a coordinate bounding box (min and max per channel), but real documents containing Markdown tables or Base64 blocks inflate those boxes until relevant blocks become indistinguishable from background noise.

In the primary Julia + Metal/MSL engine, the far 4-bit tier is indexed by **CAT(0) v2** (kernels `cat0_build_poles_ring`, `cat0_dots_parallel`, and `cat0_softmax_top16` in [`cuckoo_27b_metal_kernels.jl`](../engine/julia_metal/cuckoo_27b_metal_kernels.jl)). Far history is split into 64-token blocks (4096 blocks at 256K; buffer allocated up to 4608 blocks). To prevent two distinct facts inside the same block from averaging each other out, every 64-token block is divided into two 32-token half-blocks.

Within each 32-token half-block over the 192 semantic key coordinates (NoPE-192, $k_t \in \mathbb{R}^{192}$), the engine computes the **Einstein hyperbolic midpoint** [Ungar, 2008; Gülçehre et al., 2019]:

$$\bar{k} = \frac{1}{32}\sum_{t=0}^{31} k_t, \qquad u_t^2 = \min\!\left(0.96^2 \frac{\|k_t - \bar{k}\|_2^2}{\max_{0 \le s < 32} \|k_s - \bar{k}\|_2^2},\; 0.999\right),$$

$$\gamma_t = \frac{1}{\sqrt{1 - u_t^2}}, \qquad m_H = \frac{\sum_{t=0}^{31} \gamma_t k_t}{\sum_{t=0}^{31} \gamma_t}.$$

Here $\bar{k}$ is the Euclidean half-block mean, $u_t$ is the radial coordinate inside the Beltrami-Klein ball of radius 0.96, and $\gamma_t \in [1.0,\; 3.57]$ is the Lorentz factor. Routine background tokens stay near the center ($\gamma_t \approx 1$), while a rare informative fact shifts toward the boundary and automatically receives up to 3.57x weight without inflating coordinate boxes. Storing two poles $(m_H^{\text{left}}, m_H^{\text{right}})$ per block takes just 12 MiB per layer at 256K (total Metal memory growth from 0.5K to 256K across all 17 layers including 4-bit KV is 4.83 GiB, of which 4.53 GiB is the KV-cache itself).

### 2.2. Fair Round-Robin Block Selection and Prompt Tail Guard

During decoding, each of the 6 GQA query heads $q_g$ scores block $b$ by the maximum inner product against its two poles (scaled by $1/\sqrt{256} = 1/16$):

$$s(q_g, b) = \frac{1}{16}\max\!\Big(\langle q_{g,\text{NoPE}},\, m_H^{\text{left}}(b)\rangle,\; \langle q_{g,\text{NoPE}},\, m_H^{\text{right}}(b)\rangle\Big).$$

Selecting Top-64 blocks by summing across heads lets dominant heads starve the others. Instead, **Fair Round-Robin Top-64** runs 64 rounds where head $g = k \bmod 6$ picks its best unclaimed block and marks `taken[b] = 1`. Every decode step attends to 64 unique far blocks (4096 far tokens plus 64 sink tokens and the active recent window). In addition, chunked prefill switches to exact dense attention on the final tail of the prompt (`tail_guard`) so the user's question attends over the entire history without approximation.

### 2.3. Multi-Needle Verification (65K and 229K)

A multi-needle test on real AA-LCR prose (five dispersed numerical constants, one chronological overwrite, a distractor, and exact arithmetic) compares CAT(0) v2 against dense 4-bit KV, single-pole CAT(0) v1, Quest min-max, and Bonsai 2.5:

| Configuration (Apple M1 Max, 32 GB) | Prompt Length | Needles Found ↑ | Prefill, tok/s ↑ | Decode, tok/s ↑ | Metal Memory, GiB ↓ |
| :--- | ---: | :---: | ---: | ---: | ---: |
| **Cuckoo v2 + CAT(0) v2 (2 poles, RR Top-64)** | **65,393** | **5/5** | **94.5** | **26.3** | **16.85** |
| Cuckoo v2 (dense 4-bit KV, no index) | 65,393 | 5/5 | 51.2 | 16.5 | n/a |
| Cuckoo v2 + CAT(0) v1 (1 pole, Top-16) | 65,393 | 4/5 | n/a | n/a | n/a |
| Quest min-max ablation (RR Top-64) | 65,393 | 0/5 | n/a | n/a | n/a |
| Bonsai 2.5 (2-bit QAT, FP16 KV) | 65,393 | 5/5 | 52.8 | 4.1 | 13.70 *(17.4 GB swap)* |
| **Cuckoo v2 + CAT(0) v2 (2 poles, RR Top-64)** | **229,236** | **5/5** | **93.4** | **23.1** | **19.88** |

*Source: [`cat0_v2_multi_needle_65k_229k_report.json`](../benchmarks/cat0_v2_multi_needle_65k_229k_report.json), official sampling profile ($T = 1$, zero penalty). At 65K, CAT(0) v2 speeds up prefill by 1.85x and decode by 1.59x over dense 4-bit KV (wall time 12.1 min vs. 23.6 min for Bonsai 2.5); the `tail_guard_probe` check in [`audit_cuckoo2_julia_incompressible_256k.json`](../benchmarks/audit_cuckoo2_julia_incompressible_256k.json) measures a 9.53x chunk-prefill speedup at 256K (2749.0 ms vs. 26,201.3 ms).*

---

## 3. Speculative MTP Acceleration Without State Copying (M103 and `r_min`)

Single-stream local decoding is memory-bandwidth bound on weight reads per token. To emit 2..3 tokens per weight pass without altering the output distribution, Cuckoo v2 preserves the 8-bit single-layer multi-token prediction module MTP [Gloeckle et al., 2024] (`MTP_Qwen38_27B_v35_S255_FP16.sph`, 417.8 MiB; 8 `i8` matrices and 7 `FP32` norms). Draft tokens are verified using exact speculative rejection sampling [Leviathan et al., 2023; Chen et al., 2023], preserving the exact distribution for $T > 0$ and bit-identical output at $T = 0$.

Two optimizations remove the hybrid speculative bottlenecks on Qwen3.8-27B:

1. **KV-only MTP prefill M103 (all three engines).** Across all prompt positions except the last, MTP logits are unused and only its KV-cache needs populating. The engine skips query projection, attention, output projection, and the entire MTP MLP, reading only 61.9 MiB of weights instead of 417.7 MiB. This cuts MTP prefill memory traffic by **85.2%** with zero numerical error (0.0 ULP).
2. **Rank-1 verification and commit `r_min` (Julia and CUDA).** At each step $t$, recurrent state $S_h \in \mathbb{R}^{128 \times 128}$ in GatedDeltaNet layers [Yang et al., 2024] updates via a rank-1 delta rule:

$$S_t = d_t S_{t-1} + k_t \delta v_t^\top, \qquad \delta v_t = \beta_t \left(v_t - d_t S_{t-1}^\top k_t\right), \qquad o_t = S_t^\top q_t,$$

where $d_t$ is the decay scalar, $\beta_t$ is the write gate, $k_t, q_t, v_t \in \mathbb{R}^{128}$ are key, query, and value vectors, and $o_t$ is the head output.

Verifying $K_t = K + 1 \in \{2..4\}$ tokens (1 base plus $K \in \{1..3\}$ draft tokens) with naive rollback copies of $S$ (144 MiB across 48 layers) would require 576 to 864 MiB of state copying per step. Because the update is rank-1, $S$ never needs copying:
- During verification (`dn_verify_recurrence_k`), $S_0$ is opened **read-only** (0 bytes written), and only a compact rank-1 vector trace of roughly **192 KiB per layer** is saved instead of 12 MiB for four state copies (a **64x** write reduction).
- Once acceptance decides $m \in \{1..K_t\}$ accepted tokens, the commit kernel (`dn_commit_state`) applies exactly $m$ rank-1 updates to $S$ in a single pass and advances the convolution ring buffer `conv_hist` (30,720 FP32 values).

In the Python + MLX runtime, a two-step Metal verification kernel returns intermediate states directly. On live multi-needle runs, MTP draft acceptance reached **97.0%** at 65K and **91.9%** at 229K.

---

## 4. Standalone Engines and 256K Speed Profile

None of the three engines unpacks 4-bit weights to FP16 in memory: all three perform direct matmul on packed nibbles with in-register `lut16` decoding and FWHT64. Notably, the primary Julia engine **does not use MLX and does not depend on Python**: roughly 2,400 lines of Julia hold the entire orchestration stack (`.sph` loader, KV arena, `CAT(0)` scheduling, MTP loop, and single-command-buffer dispatch) and launch native Apple Metal via `Metal.jl` driving custom embedded MSL kernels ([`cuckoo_27b_metal_kernels.jl`](../engine/julia_metal/cuckoo_27b_metal_kernels.jl)), with standalone weight-free kernel unit tests in [`engine/julia_metal/test/runtests.jl`](../engine/julia_metal/test/runtests.jl).

| Engine & Launch | Platform | Dependencies | Key Features |
| :--- | :--- | :--- | :--- |
| **Julia + Metal (custom MSL)** *(primary for Mac)* · `run_cuckoo_v2.py --backend julia` | Apple Silicon M1..M4 (24..32 GB RAM) | Julia 1.10+, `Metal.jl`, `JSON.jl` ([`Project.toml`](../engine/julia_metal/Project.toml)) | Native Metal.jl + custom MSL kernels without Python/MLX; full 256K in 20.4 GiB, CAT(0) v2, required MTP (M103 + `r_min`), unit tests in `test/runtests.jl` |
| **Python + MLX** · `run_cuckoo_v2.py --backend mlx` | Apple Silicon M1..M4 (24..32 GB RAM) | Python 3.10+, `mlx >= 0.22`, `numpy`, `tokenizers` ([`requirements-mlx.txt`](../requirements-mlx.txt)) | Custom Metal kernels, 4-bit KV, and optional MTP (up to 19.8 tok/s in [`49_cuckoo_27b_metal_turbo_v5.py`](../engine/metal_mlx/49_cuckoo_27b_metal_turbo_v5.py)) |
| **Python + CUDA / Triton** · `run_cuckoo_v2.py --backend cuda` | NVIDIA SM80+ (24+ GB VRAM, Linux) | Python 3.10+, `torch >= 2.4`, `triton >= 3.0`, `numpy`, `tokenizers` ([`requirements-cuda.txt`](../requirements-cuda.txt)) | Triton `W4A16` Tensor Cores, 4-bit KV, optional MTP (M103 + `r_min`), `CUDAGraph` ($B = 1$), and batching $B = 12..64$ |

Full speed and memory profile of the primary Julia + Metal/MSL engine from 0.5K to 256K (direct comparison with Bonsai 2.5 and the plot are in [ARTICLE_EN.md](ARTICLE_EN.md)):

| Context | Prefill, tok/s ↑ | Base Decode ($M = 1$), tok/s ↑ | MTP Decode Median ($K = 2$), tok/s ↑ | MTP Decode Math ($K = 2$), tok/s ↑ | Metal Memory, GiB ↓ |
| :---: | ---: | ---: | ---: | ---: | ---: |
| 0.5K | 107.6 | 15.0 | 25.2 | 27.6 | 15.58 |
| 4K | 95.7 | 14.3 | 24.8 | 27.2 | 15.65 |
| 16K | 93.9 | 13.8 | 22.7 | 24.9 | 15.88 |
| 32K | 93.8 | 13.7 | 23.4 | 25.7 | 16.18 |
| 64K | 93.9 | 13.6 | 22.5 | 24.7 | 16.78 |
| 128K | 93.6 | 12.9 | 22.4 | 24.6 | 17.99 |
| 192K | 93.3 | 12.6 | 21.0 | 23.1 | 19.20 |
| 256K | 93.1 | 12.5 | 15.7 | 17.2 | 20.41 |

*Setup: Apple M1 Max (32 GB), $B = 1$, 3-run average on an incompressible non-repeating token stream; report [`audit_cuckoo2_julia_incompressible_256k.json`](../benchmarks/audit_cuckoo2_julia_incompressible_256k.json). Net swap growth stays non-positive across 0.5K..256K; prose MTP decode averages 19.8 tok/s at 4K, 17.9 tok/s at 128K, and 12.5 tok/s at 256K.*

---

## 5. Notation Index, Verification, and References

Distinct quantities across the codebase and both technical articles:
- **$H_{64}$ vs. $H_{12}$ vs. $H_{20}$:** $H_{64}$ operates on v3.5 weights and the RoPE key slice; non-dyadic Paley II $H_{12}$ operates on 4-bit KV (NoPE-192); $H_{20}$ (width 5120) belongs exclusively to the v4.0 codec.
- **4-bit vs. 4.25 bits/weight:** 4 bits store the `lut16` code, and 0.25 bits/element cover the FP16 scale per 64-element group.
- **4.53 GiB vs. 4.83 GiB (at 256K):** 4.53 GiB is the 4-bit KV-cache alone; 4.83 GiB is the total Metal memory growth from 0.5K to 256K including CAT(0) v2 pole tables across 17 layers (16 + MTP).

### Verification and License

- Repository integrity, markdown links, and 773-task certificate verification: `python3 verification/verify_repo_integrity.py` and `python3 run_cuckoo_v2.py --self-gate`.
- License: **Cuckoo Non-Commercial Research License v1.0** ([`LICENSE`](../LICENSE)). **No patent license is granted for commercial use.**

### References

1. A. A. Ungar (2008). *Analytic Hyperbolic Geometry and Albert Einstein's Special Theory of Relativity*. World Scientific.
2. C. Gülçehre et al. (2019). *Hyperbolic Attention Networks*. ICLR 2019. [arXiv:1805.09786](https://arxiv.org/abs/1805.09786).
3. Y. Leviathan, M. Kalman, Y. Matias (2023). *Fast Inference from Transformers via Speculative Decoding*. ICML 2023. [arXiv:2211.17192](https://arxiv.org/abs/2211.17192).
4. C. Chen et al. (2023). *Accelerating Large Language Model Decoding with Speculative Sampling*. [arXiv:2302.01318](https://arxiv.org/abs/2302.01318).
5. F. Gloeckle et al. (2024). *Better & Faster Large Language Models via Multi-token Prediction*. ICML 2024. [arXiv:2404.19737](https://arxiv.org/abs/2404.19737).
6. J. Tang et al. (2024). *Quest: Query-Aware Sparsity for Efficient Long-Context LLM Inference*. ICML 2024. [arXiv:2406.10774](https://arxiv.org/abs/2406.10774).
7. S. Yang et al. (2024). *Gated Delta Networks: Improving Mamba2 with Delta Rule*. ICLR 2025. [arXiv:2412.06464](https://arxiv.org/abs/2412.06464).
