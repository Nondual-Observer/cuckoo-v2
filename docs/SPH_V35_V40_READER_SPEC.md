# `SPH v3.5 / v4.0` (`S63_FP16` / `S255_FP16`) Binary Container Reader Specification

**Container Format:** `SPH_V3` / `SPH_V35` (8-byte magic `SPH3V30\0`, header version `3`)  
**Target Release:** `Cuckoo v2` (`Qwen3.8-27B`, 64-layer hybrid GatedDeltaNet + FullAttn, 262,144 context)  
**Main Weights:** `Qwen38_27B_v35_148G_SGNE49.sph` (`15,884,354,496` bytes = `14.793 GiB`, `SHA-256: cdb73b472a0a1426724af86cd3a4818d2842371facc73be33390f43cc349868d`)  
**MTP Accelerator:** `MTP_Qwen38_27B_v35_S255_FP16.sph` (`438,052,288` bytes = `417.76 MiB`, `SHA-256: 17756f24672f9ae191a99c55271c9aff676c16a30d1edb97c2a5c3e5028cd7cc`)

> **License Notice:** Cuckoo Non-Commercial Research License v1.0 ([`LICENSE`](../LICENSE)). **No patent license is granted for commercial use.**

---

## 1. Binary File Framing

Every `.sph` container begins with a 16-byte binary prefix followed by a UTF-8 JSON header padded to a 64-byte boundary (`(16 + hdr_len) % 64 == 0`):

| Offset | Size | Type | Description |
| :--- | :---: | :--- | :--- |
| `0` | `8 B` | `bytes` | Exact ASCII magic `b"SPH3V30\x00"` |
| `8` | `4 B` | `uint32 LE` | Header version (`3`) |
| `12` | `4 B` | `uint32 LE` | JSON header length `hdr_len` in bytes (`(16 + hdr_len) % 64 == 0`) |
| `16` | `hdr_len` | `UTF-8 JSON` | Metadata dictionary (`format`, `quant_mode`, `lut16`, `scale_dtype`, `scale_group`, `toc`) |
| `16 + hdr_len` | payload | raw bytes | Concatenated 64-byte-aligned tensor buffers referenced by relative offsets in `toc` |

## 2. Mixed-Precision Tensor Storage (`u4` + `i8` + `raw_fp32`)

1. **4-Bit Spherical `S63_FP16` (`sph3_u4_fp16`, 315/851 TOC entries, `11.805 GiB`):**
   - Packed 4-bit nibbles (`2` columns per byte, low nibble = even column, high nibble = odd column) + `float16` scale per 64-element group (`scale_group = 64`), covering `embed_tokens`, `lm_head`, and `313` layer projection matrices.
   - Exact odd-symmetric 16-level Lloyd-Max codebook on $\mathbb{S}^{63}$ (`lut16[k] + lut16[15 - k] == 0`):
     ```text
     idx  0..7 : [-1.00000, -0.76462, -0.60124, -0.46844, -0.35224, -0.24589, -0.14543, -0.04814]
     idx  8..15: [+0.04814, +0.14543, +0.24589, +0.35224, +0.46844, +0.60124, +0.76462, +1.00000]
     ```
2. **Kurtosis-Guided 8-Bit Promotion (`sph3_i8_fp16`, 87/851 TOC entries, `2.890 GiB` + 8/15 matrices in `MTP` sidecar):**
   - Signed 8-bit quantized entries (`int8`) with `float16` per-group scales (`scale_group = 64`), covering all `16 wk` and `16 wv` FullAttn projections, `8 wo`, `6 wq`, `19` early/late `wout`, `6 wz`, and `16` upper-layer `L48..L63` `wd` projections.
3. **Lossless `FP32` Recurrent Valves & Normalizations (`raw_fp32`, 449/851 TOC entries, `0.098 GiB`):**
   - All `RMSNorm` gains (`in_ln`, `po_ln`, `qn`, `kn`, `final_ln`) and all 48 `GatedDeltaNet` recurrent dynamics parameters (`wa`, `wb`, `conv_w`, `A_log`, `dt_bias`, `la_n`) are stored in uncompressed `FP32` to prevent state drift up to `262,144` tokens.

## 3. Non-Dyadic Paley Type-II Orthogonal Basis & `RoPE-Split` 4-Bit KV

- **Non-Dyadic Widths (`192, 2560, 5120, 6144, 9216, 12288, 28672`):** Covered with zero padding by symmetric, traceless, self-inverse Paley Type-II cores $H_{20}^{\mathrm{DOT}}$ (over $\mathbb{F}_9$) and $H_{12}$ (over $\mathbb{F}_5$), paired with block-$H_{64}$ / $H_{256}$.
- **4-Bit Spherical `RoPE-Split TieredKV` (`H_64 (+) Paley-II H_192`):** Protects the 64-dim rotary subspace (`RoPE-64`) and 192-dim semantic subspace (`NoPE-192`) with zero cross-subspace leakage, compressing far-tier KV to `4.25 bits/value` (`3.67x` smaller than FP16 KV: `0.544 GiB` at `32K`, `4.29-4.53 GiB` at `256K`).
- **`CAT(0) v2` Hyperbolic 2-Pole Sparse Indexing:** Stores two 32-token Poincare-ball Einstein midpoints $(m_H^{\mathrm{left}}, m_H^{\mathrm{right}})$ per 64-token block in `NoPE-192` with Fair Round-Robin Top-64 block selection across GQA heads (`4,096` far tokens + `64` sink + recent ring).

## 4. Reference Implementations

- **Julia + Apple Metal (custom MSL):** [`engine/julia_metal/cuckoo_27b_sph_loader.jl`](../engine/julia_metal/cuckoo_27b_sph_loader.jl)
- **Python / MLX Metal:** [`engine/metal_mlx/07_cuckoo_27b_metal_engine.py`](../engine/metal_mlx/07_cuckoo_27b_metal_engine.py)
- **NVIDIA CUDA / Triton:** [`engine/cuda_triton/04_sph3_universal_cuda_engine.py`](../engine/cuda_triton/04_sph3_universal_cuda_engine.py)
