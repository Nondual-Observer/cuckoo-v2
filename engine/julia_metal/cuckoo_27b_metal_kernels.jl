# cuckoo_27b_metal_kernels.jl
# ==============================================================================
# Native Apple Metal (`Metal.MTL`) MSL Kernel Suite for `Cuckoo v2` (`Qwen3.8-27B`
# `v35_148G_SGNE49.sph` Mixed `u4 S63 + i8 S255` + `MTP_v35_S255_FP16.sph`):
#   - 64 Layers (`48` GatedDeltaNet `DN_KH=16, DN_VH=48, GQA=3` + `16` FullAttn `H_q=24, H_kv=4, GQA=6`)
#   - `D_MODEL = 5120`, `D_FFN = 17408`, `FULL_O_DIM = DN_O_DIM = 6144`, `DN_QKV_DIM = 10240`
#   - Zero-Allocation `objc_msgSend` dispatch + Zero-Copy `out_stride` mixed `u4 + i8` projections
#   - Register-Warp `R_256 = diag(s)(H_256/16)diag(s)` (`0` barriers!) Direct-Indexed
#     `k4v4_h256_s63` Spherical TieredKV + `CAT(0) v2` Hyperbolic 2-Pole 32-tok (`m_H`) (`4K -> 256K` in 20 GiB!)
#   - 100% FP32 `GDN` (`S` + `conv_hist`) + Rank-1 Minimal-Trace (`r_min`) Verify/Commit (`0` matrix writes!)
#   - `M103` Exact Dominator `KV-only` MTP Prefill (`6x` lighter prefill, `0.0` ULP exact!)
# ==============================================================================

using Metal
using Metal.ObjectiveC

const MTL     = Metal.MTL
const PSO     = MTL.MTLComputePipelineStateInstance
const SEL_PSO = reinterpret(Ptr{Cvoid}, sel"setComputePipelineState:")
const SEL_BUF = reinterpret(Ptr{Cvoid}, sel"setBuffer:offset:atIndex:")
const SEL_BTS = reinterpret(Ptr{Cvoid}, sel"setBytes:length:atIndex:")
const SEL_DSP = reinterpret(Ptr{Cvoid}, sel"dispatchThreadgroups:threadsPerThreadgroup:")

@inline _objc_ptr(x) = reinterpret(Ptr{Cvoid}, getfield(x, :ptr))

@inline function set_pso!(cce::MTL.MTLComputeCommandEncoderInstance, pso::PSO)
    ccall(:objc_msgSend, Nothing, (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}), _objc_ptr(cce), SEL_PSO, _objc_ptr(pso))
end

@inline function dispatch_tg!(cce::MTL.MTLComputeCommandEncoderInstance, gx::Int, gy::Int, tx::Int, ty::Int)
    ccall(:objc_msgSend, Nothing, (Ptr{Cvoid}, Ptr{Cvoid}, MTL.MTLSize, MTL.MTLSize),
          _objc_ptr(cce), SEL_DSP, MTL.MTLSize(gx, gy, 1), MTL.MTLSize(tx, ty, 1))
end

@inline function dispatch_tg3!(cce::MTL.MTLComputeCommandEncoderInstance, gx::Int, gy::Int, gz::Int, tx::Int, ty::Int, tz::Int=1)
    ccall(:objc_msgSend, Nothing, (Ptr{Cvoid}, Ptr{Cvoid}, MTL.MTLSize, MTL.MTLSize),
          _objc_ptr(cce), SEL_DSP, MTL.MTLSize(gx, gy, gz), MTL.MTLSize(tx, ty, tz))
end

@inline function set_bytes_ptr!(cce::MTL.MTLComputeCommandEncoderInstance, ptr::Ptr{UInt32}, n_u32::Int, index::Int)
    ccall(:objc_msgSend, Nothing, (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Csize_t, Csize_t),
          _objc_ptr(cce), SEL_BTS, Ptr{Cvoid}(ptr), Csize_t(n_u32 * 4), Csize_t(index - 1))
end

@inline function set_buf!(cce::MTL.MTLComputeCommandEncoderInstance, arr::MtlArray{T, N, S}, index::Int, offset::Int=0) where {T, N, S}
    buf_obj = getfield(getfield(getfield(arr, :data), :rc), :obj)
    ccall(:objc_msgSend, Nothing, (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Csize_t, Csize_t),
          _objc_ptr(cce), SEL_BUF, _objc_ptr(buf_obj), Csize_t(offset), Csize_t(index - 1))
end

function _det_rademacher_256(seed::UInt64)::Vector{Float32}
    st = seed
    out = Vector{Float32}(undef, 256)
    for i in 1:256
        st = xor(st, st << 13)
        st = xor(st, st >> 7)
        st = xor(st, st << 17)
        out[i] = (st & 1) == 0 ? -1.0f0 : 1.0f0
    end
    return out
end

function _paley2_h12()::Vector{Float32}
    # Exact symmetric traceless involutory Paley Type-II `H_12` over `F_5`:
    # `H_12' == H_12`, `H_12^2 == 12*I_12`, `tr(H_12) == 0`, entries in `{-1, +1}`!
    chi = [0, 1, -1, -1, 1] # Legendre symbol mod 5
    S6  = zeros(Int, 6, 6)
    for j in 2:6
        S6[1, j] = 1
        S6[j, 1] = 1
    end
    for i in 0:4, j in 0:4
        S6[i + 2, j + 2] = chi[mod(i - j, 5) + 1]
    end
    A2 = [1 1; 1 -1]
    B2 = [1 -1; -1 -1]
    I6 = zeros(Int, 6, 6); for i in 1:6; I6[i, i] = 1; end
    H12 = kron(S6, A2) + kron(I6, B2)
    @assert H12 == transpose(H12) && (H12 * H12 == 12 * (zeros(Int, 12, 12) .+ [i == j ? 1 : 0 for i in 1:12, j in 1:12]))
    out = Vector{Float32}(undef, 144)
    for r in 1:12, c in 1:12
        out[(r - 1) * 12 + c] = Float32(H12[r, c])
    end
    return out
end

function build_cuckoo_27b_msl_source(lut16::Vector{Float32})
    @assert length(lut16) == 16
    mids15 = Float32[0.5f0 * (lut16[i] + lut16[i + 1]) for i in 1:15]
    sk192  = _det_rademacher_256(UInt64(20261202))[1:192]
    sv256  = _det_rademacher_256(UInt64(20261203))
    h12    = _paley2_h12()

    lut_half_str = join(["half($(round(Float64(v), digits=6))h)" for v in lut16], ", ")
    lut_f32_str  = join(["$(round(Float64(v), digits=7))f" for v in lut16], ", ")
    mids_str     = join(["$(round(Float64(v), digits=7))f" for v in mids15], ", ")
    sk192_str    = join([v > 0 ? "1.0f" : "-1.0f" for v in sk192], ", ")
    sv_str       = join([v > 0 ? "1.0f" : "-1.0f" for v in sv256], ", ")
    h12_str      = join([v > 0 ? "1.0f" : "-1.0f" for v in h12], ", ")

    return """
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

constant half  C_LUT_H[16]  = { $(lut_half_str) };
constant float C_LUT_F[16]  = { $(lut_f32_str) };
constant float C_MIDS_F[15] = { $(mids_str) };
constant float C_SK192[192] = { $(sk192_str) };
constant float C_H12[144]   = { $(h12_str) };
constant float C_SV256[256] = { $(sv_str) };

// ============================================================================
// SHARED PRIMITIVES:
//   1) `fwht64_shuffle`: 64-pt orthonormal FWHT (`H_64 / 8`) across 64 threads
//   2) `r256_warp`: Zero-Barrier 256-pt Symmetric Involutory `R_256` across 1 warp (for V!)
//   3) `rk_h64_paley192_warp`: Zero-Barrier Block-Diagonal `H_64 ⊕ R_192` (Paley-II over F_5)
//      strictly separating RoPE-64 `[0..63]` from NoPE-192 `[64..255]` (`0.0` cross-leakage!)
//   4) `quant_pack_s63_warp`: Zero-Barrier 2-Scale MSE-Optimal S63 4-bit KV Quantizer!
// ============================================================================
inline float fwht64_shuffle(float v, threadgroup float* s64, uint lid) {
    #pragma unroll
    for (uint st = 1u; st < 32u; st <<= 1u) {
        float peer = simd_shuffle_xor(v, ushort(st));
        v = ((lid & st) == 0u) ? (v + peer) : (peer - v);
    }
    s64[lid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float peer32 = s64[lid ^ 32u];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v = ((lid & 32u) == 0u) ? (v + peer32) : (peer32 - v);
    return v * 0.125f;
}

inline void r256_warp(thread float (&v)[8], constant float* s256, uint lane) {
    uint base = lane * 8u;
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) v[j] *= s256[base + j];
    {
        float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];
        float a4 = v[4] + v[5], a5 = v[4] - v[5], a6 = v[6] + v[7], a7 = v[6] - v[7];
        float b0 = a0 + a2, b1 = a1 + a3, b2 = a0 - a2, b3 = a1 - a3;
        float b4 = a4 + a6, b5 = a5 + a7, b6 = a4 - a6, b7 = a5 - a7;
        v[0] = b0 + b4; v[1] = b1 + b5; v[2] = b2 + b6; v[3] = b3 + b7;
        v[4] = b0 - b4; v[5] = b1 - b5; v[6] = b2 - b6; v[7] = b3 - b7;
    }
    #pragma unroll
    for (uint st = 1u; st < 32u; st <<= 1u) {
        bool neg = ((lane & st) != 0u);
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            float peer = simd_shuffle_xor(v[j], ushort(st));
            v[j] = neg ? (peer - v[j]) : (v[j] + peer);
        }
    }
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) v[j] *= (0.0625f * s256[base + j]);
}

// Block-Diagonal Symmetric Involutory `R_K = H_64 ⊕ R_192` (`Paley Type-II` `H_12 ⊗ H_16 / sqrt(192)`):
//   - Lanes `0..7`  (`RoPE-64  [0..63]`):   orthonormal `H_64` (dedicated scale `k_sc[0]`, `0.0` leakage from NoPE!)
//   - Lanes `8..31` (`NoPE-192 [64..255]`): `D_s * (H_12 ⊗ H_16 / sqrt(192)) * D_s` (`0` barriers, `0` divergence!)
inline void rk_h64_paley192_warp(thread float (&v)[8], uint lane) {
    bool is_nope = (lane >= 8u);
    uint nope_base = is_nope ? ((lane - 8u) * 8u) : 0u;
    if (is_nope) {
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) v[j] *= C_SK192[nope_base + j];
    }
    // 1) Local 8-pt FWHT across all 32 lanes
    {
        float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];
        float a4 = v[4] + v[5], a5 = v[4] - v[5], a6 = v[6] + v[7], a7 = v[6] - v[7];
        float b0 = a0 + a2, b1 = a1 + a3, b2 = a0 - a2, b3 = a1 - a3;
        float b4 = a4 + a6, b5 = a5 + a7, b6 = a4 - a6, b7 = a5 - a7;
        v[0] = b0 + b4; v[1] = b1 + b5; v[2] = b2 + b6; v[3] = b3 + b7;
        v[4] = b0 - b4; v[5] = b1 - b5; v[6] = b2 - b6; v[7] = b3 - b7;
    }
    // 2) `xor 1`: completes `H_16` on every pair `(2r, 2r+1)` across ALL 32 lanes!
    {
        bool neg1 = ((lane & 1u) != 0u);
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            float peer = simd_shuffle_xor(v[j], ushort(1));
            v[j] = neg1 ? (peer - v[j]) : (v[j] + peer);
        }
    }
    // 3) `xor 2` + `xor 4` (uniform across warp -> exact `H_64` on lanes `0..7`!)
    float h64[8];
    {
        bool neg2 = ((lane & 2u) != 0u);
        bool neg4 = ((lane & 4u) != 0u);
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            float p2 = simd_shuffle_xor(v[j], ushort(2));
            h64[j] = neg2 ? (p2 - v[j]) : (v[j] + p2);
        }
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            float p4 = simd_shuffle_xor(h64[j], ushort(4));
            h64[j] = neg4 ? (p4 - h64[j]) : (h64[j] + p4);
        }
    }
    // 4) Symmetric Paley Type-II `H_12` across the 12 NoPE row-pairs `r = 0..11` (uniform across warp!)
    float p192[8];
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) p192[j] = 0.0f;
    uint p_lane = lane & 1u;
    uint r_me   = is_nope ? ((lane - 8u) >> 1) : 0u;
    #pragma unroll
    for (uint r2 = 0u; r2 < 12u; ++r2) {
        float coeff = C_H12[r_me * 12u + r2];
        ushort src_lane = ushort(8u + (r2 << 1) + p_lane);
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            float peer = simd_shuffle(v[j], src_lane);
            p192[j] = fma(coeff, peer, p192[j]);
        }
    }
    // 5) Final block-diagonal normalization (`1/8` for `H_64`, `1/sqrt(192) * D_s` for `R_192`)
    if (!is_nope) {
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) v[j] = h64[j] * 0.125f;
    } else {
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) v[j] = p192[j] * (0.07216878364870322f * C_SK192[nope_base + j]);
    }
}

inline void quant_pack_s63_warp(
    thread const float (&xr)[8],
    device uint* out_code32,
    device half* out_sc4,
    uint lane
) {
    float amax = 1e-7f;
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) amax = fmax(amax, fabs(xr[j]));
    amax = fmax(amax, simd_shuffle_xor(amax, ushort(1)));
    amax = fmax(amax, simd_shuffle_xor(amax, ushort(2)));
    amax = fmax(amax, simd_shuffle_xor(amax, ushort(4)));

    float sc0 = fmax(float(half(amax * 0.95f)), 1e-7f);
    float sc1 = fmax(float(half(amax)), 1e-7f);
    float inv0 = 1.0f / sc0, inv1 = 1.0f / sc1;

    uint w0 = 0u, w1 = 0u;
    float e0 = 0.0f, e1 = 0.0f;
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        float u0 = clamp(xr[j] * inv0, -1.0f, 1.0f);
        float u1 = clamp(xr[j] * inv1, -1.0f, 1.0f);
        uint i0 = 0u, i1 = 0u;
        #pragma unroll
        for (uint m = 0u; m < 15u; ++m) {
            i0 += (u0 > C_MIDS_F[m]) ? 1u : 0u;
            i1 += (u1 > C_MIDS_F[m]) ? 1u : 0u;
        }
        w0 |= (i0 << (j * 4u));
        w1 |= (i1 << (j * 4u));
        float d0 = xr[j] - C_LUT_F[i0] * sc0;
        float d1 = xr[j] - C_LUT_F[i1] * sc1;
        e0 = fma(d0, d0, e0);
        e1 = fma(d1, d1, e1);
    }
    e0 += simd_shuffle_xor(e0, ushort(1)); e1 += simd_shuffle_xor(e1, ushort(1));
    e0 += simd_shuffle_xor(e0, ushort(2)); e1 += simd_shuffle_xor(e1, ushort(2));
    e0 += simd_shuffle_xor(e0, ushort(4)); e1 += simd_shuffle_xor(e1, ushort(4));

    bool use0 = (e0 < e1);
    out_code32[lane] = use0 ? w0 : w1;
    if ((lane & 7u) == 0u) out_sc4[lane >> 3] = half(use0 ? sc0 : sc1);
}

// ============================================================================
// 1. EMBEDDING LOOKUP (`D = 5120 = 80 * 64`) + FUSED MTP DUAL-NORM PREP (`10240`)
// ============================================================================
// grid = (80, M, 1), tg = (64, 1, 1)
kernel void embed_lookup_rot64(
    device const int*  tok_ids [[buffer(0)]],
    device const uint* w_u32   [[buffer(1)]], // [VOCAB, 640]
    device const half* sc_f16  [[buffer(2)]], // [VOCAB, 80]
    device half*       h_out   [[buffer(3)]], // [M, 5120]
    uint2 tgp [[threadgroup_position_in_grid]],
    uint  lid [[thread_index_in_threadgroup]]
) {
    uint blk = tgp.x, m = tgp.y;
    uint tid = (uint)tok_ids[m];
    float sc = float(sc_f16[(uint64_t)tid * 80u + blk]);
    uint w_word = w_u32[(uint64_t)tid * 640u + blk * 8u + (lid >> 3)];
    uint nib = (w_word >> ((lid & 7u) * 4u)) & 0xFu;

    threadgroup float s64[64];
    float y = fwht64_shuffle(C_LUT_F[nib] * sc, s64, lid);
    h_out[(uint64_t)m * 5120u + blk * 64u + lid] = half(y);
}

// Fuses `embed_lookup(tok_ids)` + `RMSNorm(pre_emb_ln) + FWHT64` + `RMSNorm(h_prev, pre_hid_ln) + FWHT64` -> `fc_in[M, 10240]`!
// grid = (M, 1, 1), tg = (256, 1, 1) (20 elements/thread = 5120!)
kernel void mtp_prep_fc_in_rot64(
    device const int*   tok_ids    [[buffer(0)]],
    device const uint*  emb_w      [[buffer(1)]], // [VOCAB, 640]
    device const half*  emb_sc     [[buffer(2)]], // [VOCAB, 80]
    device const half*  h_prev     [[buffer(3)]], // [M, 5120]
    device const float* pre_emb_ln [[buffer(4)]], // [5120]
    device const float* pre_hid_ln [[buffer(5)]], // [5120]
    device half*        fc_in_out  [[buffer(6)]], // [M, 10240]
    constant uint&      emb_first  [[buffer(7)]],
    uint m   [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    uint grp = tid >> 6;  // 0..3
    uint lid = tid & 63u; // 0..63
    uint tok = (uint)tok_ids[m];
    uint64_t h_row  = (uint64_t)m * 5120u;
    uint64_t fc_row = (uint64_t)m * 10240u;
    uint64_t emb_off = (emb_first != 0u) ? 0u : 5120u;
    uint64_t hid_off = (emb_first != 0u) ? 5120u : 0u;

    threadgroup float sb[4][64];
    threadgroup float red[8];

    float ev[20];
    float sq_e = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 20u; ++i) {
        uint blk = i * 4u + grp;
        float sc = float(emb_sc[(uint64_t)tok * 80u + blk]);
        uint ww  = emb_w[(uint64_t)tok * 640u + blk * 8u + (lid >> 3)];
        uint nib = (ww >> ((lid & 7u) * 4u)) & 0xFu;
        float e_val = float(half(fwht64_shuffle(C_LUT_F[nib] * sc, sb[grp], lid)));
        ev[i] = e_val;
        sq_e = fma(e_val, e_val, sq_e);
    }
    float sge = simd_sum(sq_e);
    if ((tid & 31u) == 0u) red[tid >> 5] = sge;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) red[0] = rsqrt((red[0]+red[1]+red[2]+red[3]+red[4]+red[5]+red[6]+red[7]) * (1.0f / 5120.0f) + 1e-6f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_e = red[0];

    #pragma unroll
    for (uint i = 0u; i < 20u; ++i) {
        uint col = i * 256u + tid;
        float xn = float(half(ev[i] * inv_e * pre_emb_ln[col]));
        fc_in_out[fc_row + emb_off + col] = half(fwht64_shuffle(xn, sb[grp], lid));
    }

    float hv[20];
    float sq_h = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 20u; ++i) {
        float v = float(h_prev[h_row + i * 256u + tid]);
        hv[i] = v;
        sq_h = fma(v, v, sq_h);
    }
    float sgh = simd_sum(sq_h);
    if ((tid & 31u) == 0u) red[tid >> 5] = sgh;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) red[0] = rsqrt((red[0]+red[1]+red[2]+red[3]+red[4]+red[5]+red[6]+red[7]) * (1.0f / 5120.0f) + 1e-6f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_h = red[0];

    #pragma unroll
    for (uint i = 0u; i < 20u; ++i) {
        uint col = i * 256u + tid;
        float xn = float(half(hv[i] * inv_h * pre_hid_ln[col]));
        fc_in_out[fc_row + hid_off + col] = half(fwht64_shuffle(xn, sb[grp], lid));
    }
}

// grid = (20 * n_rows, 1, 1), tg = (256, 1, 1)
kernel void copy_rows_5120_f16(
    device const half* src [[buffer(0)]],
    device half*       dst [[buffer(1)]],
    constant uint4&    cfg [[buffer(2)]], // (src_row, dst_row, n_elems, 0)
    uint gid [[thread_position_in_grid]]
) {
    if (gid < cfg.z) {
        dst[(uint64_t)cfg.y * 5120u + gid] = src[(uint64_t)cfg.x * 5120u + gid];
    }
}

// ============================================================================
// 2. SINGLE-PASS REGISTER-CACHED RMSNorm + Shuffle FWHT-64 (`D = 5120`)
// ============================================================================
kernel void rms_rot64_only(
    device const half*  h_in   [[buffer(0)]],
    device const float* w_ln   [[buffer(1)]],
    device half*        xr_out [[buffer(2)]],
    uint m   [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    uint64_t row = (uint64_t)m * 5120u;
    float hv[20];
    float sum_sq = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 20u; ++i) {
        float v = float(h_in[row + i * 256u + tid]);
        hv[i] = v;
        sum_sq = fma(v, v, sum_sq);
    }
    float sg_sum = simd_sum(sum_sq);
    threadgroup float red[8];
    if ((tid & 31u) == 0u) red[tid >> 5] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) red[0] = rsqrt((red[0]+red[1]+red[2]+red[3]+red[4]+red[5]+red[6]+red[7]) * (1.0f / 5120.0f) + 1e-6f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = red[0];

    threadgroup float sb[4][64];
    uint grp = tid >> 6, lid = tid & 63u;
    #pragma unroll
    for (uint i = 0u; i < 20u; ++i) {
        uint col = i * 256u + tid;
        float xn = float(half(hv[i] * inv_rms * w_ln[col]));
        xr_out[row + col] = half(fwht64_shuffle(xn, sb[grp], lid));
    }
}

// Note: `w_ab_T` in 27B uses `half` input in Python (`x.astype(mx.float16) @ w_ab_T`),
// while keeping `x_out` in FP32 gives maximum GDN gate fidelity!
kernel void rms_rot64_f32_f16(
    device const half*  h_in   [[buffer(0)]],
    device const float* w_ln   [[buffer(1)]],
    device float*       x_out  [[buffer(2)]],
    device half*        xr_out [[buffer(3)]],
    uint m   [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    uint64_t row = (uint64_t)m * 5120u;
    float hv[20];
    float sum_sq = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 20u; ++i) {
        float v = float(h_in[row + i * 256u + tid]);
        hv[i] = v;
        sum_sq = fma(v, v, sum_sq);
    }
    float sg_sum = simd_sum(sum_sq);
    threadgroup float red[8];
    if ((tid & 31u) == 0u) red[tid >> 5] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) red[0] = rsqrt((red[0]+red[1]+red[2]+red[3]+red[4]+red[5]+red[6]+red[7]) * (1.0f / 5120.0f) + 1e-6f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = red[0];

    threadgroup float sb[4][64];
    uint grp = tid >> 6, lid = tid & 63u;
    #pragma unroll
    for (uint i = 0u; i < 20u; ++i) {
        uint col = i * 256u + tid;
        float xn = hv[i] * inv_rms * w_ln[col];
        x_out[row + col] = float(half(xn));
        xr_out[row + col] = half(fwht64_shuffle(float(half(xn)), sb[grp], lid));
    }
}

kernel void fused_res_rms_rot64(
    device half*        h_io   [[buffer(0)]],
    device const half*  y_in   [[buffer(1)]],
    device const float* w_ln   [[buffer(2)]],
    device half*        xr_out [[buffer(3)]],
    uint m   [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    uint64_t row = (uint64_t)m * 5120u;
    float hv[20];
    float sum_sq = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 20u; ++i) {
        uint64_t idx = row + i * 256u + tid;
        half h_new = half(float(h_io[idx]) + float(y_in[idx]));
        h_io[idx] = h_new;
        float v = float(h_new);
        hv[i] = v;
        sum_sq = fma(v, v, sum_sq);
    }
    float sg_sum = simd_sum(sum_sq);
    threadgroup float red[8];
    if ((tid & 31u) == 0u) red[tid >> 5] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) red[0] = rsqrt((red[0]+red[1]+red[2]+red[3]+red[4]+red[5]+red[6]+red[7]) * (1.0f / 5120.0f) + 1e-6f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = red[0];

    threadgroup float sb[4][64];
    uint grp = tid >> 6, lid = tid & 63u;
    #pragma unroll
    for (uint i = 0u; i < 20u; ++i) {
        uint col = i * 256u + tid;
        float xn = float(half(hv[i] * inv_rms * w_ln[col]));
        xr_out[row + col] = half(fwht64_shuffle(xn, sb[grp], lid));
    }
}

kernel void rms_rot64_final(
    device const half*  h_in     [[buffer(0)]],
    device const float* w_ln     [[buffer(1)]],
    device half*        xr_out   [[buffer(2)]],
    constant uint&      row_base [[buffer(3)]],
    uint m   [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    uint64_t in_row  = (uint64_t)(row_base + m) * 5120u;
    uint64_t out_row = (uint64_t)m * 5120u;
    float hv[20];
    float sum_sq = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 20u; ++i) {
        float v = float(h_in[in_row + i * 256u + tid]);
        hv[i] = v;
        sum_sq = fma(v, v, sum_sq);
    }
    float sg_sum = simd_sum(sum_sq);
    threadgroup float red[8];
    if ((tid & 31u) == 0u) red[tid >> 5] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) red[0] = rsqrt((red[0]+red[1]+red[2]+red[3]+red[4]+red[5]+red[6]+red[7]) * (1.0f / 5120.0f) + 1e-6f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = red[0];

    threadgroup float sb[4][64];
    uint grp = tid >> 6, lid = tid & 63u;
    #pragma unroll
    for (uint i = 0u; i < 20u; ++i) {
        uint col = i * 256u + tid;
        float xn = float(half(hv[i] * inv_rms * w_ln[col]));
        xr_out[out_row + col] = half(fwht64_shuffle(xn, sb[grp], lid));
    }
}

// `grid = (n_blks_64, M, 1), tg = (64, 1, 1)` (e.g. `n_blks_64 = 96` for `FULL_O_DIM = 6144`!)
kernel void rot64_f16(
    device const half* x_in  [[buffer(0)]],
    device half*       x_out [[buffer(1)]],
    constant uint&     stride[[buffer(2)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint  lid [[thread_index_in_threadgroup]]
) {
    uint64_t off = (uint64_t)tgp.y * stride + tgp.x * 64u;
    threadgroup float s64[64];
    float y = fwht64_shuffle(float(x_in[off + lid]), s64, lid);
    x_out[off + lid] = half(y);
}

// ============================================================================
// 3. ZERO-BARRIER QUAD `SWZ8` GEMV (`u4 S63` & `i8 S255`, `M = 1..4`)
//    Supports zero-copy row-split `mixed` (`u4 + i8`) via `dims.w = out_stride`
//    and binding `y_out` with buffer byte offset `col_off * sizeof(OutT)`!
// ============================================================================
template <typename OutT, uint M, bool IsI8>
inline void sph_qmv_swz8_core(
    device const half* x_in,
    device const uint* w_swz,
    device const half* g_swz,
    device OutT*       y_out,
    uint4              dims, // (n_rblk, R_orig, n_kg, out_stride)
    uint2              tid_xy,
    uint2              tgp_xy
) {
    uint lane   = tid_xy.x, sg = tid_xy.y;
    uint n_rblk = dims.x, R_orig = dims.y, n_kg = dims.z, out_stride = dims.w;
    uint rblk   = tgp_xy.y * 2u + sg;
    if (rblk >= n_rblk) return;

    uint r_loc = lane >> 2, c_grp = lane & 3u;
    uint K_dim = n_kg * 64u;
    float acc[M];
    #pragma unroll
    for (uint m = 0u; m < M; ++m) acc[m] = 0.0f;

    device const half* g_p = g_swz + (uint64_t)rblk * n_kg * 8u + r_loc;
    uint c_off = c_grp * 16u;

    if (!IsI8) {
        device const uint2* w_u2 = (device const uint2*)w_swz + (uint64_t)rblk * n_kg * 32u + lane;
        for (uint kg = 0u; kg < n_kg; ++kg) {
            uint k_off = kg * 64u + c_off;
            uint2 wv = w_u2[kg * 32u];
            float sc = float(g_p[kg * 8u]);
            uint w0 = wv.x, w1 = wv.y;
            half2 d0 = half2(C_LUT_H[(w0 >>  0) & 0xFu], C_LUT_H[(w0 >>  4) & 0xFu]);
            half2 d1 = half2(C_LUT_H[(w0 >>  8) & 0xFu], C_LUT_H[(w0 >> 12) & 0xFu]);
            half2 d2 = half2(C_LUT_H[(w0 >> 16) & 0xFu], C_LUT_H[(w0 >> 20) & 0xFu]);
            half2 d3 = half2(C_LUT_H[(w0 >> 24) & 0xFu], C_LUT_H[(w0 >> 28) & 0xFu]);
            half2 d4 = half2(C_LUT_H[(w1 >>  0) & 0xFu], C_LUT_H[(w1 >>  4) & 0xFu]);
            half2 d5 = half2(C_LUT_H[(w1 >>  8) & 0xFu], C_LUT_H[(w1 >> 12) & 0xFu]);
            half2 d6 = half2(C_LUT_H[(w1 >> 16) & 0xFu], C_LUT_H[(w1 >> 20) & 0xFu]);
            half2 d7 = half2(C_LUT_H[(w1 >> 24) & 0xFu], C_LUT_H[(w1 >> 28) & 0xFu]);
            #pragma unroll
            for (uint m = 0u; m < M; ++m) {
                device const uint4* xp = (device const uint4*)(x_in + (uint64_t)m * K_dim + k_off);
                uint4 u0 = xp[0], u1 = xp[1];
                half2 s = d0 * as_type<half2>(u0.x);
                s = fma(d1, as_type<half2>(u0.y), s);
                s = fma(d2, as_type<half2>(u0.z), s);
                s = fma(d3, as_type<half2>(u0.w), s);
                s = fma(d4, as_type<half2>(u1.x), s);
                s = fma(d5, as_type<half2>(u1.y), s);
                s = fma(d6, as_type<half2>(u1.z), s);
                s = fma(d7, as_type<half2>(u1.w), s);
                acc[m] = fma(float(s.x) + float(s.y), sc, acc[m]);
            }
        }
    } else {
        device const char4* w_c4 = (device const char4*)w_swz + (uint64_t)rblk * n_kg * 128u + (lane << 2);
        for (uint kg = 0u; kg < n_kg; ++kg) {
            uint k_off = kg * 64u + c_off;
            device const char4* wp = w_c4 + kg * 128u;
            char4 c0 = wp[0], c1 = wp[1], c2 = wp[2], c3 = wp[3];
            float sc = float(g_p[kg * 8u]) * (1.0f / 127.0f);
            half2 d0 = half2(half(c0.x), half(c0.y)), d1 = half2(half(c0.z), half(c0.w));
            half2 d2 = half2(half(c1.x), half(c1.y)), d3 = half2(half(c1.z), half(c1.w));
            half2 d4 = half2(half(c2.x), half(c2.y)), d5 = half2(half(c2.z), half(c2.w));
            half2 d6 = half2(half(c3.x), half(c3.y)), d7 = half2(half(c3.z), half(c3.w));
            #pragma unroll
            for (uint m = 0u; m < M; ++m) {
                device const uint4* xp = (device const uint4*)(x_in + (uint64_t)m * K_dim + k_off);
                uint4 u0 = xp[0], u1 = xp[1];
                half2 s = d0 * as_type<half2>(u0.x);
                s = fma(d1, as_type<half2>(u0.y), s);
                s = fma(d2, as_type<half2>(u0.z), s);
                s = fma(d3, as_type<half2>(u0.w), s);
                s = fma(d4, as_type<half2>(u1.x), s);
                s = fma(d5, as_type<half2>(u1.y), s);
                s = fma(d6, as_type<half2>(u1.z), s);
                s = fma(d7, as_type<half2>(u1.w), s);
                acc[m] = fma(float(s.x) + float(s.y), sc, acc[m]);
            }
        }
    }

    uint out_r = (rblk << 3) + r_loc;
    #pragma unroll
    for (uint m = 0u; m < M; ++m) {
        float vm = quad_sum(acc[m]);
        if (c_grp == 0u && out_r < R_orig) {
            y_out[(uint64_t)m * out_stride + out_r] = OutT(vm);
        }
    }
}

#define DEF_QMV_SWZ8(SUFFIX, OUT_T, M_VAL, IS_I8) \
kernel void sph_qmv_swz8_##SUFFIX( \
    device const half* x_in  [[buffer(0)]], \
    device const uint* w_swz [[buffer(1)]], \
    device const half* g_swz [[buffer(2)]], \
    device OUT_T*      y_out [[buffer(3)]], \
    constant uint4&    dims  [[buffer(4)]], \
    uint2 tid_xy [[thread_position_in_threadgroup]], \
    uint2 tgp_xy [[threadgroup_position_in_grid]] \
) { sph_qmv_swz8_core<OUT_T, M_VAL, IS_I8>(x_in, w_swz, g_swz, y_out, dims, tid_xy, tgp_xy); }

DEF_QMV_SWZ8(u4_m1,        half,  1u, false)
DEF_QMV_SWZ8(u4_m1_f32out, float, 1u, false)
DEF_QMV_SWZ8(u4_m2,        half,  2u, false)
DEF_QMV_SWZ8(u4_m2_f32out, float, 2u, false)
DEF_QMV_SWZ8(u4_m3,        half,  3u, false)
DEF_QMV_SWZ8(u4_m3_f32out, float, 3u, false)
DEF_QMV_SWZ8(u4_m4,        half,  4u, false)
DEF_QMV_SWZ8(u4_m4_f32out, float, 4u, false)

DEF_QMV_SWZ8(i8_m1,        half,  1u, true)
DEF_QMV_SWZ8(i8_m2,        half,  2u, true)
DEF_QMV_SWZ8(i8_m3,        half,  3u, true)
DEF_QMV_SWZ8(i8_m4,        half,  4u, true)

// ============================================================================
// 4. TURBO V5 `SPH_SWZ8_PREFILL` (`u4` & `i8`, `M > 4`, `BM = 64, BN = 32`)
//    `dims = (n_rblk, R_orig, m_act, n_kg)`, `out_stride` in buffer(5)!
// ============================================================================
template <bool IsI8>
inline void sph_prefill_swz8_core(
    device const half* x_in,
    device const uint* w_swz,
    device const half* g_swz,
    device half*       y_out,
    uint4              dims,
    uint               out_stride,
    uint2              tid_xy,
    uint2              tgp_xy,
    threadgroup half   s_x[64][72],
    threadgroup half   s_w[32][72],
    threadgroup half   s_lut[16]
) {
    uint tg_n = tgp_xy.x, tg_m = tgp_xy.y;
    uint lane = tid_xy.x, sg = tid_xy.y, tid = sg * 32u + lane;
    uint sg_m = sg >> 1, sg_n = sg & 1u;
    uint n_rblk = dims.x, R_orig = dims.y, m_act = dims.z, n_kg = dims.w;
    uint x_u4_row = n_kg * 8u;
    uint rblk_tg = tg_n * 4u, m_tg = tg_m * 64u;

    if (!IsI8) {
        if (tid < 16u) s_lut[tid] = C_LUT_H[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_float8x8 C[4][2];
    #pragma unroll
    for (uint i = 0; i < 4; ++i)
        #pragma unroll
        for (uint j = 0; j < 2; ++j)
            C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    device const uint4* x_u4 = (device const uint4*)x_in;
    uint rblk = rblk_tg + sg;
    uint r_loc = lane >> 2, cg = lane & 3u;
    uint m_off = sg_m * 32u, n_off = sg_n * 16u;

    for (uint kg = 0u; kg < n_kg; ++kg) {
        for (uint it = tid; it < 512u; it += 128u) {
            uint xm = it >> 3; uint xq = it & 7u;
            uint gm = m_tg + xm;
            *(threadgroup uint4*)(&s_x[xm][xq << 3]) = (gm < m_act) ? x_u4[(uint64_t)gm * x_u4_row + (kg << 3) + xq] : uint4(0u);
        }
        threadgroup half4* sw_dst = (threadgroup half4*)(&s_w[sg * 8u + r_loc][cg << 4]);
        if (!IsI8) {
            device const uint2* w_u2 = (device const uint2*)w_swz;
            uint2 wv = (rblk < n_rblk) ? w_u2[((uint64_t)rblk * n_kg + kg) * 32u + lane] : uint2(0u);
            half  sc = (rblk < n_rblk) ? g_swz[((uint64_t)rblk * n_kg + kg) * 8u + r_loc] : half(0.0h);
            uint w0 = wv.x, w1 = wv.y;
            sw_dst[0] = half4(s_lut[(w0 >>  0) & 0xFu], s_lut[(w0 >>  4) & 0xFu], s_lut[(w0 >>  8) & 0xFu], s_lut[(w0 >> 12) & 0xFu]) * sc;
            sw_dst[1] = half4(s_lut[(w0 >> 16) & 0xFu], s_lut[(w0 >> 20) & 0xFu], s_lut[(w0 >> 24) & 0xFu], s_lut[(w0 >> 28) & 0xFu]) * sc;
            sw_dst[2] = half4(s_lut[(w1 >>  0) & 0xFu], s_lut[(w1 >>  4) & 0xFu], s_lut[(w1 >>  8) & 0xFu], s_lut[(w1 >> 12) & 0xFu]) * sc;
            sw_dst[3] = half4(s_lut[(w1 >> 16) & 0xFu], s_lut[(w1 >> 20) & 0xFu], s_lut[(w1 >> 24) & 0xFu], s_lut[(w1 >> 28) & 0xFu]) * sc;
        } else {
            device const char4* w_c4 = (device const char4*)w_swz;
            if (rblk < n_rblk) {
                device const char4* wp = w_c4 + ((uint64_t)rblk * n_kg + kg) * 128u + (lane << 2);
                char4 c0 = wp[0], c1 = wp[1], c2 = wp[2], c3 = wp[3];
                float sc = float(g_swz[((uint64_t)rblk * n_kg + kg) * 8u + r_loc]) * (1.0f / 127.0f);
                sw_dst[0] = half4(half(float(c0.x)*sc), half(float(c0.y)*sc), half(float(c0.z)*sc), half(float(c0.w)*sc));
                sw_dst[1] = half4(half(float(c1.x)*sc), half(float(c1.y)*sc), half(float(c1.z)*sc), half(float(c1.w)*sc));
                sw_dst[2] = half4(half(float(c2.x)*sc), half(float(c2.y)*sc), half(float(c2.z)*sc), half(float(c2.w)*sc));
                sw_dst[3] = half4(half(float(c3.x)*sc), half(float(c3.y)*sc), half(float(c3.z)*sc), half(float(c3.w)*sc));
            } else {
                sw_dst[0] = half4(0.0h); sw_dst[1] = half4(0.0h); sw_dst[2] = half4(0.0h); sw_dst[3] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_half8x8 A[4]; simdgroup_half8x8 B[2];
            #pragma unroll
            for (uint i = 0; i < 4; ++i) simdgroup_load(A[i], &s_x[m_off + i * 8u][kk], 72, ulong2(0, 0), false);
            #pragma unroll
            for (uint j = 0; j < 2; ++j) simdgroup_load(B[j], &s_w[n_off + j * 8u][kk], 72, ulong2(0, 0), true);
            #pragma unroll
            for (uint i = 0; i < 4; ++i)
                #pragma unroll
                for (uint j = 0; j < 2; ++j)
                    simdgroup_multiply_accumulate(C[i][j], A[i], B[j], C[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* s_out = (threadgroup float*)(&s_x[sg * 8u][0]);
    uint row_tg = rblk_tg * 8u;
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        #pragma unroll
        for (uint j = 0; j < 2; ++j) simdgroup_store(C[i][j], s_out + j * 8u, 16);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = lane; idx < 128u; idx += 32u) {
            uint om = idx >> 4; uint on = idx & 15u;
            uint gm = m_tg + m_off + i * 8u + om;
            uint row = row_tg + n_off + on;
            if (gm < m_act && row < R_orig) y_out[(uint64_t)gm * out_stride + row] = half(s_out[om * 16u + on]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void sph_prefill_swz8_u4(
    device const half* x_in       [[buffer(0)]],
    device const uint* w_swz      [[buffer(1)]],
    device const half* g_swz      [[buffer(2)]],
    device half*       y_out      [[buffer(3)]],
    constant uint4&    dims       [[buffer(4)]],
    constant uint&     out_stride [[buffer(5)]],
    uint2 tid_xy [[thread_position_in_threadgroup]],
    uint2 tgp_xy [[threadgroup_position_in_grid]]
) {
    alignas(16) threadgroup half s_x[64][72]; alignas(16) threadgroup half s_w[32][72]; threadgroup half s_lut[16];
    sph_prefill_swz8_core<false>(x_in, w_swz, g_swz, y_out, dims, out_stride, tid_xy, tgp_xy, s_x, s_w, s_lut);
}

kernel void sph_prefill_swz8_i8(
    device const half* x_in       [[buffer(0)]],
    device const uint* w_swz      [[buffer(1)]],
    device const half* g_swz      [[buffer(2)]],
    device half*       y_out      [[buffer(3)]],
    constant uint4&    dims       [[buffer(4)]],
    constant uint&     out_stride [[buffer(5)]],
    uint2 tid_xy [[thread_position_in_threadgroup]],
    uint2 tgp_xy [[threadgroup_position_in_grid]]
) {
    alignas(16) threadgroup half s_x[64][72]; alignas(16) threadgroup half s_w[32][72]; threadgroup half s_lut[16];
    sph_prefill_swz8_core<true>(x_in, w_swz, g_swz, y_out, dims, out_stride, tid_xy, tgp_xy, s_x, s_w, s_lut);
}

// ============================================================================
// 5. SwiGLU + ZERO-SPILL `W_down` (`D_FFN = 17408 -> D_MODEL = 5120`, `u4` & `i8`)
//    `17408 / 32 = 544` (`544 / 4 = 136` tiles/split!), `5120 / 64 = 80` col tiles!
// ============================================================================
kernel void swiglu_f16(
    device const half* gu_in [[buffer(0)]],
    device half*       c_out [[buffer(1)]],
    constant uint&     m_act [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint col = gid.x, m = gid.y;
    if (col >= 17408u || m >= m_act) return;
    uint64_t base = (uint64_t)m * 34816u;
    float g = float(gu_in[base + col]);
    float u = float(gu_in[base + 17408u + col]);
    c_out[(uint64_t)m * 17408u + col] = half((g / (1.0f + exp(-g))) * u);
}

// Unified `M = 1..4` Zero-Spill `W_down` (`grid = (80, 4, 1), tg = (32, 8, 1)`, 256 threads, 8 cols/thread!)
template <uint M, bool IsI8>
inline void sph_wdown_swz32_mk_core(
    device const half* c_in,
    device const uint* w_swz32,
    device const half* g_swz32,
    device float*      out_p,
    uint2              tid_xy,
    uint2              tgp_xy,
    threadgroup float  smem[8][64]
) {
    uint gid_x = tgp_xy.x, gid_y = tgp_xy.y; // 0..79, 0..3
    uint tid   = tid_xy.y * 32u + tid_xy.x;  // 0..255
    uint wk    = tid >> 3, w8 = tid & 7u;    // 0..31, 0..7

    uint kt_start = gid_y * 136u, kt_end = kt_start + 136u; // 4 * 136 = 544 = 17408 / 32!
    device const half* g_col = g_swz32 + (uint64_t)gid_x * 17408u;

    float acc[M][8];
    #pragma unroll
    for (uint m = 0u; m < M; ++m)
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j)
            acc[m][j] = 0.0f;

    if (!IsI8) {
        device const uint* w_p = w_swz32 + (uint64_t)gid_x * 544u * 256u + tid;
        for (uint kt = kt_start; kt < kt_end; ++kt) {
            uint k = kt * 32u + wk;
            float cm[M];
            bool any_nz = false;
            #pragma unroll
            for (uint m = 0u; m < M; ++m) {
                cm[m] = float(c_in[(uint64_t)m * 17408u + k]);
                any_nz = any_nz || (cm[m] != 0.0f);
            }
            if (any_nz) {
                float gv = float(g_col[k]);
                #pragma unroll
                for (uint m = 0u; m < M; ++m) cm[m] *= gv;
                uint w = w_p[kt * 256u];
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    float dj = float(C_LUT_H[(w >> (j * 4u)) & 0xFu]);
                    #pragma unroll
                    for (uint m = 0u; m < M; ++m) acc[m][j] = fma(dj, cm[m], acc[m][j]);
                }
            }
        }
    } else {
        device const uint2* w_u2 = (device const uint2*)w_swz32 + (uint64_t)gid_x * 544u * 256u + tid;
        for (uint kt = kt_start; kt < kt_end; ++kt) {
            uint k = kt * 32u + wk;
            float cm[M];
            bool any_nz = false;
            #pragma unroll
            for (uint m = 0u; m < M; ++m) {
                cm[m] = float(c_in[(uint64_t)m * 17408u + k]);
                any_nz = any_nz || (cm[m] != 0.0f);
            }
            if (any_nz) {
                float gv = float(g_col[k]) * (1.0f / 127.0f);
                #pragma unroll
                for (uint m = 0u; m < M; ++m) cm[m] *= gv;
                uint2 wv = w_u2[kt * 256u];
                char4 c0 = as_type<char4>(wv.x), c1 = as_type<char4>(wv.y);
                float d[8] = { float(c0.x), float(c0.y), float(c0.z), float(c0.w),
                               float(c1.x), float(c1.y), float(c1.z), float(c1.w) };
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    #pragma unroll
                    for (uint m = 0u; m < M; ++m) acc[m][j] = fma(d[j], cm[m], acc[m][j]);
                }
            }
        }
    }

    uint base_c = w8 * 8u;
    #pragma unroll
    for (uint m = 0u; m < M; ++m) {
        if (m > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            acc[m][j] += simd_shuffle_xor(acc[m][j], ushort(8));
            acc[m][j] += simd_shuffle_xor(acc[m][j], ushort(16));
        }
        if (tid_xy.x < 8u) {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) smem[tid_xy.y][base_c + j] = acc[m][j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 64u) {
            out_p[((uint64_t)m * 4u + gid_y) * 5120u + (gid_x << 6) + tid] =
                smem[0][tid] + smem[1][tid] + smem[2][tid] + smem[3][tid] + smem[4][tid] + smem[5][tid] + smem[6][tid] + smem[7][tid];
        }
    }
}

#define DEF_WDOWN_MK(SUFFIX, M_VAL, IS_I8) \
kernel void sph_wdown_swz32_##SUFFIX( \
    device const half* c_in    [[buffer(0)]], \
    device const uint* w_swz32 [[buffer(1)]], \
    device const half* g_swz32 [[buffer(2)]], \
    device float*      out_p   [[buffer(3)]], \
    uint2 tid_xy [[thread_position_in_threadgroup]], \
    uint2 tgp_xy [[threadgroup_position_in_grid]] \
) { threadgroup float smem[8][64]; sph_wdown_swz32_mk_core<M_VAL, IS_I8>(c_in, w_swz32, g_swz32, out_p, tid_xy, tgp_xy, smem); }

DEF_WDOWN_MK(u4_m1, 1u, false)
DEF_WDOWN_MK(u4_m2, 2u, false)
DEF_WDOWN_MK(u4_m3, 3u, false)
DEF_WDOWN_MK(u4_m4, 4u, false)

DEF_WDOWN_MK(i8_m1, 1u, true)
DEF_WDOWN_MK(i8_m2, 2u, true)
DEF_WDOWN_MK(i8_m3, 3u, true)
DEF_WDOWN_MK(i8_m4, 4u, true)

// `grid = (80, M, 1), tg = (64, 1, 1)`
kernel void wdown_reduce_rot64_add_m1(
    device const float* out_p [[buffer(0)]], // [M * 4, 5120]
    device half*        h_io  [[buffer(1)]], // [M, 5120]
    uint2 tgp [[threadgroup_position_in_grid]],
    uint  lid [[thread_index_in_threadgroup]]
) {
    uint blk = tgp.x, m = tgp.y;
    uint col = blk * 64u + lid;
    device const float* pm = out_p + (uint64_t)m * 20480u;
    float sum4 = pm[col] + pm[5120u + col] + pm[10240u + col] + pm[15360u + col];
    threadgroup float s64[64];
    float y = fwht64_shuffle(float(half(sum4)), s64, lid);
    uint64_t dst = (uint64_t)m * 5120u + col;
    h_io[dst] = half(float(h_io[dst]) + float(half(y)));
}

// Prefill `W_down` (`M > 4`, `BM = 32, BN = 64`, `N_KT = 544`, `grid = (80, ceil(M/32), 1), tg = (32, 4, 1)`)
template <bool IsI8>
inline void sph_wdown_prefill_core(
    device const half* c_in,
    device const uint* w_swz32,
    device const half* g_swz32,
    device half*       y_out,
    uint               m_act,
    uint2              tid_xy,
    uint2              tgp_xy,
    threadgroup half   s_c[32][40],
    threadgroup half   s_w[32][72],
    threadgroup half   s_lut[16]
) {
    uint gid_x = tgp_xy.x, gid_y = tgp_xy.y;
    uint lane = tid_xy.x, sg = tid_xy.y, tid = sg * 32u + lane;
    uint sg_m = sg >> 1, sg_n = sg & 1u;
    uint m_tg = gid_y * 32u;

    if (!IsI8) {
        if (tid < 16u) s_lut[tid] = C_LUT_H[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_float8x8 C[2][4];
    #pragma unroll
    for (uint i = 0; i < 2; ++i)
        #pragma unroll
        for (uint j = 0; j < 4; ++j)
            C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    device const uint4* c_u4  = (device const uint4*)c_in;
    device const half*  g_col = g_swz32 + (uint64_t)gid_x * 17408u;
    uint cm = tid >> 2, cq = tid & 3u;
    uint wk = tid >> 2, cg = tid & 3u;
    uint m_off = sg_m * 16u, n_off = sg_n * 32u;

    for (uint kt = 0u; kt < 544u; ++kt) {
        uint kb = kt * 32u;
        uint gm = m_tg + cm;
        *(threadgroup uint4*)(&s_c[cm][cq << 3]) = (gm < m_act) ? c_u4[(uint64_t)gm * 2176u + (kt << 2) + cq] : uint4(0u);

        threadgroup half4* sw_dst = (threadgroup half4*)(&s_w[wk][cg << 4]);
        if (!IsI8) {
            device const uint2* w_u2 = (device const uint2*)w_swz32;
            uint2 wv = w_u2[((uint64_t)gid_x * 544u + kt) * 128u + tid];
            half  sc = g_col[kb + wk];
            uint w0 = wv.x, w1 = wv.y;
            sw_dst[0] = half4(s_lut[(w0 >>  0) & 0xFu], s_lut[(w0 >>  4) & 0xFu], s_lut[(w0 >>  8) & 0xFu], s_lut[(w0 >> 12) & 0xFu]) * sc;
            sw_dst[1] = half4(s_lut[(w0 >> 16) & 0xFu], s_lut[(w0 >> 20) & 0xFu], s_lut[(w0 >> 24) & 0xFu], s_lut[(w0 >> 28) & 0xFu]) * sc;
            sw_dst[2] = half4(s_lut[(w1 >>  0) & 0xFu], s_lut[(w1 >>  4) & 0xFu], s_lut[(w1 >>  8) & 0xFu], s_lut[(w1 >> 12) & 0xFu]) * sc;
            sw_dst[3] = half4(s_lut[(w1 >> 16) & 0xFu], s_lut[(w1 >> 20) & 0xFu], s_lut[(w1 >> 24) & 0xFu], s_lut[(w1 >> 28) & 0xFu]) * sc;
        } else {
            device const char4* w_c4 = (device const char4*)w_swz32;
            device const char4* wp   = w_c4 + ((uint64_t)gid_x * 544u + kt) * 512u + (tid << 2);
            char4 v0 = wp[0], v1 = wp[1], v2 = wp[2], v3 = wp[3];
            float sc = float(g_col[kb + wk]) * (1.0f / 127.0f);
            sw_dst[0] = half4(half(float(v0.x)*sc), half(float(v0.y)*sc), half(float(v0.z)*sc), half(float(v0.w)*sc));
            sw_dst[1] = half4(half(float(v1.x)*sc), half(float(v1.y)*sc), half(float(v1.z)*sc), half(float(v1.w)*sc));
            sw_dst[2] = half4(half(float(v2.x)*sc), half(float(v2.y)*sc), half(float(v2.z)*sc), half(float(v2.w)*sc));
            sw_dst[3] = half4(half(float(v3.x)*sc), half(float(v3.y)*sc), half(float(v3.z)*sc), half(float(v3.w)*sc));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 A[2]; simdgroup_half8x8 B[4];
            #pragma unroll
            for (uint i = 0; i < 2; ++i) simdgroup_load(A[i], &s_c[m_off + i * 8u][kk], 40, ulong2(0, 0), false);
            #pragma unroll
            for (uint j = 0; j < 4; ++j) simdgroup_load(B[j], &s_w[kk][n_off + j * 8u], 72, ulong2(0, 0), false);
            #pragma unroll
            for (uint i = 0; i < 2; ++i)
                #pragma unroll
                for (uint j = 0; j < 4; ++j)
                    simdgroup_multiply_accumulate(C[i][j], A[i], B[j], C[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* s_out = (threadgroup float*)(&s_w[sg * 8u][0]);
    #pragma unroll
    for (uint i = 0; i < 2; ++i) {
        #pragma unroll
        for (uint j = 0; j < 4; ++j) simdgroup_store(C[i][j], s_out + j * 8u, 32);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = lane; idx < 256u; idx += 32u) {
            uint om = idx >> 5; uint on = idx & 31u;
            uint gm = m_tg + m_off + i * 8u + om;
            if (gm < m_act) y_out[(uint64_t)gm * 5120u + (gid_x << 6) + n_off + on] = half(s_out[om * 32u + on]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void sph_wdown_prefill_swz32_u4(
    device const half* c_in    [[buffer(0)]],
    device const uint* w_swz32 [[buffer(1)]],
    device const half* g_swz32 [[buffer(2)]],
    device half*       y_out   [[buffer(3)]],
    constant uint&     m_act   [[buffer(4)]],
    uint2 tid_xy [[thread_position_in_threadgroup]],
    uint2 tgp_xy [[threadgroup_position_in_grid]]
) {
    alignas(16) threadgroup half s_c[32][40]; alignas(16) threadgroup half s_w[32][72]; threadgroup half s_lut[16];
    sph_wdown_prefill_core<false>(c_in, w_swz32, g_swz32, y_out, m_act, tid_xy, tgp_xy, s_c, s_w, s_lut);
}

kernel void sph_wdown_prefill_swz32_i8(
    device const half* c_in    [[buffer(0)]],
    device const uint* w_swz32 [[buffer(1)]],
    device const half* g_swz32 [[buffer(2)]],
    device half*       y_out   [[buffer(3)]],
    constant uint&     m_act   [[buffer(4)]],
    uint2 tid_xy [[thread_position_in_threadgroup]],
    uint2 tgp_xy [[threadgroup_position_in_grid]]
) {
    alignas(16) threadgroup half s_c[32][40]; alignas(16) threadgroup half s_w[32][72]; threadgroup half s_lut[16];
    sph_wdown_prefill_core<true>(c_in, w_swz32, g_swz32, y_out, m_act, tid_xy, tgp_xy, s_c, s_w, s_lut);
}

// `grid = (80, M, 1), tg = (64, 1, 1)`
kernel void rot64_add_f16(
    device const half* y_had [[buffer(0)]],
    device half*       h_io  [[buffer(1)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint  lid [[thread_index_in_threadgroup]]
) {
    uint64_t off = (uint64_t)tgp.y * 5120u + tgp.x * 64u;
    threadgroup float s64[64];
    float y = fwht64_shuffle(float(y_had[off + lid]), s64, lid);
    h_io[off + lid] = half(float(h_io[off + lid]) + float(half(y)));
}

// ============================================================================
// 6. DIRECT-INDEXED `k4v4_h256_s63` SPHERICAL TIERED-KV + `CAT(0) v2` 2-POLE 32-TOK (`m_H`)
//    (`H_q = 24, H_kv = 4, GQA = 6, HD = 256, FULL_O_DIM = 6144, RING = 1024`)
// ============================================================================
// `grid = (28, M, 1), tg = (256, 1, 1)`: `h = 0..23` Q heads, `h = 24..27` KV heads!
kernel void fullattn_qkv_prep_write_tkv(
    device const half*  qkv     [[buffer(0)]], // [M, 14336]
    device const float* qn      [[buffer(1)]], // [256]
    device const float* kn      [[buffer(2)]], // [256]
    device const float* cos_tbl [[buffer(3)]],
    device const float* sin_tbl [[buffer(4)]],
    device half*        q_out   [[buffer(5)]], // [M, 24, 256] (raw RoPE'd)
    device half*        q_rot   [[buffer(6)]], // [M, 24, 256] (R_K256 rotated for Far k4v4!)
    device half*        gate_o  [[buffer(7)]], // [M, 6144]
    device half*        sink_k  [[buffer(8)]], // [4, 64, 256]
    device half*        sink_v  [[buffer(9)]], // [4, 64, 256]
    device half*        rec_k   [[buffer(10)]],// [4, 1024, 256]
    device half*        rec_v   [[buffer(11)]],// [4, 1024, 256]
    device uint*        k_code  [[buffer(12)]],// [4, max_seq, 32]
    device half*        k_sc    [[buffer(13)]],// [4, max_seq, 4]
    device uint*        v_code  [[buffer(14)]],// [4, max_seq, 32]
    device half*        v_sc    [[buffer(15)]],// [4, max_seq, 4]
    constant uint4&     pm      [[buffer(16)]],// (kv_pos_base, max_seq, rope_pos_base, 0)
    uint2 tgp [[threadgroup_position_in_grid]],
    uint  tid [[thread_index_in_threadgroup]]
) {
    uint h = tgp.x, m = tgp.y;
    uint kv_pos   = pm.x + m;
    uint max_seq  = pm.y;
    uint rope_pos = pm.z + m;
    uint64_t qkv_base = (uint64_t)m * 14336u;

    threadgroup float vals[256];
    threadgroup float v_sh[256];
    threadgroup float red[8];

    bool is_q = (h < 24u);
    uint hkv  = is_q ? 0u : (h - 24u);
    uint64_t in_off = is_q ? (qkv_base + (uint64_t)h * 512u) : (qkv_base + 12288u + (uint64_t)hkv * 256u);
    device const float* nw = is_q ? qn : kn;

    float v = float(qkv[in_off + tid]);
    float s = simd_sum(v * v);
    if ((tid & 31u) == 0u) red[tid >> 5] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) red[0] = rsqrt((red[0]+red[1]+red[2]+red[3]+red[4]+red[5]+red[6]+red[7]) * (1.0f/256.0f) + 1e-6f);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float xn = v * red[0] * nw[tid];
    vals[tid] = xn;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u) {
        float c  = cos_tbl[(uint64_t)rope_pos * 64u + tid];
        float sn = sin_tbl[(uint64_t)rope_pos * 64u + tid];
        float partner = (tid < 32u) ? (-vals[tid + 32u]) : vals[tid - 32u];
        xn = xn * c + partner * sn;
    }
    half xh = half(xn);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    vals[tid] = float(xh);

    if (is_q) {
        uint64_t q_dst = ((uint64_t)m * 24u + h) * 256u;
        q_out[q_dst + tid] = xh;
        float g = float(qkv[in_off + 256u + tid]);
        gate_o[(uint64_t)m * 6144u + h * 256u + tid] = half(1.0f / (1.0f + exp(-g)));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 32u) {
            float q8[8];
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) q8[j] = vals[tid * 8u + j];
            rk_h64_paley192_warp(q8, tid);
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) q_rot[q_dst + tid * 8u + j] = half(q8[j]);
        }
    } else {
        half vh = qkv[qkv_base + 13312u + (uint64_t)hkv * 256u + tid];
        v_sh[tid] = float(vh);
        uint rslot = kv_pos & 1023u;
        uint64_t r_dst = ((uint64_t)hkv * 1024u + rslot) * 256u + tid;
        rec_k[r_dst] = xh;
        rec_v[r_dst] = vh;
        if (kv_pos < 64u) {
            uint64_t s_dst = ((uint64_t)hkv * 64u + kv_pos) * 256u + tid;
            sink_k[s_dst] = xh;
            sink_v[s_dst] = vh;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint64_t tok_idx = (uint64_t)hkv * max_seq + kv_pos;
        uint warp = tid >> 5, lane = tid & 31u;
        if (warp == 0u) {
            float k8[8];
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) k8[j] = vals[lane * 8u + j];
            rk_h64_paley192_warp(k8, lane);
            quant_pack_s63_warp(k8, k_code + tok_idx * 32u, k_sc + tok_idx * 4u, lane);
        } else if (warp == 1u) {
            float v8[8];
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) v8[j] = v_sh[lane * 8u + j];
            r256_warp(v8, C_SV256, lane);
            quant_pack_s63_warp(v8, v_code + tok_idx * 32u, v_sc + tok_idx * 4u, lane);
        }
    }
}

// `M103` Exact Dominator KV-Only Writer (`grid = (4, M, 1), tg = (256, 1, 1)`) for MTP Prefill (`0.0` ULP exact!)
kernel void fullattn_kv_only_write_tkv(
    device const half*  kv_in   [[buffer(0)]], // [M, 2048]
    device const float* kn      [[buffer(1)]], // [256]
    device const float* cos_tbl [[buffer(2)]],
    device const float* sin_tbl [[buffer(3)]],
    device half*        sink_k  [[buffer(4)]],
    device half*        sink_v  [[buffer(5)]],
    device half*        rec_k   [[buffer(6)]],
    device half*        rec_v   [[buffer(7)]],
    device uint*        k_code  [[buffer(8)]],
    device half*        k_sc    [[buffer(9)]],
    device uint*        v_code  [[buffer(10)]],
    device half*        v_sc    [[buffer(11)]],
    constant uint4&     pm      [[buffer(12)]],// (kv_pos_base, max_seq, rope_pos_base, 0)
    uint2 tgp [[threadgroup_position_in_grid]],
    uint  tid [[thread_index_in_threadgroup]]
) {
    uint hkv = tgp.x, m = tgp.y;
    uint kv_pos   = pm.x + m;
    uint max_seq  = pm.y;
    uint rope_pos = pm.z + m;
    uint64_t kv_base = (uint64_t)m * 2048u;

    threadgroup float vals[256];
    threadgroup float v_sh[256];
    threadgroup float red[8];

    float v = float(kv_in[kv_base + hkv * 256u + tid]);
    float s = simd_sum(v * v);
    if ((tid & 31u) == 0u) red[tid >> 5] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) red[0] = rsqrt((red[0]+red[1]+red[2]+red[3]+red[4]+red[5]+red[6]+red[7]) * (1.0f/256.0f) + 1e-6f);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float xn = v * red[0] * kn[tid];
    vals[tid] = xn;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u) {
        float c  = cos_tbl[(uint64_t)rope_pos * 64u + tid];
        float sn = sin_tbl[(uint64_t)rope_pos * 64u + tid];
        float partner = (tid < 32u) ? (-vals[tid + 32u]) : vals[tid - 32u];
        xn = xn * c + partner * sn;
    }
    half xh = half(xn);
    half vh = kv_in[kv_base + 1024u + hkv * 256u + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    vals[tid] = float(xh);
    v_sh[tid] = float(vh);

    uint rslot = kv_pos & 1023u;
    uint64_t r_dst = ((uint64_t)hkv * 1024u + rslot) * 256u + tid;
    rec_k[r_dst] = xh;
    rec_v[r_dst] = vh;
    if (kv_pos < 64u) {
        uint64_t s_dst = ((uint64_t)hkv * 64u + kv_pos) * 256u + tid;
        sink_k[s_dst] = xh;
        sink_v[s_dst] = vh;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint64_t tok_idx = (uint64_t)hkv * max_seq + kv_pos;
    uint warp = tid >> 5, lane = tid & 31u;
    if (warp == 0u) {
        float k8[8];
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) k8[j] = vals[lane * 8u + j];
        rk_h64_paley192_warp(k8, lane);
        quant_pack_s63_warp(k8, k_code + tok_idx * 32u, k_sc + tok_idx * 4u, lane);
    } else if (warp == 1u) {
        float v8[8];
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) v8[j] = v_sh[lane * 8u + j];
        r256_warp(v8, C_SV256, lane);
        quant_pack_s63_warp(v8, v_code + tok_idx * 32u, v_sc + tok_idx * 4u, lane);
    }
}

// Builds `CAT(0) v2` 2-Pole Hyperbolic Barycenters `(m_H_left[0..31], m_H_right[32..63])`
// in raw `NoPE-192 [64..255]` from exact FP16 `sink_k` (`blk==0`) or `rec_k` (`blk>=1`)!
// Half the dilution of 1-Pole (32 tok/pole vs 64), ZERO Quest Min/Max outlier inflation!
// `grid = (build_cnt, 4, 1), tg = (192, 1, 1)`
kernel void cat0_build_poles_ring(
    device const half* sink_k     [[buffer(0)]],
    device const half* rec_k      [[buffer(1)]],
    device half*       cat0_poles [[buffer(2)]], // [4, max_blks, 2, 192]
    constant uint4&    cfg        [[buffer(3)]], // (blk_start, max_blks, 0, 0)
    uint2 tgp [[threadgroup_position_in_grid]],
    uint  tid [[thread_index_in_threadgroup]]
) {
    uint blk = cfg.x + tgp.x, hkv = tgp.y;
    uint max_blks = cfg.y;

    threadgroup float c_sh[192];
    threadgroup float gam_sh[32];
    threadgroup float red_val[1];

    uint64_t dst = ((uint64_t)hkv * max_blks + blk) * 384u;

    for (uint half_i = 0u; half_i < 2u; ++half_i) {
        uint t_off = half_i * 32u;

        // Pass 1: Euclidean mean c_sh[0..191] over 32 tokens
        float sum_d = 0.0f;
        if (blk == 0u) {
            uint64_t sb = (uint64_t)hkv * 64u * 256u + 64u;
            for (uint t = 0u; t < 32u; ++t) sum_d += float(sink_k[sb + (t_off + t) * 256u + tid]);
        } else {
            uint64_t rb = (uint64_t)hkv * 1024u * 256u + 64u;
            uint p0 = blk * 64u + t_off;
            for (uint t = 0u; t < 32u; ++t) sum_d += float(rec_k[rb + ((p0 + t) & 1023u) * 256u + tid]);
        }
        c_sh[tid] = sum_d * (1.0f / 32.0f);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Pass 2: Lorentz weights gamma_t over 32 tokens (fits in 1 single SIMD warp!)
        if (tid < 32u) {
            device const half* kt = (blk == 0u)
                ? (sink_k + ((uint64_t)hkv * 64u + (t_off + tid)) * 256u + 64u)
                : (rec_k  + ((uint64_t)hkv * 1024u + ((blk * 64u + t_off + tid) & 1023u)) * 256u + 64u);
            float n2 = 0.0f;
            for (uint d = 0u; d < 192u; ++d) {
                float r = float(kt[d]) - c_sh[d];
                n2 = fma(r, r, n2);
            }
            float max_n2 = fmax(simd_max(n2), 1e-12f);
            float u_n2 = fmin(n2 * ((0.96f * 0.96f) / max_n2), 0.999f);
            float g = rsqrt(1.0f - u_n2);
            gam_sh[tid] = g;
            float sum_g = simd_sum(g);
            if (tid == 0u) red_val[0] = 1.0f / fmax(sum_g, 1e-12f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Pass 3: Hyperbolic barycenter m_H for this 32-token half-block
        float inv_sum_g = red_val[0];
        float acc_d = 0.0f;
        if (blk == 0u) {
            uint64_t sb = (uint64_t)hkv * 64u * 256u + 64u;
            for (uint t = 0u; t < 32u; ++t) acc_d = fma(gam_sh[t], float(sink_k[sb + (t_off + t) * 256u + tid]), acc_d);
        } else {
            uint64_t rb = (uint64_t)hkv * 1024u * 256u + 64u;
            uint p0 = blk * 64u + t_off;
            for (uint t = 0u; t < 32u; ++t) acc_d = fma(gam_sh[t], float(rec_k[rb + ((p0 + t) & 1023u) * 256u + tid]), acc_d);
        }
        cat0_poles[dst + half_i * 192u + tid] = half(acc_d * inv_sum_g);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 1) Prefill Query Pooler (`Tc > 4` -> `4` sub-chunk queries, with `s_q == 3` = exact last query `Tc - 1`!):
//    `grid = (24, 4, 1), tg = (192, 1, 1)`
kernel void cat0_pool_q4(
    device const half* q_in   [[buffer(0)]], // [Tc, 24, 256]
    device half*       q_pool [[buffer(1)]], // [4, 24, 256]
    constant uint&     Tc     [[buffer(2)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint  tid [[thread_index_in_threadgroup]]
) {
    uint h_q = tgp.x, s_q = tgp.y;
    uint d   = 64u + tid;
    uint64_t dst = ((uint64_t)s_q * 24u + h_q) * 256u + d;
    if (s_q == 3u || Tc <= 4u) {
        uint t_idx = (s_q == 3u) ? (Tc - 1u) : min(s_q, Tc - 1u);
        q_pool[dst] = q_in[((uint64_t)t_idx * 24u + h_q) * 256u + d];
        return;
    }
    uint rem = Tc - 1u;
    uint t0  = (s_q * rem) / 3u;
    uint t1  = max(t0 + 1u, ((s_q + 1u) * rem) / 3u);
    float sum_q = 0.0f;
    for (uint t = t0; t < t1; ++t) {
        sum_q += float(q_in[((uint64_t)t * 24u + h_q) * 256u + d]);
    }
    q_pool[dst] = half(sum_q * (1.0f / float(t1 - t0)));
}

// 2) 40-Core Parallel `CAT(0)` Pole Dot-Product Scorer (`reads each pole ONCE from DRAM!` -> `12,000x` less BW at 256K!):
//    `grid = (ceil((max_n_blks - 1) / 64), 4, 1), tg = (64, 1, 1)`
//    `cfg = (max_n_blks, max_blks, M_q, 0)` where `M_q in 1..4`!
kernel void cat0_dots_parallel(
    device const half* q_src      [[buffer(0)]], // [M_q, 24, 256]
    device const half* cat0_poles [[buffer(1)]], // [4, max_blks, 192]
    device float*      sc_buf     [[buffer(2)]], // [4, 4, 6, max_blks]
    constant uint4&    cfg        [[buffer(3)]], // (max_n_blks, max_blks, M_q, 0)
    uint2 tgp [[threadgroup_position_in_grid]],
    uint  tid [[thread_index_in_threadgroup]]
) {
    uint blk_tg = tgp.x, hkv = tgp.y;
    uint max_n_blks = cfg.x, max_blks = cfg.y, M_q = cfg.z;
    uint n_qv = M_q * 6u;

    alignas(8) threadgroup half q_sh[24][192];
    uint tot_elems = n_qv * 192u;
    for (uint idx = tid; idx < tot_elems; idx += 64u) {
        uint qv  = idx / 192u;
        uint d   = idx - qv * 192u;
        uint m_q = qv / 6u;
        uint g   = qv - m_q * 6u;
        q_sh[qv][d] = q_src[((uint64_t)m_q * 24u + (hkv * 6u + g)) * 256u + 64u + d];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint b = 1u + blk_tg * 64u + tid;
    if (b >= max_n_blks) return;

    float acc0[24], acc1[24];
    for (uint qv = 0u; qv < 24u; ++qv) { acc0[qv] = 0.0f; acc1[qv] = 0.0f; }

    uint64_t p_off = ((uint64_t)hkv * max_blks + b) * 384u;
    device const half4* p0_4 = (device const half4*)(cat0_poles + p_off);
    device const half4* p1_4 = (device const half4*)(cat0_poles + p_off + 192u);
    for (uint j4 = 0u; j4 < 48u; ++j4) {
        float4 v0 = float4(p0_4[j4]);
        float4 v1 = float4(p1_4[j4]);
        uint d0 = j4 * 4u;
        for (uint qv = 0u; qv < n_qv; ++qv) {
            threadgroup const half4* q4 = (threadgroup const half4*)(&q_sh[qv][d0]);
            float4 qv4 = float4(q4[0]);
            acc0[qv] = fma(qv4.x, v0.x, fma(qv4.y, v0.y, fma(qv4.z, v0.z, fma(qv4.w, v0.w, acc0[qv]))));
            acc1[qv] = fma(qv4.x, v1.x, fma(qv4.y, v1.y, fma(qv4.z, v1.z, fma(qv4.w, v1.w, acc1[qv]))));
        }
    }

    for (uint qv = 0u; qv < n_qv; ++qv) {
        uint m_q = qv / 6u;
        uint g   = qv - m_q * 6u;
        sc_buf[(((uint64_t)m_q * 4u + hkv) * 6u + g) * max_blks + b] = fmax(acc0[qv], acc1[qv]) * 0.0625f;
    }
}

// 3) Per-Token (`is_prefill == 0`, `grid = (4, M_act, 1)`) or Chunk (`is_prefill == 1`, `grid = (4, 1, 1)`)
//    Fair Round-Robin Top-64 Block Selector (ZERO GQA Head Starvation, 100% Unique Blocks)!
//    `cfg = (pos_base_or_nblks, max_blks, is_prefill, 0)`
kernel void cat0_softmax_top16(
    device const float* sc_buf   [[buffer(0)]], // [4, 4, 6, max_blks]
    device float*       best_sc  [[buffer(1)]], // [4, 4, max_blks] (used as taken mask: 0=free, 1=picked)
    device int*         top_blks [[buffer(2)]], // [4, 4, 64]
    constant uint4&     cfg      [[buffer(3)]], // (pos_base_or_nblks, max_blks, is_prefill, 0)
    uint2 tgp [[threadgroup_position_in_grid]],
    uint  tid [[thread_index_in_threadgroup]]
) {
    uint hkv = tgp.x, m_out = tgp.y;
    uint max_blks = cfg.y, is_prefill = cfg.z;

    uint n_blks = 0u;
    if (is_prefill == 0u) {
        uint pos_m    = cfg.x + m_out;
        uint seq_m    = pos_m + 1u;
        uint recent_m = (seq_m > 768u) ? ((pos_m - 256u) & ~63u) : 0u;
        n_blks = recent_m >> 6;
        if (n_blks <= 65u) return;
    } else {
        n_blks = cfg.x;
        if (n_blks <= 65u) return;
    }

    device float* taken = best_sc  + ((uint64_t)m_out * 4u + hkv) * max_blks;
    device int*   top   = top_blks + (m_out * 4u + hkv) * 64u;

    for (uint b = tid; b < n_blks; b += 256u) taken[b] = 0.0f;
    if (tid == 0u) taken[0] = 1.0f;
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    threadgroup float sv[256];
    threadgroup int   si[256];

    for (uint k = 0u; k < 64u; ++k) {
        uint m_q = m_out;
        uint g   = k % 6u;
        if (is_prefill != 0u) {
            uint qv = k % 24u;
            m_q = 3u - (qv / 6u);
            g   = qv % 6u;
        }
        device const float* sc = sc_buf + (((uint64_t)m_q * 4u + hkv) * 6u + g) * max_blks;

        float lv = -1e30f; int li = 2147483647;
        for (uint b = 1u + tid; b < n_blks; b += 256u) {
            if (taken[b] == 0.0f) {
                float v = sc[b];
                if (v > lv || (v == lv && (int)b < li)) { lv = v; li = (int)b; }
            }
        }
        sv[tid] = lv; si[tid] = li;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 128u; s > 0u; s >>= 1u) {
            if (tid < s) {
                if (sv[tid + s] > sv[tid] || (sv[tid + s] == sv[tid] && si[tid + s] < si[tid])) {
                    sv[tid] = sv[tid + s]; si[tid] = si[tid + s];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0u) {
            int best_b = si[0];
            if (best_b >= 1 && (uint)best_b < n_blks) {
                top[k] = best_b;
                taken[best_b] = 1.0f;
            } else {
                top[k] = 1;
            }
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }
}

// A) Far `k4v4_h256_s63` Split-K=16 (`sp = 0..15` of 20 splits!):
//    `grid = (4, 16, M), tg = (32, 6, 1)`, `cfg = (pos_base, max_seq, cat0_flag, 0)`
//    Computes exact per-token `pos_m = pos_base + m` partition and reads `top_blks[m, kv_h, 0..15]`!
kernel void fullattn_far_k4v4_gqa6(
    device const half* q_rot    [[buffer(0)]], // [M, 24, 256]
    device const uint* k_code   [[buffer(1)]], // [4, max_seq, 32]
    device const half* k_sc     [[buffer(2)]], // [4, max_seq, 4]
    device const uint* v_code   [[buffer(3)]], // [4, max_seq, 32]
    device const half* v_sc     [[buffer(4)]], // [4, max_seq, 4]
    device const int*  top_blks [[buffer(5)]], // [4, 4, 16]
    device float*      pm       [[buffer(6)]], // [M * 24 * 20]
    device float*      pl       [[buffer(7)]], // [M * 24 * 20]
    device float*      pacc     [[buffer(8)]], // [M * 24 * 20 * 256]
    constant uint4&    cfg      [[buffer(9)]], // (pos_base, max_seq, cat0_flag, 0)
    uint3 tgp [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]
) {
    uint kv_h = tgp.x, sp = tgp.y, m = tgp.z;
    uint lane = lid.x, g_i = lid.y;
    uint h_q  = kv_h * 6u + g_i;

    uint pos_m      = cfg.x + m;
    uint max_seq    = cfg.y;
    uint cat0_flag  = cfg.z;
    uint seq_m      = pos_m + 1u;
    uint recent_m   = (seq_m > 768u) ? ((pos_m - 256u) & ~63u) : 0u;
    uint n_blks_m   = recent_m >> 6;
    uint n_far_blks = (n_blks_m > 0u) ? (n_blks_m - 1u) : 0u;
    uint use_cat0   = (cat0_flag != 0u && n_far_blks > 64u) ? 1u : 0u;
    uint v_tot      = (n_far_blks == 0u) ? 0u : ((use_cat0 != 0u) ? 4096u : (n_far_blks * 64u));

    uint chunk   = (v_tot + 15u) / 16u;
    uint v_start = sp * chunk;
    uint v_end   = min(v_tot, v_start + chunk);

    uint out_idx = (m * 24u + h_q) * 20u + sp;
    uint out_off = out_idx * 256u + lane * 8u;
    if (v_start >= v_end) {
        if (lane == 0u) { pm[out_idx] = -1e30f; pl[out_idx] = 0.0f; }
        for (uint j = 0u; j < 8u; ++j) pacc[out_off + j] = 0.0f;
        return;
    }

    threadgroup float s_lut[16];
    alignas(16) threadgroup half  k_sh[6][256];
    alignas(16) threadgroup half  v_sh[6][256];
    if (g_i == 0u && lane < 16u) s_lut[lane] = C_LUT_F[lane];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float q8[8], acc8[8];
    uint sh_off = lane * 8u, grp = lane >> 3;
    uint64_t q_off = ((uint64_t)m * 24u + h_q) * 256u + sh_off;
    for (uint j = 0u; j < 8u; ++j) { q8[j] = float(q_rot[q_off + j]); acc8[j] = 0.0f; }

    float m_cur = -1e30f, l_cur = 0.0f;
    constexpr float SM_LOG2E = 0.0625f * 1.4426950408889634f;
    uint64_t kv_base = (uint64_t)kv_h * max_seq;
    device const int* my_top = top_blks + (m * 4u + kv_h) * 64u;

    for (uint v0 = v_start; v0 < v_end; v0 += 6u) {
        uint v_me = v0 + g_i;
        if (v_me < v_end) {
            uint t_phys = (use_cat0 != 0u)
                ? (((uint)my_top[v_me >> 6] << 6) + (v_me & 63u))
                : (64u + v_me);
            uint64_t tok_idx = kv_base + t_phys;
            uint pk = k_code[tok_idx * 32u + lane];
            float ksc = float(k_sc[tok_idx * 4u + grp]);
            uint pv = v_code[tok_idx * 32u + lane];
            float vsc = float(v_sc[tok_idx * 4u + grp]);
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                k_sh[g_i][sh_off + j] = half(s_lut[(pk >> (j * 4u)) & 0xFu] * ksc);
                v_sh[g_i][sh_off + j] = half(s_lut[(pv >> (j * 4u)) & 0xFu] * vsc);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint n_b = min(6u, v_end - v0);
        float sc_b[6], m_b = -1e30f;
        for (uint b = 0u; b < n_b; ++b) {
            float d = 0.0f;
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) d = fma(float(k_sh[b][sh_off + j]), q8[j], d);
            float sc = simd_sum(d) * SM_LOG2E;
            sc_b[b] = sc;
            m_b = fmax(m_b, sc);
        }
        float m_new = fmax(m_cur, m_b);
        float alpha = (m_cur > -1e29f) ? fast::exp2(m_cur - m_new) : 0.0f;
        l_cur *= alpha;
        for (uint j = 0u; j < 8u; ++j) acc8[j] *= alpha;
        m_cur = m_new;
        for (uint b = 0u; b < n_b; ++b) {
            float p = fast::exp2(sc_b[b] - m_cur);
            l_cur += p;
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) acc8[j] = fma(float(v_sh[b][sh_off + j]), p, acc8[j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Rotate `acc8` back from `R_V256` Hadamard space to raw value space in registers!
    r256_warp(acc8, C_SV256, lane);

    constexpr float LN2 = 0.6931471805599453f;
    if (lane == 0u) {
        pm[out_idx] = (m_cur > -1e29f) ? (m_cur * LN2) : -1e30f;
        pl[out_idx] = l_cur;
    }
    for (uint j = 0u; j < 8u; ++j) pacc[out_off + j] = acc8[j];
}

// B) Hot Exact FP16 Split-4 (`sp = 16..19` of 20 splits!):
//    Covers `Sink [0..min(64, seq_len)-1]` + `Recent [recent_start .. seq_len - 1]` (or `[0..seq_len-1]` when `recent_start == 0`!)
//    `grid = (4, 4, M), tg = (32, 6, 1)`, `cfg = (pos_base, recent_start, 0, 0)`
kernel void fullattn_hot_f16_gqa6(
    device const half* q_in   [[buffer(0)]], // [M, 24, 256]
    device const half* sink_k [[buffer(1)]], // [4, 64, 256]
    device const half* sink_v [[buffer(2)]], // [4, 64, 256]
    device const half* rec_k  [[buffer(3)]], // [4, 1024, 256]
    device const half* rec_v  [[buffer(4)]], // [4, 1024, 256]
    device float*      pm     [[buffer(5)]], // [M * 24 * 20]
    device float*      pl     [[buffer(6)]], // [M * 24 * 20]
    device float*      pacc   [[buffer(7)]], // [M * 24 * 20 * 256]
    constant uint4&    cfg    [[buffer(8)]], // (pos_base, recent_start, 0, 0)
    uint3 tgp [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]
) {
    uint kv_h = tgp.x, hsp = tgp.y, m = tgp.z;
    uint lane = lid.x, g_i = lid.y;
    uint h_q  = kv_h * 6u + g_i;
    uint sp   = 16u + hsp;

    uint pos_m        = cfg.x + m;
    uint seq_len      = pos_m + 1u;
    uint recent_start = (seq_len > 768u) ? ((pos_m - 256u) & ~63u) : 0u;
    uint n_sink       = (recent_start == 0u) ? min(64u, seq_len) : 64u;
    uint r_beg        = (recent_start == 0u) ? 64u : recent_start;
    uint n_rec        = (seq_len > r_beg) ? (seq_len - r_beg) : 0u;
    uint v_tot        = n_sink + n_rec;

    uint chunk   = (v_tot + 3u) / 4u;
    uint v_start = hsp * chunk;
    uint v_end   = min(v_tot, v_start + chunk);

    uint out_idx = (m * 24u + h_q) * 20u + sp;
    uint out_off = out_idx * 256u + lane * 8u;
    if (v_start >= v_end) {
        if (lane == 0u) { pm[out_idx] = -1e30f; pl[out_idx] = 0.0f; }
        for (uint j = 0u; j < 8u; ++j) pacc[out_off + j] = 0.0f;
        return;
    }

    float q8[8], acc8[8];
    uint sh_off = lane * 8u;
    uint64_t q_off = ((uint64_t)m * 24u + h_q) * 256u + sh_off;
    for (uint j = 0u; j < 8u; ++j) { q8[j] = float(q_in[q_off + j]); acc8[j] = 0.0f; }

    float m_cur = -1e30f, l_cur = 0.0f;
    constexpr float SM_LOG2E = 0.0625f * 1.4426950408889634f;
    alignas(16) threadgroup half k_sh[6][256];
    alignas(16) threadgroup half v_sh[6][256];

    for (uint v0 = v_start; v0 < v_end; v0 += 6u) {
        uint v_me = v0 + g_i;
        if (v_me < v_end) {
            if (v_me < n_sink) {
                uint64_t s_off = ((uint64_t)kv_h * 64u + v_me) * 256u + sh_off;
                *(threadgroup uint4*)(&k_sh[g_i][sh_off]) = *(device const uint4*)(sink_k + s_off);
                *(threadgroup uint4*)(&v_sh[g_i][sh_off]) = *(device const uint4*)(sink_v + s_off);
            } else {
                uint t_phys = r_beg + (v_me - n_sink);
                uint64_t r_off = ((uint64_t)kv_h * 1024u + (t_phys & 1023u)) * 256u + sh_off;
                *(threadgroup uint4*)(&k_sh[g_i][sh_off]) = *(device const uint4*)(rec_k + r_off);
                *(threadgroup uint4*)(&v_sh[g_i][sh_off]) = *(device const uint4*)(rec_v + r_off);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint n_b = min(6u, v_end - v0);
        float sc_b[6], m_b = -1e30f;
        for (uint b = 0u; b < n_b; ++b) {
            float d = 0.0f;
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) d = fma(float(k_sh[b][sh_off + j]), q8[j], d);
            float sc = simd_sum(d) * SM_LOG2E;
            sc_b[b] = sc;
            m_b = fmax(m_b, sc);
        }
        float m_new = fmax(m_cur, m_b);
        float alpha = (m_cur > -1e29f) ? fast::exp2(m_cur - m_new) : 0.0f;
        l_cur *= alpha;
        for (uint j = 0u; j < 8u; ++j) acc8[j] *= alpha;
        m_cur = m_new;
        for (uint b = 0u; b < n_b; ++b) {
            float p = fast::exp2(sc_b[b] - m_cur);
            l_cur += p;
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) acc8[j] = fma(float(v_sh[b][sh_off + j]), p, acc8[j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    constexpr float LN2 = 0.6931471805599453f;
    if (lane == 0u) {
        pm[out_idx] = (m_cur > -1e29f) ? (m_cur * LN2) : -1e30f;
        pl[out_idx] = l_cur;
    }
    for (uint j = 0u; j < 8u; ++j) pacc[out_off + j] = acc8[j];
}

// C) Merge 20 splits (`0..15` Far + `16..19` Hot) + Gate + Shuffle FWHT-64 -> `xr_out[M, 6144]`
//    `grid = (24, M, 1), tg = (256, 1, 1)`
kernel void fullattn_merge20_gate_rot64(
    device const float* pm     [[buffer(0)]], // [M * 24 * 20]
    device const float* pl     [[buffer(1)]], // [M * 24 * 20]
    device const float* pacc   [[buffer(2)]], // [M * 24 * 20 * 256]
    device const half*  gate_s [[buffer(3)]], // [M, 6144]
    device half*        xr_out [[buffer(4)]], // [M, 6144]
    uint2 tgp [[threadgroup_position_in_grid]],
    uint  tid [[thread_index_in_threadgroup]]
) {
    uint h = tgp.x, m = tgp.y;
    uint base_sp = (m * 24u + h) * 20u;
    float m_max = -1e30f;
    for (uint sp = 0u; sp < 20u; ++sp) m_max = fmax(m_max, pm[base_sp + sp]);
    float l_tot = 0.0f, acc = 0.0f;
    for (uint sp = 0u; sp < 20u; ++sp) {
        float m_sp = pm[base_sp + sp];
        if (m_sp > -1e29f) {
            float w = exp(m_sp - m_max);
            l_tot += pl[base_sp + sp] * w;
            acc = fma(pacc[(base_sp + sp) * 256u + tid], w, acc);
        }
    }
    uint64_t col = (uint64_t)m * 6144u + h * 256u + tid;
    float val = float(half((acc / fmax(l_tot, 1e-30f)) * float(gate_s[col])));

    threadgroup float sb[4][64];
    xr_out[col] = half(fwht64_shuffle(val, sb[tid >> 6], tid & 63u));
}

// D) Prefill Single-Pass Causal `k4v4 + CAT(0) + Hot FP16` GQA=6 Attention (`grid = (4, Tc, 1), tg = (32, 6, 1)`)
//    `cfg = (pos_base, max_seq, recent_start, n_far_toks)`, `use_cat0` in buffer(12)
kernel void fullattn_prefill_tkv_gqa6(
    device const half* q_in     [[buffer(0)]],  // [Tc, 24, 256]
    device const half* q_rot    [[buffer(1)]],  // [Tc, 24, 256]
    device const half* sink_k   [[buffer(2)]],
    device const half* sink_v   [[buffer(3)]],
    device const half* rec_k    [[buffer(4)]],
    device const half* rec_v    [[buffer(5)]],
    device const uint* k_code   [[buffer(6)]],
    device const half* k_sc     [[buffer(7)]],
    device const uint* v_code   [[buffer(8)]],
    device const half* v_sc     [[buffer(9)]],
    device const half* gate_s   [[buffer(10)]], // [Tc, 6144]
    device const int*  top_blks [[buffer(11)]], // [4, 16]
    device half*       att_out  [[buffer(12)]], // [Tc, 6144]
    constant uint4&    cfg      [[buffer(13)]], // (pos_base, max_seq, recent_start, n_far_toks)
    constant uint&     use_cat0 [[buffer(14)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint2 lid [[thread_position_in_threadgroup]]
) {
    uint kv_h = tgp.x, m = tgp.y;
    uint lane = lid.x, g_i = lid.y;
    uint h_q  = kv_h * 6u + g_i;

    uint pos_base = cfg.x, max_seq = cfg.y, recent_start = cfg.z, n_far_toks = cfg.w;
    uint seq_len  = pos_base + m + 1u;

    float q8[8], acc8[8];
    uint sh_off = lane * 8u, grp = lane >> 3;
    uint64_t q_off = ((uint64_t)m * 24u + h_q) * 256u + sh_off;
    for (uint j = 0u; j < 8u; ++j) acc8[j] = 0.0f;

    float m_cur = -1e30f, l_cur = 0.0f;
    constexpr float SM_LOG2E = 0.0625f * 1.4426950408889634f;
    threadgroup float s_lut[16];
    alignas(16) threadgroup half  k_sh[6][256];
    alignas(16) threadgroup half  v_sh[6][256];

    // Phase 1: Far `k4v4` tokens in `R_256` Hadamard space (if `n_far_toks > 0`)
    if (n_far_toks > 0u) {
        if (g_i == 0u && lane < 16u) s_lut[lane] = C_LUT_F[lane];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = 0u; j < 8u; ++j) q8[j] = float(q_rot[q_off + j]);

        uint64_t kv_base = (uint64_t)kv_h * max_seq;
        for (uint v0 = 0u; v0 < n_far_toks; v0 += 6u) {
            uint v_me = v0 + g_i;
            if (v_me < n_far_toks) {
                uint t_phys = (use_cat0 != 0u)
                    ? (((uint)top_blks[kv_h * 64u + (v_me >> 6)] << 6) + (v_me & 63u))
                    : (64u + v_me);
                uint64_t tok_idx = kv_base + t_phys;
                uint pk = k_code[tok_idx * 32u + lane];
                float ksc = float(k_sc[tok_idx * 4u + grp]);
                uint pv = v_code[tok_idx * 32u + lane];
                float vsc = float(v_sc[tok_idx * 4u + grp]);
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    k_sh[g_i][sh_off + j] = half(s_lut[(pk >> (j * 4u)) & 0xFu] * ksc);
                    v_sh[g_i][sh_off + j] = half(s_lut[(pv >> (j * 4u)) & 0xFu] * vsc);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint n_b = min(6u, n_far_toks - v0);
            float sc_b[6], m_b = -1e30f;
            for (uint b = 0u; b < n_b; ++b) {
                float d = 0.0f;
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) d = fma(float(k_sh[b][sh_off + j]), q8[j], d);
                float sc = simd_sum(d) * SM_LOG2E;
                sc_b[b] = sc;
                m_b = fmax(m_b, sc);
            }
            float m_new = fmax(m_cur, m_b);
            float alpha = (m_cur > -1e29f) ? fast::exp2(m_cur - m_new) : 0.0f;
            l_cur *= alpha;
            for (uint j = 0u; j < 8u; ++j) acc8[j] *= alpha;
            m_cur = m_new;
            for (uint b = 0u; b < n_b; ++b) {
                float p = fast::exp2(sc_b[b] - m_cur);
                l_cur += p;
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) acc8[j] = fma(float(v_sh[b][sh_off + j]), p, acc8[j]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        // Single linear inverse `R_V256` before continuing online softmax in raw FP16 space!
        r256_warp(acc8, C_SV256, lane);
    }

    // Phase 2: Exact FP16 Hot (`Sink [0..n_sink-1]` + `Recent [r_beg .. seq_len - 1]`)
    for (uint j = 0u; j < 8u; ++j) q8[j] = float(q_in[q_off + j]);
    uint n_sink = (recent_start == 0u) ? min(64u, seq_len) : 64u;
    uint r_beg  = (recent_start == 0u) ? 64u : recent_start;
    uint n_rec  = (seq_len > r_beg) ? (seq_len - r_beg) : 0u;
    uint h_tot  = n_sink + n_rec;

    for (uint v0 = 0u; v0 < h_tot; v0 += 6u) {
        uint v_me = v0 + g_i;
        if (v_me < h_tot) {
            if (v_me < n_sink) {
                uint64_t s_off = ((uint64_t)kv_h * 64u + v_me) * 256u + sh_off;
                *(threadgroup uint4*)(&k_sh[g_i][sh_off]) = *(device const uint4*)(sink_k + s_off);
                *(threadgroup uint4*)(&v_sh[g_i][sh_off]) = *(device const uint4*)(sink_v + s_off);
            } else {
                uint t_phys = r_beg + (v_me - n_sink);
                uint64_t r_off = ((uint64_t)kv_h * 1024u + (t_phys & 1023u)) * 256u + sh_off;
                *(threadgroup uint4*)(&k_sh[g_i][sh_off]) = *(device const uint4*)(rec_k + r_off);
                *(threadgroup uint4*)(&v_sh[g_i][sh_off]) = *(device const uint4*)(rec_v + r_off);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint n_b = min(6u, h_tot - v0);
        float sc_b[6], m_b = -1e30f;
        for (uint b = 0u; b < n_b; ++b) {
            float d = 0.0f;
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) d = fma(float(k_sh[b][sh_off + j]), q8[j], d);
            float sc = simd_sum(d) * SM_LOG2E;
            sc_b[b] = sc;
            m_b = fmax(m_b, sc);
        }
        float m_new = fmax(m_cur, m_b);
        float alpha = (m_cur > -1e29f) ? fast::exp2(m_cur - m_new) : 0.0f;
        l_cur *= alpha;
        for (uint j = 0u; j < 8u; ++j) acc8[j] *= alpha;
        m_cur = m_new;
        for (uint b = 0u; b < n_b; ++b) {
            float p = fast::exp2(sc_b[b] - m_cur);
            l_cur += p;
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) acc8[j] = fma(float(v_sh[b][sh_off + j]), p, acc8[j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float inv_l = 1.0f / fmax(l_cur, 1e-30f);
    uint64_t o_off = (uint64_t)m * 6144u + h_q * 256u + sh_off;
    for (uint j = 0u; j < 8u; ++j) {
        att_out[o_off + j] = half(acc8[j] * inv_l * float(gate_s[o_off + j]));
    }
}

// ============================================================================
// 7. 48-LAYER 100% FP32 GATED DELTANET (`DN_KH=16, DN_VH=48, GQA=3, DN_QKV=10240`)
//    Unified `M=1` / `Tc=256` + Rank-1 Minimal-Trace (`r_min`) Verify & Commit!
// ============================================================================
// `grid = (96, M, 1), tg = (128, 1, 1)`
kernel void dn_ab_proj_m1(
    device const float* x_in [[buffer(0)]], // [M, 5120]
    device const float* w_ab [[buffer(1)]], // [96, 5120]
    device float*       ab_o [[buffer(2)]], // [M, 96]
    uint2 tgp [[threadgroup_position_in_grid]],
    uint  tid [[thread_index_in_threadgroup]]
) {
    uint row_w = tgp.x, m = tgp.y;
    device const float* xp = x_in + (uint64_t)m * 5120u;
    device const float* wp = w_ab + (uint64_t)row_w * 5120u;
    float s = 0.0f;
    for (uint k = tid; k < 5120u; k += 128u) s = fma(xp[k], wp[k], s);
    float sg = simd_sum(s);
    threadgroup float red[4];
    if ((tid & 31u) == 0u) red[tid >> 5] = sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) ab_o[(uint64_t)m * 96u + row_w] = red[0] + red[1] + red[2] + red[3];
}

// `BM = 32, BN = 16`, `grid = (6, ceil(Tc/32), 1), tg = (32, 4, 1)` (`6 * 16 = 96`, `160 * 32 = 5120`)
kernel void dn_ab_prefill_sgmm(
    device const float* x_in  [[buffer(0)]],
    device const float* w_ab  [[buffer(1)]],
    device float*       ab_o  [[buffer(2)]],
    constant uint&      m_act [[buffer(3)]],
    uint2 tid_xy [[thread_position_in_threadgroup]],
    uint2 tgp_xy [[threadgroup_position_in_grid]]
) {
    uint n_tg = tgp_xy.x * 16u, m_tg = tgp_xy.y * 32u;
    uint lane = tid_xy.x, sg = tid_xy.y, tid = sg * 32u + lane;
    uint sg_m = sg >> 1, sg_n = sg & 1u;
    uint m_off = sg_m * 16u, n_off = sg_n * 8u;

    threadgroup float s_x[32][36];
    threadgroup float s_w[16][36];
    simdgroup_float8x8 C[2];
    C[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    C[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint kt = 0u; kt < 160u; ++kt) {
        uint kb = kt * 32u;
        for (uint it = tid; it < 1024u; it += 128u) {
            uint xm = it >> 5; uint xk = it & 31u;
            uint gm = m_tg + xm;
            s_x[xm][xk] = (gm < m_act) ? x_in[(uint64_t)gm * 5120u + kb + xk] : 0.0f;
        }
        for (uint it = tid; it < 512u; it += 128u) {
            uint wn = it >> 5; uint wk = it & 31u;
            s_w[wn][wk] = w_ab[(uint64_t)(n_tg + wn) * 5120u + kb + wk];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_float8x8 A0, A1, B0;
            simdgroup_load(A0, &s_x[m_off + 0u][kk], 36, ulong2(0, 0), false);
            simdgroup_load(A1, &s_x[m_off + 8u][kk], 36, ulong2(0, 0), false);
            simdgroup_load(B0, &s_w[n_off][kk], 36, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(C[0], A0, B0, C[0]);
            simdgroup_multiply_accumulate(C[1], A1, B0, C[1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* s_out = &s_x[sg * 8u][0];
    #pragma unroll
    for (uint i = 0; i < 2; ++i) {
        simdgroup_store(C[i], s_out, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = lane; idx < 64u; idx += 32u) {
            uint om = idx >> 3; uint on = idx & 7u;
            uint gm = m_tg + m_off + i * 8u + om;
            if (gm < m_act) ab_o[(uint64_t)gm * 96u + n_tg + n_off + on] = s_out[om * 8u + on];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Unified In-Place 100% FP32 Conv4 + SiLU (`M = 1` Decode AND `Tc = 256` Prefill! `grid = (40, 1, 1), tg = (256, 1, 1)`)
kernel void dn_conv_silu_prefill(
    device const half*  qkvz      [[buffer(0)]], // [Tc, 16384]
    device float*       conv_hist [[buffer(1)]], // [3, 10240] FP32!
    device const float* cw        [[buffer(2)]], // [10240, 4] FP32!
    device float*       ca_out    [[buffer(3)]], // [Tc, 10240]
    constant uint&      Tc        [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= 10240u) return;
    float h0 = conv_hist[gid], h1 = conv_hist[10240u + gid], h2 = conv_hist[20480u + gid];
    float w0 = cw[gid*4u+0u], w1 = cw[gid*4u+1u], w2 = cw[gid*4u+2u], w3 = cw[gid*4u+3u];
    for (uint t = 0u; t < Tc; ++t) {
        float qv = float(qkvz[(uint64_t)t * 16384u + gid]);
        float co = h0 * w0 + h1 * w1 + h2 * w2 + qv * w3;
        ca_out[(uint64_t)t * 10240u + gid] = co / (1.0f + exp(-co));
        h0 = h1; h1 = h2; h2 = qv;
    }
    conv_hist[gid] = h0; conv_hist[10240u + gid] = h1; conv_hist[20480u + gid] = h2;
}

// Non-destructive Speculative 100% FP32 Conv4 + SiLU (`Kt = 2..4`, `grid = (40, 1, 1), tg = (256, 1, 1)`)
kernel void dn_conv_silu_verify_k(
    device const half*  qkvz      [[buffer(0)]],
    device const float* conv_hist [[buffer(1)]], // read-only!
    device const float* cw        [[buffer(2)]],
    device float*       ca_out    [[buffer(3)]],
    device float*       ch_stack  [[buffer(4)]], // [Kt, 30720] FP32!
    constant uint&      Kt        [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= 10240u) return;
    float h0 = conv_hist[gid], h1 = conv_hist[10240u + gid], h2 = conv_hist[20480u + gid];
    float w0 = cw[gid*4u+0u], w1 = cw[gid*4u+1u], w2 = cw[gid*4u+2u], w3 = cw[gid*4u+3u];
    for (uint t = 0u; t < Kt; ++t) {
        float qv = float(qkvz[(uint64_t)t * 16384u + gid]);
        float co = h0 * w0 + h1 * w1 + h2 * w2 + qv * w3;
        ca_out[(uint64_t)t * 10240u + gid] = co / (1.0f + exp(-co));
        h0 = h1; h1 = h2; h2 = qv;
        uint64_t ch_base = (uint64_t)t * 30720u + gid;
        ch_stack[ch_base]           = h0;
        ch_stack[ch_base + 10240u]  = h1;
        ch_stack[ch_base + 20480u]  = h2;
    }
}

// `grid = (48, M, 1), tg = (128, 1, 1)`, `kh = h / 3u` (`DN_GQA_REP = 3`!)
kernel void dn_prep_qk_db(
    device const float* ca_in    [[buffer(0)]],
    device const float* ab_in    [[buffer(1)]],
    device const float* dt_b     [[buffer(2)]],
    device const float* neg_expA [[buffer(3)]],
    device float*       qr_out   [[buffer(4)]],
    device float*       kr_out   [[buffer(5)]],
    device float*       vr_out   [[buffer(6)]],
    device float*       dec_out  [[buffer(7)]],
    device float*       bet_out  [[buffer(8)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint  tid [[thread_index_in_threadgroup]]
) {
    uint h = tgp.x, t = tgp.y, kh = h / 3u;
    uint64_t ca_row = (uint64_t)t * 10240u;
    float qv = ca_in[ca_row + kh * 128u + tid];
    float kv = ca_in[ca_row + 2048u + kh * 128u + tid];
    float vv = ca_in[ca_row + 4096u + h * 128u + tid];

    threadgroup float rq[4], rk[4];
    float sq = simd_sum(qv * qv), sk = simd_sum(kv * kv);
    if ((tid & 31u) == 0u) { rq[tid >> 5] = sq; rk[tid >> 5] = sk; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        rq[0] = rsqrt(rq[0]+rq[1]+rq[2]+rq[3] + 1e-6f) * 0.08838834764831845f;
        rk[0] = rsqrt(rk[0]+rk[1]+rk[2]+rk[3] + 1e-6f);
        float a_raw = ab_in[(uint64_t)t * 96u + h], b_raw = ab_in[(uint64_t)t * 96u + 48u + h];
        float xsp = a_raw + dt_b[h];
        float sp  = fmax(xsp, 0.0f) + log(1.0f + exp(-fabs(xsp)));
        dec_out[(uint64_t)t * 48u + h] = exp(neg_expA[h] * sp);
        bet_out[(uint64_t)t * 48u + h] = 1.0f / (1.0f + exp(-b_raw));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint64_t dst = ((uint64_t)t * 48u + h) * 128u + tid;
    qr_out[dst] = qv * rq[0];
    kr_out[dst] = kv * rk[0];
    vr_out[dst] = vv;
}

// Register-Resident `S[128, 128]` In-Place GDN Recurrence (`M = 1` AND `Tc = 256`, `grid = (4, 48, 1), tg = (128, 1, 1)`)
kernel void dn_recurrence_inplace(
    device float*       S_io [[buffer(0)]],
    device const float* qr   [[buffer(1)]],
    device const float* kr   [[buffer(2)]],
    device const float* vr   [[buffer(3)]],
    device const float* dec  [[buffer(4)]],
    device const float* bet  [[buffer(5)]],
    device float*       ot   [[buffer(6)]],
    constant uint&      Tc   [[buffer(7)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint  tid [[thread_index_in_threadgroup]]
) {
    uint tile_x = tgp.x, h = tgp.y;
    uint tx = tid & 31u, ty = tid >> 5;
    uint col_v = (tile_x << 5) + tx, r_base = ty << 5;
    uint s_base = h * 16384u + r_base * 128u + col_v;

    float s[32];
    for (uint r = 0u; r < 32u; ++r) s[r] = S_io[s_base + r * 128u];

    threadgroup float smem[4][32];
    threadgroup float k_sh[128];
    threadgroup float q_sh[128];

    for (uint t = 0u; t < Tc; ++t) {
        uint64_t sh_idx = (uint64_t)t * 48u + h;
        uint64_t v_off  = sh_idx * 128u;
        k_sh[tid] = kr[v_off + tid];
        q_sh[tid] = qr[v_off + tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float d = dec[sh_idx], b = bet[sh_idx];
        float p_kv = 0.0f;
        for (uint r = 0u; r < 32u; ++r) {
            float sr = s[r] * d;
            s[r] = sr;
            p_kv = fma(sr, k_sh[r_base + r], p_kv);
        }
        smem[ty][tx] = p_kv;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float kv = smem[0][tx] + smem[1][tx] + smem[2][tx] + smem[3][tx];
        float dv = (vr[v_off + col_v] - kv) * b;

        float p_ot = 0.0f;
        for (uint r = 0u; r < 32u; ++r) {
            float sr = fma(k_sh[r_base + r], dv, s[r]);
            s[r] = sr;
            p_ot = fma(sr, q_sh[r_base + r], p_ot);
        }
        smem[ty][tx] = p_ot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ty == 0u) ot[v_off + col_v] = smem[0][tx] + smem[1][tx] + smem[2][tx] + smem[3][tx];
    }

    for (uint r = 0u; r < 32u; ++r) S_io[s_base + r * 128u] = s[r];
}

// Rank-1 Minimal-Trace (`r_min`) Speculative Verify (`Kt = 2..4`, `0` matrix bytes written! `grid = (4, 48, 1), tg = (128, 1, 1)`)
kernel void dn_verify_recurrence_k(
    device const float* S0       [[buffer(0)]], // read-only!
    device const float* qr       [[buffer(1)]],
    device const float* kr       [[buffer(2)]],
    device const float* vr       [[buffer(3)]],
    device const float* dec      [[buffer(4)]],
    device const float* bet      [[buffer(5)]],
    device float*       dv_stack [[buffer(6)]], // [Kt, 48 * 128] (96 KiB vs 12 MiB!)
    device float*       ot       [[buffer(7)]],
    constant uint&      Kt       [[buffer(8)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint  tid [[thread_index_in_threadgroup]]
) {
    uint tile_x = tgp.x, h = tgp.y;
    uint tx = tid & 31u, ty = tid >> 5;
    uint col_v = (tile_x << 5) + tx, r_base = ty << 5;
    uint s_base = h * 16384u + r_base * 128u + col_v;

    float s[32];
    for (uint r = 0u; r < 32u; ++r) s[r] = S0[s_base + r * 128u];

    threadgroup float smem[4][32];
    threadgroup float k_sh[128];
    threadgroup float q_sh[128];

    for (uint t = 0u; t < Kt; ++t) {
        uint64_t sh_idx = (uint64_t)t * 48u + h;
        uint64_t v_off  = sh_idx * 128u;
        k_sh[tid] = kr[v_off + tid];
        q_sh[tid] = qr[v_off + tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float d = dec[sh_idx], b = bet[sh_idx];
        float p_kv = 0.0f;
        for (uint r = 0u; r < 32u; ++r) {
            float sr = s[r] * d;
            s[r] = sr;
            p_kv = fma(sr, k_sh[r_base + r], p_kv);
        }
        smem[ty][tx] = p_kv;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float kv = smem[0][tx] + smem[1][tx] + smem[2][tx] + smem[3][tx];
        float dv = (vr[v_off + col_v] - kv) * b;
        if (ty == 0u) dv_stack[v_off + col_v] = dv;

        float p_ot = 0.0f;
        for (uint r = 0u; r < 32u; ++r) {
            float sr = fma(k_sh[r_base + r], dv, s[r]);
            s[r] = sr;
            p_ot = fma(sr, q_sh[r_base + r], p_ot);
        }
        smem[ty][tx] = p_ot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ty == 0u) ot[v_off + col_v] = smem[0][tx] + smem[1][tx] + smem[2][tx] + smem[3][tx];
    }
}

// Bit-Exact Rank-1 GDN State Commit (`0..pick` steps + `30,720`-float `conv_hist` bijection across `24,576` threads!)
// `grid = (4, 48, 1), tg = (128, 1, 1)`
kernel void dn_commit_state(
    device float*       S_io      [[buffer(0)]],
    device const float* kr_stack  [[buffer(1)]],
    device const float* dv_stack  [[buffer(2)]],
    device const float* dec_stack [[buffer(3)]],
    device const float* ch_stack  [[buffer(4)]],
    device float*       ch_dst    [[buffer(5)]],
    constant uint&      pick      [[buffer(6)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint  tid [[thread_index_in_threadgroup]]
) {
    uint tile_x = tgp.x, h = tgp.y;
    uint tx = tid & 31u, ty = tid >> 5;
    uint col_v = (tile_x << 5) + tx, r_base = ty << 5;
    uint s_base = h * 16384u + r_base * 128u + col_v;

    uint g_lin = (h * 4u + tile_x) * 128u + tid; // 0..24575
    uint64_t ch_src = (uint64_t)pick * 30720u;
    ch_dst[g_lin] = ch_stack[ch_src + g_lin];
    if (g_lin < 6144u) ch_dst[24576u + g_lin] = ch_stack[ch_src + 24576u + g_lin];

    float s[32];
    for (uint r = 0u; r < 32u; ++r) s[r] = S_io[s_base + r * 128u];

    threadgroup float k_sh[128];
    for (uint t = 0u; t <= pick; ++t) {
        uint64_t sh_idx = (uint64_t)t * 48u + h;
        uint64_t v_off  = sh_idx * 128u;
        k_sh[tid] = kr_stack[v_off + tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float d  = dec_stack[sh_idx];
        float dv = dv_stack[v_off + col_v];
        #pragma unroll
        for (uint r = 0u; r < 32u; ++r) {
            s[r] = fma(k_sh[r_base + r], dv, s[r] * d);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint r = 0u; r < 32u; ++r) S_io[s_base + r * 128u] = s[r];
}

// `grid = (48, M, 1), tg = (128, 1, 1)` -> `xr_out[M, 6144]`
kernel void dn_post_gate_rot64(
    device const float* ot     [[buffer(0)]],
    device const half*  qkvz   [[buffer(1)]],
    device const float* la_n   [[buffer(2)]],
    device half*        xr_out [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint  tid [[thread_index_in_threadgroup]]
) {
    uint h = tgp.x, t = tgp.y;
    float v = ot[((uint64_t)t * 48u + h) * 128u + tid];
    threadgroup float red[4];
    float sq = simd_sum(v * v);
    if ((tid & 31u) == 0u) red[tid >> 5] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) red[0] = rsqrt((red[0]+red[1]+red[2]+red[3]) * (1.0f/128.0f) + 1e-6f);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float zf = float(qkvz[(uint64_t)t * 16384u + 10240u + h * 128u + tid]);
    float gated = float(half((v * red[0] * la_n[tid]) * (zf / (1.0f + exp(-zf)))));

    threadgroup float sb[2][64];
    xr_out[(uint64_t)t * 6144u + h * 128u + tid] = half(fwht64_shuffle(gated, sb[tid >> 6], tid & 63u));
}

// ============================================================================
// 8. MULTI-ROW 2-STAGE GPU ARGMAX (`M = 1..4`, `VOCAB = 248320`)
// ============================================================================
inline void tg_argmax_256(float best_v, int best_i, threadgroup float* sv, threadgroup int* si, uint tid) {
    sv[tid] = best_v; si[tid] = best_i;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) {
            if (sv[tid + s] > sv[tid] || (sv[tid + s] == sv[tid] && si[tid + s] < si[tid])) {
                sv[tid] = sv[tid + s]; si[tid] = si[tid + s];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// 8. FULLATTN GEODESIC IMPULSE-CRUISE ROTATION ON `||h|| = const` (`D = 5120`)
// ============================================================================
// grid = (n_rows, 1, 1), tg = (256, 1, 1) (20 elements/thread = 5120!)
// cfg.x = row_off (0 for all rows, Tc-1 for Clean Prefill Law G4 last token)
// cfg.y = per_row (0 => scalar (cs_buf[0], cs_buf[1]); 1 => per-row cs_buf[2*r..2*r+1])
kernel void geodesic_rotate_f16(
    device half*        h_io   [[buffer(0)]], // [M, 5120]
    device const float* u_vec  [[buffer(1)]], // [5120] unit direction
    device const float* cs_buf [[buffer(2)]], // [2] or [2 * n_rows]
    constant uint4&     cfg    [[buffer(3)]], // x = row_off, y = per_row
    uint tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    uint row    = cfg.x + tgp;
    uint cs_idx = (cfg.y != 0u) ? (tgp * 2u) : 0u;
    float c_th  = cs_buf[cs_idx];
    float s_th  = cs_buf[cs_idx + 1u];

    device half* h_row = h_io + (uint64_t)row * 5120u;
    float hv[20], uv[20];
    float sq_h = 0.0f;
    float dot_uh = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 20u; ++i) {
        uint c = tid + i * 256u;
        float h_val = float(h_row[c]);
        float u_val = u_vec[c];
        hv[i] = h_val;
        uv[i] = u_val;
        sq_h   = fma(h_val, h_val, sq_h);
        dot_uh = fma(u_val, h_val, dot_uh);
    }

    sq_h   = simd_sum(sq_h);
    dot_uh = simd_sum(dot_uh);
    threadgroup float sh_a[8];
    threadgroup float sh_b[8];
    uint lane = tid & 31u;
    uint wid  = tid >> 5;
    if (lane == 0u) { sh_a[wid] = sq_h; sh_b[wid] = dot_uh; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wid == 0u) {
        float va = (lane < 8u) ? sh_a[lane] : 0.0f;
        float vb = (lane < 8u) ? sh_b[lane] : 0.0f;
        va = simd_sum(va);
        vb = simd_sum(vb);
        if (lane == 0u) { sh_a[0] = va; sh_b[0] = vb; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float h_norm = fmax(sqrt(sh_a[0]), 1e-6f);
    float inv_hn = 1.0f / h_norm;
    float proj   = sh_b[0] * inv_hn;

    float sq_vp = 0.0f;
    float vp[20];
    #pragma unroll
    for (uint i = 0u; i < 20u; ++i) {
        float v = uv[i] - proj * (hv[i] * inv_hn);
        vp[i] = v;
        sq_vp = fma(v, v, sq_vp);
    }
    sq_vp = simd_sum(sq_vp);
    if (lane == 0u) sh_a[wid] = sq_vp;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wid == 0u) {
        float vc = (lane < 8u) ? sh_a[lane] : 0.0f;
        vc = simd_sum(vc);
        if (lane == 0u) sh_a[0] = vc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float vp_scale = (s_th * h_norm) / fmax(sqrt(sh_a[0]), 1e-6f);
    #pragma unroll
    for (uint i = 0u; i < 20u; ++i) {
        uint c = tid + i * 256u;
        h_row[c] = half(fma(c_th, hv[i], vp_scale * vp[i]));
    }
}

kernel void argmax_stage1(
    device const float* logits [[buffer(0)]],
    device float*       p_val  [[buffer(1)]],
    device int*         p_idx  [[buffer(2)]],
    constant uint&      n_v    [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint  tid [[thread_index_in_threadgroup]]
) {
    uint blk = tgp.x, m = tgp.y;
    device const float* lg = logits + (uint64_t)m * n_v;
    float best_v = -1e30f; int best_i = 0;
    for (uint i = blk * 256u + tid; i < n_v; i += 65536u) {
        float v = lg[i];
        if (v > best_v) { best_v = v; best_i = (int)i; }
    }
    threadgroup float sv[256]; threadgroup int si[256];
    tg_argmax_256(best_v, best_i, sv, si, tid);
    if (tid == 0u) { p_val[m * 256u + blk] = sv[0]; p_idx[m * 256u + blk] = si[0]; }
}

kernel void argmax_stage2(
    device const float* p_val   [[buffer(0)]],
    device const int*   p_idx   [[buffer(1)]],
    device int*         out_tok [[buffer(2)]],
    uint m   [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    threadgroup float sv[256]; threadgroup int si[256];
    tg_argmax_256(p_val[m * 256u + tid], p_idx[m * 256u + tid], sv, si, tid);
    if (tid == 0u) out_tok[m] = si[0];
}
""";
end

struct Cuckoo27BMetalPipelines
    lib::MTL.MTLLibraryInstance
    embed_lookup_rot64::PSO
    mtp_prep_fc_in_rot64::PSO
    copy_rows_5120_f16::PSO
    rms_rot64_only::PSO
    rms_rot64_f32_f16::PSO
    fused_res_rms_rot64::PSO
    rms_rot64_final::PSO
    rot64_f16::PSO
    sph_qmv_swz8_u4_m1::PSO
    sph_qmv_swz8_u4_m1_f32out::PSO
    sph_qmv_swz8_u4_m2::PSO
    sph_qmv_swz8_u4_m2_f32out::PSO
    sph_qmv_swz8_u4_m3::PSO
    sph_qmv_swz8_u4_m3_f32out::PSO
    sph_qmv_swz8_u4_m4::PSO
    sph_qmv_swz8_u4_m4_f32out::PSO
    sph_qmv_swz8_i8_m1::PSO
    sph_qmv_swz8_i8_m2::PSO
    sph_qmv_swz8_i8_m3::PSO
    sph_qmv_swz8_i8_m4::PSO
    sph_prefill_swz8_u4::PSO
    sph_prefill_swz8_i8::PSO
    swiglu_f16::PSO
    sph_wdown_swz32_u4_m1::PSO
    sph_wdown_swz32_u4_m2::PSO
    sph_wdown_swz32_u4_m3::PSO
    sph_wdown_swz32_u4_m4::PSO
    sph_wdown_swz32_i8_m1::PSO
    sph_wdown_swz32_i8_m2::PSO
    sph_wdown_swz32_i8_m3::PSO
    sph_wdown_swz32_i8_m4::PSO
    wdown_reduce_rot64_add_m1::PSO
    sph_wdown_prefill_swz32_u4::PSO
    sph_wdown_prefill_swz32_i8::PSO
    rot64_add_f16::PSO
    fullattn_qkv_prep_write_tkv::PSO
    fullattn_kv_only_write_tkv::PSO
    cat0_build_poles_ring::PSO
    cat0_pool_q4::PSO
    cat0_dots_parallel::PSO
    cat0_softmax_top16::PSO
    fullattn_far_k4v4_gqa6::PSO
    fullattn_hot_f16_gqa6::PSO
    fullattn_merge20_gate_rot64::PSO
    fullattn_prefill_tkv_gqa6::PSO
    dn_ab_proj_m1::PSO
    dn_ab_prefill_sgmm::PSO
    dn_conv_silu_prefill::PSO
    dn_conv_silu_verify_k::PSO
    dn_prep_qk_db::PSO
    dn_recurrence_inplace::PSO
    dn_verify_recurrence_k::PSO
    dn_commit_state::PSO
    dn_post_gate_rot64::PSO
    geodesic_rotate_f16::PSO
    argmax_stage1::PSO
    argmax_stage2::PSO
end

function compile_cuckoo_27b_pipelines(dev::MTL.MTLDeviceInstance, lut16::Vector{Float32})
    t0  = time()
    src = build_cuckoo_27b_msl_source(lut16)
    lib = MTL.MTLLibrary(dev, src)
    mk(name) = MTL.MTLComputePipelineState(dev, MTL.MTLFunction(lib, name))
    ps = Cuckoo27BMetalPipelines(
        lib,
        mk("embed_lookup_rot64"),
        mk("mtp_prep_fc_in_rot64"),
        mk("copy_rows_5120_f16"),
        mk("rms_rot64_only"),
        mk("rms_rot64_f32_f16"),
        mk("fused_res_rms_rot64"),
        mk("rms_rot64_final"),
        mk("rot64_f16"),
        mk("sph_qmv_swz8_u4_m1"),
        mk("sph_qmv_swz8_u4_m1_f32out"),
        mk("sph_qmv_swz8_u4_m2"),
        mk("sph_qmv_swz8_u4_m2_f32out"),
        mk("sph_qmv_swz8_u4_m3"),
        mk("sph_qmv_swz8_u4_m3_f32out"),
        mk("sph_qmv_swz8_u4_m4"),
        mk("sph_qmv_swz8_u4_m4_f32out"),
        mk("sph_qmv_swz8_i8_m1"),
        mk("sph_qmv_swz8_i8_m2"),
        mk("sph_qmv_swz8_i8_m3"),
        mk("sph_qmv_swz8_i8_m4"),
        mk("sph_prefill_swz8_u4"),
        mk("sph_prefill_swz8_i8"),
        mk("swiglu_f16"),
        mk("sph_wdown_swz32_u4_m1"),
        mk("sph_wdown_swz32_u4_m2"),
        mk("sph_wdown_swz32_u4_m3"),
        mk("sph_wdown_swz32_u4_m4"),
        mk("sph_wdown_swz32_i8_m1"),
        mk("sph_wdown_swz32_i8_m2"),
        mk("sph_wdown_swz32_i8_m3"),
        mk("sph_wdown_swz32_i8_m4"),
        mk("wdown_reduce_rot64_add_m1"),
        mk("sph_wdown_prefill_swz32_u4"),
        mk("sph_wdown_prefill_swz32_i8"),
        mk("rot64_add_f16"),
        mk("fullattn_qkv_prep_write_tkv"),
        mk("fullattn_kv_only_write_tkv"),
        mk("cat0_build_poles_ring"),
        mk("cat0_pool_q4"),
        mk("cat0_dots_parallel"),
        mk("cat0_softmax_top16"),
        mk("fullattn_far_k4v4_gqa6"),
        mk("fullattn_hot_f16_gqa6"),
        mk("fullattn_merge20_gate_rot64"),
        mk("fullattn_prefill_tkv_gqa6"),
        mk("dn_ab_proj_m1"),
        mk("dn_ab_prefill_sgmm"),
        mk("dn_conv_silu_prefill"),
        mk("dn_conv_silu_verify_k"),
        mk("dn_prep_qk_db"),
        mk("dn_recurrence_inplace"),
        mk("dn_verify_recurrence_k"),
        mk("dn_commit_state"),
        mk("dn_post_gate_rot64"),
        mk("geodesic_rotate_f16"),
        mk("argmax_stage1"),
        mk("argmax_stage2"),
    )
    println("[JULIA-METAL-27B] Compiled 57 MSL pipelines in $(round((time()-t0)*1000, digits=1)) ms")
    flush(stdout)
    return ps
end
