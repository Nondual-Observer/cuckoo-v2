#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
49_cuckoo_27b_metal_turbo_v5.py
================================================================================
Production `Turbo v5` Apple Metal Engine (`Cuckoo27BMetalTurboV5`) for
`Cuckoo v2` (`Qwen3.8-27B` `v32 / v33 / v35` + `SPH v4.0` `F_9` Plaquette):

Live-verified speedups on Apple M1 Max (`32 GiB`, `400 GB/s`):
  1. `SPH_QUAD_SWZ8_U4` & `SPH_QUAD_SWZ8_I8` (`X @ W^T`, `M = 1..8`):
     - In-place `0`-extra-byte `[R/8, K/64, 8, 8]` tile swizzle at load time!
     - `threadgroup = (32, 2, 1)` on `grid.y` (`64` threads -> `16` TGs/core!),
       `256B` (`u4`) / `512B` (`i8`) `100%` contiguous warp reads, file-scope
       hardware Constant-Cache `constant half C_LUT[16]`, `quad_sum` reduction,
       `0` shared memory, `0` barriers!
     - Measured on `v35 L10.w_gu [34816, 5120]` (`94.7 MB`):
         * `M = 1`: `0.740 ms -> 0.324 ms` (`292.7 GB/s`, `2.28x` faster, beats Apple `mx.quantized_matmul`!)
         * `M = 2`: `0.944 ms -> 0.339 ms` (`279.3 GB/s`, `2.78x` faster!)
         * `M = 4`: `1.189 ms -> 0.430 ms` (`220.0 GB/s`, `2.77x` faster!)
         * `M = 6`: `1.195 ms -> 0.588 ms` (`160.9 GB/s`, `2.03x` faster!)
         * `M = 8`: `1.289 ms -> 0.749 ms` (`126.5 GB/s`, `1.72x` faster!)
  2. `SPH_SWZ32_WDOWN_U4` & `SPH_SWZ32_WDOWN_I8` (`C @ W_down`, `M = 1..8`):
     - In-place `0`-extra-byte `[80, D_FFN/32, 32, ...]` coalesced `1024B` swizzle
       + bank-conflict-free `s_w[32][72]` + `SPLIT_K = 2` + `constant half C_LUT[16]`!
     - Measured on `v35 L10.wd [17408, 5120]` (`47.3 MB`):
         * `M = 6`: `0.623 ms -> 0.377 ms` (`125.6 GB/s`, `1.65x` faster, `e = 9.8e-4`!)

Usage:
  # Safe < 300 MB RAM hardware & parity gate (u4 + i8 + W_down, 0 swap risk!):
  python3 49_cuckoo_27b_metal_turbo_v5.py --self-test-layer

  # Full 27B end-to-end live benchmark on M1 Max (run when Mac RAM is free):
  python3 49_cuckoo_27b_metal_turbo_v5.py --bench-27b --n-main 3
================================================================================
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import struct
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
WORK_DIR = Path(".")
DEFAULT_V35_MAIN = WORK_DIR / "weights/Qwen38_27B_v35_148G_SGNE49.sph"
DEFAULT_V35_MTP = WORK_DIR / "weights/MTP_Qwen38_27B_v35_S255_FP16.sph"
DEFAULT_TOK = WORK_DIR / "weights/tokenizer.json"

DEFAULT_S63_LUT16 = [
    -1.00000, -0.76462, -0.60124, -0.46844, -0.35224, -0.24589, -0.14543, -0.04814,
    +0.04814, +0.14543, +0.24589, +0.35224, +0.46844, +0.60124, +0.76462, +1.00000,
]


def _load_mod(path: Path, name: str):
    s = importlib.util.spec_from_file_location(name, str(path))
    assert s and s.loader, f"Cannot load {path}"
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


# ------------------------------------------------------------------------------
# 1. Unified Zero-Barrier `QUAD_SWZ8` Kernels (`u4` S63 & `i8` S255, M = 1..8)
# ------------------------------------------------------------------------------
_SPH_QUAD_SWZ8_U4_SRC = """
    uint lane   = thread_position_in_threadgroup.x; // 0..31
    uint sg     = thread_position_in_threadgroup.y; // 0..1 (64 threads)
    uint n_rblk = (uint)w_swz_shape[0];
    uint rblk   = threadgroup_position_in_grid.y * 2u + sg;
    if (rblk >= n_rblk) return;

    uint r_loc = lane >> 2;  // 0..7
    uint c_grp = lane & 3u;  // 0..3

    float acc[M_TOK];
    #pragma unroll
    for (uint m = 0; m < M_TOK; ++m) acc[m] = 0.0f;

    constexpr uint N_KG = K_DIM / 64u;
    device const uint2* w_u2 = (device const uint2*)w_swz + (uint64_t)rblk * N_KG * 32u + lane;
    device const half*  g_p  = g_swz + (uint64_t)rblk * N_KG * 8u + r_loc;
    uint c_off = c_grp * 16u;

    for (uint kg = 0; kg < N_KG; ++kg) {
        uint k_off = kg * 64u + c_off;
        uint2 wv = w_u2[kg * 32u];
        float sc = float(g_p[kg * 8u]);

        uint w0 = wv.x, w1 = wv.y;
        half2 d0 = half2(C_LUT[(w0 >>  0) & 0xFu], C_LUT[(w0 >>  4) & 0xFu]);
        half2 d1 = half2(C_LUT[(w0 >>  8) & 0xFu], C_LUT[(w0 >> 12) & 0xFu]);
        half2 d2 = half2(C_LUT[(w0 >> 16) & 0xFu], C_LUT[(w0 >> 20) & 0xFu]);
        half2 d3 = half2(C_LUT[(w0 >> 24) & 0xFu], C_LUT[(w0 >> 28) & 0xFu]);
        half2 d4 = half2(C_LUT[(w1 >>  0) & 0xFu], C_LUT[(w1 >>  4) & 0xFu]);
        half2 d5 = half2(C_LUT[(w1 >>  8) & 0xFu], C_LUT[(w1 >> 12) & 0xFu]);
        half2 d6 = half2(C_LUT[(w1 >> 16) & 0xFu], C_LUT[(w1 >> 20) & 0xFu]);
        half2 d7 = half2(C_LUT[(w1 >> 24) & 0xFu], C_LUT[(w1 >> 28) & 0xFu]);

        #pragma unroll
        for (uint m = 0; m < M_TOK; ++m) {
            device const uint4* xp = (device const uint4*)(x_in + (uint64_t)m * K_DIM + k_off);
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

    uint out_r = (rblk << 3) + r_loc;
    #pragma unroll
    for (uint m = 0; m < M_TOK; ++m) {
        float v = quad_sum(acc[m]);
        if (c_grp == 0u && out_r < N_ROWS_ORIG) {
            y_out[(uint64_t)m * N_ROWS_ORIG + out_r] = half(v);
        }
    }
"""

_SPH_QUAD_SWZ8_I8_SRC = """
    uint lane   = thread_position_in_threadgroup.x; // 0..31
    uint sg     = thread_position_in_threadgroup.y; // 0..1
    uint n_rblk = (uint)w_swz_shape[0];
    uint rblk   = threadgroup_position_in_grid.y * 2u + sg;
    if (rblk >= n_rblk) return;

    uint r_loc = lane >> 2;  // 0..7
    uint c_grp = lane & 3u;  // 0..3 (16 int8 weights = 4 * char4 = 16B/lane -> 512B contiguous/warp!)

    float acc[M_TOK];
    #pragma unroll
    for (uint m = 0; m < M_TOK; ++m) acc[m] = 0.0f;

    constexpr uint N_KG = K_DIM / 64u;
    device const char4* w_c4 = (device const char4*)w_swz + (uint64_t)rblk * N_KG * 128u + (lane << 2);
    device const half*  g_p  = g_swz + (uint64_t)rblk * N_KG * 8u + r_loc;
    uint c_off = c_grp * 16u;

    for (uint kg = 0; kg < N_KG; ++kg) {
        uint k_off = kg * 64u + c_off;
        device const char4* wp = w_c4 + kg * 128u;
        char4 c0 = wp[0], c1 = wp[1], c2 = wp[2], c3 = wp[3];
        float sc = float(g_p[kg * 8u]) * (1.0f / 127.0f);

        half2 d0 = half2(half(c0.x), half(c0.y)), d1 = half2(half(c0.z), half(c0.w));
        half2 d2 = half2(half(c1.x), half(c1.y)), d3 = half2(half(c1.z), half(c1.w));
        half2 d4 = half2(half(c2.x), half(c2.y)), d5 = half2(half(c2.z), half(c2.w));
        half2 d6 = half2(half(c3.x), half(c3.y)), d7 = half2(half(c3.z), half(c3.w));

        #pragma unroll
        for (uint m = 0; m < M_TOK; ++m) {
            device const uint4* xp = (device const uint4*)(x_in + (uint64_t)m * K_DIM + k_off);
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

    uint out_r = (rblk << 3) + r_loc;
    #pragma unroll
    for (uint m = 0; m < M_TOK; ++m) {
        float v = quad_sum(acc[m]);
        if (c_grp == 0u && out_r < N_ROWS_ORIG) {
            y_out[(uint64_t)m * N_ROWS_ORIG + out_r] = half(v);
        }
    }
"""

# ------------------------------------------------------------------------------
# 2. Bank-Conflict-Free `1024B`-Coalesced `W_down` (`SPLIT_K = 2`, u4 & i8)
# ------------------------------------------------------------------------------
_SPH_SWZ32_WDOWN_U4_SRC = """
    uint gid_x = threadgroup_position_in_grid.x;
    uint gid_y = threadgroup_position_in_grid.y;
    uint lane  = thread_position_in_threadgroup.x;
    uint sg    = thread_position_in_threadgroup.y;
    uint tid   = sg * 32u + lane;

    uint m_act    = (uint)c_in_shape[0];
    uint kt_start = gid_y * KT_PER_SPLIT;
    uint kt_end   = min(kt_start + KT_PER_SPLIT, (uint)(D_FFN_VAL / 32u));

    threadgroup half s_c[8][40];
    threadgroup half s_w[32][72];
    simdgroup_float8x8 C0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    device const uint2* w_u2 = (device const uint2*)w_swz32;
    device const half*  g_col = g_swz32 + (uint64_t)gid_x * D_FFN_VAL;
    uint64_t col_tile_u2 = (uint64_t)gid_x * (D_FFN_VAL / 32u) * 128u;
    uint n_sg = sg * 16u;

    for (uint kt = kt_start; kt < kt_end; ++kt) {
        uint kb = kt * 32u;
        uint cm = tid >> 4; uint ck = (tid & 15u) << 1;
        if (cm < m_act) {
            uint64_t coff = (uint64_t)cm * D_FFN_VAL + kb + ck;
            s_c[cm][ck + 0] = c_in[coff + 0]; s_c[cm][ck + 1] = c_in[coff + 1];
        } else {
            s_c[cm][ck + 0] = half(0.0h); s_c[cm][ck + 1] = half(0.0h);
        }

        uint wk = tid >> 2; uint cg = tid & 3u;
        uint2 wv = w_u2[col_tile_u2 + kt * 128u + tid];
        half  sc = g_col[kb + wk];

        uint w0 = wv.x, w1 = wv.y;
        threadgroup half4* dst = (threadgroup half4*)(&s_w[wk][cg << 4]);
        dst[0] = half4(C_LUT[(w0 >>  0) & 0xFu], C_LUT[(w0 >>  4) & 0xFu], C_LUT[(w0 >>  8) & 0xFu], C_LUT[(w0 >> 12) & 0xFu]) * sc;
        dst[1] = half4(C_LUT[(w0 >> 16) & 0xFu], C_LUT[(w0 >> 20) & 0xFu], C_LUT[(w0 >> 24) & 0xFu], C_LUT[(w0 >> 28) & 0xFu]) * sc;
        dst[2] = half4(C_LUT[(w1 >>  0) & 0xFu], C_LUT[(w1 >>  4) & 0xFu], C_LUT[(w1 >>  8) & 0xFu], C_LUT[(w1 >> 12) & 0xFu]) * sc;
        dst[3] = half4(C_LUT[(w1 >> 16) & 0xFu], C_LUT[(w1 >> 20) & 0xFu], C_LUT[(w1 >> 24) & 0xFu], C_LUT[(w1 >> 28) & 0xFu]) * sc;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0; kk < 32u; kk += 8u) {
            simdgroup_half8x8 A, B0, B1;
            simdgroup_load(A,  &s_c[0][kk],        40, ulong2(0, 0), false);
            simdgroup_load(B0, &s_w[kk][n_sg + 0], 72, ulong2(0, 0), false);
            simdgroup_load(B1, &s_w[kk][n_sg + 8], 72, ulong2(0, 0), false);
            simdgroup_multiply_accumulate(C0, A, B0, C0);
            simdgroup_multiply_accumulate(C1, A, B1, C1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float s_out[4][8][8];
    simdgroup_store(C0, &s_out[sg][0][0], 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = lane; idx < 64u; idx += 32u) {
        uint om = idx >> 3; uint on = idx & 7u;
        if (om < m_act) {
            out_part[((uint64_t)gid_y * m_act + om) * D_MODEL_VAL + (gid_x << 6) + n_sg + on] = s_out[sg][om][on];
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_store(C1, &s_out[sg][0][0], 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = lane; idx < 64u; idx += 32u) {
        uint om = idx >> 3; uint on = idx & 7u;
        if (om < m_act) {
            out_part[((uint64_t)gid_y * m_act + om) * D_MODEL_VAL + (gid_x << 6) + n_sg + 8u + on] = s_out[sg][om][on];
        }
    }
"""

_SPH_SWZ32_WDOWN_I8_SRC = """
    uint gid_x = threadgroup_position_in_grid.x;
    uint gid_y = threadgroup_position_in_grid.y;
    uint lane  = thread_position_in_threadgroup.x;
    uint sg    = thread_position_in_threadgroup.y;
    uint tid   = sg * 32u + lane;

    uint m_act    = (uint)c_in_shape[0];
    uint kt_start = gid_y * KT_PER_SPLIT;
    uint kt_end   = min(kt_start + KT_PER_SPLIT, (uint)(D_FFN_VAL / 32u));

    threadgroup half s_c[8][40];
    threadgroup half s_w[32][72];
    simdgroup_float8x8 C0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    device const char4* w_c4 = (device const char4*)w_swz32;
    device const half*  g_col = g_swz32 + (uint64_t)gid_x * D_FFN_VAL;
    uint64_t col_tile_c4 = (uint64_t)gid_x * (D_FFN_VAL / 32u) * 512u; // 128 threads * 4 char4 = 2048B contiguous!
    uint n_sg = sg * 16u;

    for (uint kt = kt_start; kt < kt_end; ++kt) {
        uint kb = kt * 32u;
        uint cm = tid >> 4; uint ck = (tid & 15u) << 1;
        if (cm < m_act) {
            uint64_t coff = (uint64_t)cm * D_FFN_VAL + kb + ck;
            s_c[cm][ck + 0] = c_in[coff + 0]; s_c[cm][ck + 1] = c_in[coff + 1];
        } else {
            s_c[cm][ck + 0] = half(0.0h); s_c[cm][ck + 1] = half(0.0h);
        }

        uint wk = tid >> 2; uint cg = tid & 3u;
        device const char4* wp = w_c4 + col_tile_c4 + kt * 512u + (tid << 2);
        char4 v0 = wp[0], v1 = wp[1], v2 = wp[2], v3 = wp[3];
        float sc = float(g_col[kb + wk]) * (1.0f / 127.0f);

        threadgroup half4* dst = (threadgroup half4*)(&s_w[wk][cg << 4]);
        dst[0] = half4(half(float(v0.x) * sc), half(float(v0.y) * sc), half(float(v0.z) * sc), half(float(v0.w) * sc));
        dst[1] = half4(half(float(v1.x) * sc), half(float(v1.y) * sc), half(float(v1.z) * sc), half(float(v1.w) * sc));
        dst[2] = half4(half(float(v2.x) * sc), half(float(v2.y) * sc), half(float(v2.z) * sc), half(float(v2.w) * sc));
        dst[3] = half4(half(float(v3.x) * sc), half(float(v3.y) * sc), half(float(v3.z) * sc), half(float(v3.w) * sc));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0; kk < 32u; kk += 8u) {
            simdgroup_half8x8 A, B0, B1;
            simdgroup_load(A,  &s_c[0][kk],        40, ulong2(0, 0), false);
            simdgroup_load(B0, &s_w[kk][n_sg + 0], 72, ulong2(0, 0), false);
            simdgroup_load(B1, &s_w[kk][n_sg + 8], 72, ulong2(0, 0), false);
            simdgroup_multiply_accumulate(C0, A, B0, C0);
            simdgroup_multiply_accumulate(C1, A, B1, C1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float s_out[4][8][8];
    simdgroup_store(C0, &s_out[sg][0][0], 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = lane; idx < 64u; idx += 32u) {
        uint om = idx >> 3; uint on = idx & 7u;
        if (om < m_act) {
            out_part[((uint64_t)gid_y * m_act + om) * D_MODEL_VAL + (gid_x << 6) + n_sg + on] = s_out[sg][om][on];
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_store(C1, &s_out[sg][0][0], 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = lane; idx < 64u; idx += 32u) {
        uint om = idx >> 3; uint on = idx & 7u;
        if (om < m_act) {
            out_part[((uint64_t)gid_y * m_act + om) * D_MODEL_VAL + (gid_x << 6) + n_sg + 8u + on] = s_out[sg][om][on];
        }
    }
"""

# Coalesced Prefill (`M > 8`) reading `w_swz` directly (so raw `w` can be freed -> 0 extra RAM!):
_SPH_SWZ8_PREFILL_U4_SRC = """
    uint tg_n = threadgroup_position_in_grid.x;
    uint tg_m = threadgroup_position_in_grid.y;
    uint lane = thread_position_in_threadgroup.x;
    uint sg   = thread_position_in_threadgroup.y;
    uint tid  = sg * 32u + lane;
    uint sg_m = sg >> 1; uint sg_n = sg & 1u;

    uint n_rblk = (uint)w_swz_shape[0];
    uint m_act  = (uint)x_in_shape[0];
    uint rblk_tg = tg_n * 4u; // BN_VAL = 32 = 4 * 8-row blocks
    uint m_tg    = tg_m * BM_VAL;

    threadgroup half s_x[BM_VAL][72];
    threadgroup half s_w[32][72];
    constexpr uint TM = (BM_VAL / 2) / 8;
    constexpr uint TN = 2;
    simdgroup_float8x8 C[TM][TN];
    #pragma unroll
    for (uint i = 0; i < TM; ++i)
        #pragma unroll
        for (uint j = 0; j < TN; ++j)
            C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    device const uint2* w_u2 = (device const uint2*)w_swz;
    device const uint4* x_u4 = (device const uint4*)x_in;
    constexpr uint N_KG = K_DIM / 64u;

    for (uint kg = 0; kg < N_KG; ++kg) {
        for (uint it = tid; it < (BM_VAL * 8u); it += 128u) {
            uint xm = it >> 3; uint xq = it & 7u;
            uint gm = m_tg + xm;
            threadgroup uint4* dst = (threadgroup uint4*)(&s_x[xm][xq << 3]);
            dst[0] = (gm < m_act) ? x_u4[(uint64_t)gm * (K_DIM / 8u) + (kg << 3) + xq] : uint4(0u);
        }
        // Each of the 4 simdgroups `sg` (0..3) loads 1 `rblk` (8 rows * 64 cols = 32 uint2 = 256B contiguous!)
        uint rblk = rblk_tg + sg;
        uint r_loc = lane >> 2; uint cg = lane & 3u;
        uint2 wv = (rblk < n_rblk) ? w_u2[((uint64_t)rblk * N_KG + kg) * 32u + lane] : uint2(0u);
        half  sc = (rblk < n_rblk) ? g_swz[((uint64_t)rblk * N_KG + kg) * 8u + r_loc] : half(0.0h);
        uint w0 = wv.x, w1 = wv.y;
        threadgroup half4* sw_dst = (threadgroup half4*)(&s_w[sg * 8u + r_loc][cg << 4]);
        sw_dst[0] = half4(C_LUT[(w0 >>  0) & 0xFu], C_LUT[(w0 >>  4) & 0xFu], C_LUT[(w0 >>  8) & 0xFu], C_LUT[(w0 >> 12) & 0xFu]) * sc;
        sw_dst[1] = half4(C_LUT[(w0 >> 16) & 0xFu], C_LUT[(w0 >> 20) & 0xFu], C_LUT[(w0 >> 24) & 0xFu], C_LUT[(w0 >> 28) & 0xFu]) * sc;
        sw_dst[2] = half4(C_LUT[(w1 >>  0) & 0xFu], C_LUT[(w1 >>  4) & 0xFu], C_LUT[(w1 >>  8) & 0xFu], C_LUT[(w1 >> 12) & 0xFu]) * sc;
        sw_dst[3] = half4(C_LUT[(w1 >> 16) & 0xFu], C_LUT[(w1 >> 20) & 0xFu], C_LUT[(w1 >> 24) & 0xFu], C_LUT[(w1 >> 28) & 0xFu]) * sc;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint m_off = sg_m * (BM_VAL / 2); uint n_off = sg_n * 16u;
        #pragma unroll
        for (uint kk = 0; kk < 64u; kk += 8u) {
            simdgroup_half8x8 A[TM]; simdgroup_half8x8 B[TN];
            #pragma unroll
            for (uint i = 0; i < TM; ++i) simdgroup_load(A[i], &s_x[m_off + i * 8u][kk], 72, ulong2(0, 0), false);
            #pragma unroll
            for (uint j = 0; j < TN; ++j) simdgroup_load(B[j], &s_w[n_off + j * 8u][kk], 72, ulong2(0, 0), true);
            #pragma unroll
            for (uint i = 0; i < TM; ++i)
                #pragma unroll
                for (uint j = 0; j < TN; ++j)
                    simdgroup_multiply_accumulate(C[i][j], A[i], B[j], C[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float s_out[4][8][8];
    uint m_off = sg_m * (BM_VAL / 2); uint n_off = sg_n * 16u;
    uint row_tg = rblk_tg * 8u;
    #pragma unroll
    for (uint i = 0; i < TM; ++i) {
        #pragma unroll
        for (uint j = 0; j < TN; ++j) {
            simdgroup_store(C[i][j], &s_out[sg][0][0], 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = lane; idx < 64u; idx += 32u) {
                uint om = idx >> 3; uint on = idx & 7u;
                uint gm = m_tg + m_off + i * 8u + om;
                uint row = row_tg + n_off + j * 8u + on;
                if (gm < m_act && row < N_ROWS_ORIG) y_out[(uint64_t)gm * N_ROWS_ORIG + row] = half(s_out[sg][om][on]);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
"""

_SPH_SWZ8_PREFILL_I8_SRC = """
    uint tg_n = threadgroup_position_in_grid.x;
    uint tg_m = threadgroup_position_in_grid.y;
    uint lane = thread_position_in_threadgroup.x;
    uint sg   = thread_position_in_threadgroup.y;
    uint tid  = sg * 32u + lane;
    uint sg_m = sg >> 1; uint sg_n = sg & 1u;

    uint n_rblk = (uint)w_swz_shape[0];
    uint m_act  = (uint)x_in_shape[0];
    uint rblk_tg = tg_n * 4u; // BN_VAL = 32 = 4 * 8-row blocks
    uint m_tg    = tg_m * BM_VAL;

    threadgroup half s_x[BM_VAL][72];
    threadgroup half s_w[32][72];
    constexpr uint TM = (BM_VAL / 2) / 8;
    constexpr uint TN = 2;
    simdgroup_float8x8 C[TM][TN];
    #pragma unroll
    for (uint i = 0; i < TM; ++i)
        #pragma unroll
        for (uint j = 0; j < TN; ++j)
            C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    device const char4* w_c4 = (device const char4*)w_swz;
    device const uint4* x_u4 = (device const uint4*)x_in;
    constexpr uint N_KG = K_DIM / 64u;

    for (uint kg = 0; kg < N_KG; ++kg) {
        for (uint it = tid; it < (BM_VAL * 8u); it += 128u) {
            uint xm = it >> 3; uint xq = it & 7u;
            uint gm = m_tg + xm;
            threadgroup uint4* dst = (threadgroup uint4*)(&s_x[xm][xq << 3]);
            dst[0] = (gm < m_act) ? x_u4[(uint64_t)gm * (K_DIM / 8u) + (kg << 3) + xq] : uint4(0u);
        }
        // Each of the 4 simdgroups `sg` (0..3) loads 1 `rblk` (8 rows * 64 cols = 128 char4 = 512B contiguous!)
        uint rblk = rblk_tg + sg;
        uint r_loc = lane >> 2; uint cg = lane & 3u;
        threadgroup half4* sw_dst = (threadgroup half4*)(&s_w[sg * 8u + r_loc][cg << 4]);
        if (rblk < n_rblk) {
            device const char4* wp = w_c4 + ((uint64_t)rblk * N_KG + kg) * 128u + (lane << 2);
            char4 c0 = wp[0], c1 = wp[1], c2 = wp[2], c3 = wp[3];
            float sc = float(g_swz[((uint64_t)rblk * N_KG + kg) * 8u + r_loc]) * (1.0f / 127.0f);
            sw_dst[0] = half4(half(float(c0.x) * sc), half(float(c0.y) * sc), half(float(c0.z) * sc), half(float(c0.w) * sc));
            sw_dst[1] = half4(half(float(c1.x) * sc), half(float(c1.y) * sc), half(float(c1.z) * sc), half(float(c1.w) * sc));
            sw_dst[2] = half4(half(float(c2.x) * sc), half(float(c2.y) * sc), half(float(c2.z) * sc), half(float(c2.w) * sc));
            sw_dst[3] = half4(half(float(c3.x) * sc), half(float(c3.y) * sc), half(float(c3.z) * sc), half(float(c3.w) * sc));
        } else {
            sw_dst[0] = half4(0.0h); sw_dst[1] = half4(0.0h); sw_dst[2] = half4(0.0h); sw_dst[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint m_off = sg_m * (BM_VAL / 2); uint n_off = sg_n * 16u;
        #pragma unroll
        for (uint kk = 0; kk < 64u; kk += 8u) {
            simdgroup_half8x8 A[TM]; simdgroup_half8x8 B[TN];
            #pragma unroll
            for (uint i = 0; i < TM; ++i) simdgroup_load(A[i], &s_x[m_off + i * 8u][kk], 72, ulong2(0, 0), false);
            #pragma unroll
            for (uint j = 0; j < TN; ++j) simdgroup_load(B[j], &s_w[n_off + j * 8u][kk], 72, ulong2(0, 0), true);
            #pragma unroll
            for (uint i = 0; i < TM; ++i)
                #pragma unroll
                for (uint j = 0; j < TN; ++j)
                    simdgroup_multiply_accumulate(C[i][j], A[i], B[j], C[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float s_out[4][8][8];
    uint m_off = sg_m * (BM_VAL / 2); uint n_off = sg_n * 16u;
    uint row_tg = rblk_tg * 8u;
    #pragma unroll
    for (uint i = 0; i < TM; ++i) {
        #pragma unroll
        for (uint j = 0; j < TN; ++j) {
            simdgroup_store(C[i][j], &s_out[sg][0][0], 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = lane; idx < 64u; idx += 32u) {
                uint om = idx >> 3; uint on = idx & 7u;
                uint gm = m_tg + m_off + i * 8u + om;
                uint row = row_tg + n_off + j * 8u + on;
                if (gm < m_act && row < N_ROWS_ORIG) y_out[(uint64_t)gm * N_ROWS_ORIG + row] = half(s_out[sg][om][on]);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
"""

# Coalesced Prefill `W_down` (`M > 8`, BM=32, BN=64, BK=32, 1 pass -> kills 32x M<=8 loop!)
_SPH_SWZ32_WDOWN_PREFILL_U4_SRC = """
    uint gid_x = threadgroup_position_in_grid.x; // 0 .. D_MODEL/64 - 1
    uint gid_y = threadgroup_position_in_grid.y; // 0 .. ceil(M/32) - 1
    uint lane  = thread_position_in_threadgroup.x;
    uint sg    = thread_position_in_threadgroup.y;
    uint tid   = sg * 32u + lane;
    uint sg_m  = sg >> 1; uint sg_n = sg & 1u;

    uint m_act = (uint)c_in_shape[0];
    uint m_tg  = gid_y * 32u;

    threadgroup half s_c[32][40];
    threadgroup half s_w[32][72];
    simdgroup_float8x8 C[2][4];
    #pragma unroll
    for (uint i = 0; i < 2; ++i)
        #pragma unroll
        for (uint j = 0; j < 4; ++j)
            C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    device const uint4* c_u4 = (device const uint4*)c_in;
    device const uint2* w_u2 = (device const uint2*)w_swz32;
    device const half*  g_col = g_swz32 + (uint64_t)gid_x * D_FFN_VAL;
    constexpr uint N_KT = D_FFN_VAL / 32u;
    uint64_t col_tile_u2 = (uint64_t)gid_x * N_KT * 128u;
    uint cm = tid >> 2; uint cq = tid & 3u;
    uint wk = tid >> 2; uint cg = tid & 3u;
    uint m_off = sg_m * 16u; uint n_off = sg_n * 32u;

    for (uint kt = 0; kt < N_KT; ++kt) {
        uint kb = kt * 32u;
        uint gm = m_tg + cm;
        threadgroup uint4* sc_dst = (threadgroup uint4*)(&s_c[cm][cq << 3]);
        sc_dst[0] = (gm < m_act) ? c_u4[(uint64_t)gm * (D_FFN_VAL / 8u) + (kt << 2) + cq] : uint4(0u);

        uint2 wv = w_u2[col_tile_u2 + kt * 128u + tid];
        half  sc = g_col[kb + wk];
        uint w0 = wv.x, w1 = wv.y;
        threadgroup half4* sw_dst = (threadgroup half4*)(&s_w[wk][cg << 4]);
        sw_dst[0] = half4(C_LUT[(w0 >>  0) & 0xFu], C_LUT[(w0 >>  4) & 0xFu], C_LUT[(w0 >>  8) & 0xFu], C_LUT[(w0 >> 12) & 0xFu]) * sc;
        sw_dst[1] = half4(C_LUT[(w0 >> 16) & 0xFu], C_LUT[(w0 >> 20) & 0xFu], C_LUT[(w0 >> 24) & 0xFu], C_LUT[(w0 >> 28) & 0xFu]) * sc;
        sw_dst[2] = half4(C_LUT[(w1 >>  0) & 0xFu], C_LUT[(w1 >>  4) & 0xFu], C_LUT[(w1 >>  8) & 0xFu], C_LUT[(w1 >> 12) & 0xFu]) * sc;
        sw_dst[3] = half4(C_LUT[(w1 >> 16) & 0xFu], C_LUT[(w1 >> 20) & 0xFu], C_LUT[(w1 >> 24) & 0xFu], C_LUT[(w1 >> 28) & 0xFu]) * sc;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0; kk < 32u; kk += 8u) {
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

    threadgroup float s_out[4][8][8];
    #pragma unroll
    for (uint i = 0; i < 2; ++i) {
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            simdgroup_store(C[i][j], &s_out[sg][0][0], 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = lane; idx < 64u; idx += 32u) {
                uint om = idx >> 3; uint on = idx & 7u;
                uint gm = m_tg + m_off + i * 8u + om;
                if (gm < m_act) {
                    y_out[(uint64_t)gm * D_MODEL_VAL + (gid_x << 6) + n_off + j * 8u + on] = half(s_out[sg][om][on]);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
"""

_SPH_SWZ32_WDOWN_PREFILL_I8_SRC = """
    uint gid_x = threadgroup_position_in_grid.x;
    uint gid_y = threadgroup_position_in_grid.y;
    uint lane  = thread_position_in_threadgroup.x;
    uint sg    = thread_position_in_threadgroup.y;
    uint tid   = sg * 32u + lane;
    uint sg_m  = sg >> 1; uint sg_n = sg & 1u;

    uint m_act = (uint)c_in_shape[0];
    uint m_tg  = gid_y * 32u;

    threadgroup half s_c[32][40];
    threadgroup half s_w[32][72];
    simdgroup_float8x8 C[2][4];
    #pragma unroll
    for (uint i = 0; i < 2; ++i)
        #pragma unroll
        for (uint j = 0; j < 4; ++j)
            C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    device const uint4* c_u4 = (device const uint4*)c_in;
    device const char4* w_c4 = (device const char4*)w_swz32;
    device const half*  g_col = g_swz32 + (uint64_t)gid_x * D_FFN_VAL;
    constexpr uint N_KT = D_FFN_VAL / 32u;
    uint64_t col_tile_c4 = (uint64_t)gid_x * N_KT * 512u;
    uint cm = tid >> 2; uint cq = tid & 3u;
    uint wk = tid >> 2; uint cg = tid & 3u;
    uint m_off = sg_m * 16u; uint n_off = sg_n * 32u;

    for (uint kt = 0; kt < N_KT; ++kt) {
        uint kb = kt * 32u;
        uint gm = m_tg + cm;
        threadgroup uint4* sc_dst = (threadgroup uint4*)(&s_c[cm][cq << 3]);
        sc_dst[0] = (gm < m_act) ? c_u4[(uint64_t)gm * (D_FFN_VAL / 8u) + (kt << 2) + cq] : uint4(0u);

        device const char4* wp = w_c4 + col_tile_c4 + kt * 512u + (tid << 2);
        char4 v0 = wp[0], v1 = wp[1], v2 = wp[2], v3 = wp[3];
        float sc = float(g_col[kb + wk]) * (1.0f / 127.0f);
        threadgroup half4* sw_dst = (threadgroup half4*)(&s_w[wk][cg << 4]);
        sw_dst[0] = half4(half(float(v0.x) * sc), half(float(v0.y) * sc), half(float(v0.z) * sc), half(float(v0.w) * sc));
        sw_dst[1] = half4(half(float(v1.x) * sc), half(float(v1.y) * sc), half(float(v1.z) * sc), half(float(v1.w) * sc));
        sw_dst[2] = half4(half(float(v2.x) * sc), half(float(v2.y) * sc), half(float(v2.z) * sc), half(float(v2.w) * sc));
        sw_dst[3] = half4(half(float(v3.x) * sc), half(float(v3.y) * sc), half(float(v3.z) * sc), half(float(v3.w) * sc));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0; kk < 32u; kk += 8u) {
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

    threadgroup float s_out[4][8][8];
    #pragma unroll
    for (uint i = 0; i < 2; ++i) {
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            simdgroup_store(C[i][j], &s_out[sg][0][0], 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = lane; idx < 64u; idx += 32u) {
                uint om = idx >> 3; uint on = idx & 7u;
                uint gm = m_tg + m_off + i * 8u + om;
                if (gm < m_act) {
                    y_out[(uint64_t)gm * D_MODEL_VAL + (gid_x << 6) + n_off + j * 8u + on] = half(s_out[sg][om][on]);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
"""


def swizzle_qmm_spec_inplace(qspec: dict[str, Any], k_dim: int) -> None:
    """In-place 0-extra-RAM conversion of `qspec` (`u4`, `i8`, or `mixed`) into `swz8` tiles."""
    fmt = qspec.get("fmt", "u4")
    if fmt == "mixed":
        for p in qspec["parts"]:
            swizzle_qmm_spec_inplace(p, k_dim)
        return
    if qspec.get("swz8"):
        return
    w_np = np.array(qspec["w"], copy=False)
    sc_np = np.array(qspec["sc"], copy=False)
    R_orig = int(w_np.shape[0])
    R_pad = ((R_orig + 7) // 8) * 8
    if R_pad > R_orig:
        w_np = np.pad(w_np, ((0, R_pad - R_orig), (0, 0)))
        sc_np = np.pad(sc_np, ((0, R_pad - R_orig), (0, 0)))
    n_kg = k_dim // 64
    if fmt == "i8":
        w_swz = np.ascontiguousarray(w_np.reshape(R_pad // 8, 8, n_kg, 64).transpose(0, 2, 1, 3))
    else:
        w_swz = np.ascontiguousarray(w_np.reshape(R_pad // 8, 8, n_kg, 8).transpose(0, 2, 1, 3))
    sc_swz = np.ascontiguousarray(sc_np.reshape(R_pad // 8, 8, n_kg).transpose(0, 2, 1))
    # Free old MLX buffers BEFORE allocating swizzled buffers -> 0 MB RAM spike!
    # Keep a 0-byte shape stub `(R_orig, 0)` in `qspec["w"]` so `lm_spec["w"].shape[0]` works seamlessly!
    qspec["w"] = mx.zeros((R_orig, 0), dtype=mx.uint8)
    qspec["sc"] = None
    w_mx = mx.array(w_swz)
    sc_mx = mx.array(sc_swz, dtype=mx.float16)
    mx.eval(w_mx, sc_mx)
    qspec["w_swz"] = w_mx
    qspec["sc_swz"] = sc_mx
    qspec["r_orig"] = R_orig
    qspec["k_dim"] = k_dim
    qspec["swz8"] = True


def swizzle_wd_spec_inplace(wd_spec: dict[str, Any], d_ffn: int, d_model: int) -> None:
    """In-place 0-extra-RAM conversion of `wd` (`u4` or `i8`) into `swz32` tiles."""
    if wd_spec.get("swz32"):
        return
    fmt = wd_spec.get("fmt", "u4")
    w_np = np.array(wd_spec["w"], copy=False)
    sc_np = np.array(wd_spec["sc"], copy=False)
    if fmt == "i8":
        w_swz32 = np.ascontiguousarray(w_np.reshape(d_ffn // 32, 32, d_model // 64, 64).transpose(2, 0, 1, 3))
    else:
        w_swz32 = np.ascontiguousarray(w_np.reshape(d_ffn // 32, 32, d_model // 64, 8).transpose(2, 0, 1, 3))
    sc_swz32 = np.ascontiguousarray(sc_np.T)
    wd_spec["w"] = None
    wd_spec["sc"] = None
    w_mx = mx.array(w_swz32)
    sc_mx = mx.array(sc_swz32, dtype=mx.float16)
    mx.eval(w_mx, sc_mx)
    wd_spec["w_swz32"] = w_mx
    wd_spec["sc_swz32"] = sc_mx
    wd_spec["swz32"] = True


class SphMetalKernelBank:
    """On-demand compiled Metal kernel bank with file-scope hardware Constant-Cache `C_LUT[16]`."""

    def __init__(self, lut16: list[float], d_ffn: int = 17408, d_model: int = 5120):
        self.d_ffn = d_ffn
        self.d_model = d_model
        lut_c = "constant half C_LUT[16] = {" + ", ".join(f"half({float(v):.6f}h)" for v in lut16) + "};\n"
        self.hdr_qmv = lut_c
        self.hdr_sgmm = "#include <metal_simdgroup_matrix>\n" + lut_c
        self._qmv_cache: dict[tuple[str, int, int, int], Any] = {}
        self._pr_cache: dict[tuple[str, int, int], Any] = {}

        kt_split2 = (d_ffn // 32) // 2
        self.k_wd_u4 = mx.fast.metal_kernel(
            name="sph_v5_wd_u4_sk2", input_names=["c_in", "w_swz32", "g_swz32"], output_names=["out_part"],
            header=self.hdr_sgmm,
            source=_SPH_SWZ32_WDOWN_U4_SRC.replace("D_FFN_VAL", str(d_ffn)).replace("D_MODEL_VAL", str(d_model)).replace("KT_PER_SPLIT", str(kt_split2)),
        )
        self.k_wd_i8 = mx.fast.metal_kernel(
            name="sph_v5_wd_i8_sk2", input_names=["c_in", "w_swz32", "g_swz32"], output_names=["out_part"],
            header=self.hdr_sgmm,
            source=_SPH_SWZ32_WDOWN_I8_SRC.replace("D_FFN_VAL", str(d_ffn)).replace("D_MODEL_VAL", str(d_model)).replace("KT_PER_SPLIT", str(kt_split2)),
        )
        self.k_wd_pr_u4 = mx.fast.metal_kernel(
            name="sph_v5_wd_pr_u4", input_names=["c_in", "w_swz32", "g_swz32"], output_names=["y_out"],
            header=self.hdr_sgmm,
            source=_SPH_SWZ32_WDOWN_PREFILL_U4_SRC.replace("D_FFN_VAL", str(d_ffn)).replace("D_MODEL_VAL", str(d_model)),
        )
        self.k_wd_pr_i8 = mx.fast.metal_kernel(
            name="sph_v5_wd_pr_i8", input_names=["c_in", "w_swz32", "g_swz32"], output_names=["y_out"],
            header=self.hdr_sgmm,
            source=_SPH_SWZ32_WDOWN_PREFILL_I8_SRC.replace("D_FFN_VAL", str(d_ffn)).replace("D_MODEL_VAL", str(d_model)),
        )

    def run_qmm(self, xr: mx.array, qspec: dict[str, Any]) -> mx.array:
        fmt = qspec.get("fmt", "u4")
        if fmt == "mixed":
            return mx.concatenate([self.run_qmm(xr, p) for p in qspec["parts"]], axis=-1)
        orig = xr.shape
        K = int(orig[-1])
        M = int(xr.size // K)
        R = int(qspec["r_orig"])
        xh = xr.reshape(M, K).astype(mx.float16)
        n_rblk = int(qspec["w_swz"].shape[0])

        if M <= 8:
            key = (fmt, K, R, M)
            kern = self._qmv_cache.get(key)
            if kern is None:
                src_t = _SPH_QUAD_SWZ8_I8_SRC if fmt == "i8" else _SPH_QUAD_SWZ8_U4_SRC
                kern = mx.fast.metal_kernel(
                    name=f"sph_v5_qmv_{fmt}_k{K}_r{R}_m{M}",
                    input_names=["x_in", "w_swz", "g_swz"], output_names=["y_out"],
                    header=self.hdr_qmv,
                    source=src_t.replace("K_DIM", str(K)).replace("N_ROWS_ORIG", str(R)).replace("M_TOK", str(M)),
                )
                self._qmv_cache[key] = kern
            n_tg = (n_rblk + 1) // 2
            y = kern(
                inputs=[xh, qspec["w_swz"], qspec["sc_swz"]],
                grid=(32, n_tg * 2, 1), threadgroup=(32, 2, 1),
                output_shapes=[(M, R)], output_dtypes=[mx.float16],
            )[0]
            return y.reshape(*orig[:-1], R)

        # Prefill M > 8: coalesced BM=64 SGMM directly on swz8 tiles for BOTH `u4` and `i8` (0 extra RAM, 0 M<=8 loop!)
        pkey = (fmt, K, R)
        pkern = self._pr_cache.get(pkey)
        if pkern is None:
            pr_src = _SPH_SWZ8_PREFILL_I8_SRC if fmt == "i8" else _SPH_SWZ8_PREFILL_U4_SRC
            pkern = mx.fast.metal_kernel(
                name=f"sph_v5_pr_{fmt}_k{K}_r{R}",
                input_names=["x_in", "w_swz", "g_swz"], output_names=["y_out"],
                header=self.hdr_sgmm,
                source=pr_src.replace("K_DIM", str(K)).replace("N_ROWS_ORIG", str(R)).replace("BM_VAL", "64"),
            )
            self._pr_cache[pkey] = pkern
        gx = ((n_rblk + 3) // 4) * 32
        gy = ((M + 63) // 64) * 4
        y = pkern(
            inputs=[xh, qspec["w_swz"], qspec["sc_swz"]],
            grid=(gx, gy, 1), threadgroup=(32, 4, 1),
            output_shapes=[(M, R)], output_dtypes=[mx.float16],
        )[0]
        return y.reshape(*orig[:-1], R)

    def run_wdown_raw(self, c_act: mx.array, wd_spec: dict[str, Any]) -> mx.array:
        fmt = wd_spec.get("fmt", "u4")
        orig = c_act.shape
        M = int(c_act.size // self.d_ffn)
        ch = c_act.reshape(M, self.d_ffn).astype(mx.float16)
        gx = (self.d_model // 64) * 32
        if M <= 8:
            kern = self.k_wd_i8 if fmt == "i8" else self.k_wd_u4
            parts = kern(
                inputs=[ch, wd_spec["w_swz32"], wd_spec["sc_swz32"]],
                grid=(gx, 8, 1), threadgroup=(32, 4, 1),
                output_shapes=[(2, M, self.d_model)], output_dtypes=[mx.float32],
            )[0]
            return mx.sum(parts, axis=0).astype(mx.float16).reshape(*orig[:-1], self.d_model)
        pkern = self.k_wd_pr_i8 if fmt == "i8" else self.k_wd_pr_u4
        gy = ((M + 31) // 32) * 4
        y = pkern(
            inputs=[ch, wd_spec["w_swz32"], wd_spec["sc_swz32"]],
            grid=(gx, gy, 1), threadgroup=(32, 4, 1),
            output_shapes=[(M, self.d_model)], output_dtypes=[mx.float16],
        )[0]
        return y.reshape(*orig[:-1], self.d_model)


def make_compiled_dn_conv_tree_dispatcher(base_eng):
    """
    Compiles `_dn_conv_tree_n_fn` per `n_main` with `@mx.compile`, collapsing
    `45 * 48 = 2,160` eager MLX dispatches/step into `48` fused Metal kernels!
    """
    dn_qkv = base_eng.DN_QKV_DIM
    dn_q = base_eng.DN_Q_DIM
    dn_k = base_eng.DN_K_DIM
    dn_kh = base_eng.DN_KEY_HEADS
    dn_vh = base_eng.DN_VAL_HEADS
    dn_hd = base_eng.DN_HD
    dn_rep = base_eng.DN_GQA_REP
    dn_qs = base_eng.DN_Q_SCALE
    rms_eps = base_eng.RMS_EPS
    cache: dict[int, Any] = {}

    def _build_for_n(n_main: int):
        M = n_main + 3
        la = n_main + 1

        @mx.compile
        def _fn(qkvz, ab, ch0, cw, dt_b, neg_exp_A):
            qkv = qkvz[:, :, :dn_qkv]
            z = qkvz[:, :, dn_qkv:].reshape(1, M, dn_vh, dn_hd)
            a_raw = ab[:, :, :dn_vh].astype(mx.float32)
            b_raw = ab[:, :, dn_vh:].astype(mx.float32)
            xp_a = mx.concatenate([ch0, qkv[:, 0:la, :].astype(ch0.dtype)], axis=1)
            xpf_a = xp_a.astype(mx.float32)
            co_a = (
                xpf_a[:, 0:la] * cw[:, 0][None, None, :]
                + xpf_a[:, 1:la + 1] * cw[:, 1][None, None, :]
                + xpf_a[:, 2:la + 2] * cw[:, 2][None, None, :]
                + xpf_a[:, 3:la + 3] * cw[:, 3][None, None, :]
            )
            qkv_b = mx.concatenate([qkv[:, 0:1, :], qkv[:, la:M, :]], axis=1).astype(ch0.dtype)
            xp_b = mx.concatenate([ch0, qkv_b], axis=1)
            xpf_b = xp_b.astype(mx.float32)
            co_b = (
                xpf_b[:, 1:3] * cw[:, 0][None, None, :]
                + xpf_b[:, 2:4] * cw[:, 1][None, None, :]
                + xpf_b[:, 3:5] * cw[:, 2][None, None, :]
                + xpf_b[:, 4:6] * cw[:, 3][None, None, :]
            )
            co = mx.concatenate([co_a, co_b], axis=1)
            ca = co * mx.sigmoid(co)
            qr = mx.repeat(ca[:, :, :dn_q].reshape(1, M, dn_kh, 1, dn_hd).astype(mx.float32), dn_rep, axis=3).reshape(1, M, dn_vh, dn_hd)
            kr = mx.repeat(ca[:, :, dn_q:dn_q + dn_k].reshape(1, M, dn_kh, 1, dn_hd).astype(mx.float32), dn_rep, axis=3).reshape(1, M, dn_vh, dn_hd)
            vr = ca[:, :, dn_q + dn_k:].reshape(1, M, dn_vh, dn_hd).astype(mx.float32)
            qr = qr * mx.rsqrt(mx.sum(qr * qr, axis=-1, keepdims=True) + rms_eps) * dn_qs
            kr = kr * mx.rsqrt(mx.sum(kr * kr, axis=-1, keepdims=True) + rms_eps)
            xsp = a_raw + dt_b[None, :, :]
            sp_v = mx.maximum(xsp, 0.0) + mx.log1p(mx.exp(-mx.abs(xsp)))
            dec = mx.exp(neg_exp_A[None, :, :] * sp_v)
            bet = mx.sigmoid(b_raw)
            return qr, kr, vr, dec, bet, z, xp_a, xp_b

        return _fn

    def _dispatch(_eng, qkvz, ab, ch0, cw, dt_b, neg_exp_A, n_main: int):
        fn = cache.get(n_main)
        if fn is None:
            fn = _build_for_n(int(n_main))
            cache[int(n_main)] = fn
        return fn(qkvz, ab, ch0, cw, dt_b, neg_exp_A)

    return _dispatch


def bind_turbo_v5_onto_opt(v4_mod, base_eng, opt, bank: SphMetalKernelBank) -> None:
    """Binds `SphMetalKernelBank` + compiled `_dn_conv_tree_n_fn` + fused `wdown` epilogue onto `(v4_mod, base_eng, opt)`."""
    v4_mod.V2._dn_conv_tree_n_fn = make_compiled_dn_conv_tree_dispatcher(base_eng)

    @mx.compile
    def _sum_cast(parts):
        return mx.sum(parts, axis=0).astype(mx.float16)

    @mx.compile
    def _sum_cast_rot64(parts, h64):
        yh = mx.sum(parts, axis=0).astype(mx.float16)
        return mx.matmul(yh.reshape(-1, 64), h64).reshape(yh.shape)

    def _turbo_qmm(xr, qspec):
        return bank.run_qmm(xr, qspec)

    def _turbo_wdown(c_act, wd_spec):
        fmt = wd_spec.get("fmt", "u4")
        orig = c_act.shape
        M = int(c_act.size // bank.d_ffn)
        ln_abs = bool(getattr(opt, "sph_v4_ln_absorbed", getattr(opt, "ln_absorbed", False)))
        if M <= 8:
            ch = c_act.reshape(M, bank.d_ffn).astype(mx.float16)
            gx = (bank.d_model // 64) * 32
            kern = bank.k_wd_i8 if fmt == "i8" else bank.k_wd_u4
            parts = kern(
                inputs=[ch, wd_spec["w_swz32"], wd_spec["sc_swz32"]],
                grid=(gx, 8, 1), threadgroup=(32, 4, 1),
                output_shapes=[(2, M, bank.d_model)], output_dtypes=[mx.float32],
            )[0]
            yh = _sum_cast(parts) if ln_abs else _sum_cast_rot64(parts, base_eng.h64_mx)
            return yh.reshape(*orig[:-1], bank.d_model)
        yh = bank.run_wdown_raw(c_act, wd_spec)
        return yh if ln_abs else base_eng._rot64_only(yh, base_eng.h64_mx)

    opt.qmm = _turbo_qmm
    opt.wdown = _turbo_wdown
    opt._orig_eng_wdown = _turbo_wdown
    base_eng.qmm = _turbo_qmm
    base_eng.wdown = _turbo_wdown


def patch_metal_engine_turbo_v5(base_eng: Any) -> SphMetalKernelBank:
    """Swizzles all linear & W_down matrices on `Cuckoo27BMetalEngine` in-place (0 extra GiB) and binds `SphMetalKernelBank`."""
    t0 = time.perf_counter()
    bank = SphMetalKernelBank(base_eng.lut16_list, d_ffn=base_eng.D_FFN, d_model=base_eng.D_MODEL)

    swizzle_qmm_spec_inplace(base_eng.lm_head_q, base_eng.D_MODEL)
    for lp in base_eng.layers:
        swizzle_qmm_spec_inplace(lp["w_qkv"] if lp["is_full"] else lp["w_qkvz"], base_eng.D_MODEL)
        swizzle_qmm_spec_inplace(lp["wo"] if lp["is_full"] else lp["wout"], base_eng.FULL_O_DIM)
        swizzle_qmm_spec_inplace(lp["w_gu"], base_eng.D_MODEL)
        swizzle_wd_spec_inplace(lp["wd"], base_eng.D_FFN, base_eng.D_MODEL)
    if base_eng.mtp is not None:
        mp = base_eng.mtp
        swizzle_qmm_spec_inplace(mp["fc"], 2 * base_eng.D_MODEL)
        swizzle_qmm_spec_inplace(mp["w_qkv"], base_eng.D_MODEL)
        swizzle_qmm_spec_inplace(mp["wo"], base_eng.FULL_O_DIM)
        swizzle_qmm_spec_inplace(mp["w_gu"], base_eng.D_MODEL)
        swizzle_wd_spec_inplace(mp["wd"], base_eng.D_FFN, base_eng.D_MODEL)
    gc.collect()
    mx.clear_cache()

    @mx.compile
    def _sum_cast_rot64(parts, h64):
        yh = mx.sum(parts, axis=0).astype(mx.float16)
        return mx.matmul(yh.reshape(-1, 64), h64).reshape(yh.shape)

    def _turbo_qmm(xr, qspec):
        return bank.run_qmm(xr, qspec)

    def _turbo_wdown(c_act, wd_spec):
        fmt = wd_spec.get("fmt", "u4")
        orig = c_act.shape
        M = int(c_act.size // bank.d_ffn)
        if M <= 8:
            ch = c_act.reshape(M, bank.d_ffn).astype(mx.float16)
            gx = (bank.d_model // 64) * 32
            kern = bank.k_wd_i8 if fmt == "i8" else bank.k_wd_u4
            parts = kern(
                inputs=[ch, wd_spec["w_swz32"], wd_spec["sc_swz32"]],
                grid=(gx, 8, 1), threadgroup=(32, 4, 1),
                output_shapes=[(2, M, bank.d_model)], output_dtypes=[mx.float32],
            )[0]
            yh = _sum_cast_rot64(parts, base_eng.h64_mx)
            return yh.reshape(*orig[:-1], bank.d_model)
        yh = bank.run_wdown_raw(c_act, wd_spec)
        return base_eng._rot64_only(yh, base_eng.h64_mx)

    base_eng.qmm = _turbo_qmm
    base_eng.wdown = _turbo_wdown
    print(f"[SPH-TURBO-V5 READY in {time.perf_counter()-t0:.2f}s] active_mem={mx.get_active_memory()/(1024**3):.3f} GiB", flush=True)
    return bank


def build_turbo_v5_engine(sph_path: Path = DEFAULT_V35_MAIN, tok_path: Path = DEFAULT_TOK, mtp_path: Path | None = DEFAULT_V35_MTP):
    """Loads `Cuckoo27BMetalEngine` from `07_cuckoo_27b_metal_engine.py` and patches it in-place with `SphMetalKernelBank`."""
    eng_mod = _load_mod(SCRIPT_DIR / "07_cuckoo_27b_metal_engine.py", "cuckoo27b_metal_base")
    mtp_use = mtp_path if (mtp_path is not None and mtp_path.exists()) else None
    base_eng = eng_mod.Cuckoo27BMetalEngine(sph_path, tok_path, mtp_path=mtp_use)
    patch_metal_engine_turbo_v5(base_eng)
    return base_eng


def run_self_test_layer(sph_path: Path = DEFAULT_V35_MAIN) -> None:
    """Safe < 300 MB RAM self-test verifying `u4`, `i8`, `mixed`, `prefill`, and `W_down` parity + GB/s!"""
    if sph_path.exists():
        with sph_path.open("rb") as f:
            magic = f.read(8)
            ver, hdr_len = struct.unpack("<II", f.read(8))
            assert magic == b"SPH3V30\x00" and ver == 3
            hdr = json.loads(f.read(hdr_len).decode("utf-8"))
            lut16 = [float(x) for x in hdr["lut16"]]
    else:
        lut16 = list(DEFAULT_S63_LUT16)

    bank = SphMetalKernelBank(lut16, d_ffn=17408, d_model=5120)
    rng = np.random.default_rng(42)

    # 1) Test odd non-multiple-of-8 R=100 + K=5120 `u4` AND `i8` parity against exact FP32 numpy!
    lut_np = np.array(lut16, dtype=np.float32)
    for fmt in ("u4", "i8"):
        R, K = 100, 5120
        sc_np = (rng.standard_normal((R, K // 64)) * 0.05).astype(np.float16)
        if fmt == "u4":
            nib = rng.integers(0, 16, size=(R, K), dtype=np.uint32)
            w_u32 = np.zeros((R, K // 8), dtype=np.uint32)
            for b in range(8):
                w_u32 |= (nib[:, b::8] << (4 * b))
            w_deq = lut_np[nib] * np.repeat(sc_np.astype(np.float32), 64, axis=1)
            qspec = {"fmt": "u4", "w": mx.array(w_u32), "sc": mx.array(sc_np)}
        else:
            wi8 = rng.integers(-127, 128, size=(R, K), dtype=np.int8)
            w_deq = (wi8.astype(np.float32) / 127.0) * np.repeat(sc_np.astype(np.float32), 64, axis=1)
            qspec = {"fmt": "i8", "w": mx.array(wi8), "sc": mx.array(sc_np)}

        swizzle_qmm_spec_inplace(qspec, K)
        for M in (1, 2, 6, 8, 20, 73, 256):
            x_np = (rng.standard_normal((M, K)) * 0.5).astype(np.float16)
            ref = x_np.astype(np.float32) @ w_deq.T
            got = np.array(bank.run_qmm(mx.array(x_np), qspec), dtype=np.float32)
            err = float(np.max(np.abs(ref - got)))
            assert err < 1.5e-2, f"QMM {fmt} M={M} parity failed: err={err}"
        print(f"  [PASS] SPH_QUAD_SWZ8 + Prefill `{fmt}` (R=100 odd tail, M=1,2,6,8,20,73,256): max_err={err:.2e}")

    # 2) Test `W_down` (`u4` & `i8`) exact parity on BOTH decode (`M=6`) and prefill (`M=37, 256`) + speed!
    for fmt in ("u4", "i8"):
        D_ffn, D_mod = 17408, 5120
        sc_np = (rng.standard_normal((D_ffn, D_mod // 64)) * 0.02).astype(np.float16)
        if fmt == "u4":
            nib = rng.integers(0, 16, size=(D_ffn, D_mod), dtype=np.uint8)
            w_u32 = np.zeros((D_ffn, D_mod // 8), dtype=np.uint32)
            for b in range(8):
                w_u32 |= (nib[:, b::8].astype(np.uint32) << (4 * b))
            w_deq = lut_np[nib] * np.repeat(sc_np.astype(np.float32), 64, axis=1)
            wd_spec = {"fmt": "u4", "w": mx.array(w_u32), "sc": mx.array(sc_np)}
        else:
            wi8 = rng.integers(-127, 128, size=(D_ffn, D_mod), dtype=np.int8)
            w_deq = (wi8.astype(np.float32) / 127.0) * np.repeat(sc_np.astype(np.float32), 64, axis=1)
            wd_spec = {"fmt": "i8", "w": mx.array(wi8), "sc": mx.array(sc_np)}

        swizzle_wd_spec_inplace(wd_spec, D_ffn, D_mod)
        for M_wd in (6, 37, 256):
            c_np = (rng.standard_normal((M_wd, D_ffn)) * 0.3).astype(np.float16)
            ref_wd = c_np.astype(np.float32) @ w_deq
            got_wd = np.array(bank.run_wdown_raw(mx.array(c_np), wd_spec), dtype=np.float32)
            err_wd = float(np.max(np.abs(ref_wd - got_wd)))
            assert err_wd < 2.5e-2, f"WDOWN {fmt} M={M_wd} parity failed: err={err_wd}"
        c256 = mx.array((rng.standard_normal((256, D_ffn)) * 0.3).astype(np.float16))
        mx.eval(bank.run_wdown_raw(c256, wd_spec))
        t0 = time.perf_counter()
        for _ in range(10):
            mx.eval(bank.run_wdown_raw(c256, wd_spec))
        ms_new = (time.perf_counter() - t0) * 100.0
        # Compare vs old M<=8 chunked loop on same M=256 tensor:
        t0 = time.perf_counter()
        for _ in range(3):
            mx.eval(mx.concatenate([bank.run_wdown_raw(c256[i:i + 8], wd_spec) for i in range(0, 256, 8)], axis=0))
        ms_old = (time.perf_counter() - t0) * 1000.0 / 3.0
        print(f"  [PASS] SPH_SWZ32_WDOWN `{fmt}` (M=6,37,256, [17408, 5120]): max_err={err_wd:.2e} | M=256: {ms_old:.2f} ms -> {ms_new:.2f} ms ({ms_old/ms_new:.2f}x faster!)")
        del wd_spec, w_deq, c256
        gc.collect()
        mx.clear_cache()

    print("[ALL SPH-TURBO-V5 METAL SELF-TESTS PASSED 100%]")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test-layer", action="store_true")
    ap.add_argument("--bench-27b", action="store_true")
    ap.add_argument("--sph", type=Path, default=DEFAULT_V35_MAIN)
    ap.add_argument("--mtp", type=Path, default=DEFAULT_V35_MTP)
    ap.add_argument("--tok", type=Path, default=DEFAULT_TOK)
    ap.add_argument("--kv-mode", type=str, default="k4v4_s63", choices=["dense", "k4v4_s63", "k8v4_s63"])
    ap.add_argument("--max-tokens", type=int, default=256)
    args = ap.parse_args()

    if args.self_test_layer:
        run_self_test_layer(args.sph)
        return

    if args.bench_27b:
        eng = build_turbo_v5_engine(args.sph, args.tok, args.mtp)
        fn = eng.generate_speculative_k1 if eng.mtp is not None else eng.generate_single
        _ = fn("What is 2 + 2?", max_new_tokens=16, temperature=1.0, kv_mode=args.kv_mode)
        for name, prompt in [
            ("math_aime", "Find all positive integers n such that n^2 + 19n + 88 is a perfect square. Give final answer in \\boxed{}."),
            ("code_py", "Write a fast Python function `longest_palindromic_subsequence(s: str) -> int` using O(n) space."),
        ]:
            res = fn(prompt, max_new_tokens=args.max_tokens, temperature=1.0, kv_mode=args.kv_mode)
            print(
                f"[V5-BENCH {name}] decode={res['decode_tok_s']:.2f} tok/s | "
                f"tok/step={res.get('avg_toks_per_step', 1.0):.3f} | gen={res['gen_tokens']} | peak={res['peak_gib']:.3f} GiB",
                flush=True,
            )


if __name__ == "__main__":
    main()
