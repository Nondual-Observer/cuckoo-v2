#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
07b_metal_spherical_tiered_kv.py
================================================================================
Apple Silicon Metal (MLX) 4-bit / 8-bit Spherical `TieredKV` (`FWHT-64 + S63/S255`,
`0` bias, `sg=64`) with Zero-Rollback `MTP` Staging + GQA/MTP-Fused SIMD-32 Metal
Far-Tier Hadamard-Domain Split-K Attention Kernel for `Qwen3.8-27B` (`16` FullAttn).

Memory on Mac M1 Max (`32 GiB Unified Memory`):
  - `k4v4_s63` (`3.67x`): `0.544 GiB @ 32K` (`4.29 GiB @ 262K` -> full 262K fits 32 GiB Mac!)
  - `k8v4_s63` (`2.52x`): `0.793 GiB @ 32K` (`6.28 GiB @ 262K`)

Metal GQA+MTP-Fused Kernel Design (`threadgroup = (32, GQA, 1)`):
  - `1` threadgroup per `(kv_h, split_id)` serves ALL `GQA` (`6`) heads AND ALL `Q_LEN`
    (`1` or `2`) MTP queries simultaneously!
  - Dequantizes `k_u32` and `v_u32` ONCE into `threadgroup float kv_sh[256]` via
    `threadgroup float s_lut[16]` (ZERO register stack spills, **6x..12x less DRAM reads**!).
  - Online softmax via `simd_sum` directly in Hadamard domain (`<H64 q, H64 k> == <q, k>`),
    followed by `@mx.compile` fused Split-K + hot-tier FP32 LSE merge!
================================================================================
"""
from __future__ import annotations

import math
import time
import numpy as np

S63_POS_NP = np.array([0.04814, 0.14543, 0.24589, 0.35224, 0.46844, 0.60124, 0.76462, 1.00000], dtype=np.float32)
S63_LUT_NP = np.concatenate([-S63_POS_NP[::-1], S63_POS_NP]).astype(np.float32)
S63_MIDS_NP = (0.5 * (S63_LUT_NP[:-1] + S63_LUT_NP[1:])).astype(np.float32)


def build_h64_np() -> np.ndarray:
    h = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.float32)
    for _ in range(5):
        h = np.kron(h, np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.float32))
    return (h / 8.0).astype(np.float32)


_METAL_TKV_K4V4_GQA_SRC = """
    uint kv_h     = threadgroup_position_in_grid.x;   // 0 .. N_KV - 1
    uint split_id = threadgroup_position_in_grid.y;   // 0 .. SPLIT_K - 1
    uint lane     = thread_position_in_threadgroup.x; // 0 .. 31
    uint g_i      = thread_position_in_threadgroup.y; // 0 .. GQA - 1 (6)

    threadgroup float s_lut[16];
    threadgroup half k_sh[GQA_VAL][256];
    threadgroup half v_sh[GQA_VAL][256];

    if (g_i == 0 && lane < 16) s_lut[lane] = lut16[lane];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int far_len = far_len_buf[0];
    int chunk   = (far_len + SPLIT_K_VAL - 1) / SPLIT_K_VAL;
    int t_start = int(split_id) * chunk;
    int t_end   = min(far_len, t_start + chunk);

    uint h_q = kv_h * GQA_VAL + g_i;

    if (far_len <= 0 || t_start >= t_end) {
        for (uint qi = 0; qi < Q_LEN_VAL; ++qi) {
            uint head_idx = qi * N_Q_VAL + h_q;
            uint out_idx = head_idx * SPLIT_K_VAL + split_id;
            uint out_off = out_idx * 256 + lane * 8;
            if (lane == 0) {
                pm[out_idx] = -1e30f;
                pl[out_idx] = 0.0f;
            }
            for (uint j = 0; j < 8; ++j) pacc[out_off + j] = 0.0f;
        }
        return;
    }

    float q8[Q_LEN_VAL][8];
    float acc8[Q_LEN_VAL][8];
    float m_cur[Q_LEN_VAL];
    float l_cur[Q_LEN_VAL];
    for (uint qi = 0; qi < Q_LEN_VAL; ++qi) {
        uint head_idx = qi * N_Q_VAL + h_q;
        uint q_off = head_idx * 256 + lane * 8;
        m_cur[qi] = -1e30f;
        l_cur[qi] = 0.0f;
        for (uint j = 0; j < 8; ++j) {
            q8[qi][j] = float(q_rot[q_off + j]);
            acc8[qi][j] = 0.0f;
        }
    }

    uint grp = lane >> 3;
    uint kv_row_base = kv_h * FAR_CAP_VAL;
    uint sh_off = lane * 8;
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float SM_LOG2E = SM_SCALE_VAL * LOG2E;

    // ALL 6 warps cooperatively unpack 6 tokens in parallel + block-max fast::exp2!
    for (int t0 = t_start; t0 < t_end; t0 += GQA_VAL) {
        int t_me = t0 + int(g_i);
        if (t_me < t_end) {
            uint tok_idx = kv_row_base + uint(t_me);
            uint pk = k_u32[tok_idx * 32 + lane];
            float ksc = float(k_sc[tok_idx * 4 + grp]);
            k_sh[g_i][sh_off + 0] = half(s_lut[pk & 15u] * ksc); pk >>= 4;
            k_sh[g_i][sh_off + 1] = half(s_lut[pk & 15u] * ksc); pk >>= 4;
            k_sh[g_i][sh_off + 2] = half(s_lut[pk & 15u] * ksc); pk >>= 4;
            k_sh[g_i][sh_off + 3] = half(s_lut[pk & 15u] * ksc); pk >>= 4;
            k_sh[g_i][sh_off + 4] = half(s_lut[pk & 15u] * ksc); pk >>= 4;
            k_sh[g_i][sh_off + 5] = half(s_lut[pk & 15u] * ksc); pk >>= 4;
            k_sh[g_i][sh_off + 6] = half(s_lut[pk & 15u] * ksc); pk >>= 4;
            k_sh[g_i][sh_off + 7] = half(s_lut[pk & 15u] * ksc);
            uint pv = v_u32[tok_idx * 32 + lane];
            float vsc = float(v_sc[tok_idx * 4 + grp]);
            v_sh[g_i][sh_off + 0] = half(s_lut[pv & 15u] * vsc); pv >>= 4;
            v_sh[g_i][sh_off + 1] = half(s_lut[pv & 15u] * vsc); pv >>= 4;
            v_sh[g_i][sh_off + 2] = half(s_lut[pv & 15u] * vsc); pv >>= 4;
            v_sh[g_i][sh_off + 3] = half(s_lut[pv & 15u] * vsc); pv >>= 4;
            v_sh[g_i][sh_off + 4] = half(s_lut[pv & 15u] * vsc); pv >>= 4;
            v_sh[g_i][sh_off + 5] = half(s_lut[pv & 15u] * vsc); pv >>= 4;
            v_sh[g_i][sh_off + 6] = half(s_lut[pv & 15u] * vsc); pv >>= 4;
            v_sh[g_i][sh_off + 7] = half(s_lut[pv & 15u] * vsc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int n_blk = min(int(GQA_VAL), t_end - t0);
        float sc_blk[Q_LEN_VAL][GQA_VAL];
        float m_blk[Q_LEN_VAL];
        for (uint qi = 0; qi < Q_LEN_VAL; ++qi) m_blk[qi] = -1e30f;

        for (int b = 0; b < n_blk; ++b) {
            float kv0 = float(k_sh[b][sh_off + 0]), kv1 = float(k_sh[b][sh_off + 1]), kv2 = float(k_sh[b][sh_off + 2]), kv3 = float(k_sh[b][sh_off + 3]);
            float kv4 = float(k_sh[b][sh_off + 4]), kv5 = float(k_sh[b][sh_off + 5]), kv6 = float(k_sh[b][sh_off + 6]), kv7 = float(k_sh[b][sh_off + 7]);
            for (uint qi = 0; qi < Q_LEN_VAL; ++qi) {
                float d = fma(kv0, q8[qi][0], fma(kv1, q8[qi][1], fma(kv2, q8[qi][2], fma(kv3, q8[qi][3],
                          fma(kv4, q8[qi][4], fma(kv5, q8[qi][5], fma(kv6, q8[qi][6], kv7 * q8[qi][7])))))));
                float sc = simd_sum(d) * SM_LOG2E;
                sc_blk[qi][b] = sc;
                m_blk[qi] = fmax(m_blk[qi], sc);
            }
        }

        // Rescale acc8 ONCE per 6-token block (6x fewer rescalings!)
        for (uint qi = 0; qi < Q_LEN_VAL; ++qi) {
            float m_new = fmax(m_cur[qi], m_blk[qi]);
            float alpha = (m_cur[qi] > -1e29f) ? fast::exp2(m_cur[qi] - m_new) : 0.0f;
            l_cur[qi] *= alpha;
            for (uint j = 0; j < 8; ++j) acc8[qi][j] *= alpha;
            m_cur[qi] = m_new;
        }

        for (int b = 0; b < n_blk; ++b) {
            float vv0 = float(v_sh[b][sh_off + 0]), vv1 = float(v_sh[b][sh_off + 1]), vv2 = float(v_sh[b][sh_off + 2]), vv3 = float(v_sh[b][sh_off + 3]);
            float vv4 = float(v_sh[b][sh_off + 4]), vv5 = float(v_sh[b][sh_off + 5]), vv6 = float(v_sh[b][sh_off + 6]), vv7 = float(v_sh[b][sh_off + 7]);
            for (uint qi = 0; qi < Q_LEN_VAL; ++qi) {
                float p = fast::exp2(sc_blk[qi][b] - m_cur[qi]);
                l_cur[qi] += p;
                acc8[qi][0] = fma(vv0, p, acc8[qi][0]);
                acc8[qi][1] = fma(vv1, p, acc8[qi][1]);
                acc8[qi][2] = fma(vv2, p, acc8[qi][2]);
                acc8[qi][3] = fma(vv3, p, acc8[qi][3]);
                acc8[qi][4] = fma(vv4, p, acc8[qi][4]);
                acc8[qi][5] = fma(vv5, p, acc8[qi][5]);
                acc8[qi][6] = fma(vv6, p, acc8[qi][6]);
                acc8[qi][7] = fma(vv7, p, acc8[qi][7]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    constexpr float LN2 = 0.6931471805599453f;
    for (uint qi = 0; qi < Q_LEN_VAL; ++qi) {
        uint head_idx = qi * N_Q_VAL + h_q;
        uint out_idx = head_idx * SPLIT_K_VAL + split_id;
        uint out_off = out_idx * 256 + lane * 8;
        if (lane == 0) {
            pm[out_idx] = (m_cur[qi] > -1e29f) ? (m_cur[qi] * LN2) : -1e30f;
            pl[out_idx] = l_cur[qi];
        }
        for (uint j = 0; j < 8; ++j) pacc[out_off + j] = acc8[qi][j];
    }
"""

_METAL_TKV_K8V4_GQA_SRC = """
    uint kv_h     = threadgroup_position_in_grid.x;
    uint split_id = threadgroup_position_in_grid.y;
    uint lane     = thread_position_in_threadgroup.x;
    uint g_i      = thread_position_in_threadgroup.y;

    threadgroup float s_lut[16];
    threadgroup half k_sh[GQA_VAL][256];
    threadgroup half v_sh[GQA_VAL][256];

    if (g_i == 0 && lane < 16) s_lut[lane] = lut16[lane];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int far_len = far_len_buf[0];
    int chunk   = (far_len + SPLIT_K_VAL - 1) / SPLIT_K_VAL;
    int t_start = int(split_id) * chunk;
    int t_end   = min(far_len, t_start + chunk);

    uint h_q = kv_h * GQA_VAL + g_i;

    if (far_len <= 0 || t_start >= t_end) {
        for (uint qi = 0; qi < Q_LEN_VAL; ++qi) {
            uint head_idx = qi * N_Q_VAL + h_q;
            uint out_idx = head_idx * SPLIT_K_VAL + split_id;
            uint out_off = out_idx * 256 + lane * 8;
            if (lane == 0) {
                pm[out_idx] = -1e30f;
                pl[out_idx] = 0.0f;
            }
            for (uint j = 0; j < 8; ++j) pacc[out_off + j] = 0.0f;
        }
        return;
    }

    float L0=s_lut[0], L1=s_lut[1], L2=s_lut[2], L3=s_lut[3], L4=s_lut[4], L5=s_lut[5], L6=s_lut[6], L7=s_lut[7];
    float L8=s_lut[8], L9=s_lut[9], L10=s_lut[10], L11=s_lut[11], L12=s_lut[12], L13=s_lut[13], L14=s_lut[14], L15=s_lut[15];
    auto dec_nib = [&](uint idx) -> float {
        return (idx < 8u)
            ? ((idx < 4u) ? ((idx < 2u) ? ((idx == 0u) ? L0 : L1) : ((idx == 2u) ? L2 : L3))
                          : ((idx < 6u) ? ((idx == 4u) ? L4 : L5) : ((idx == 6u) ? L6 : L7)))
            : ((idx < 12u) ? ((idx < 10u) ? ((idx == 8u) ? L8 : L9) : ((idx == 10u) ? L10 : L11))
                           : ((idx < 14u) ? ((idx == 12u) ? L12 : L13) : ((idx == 14u) ? L14 : L15)));
    };

    float q8[Q_LEN_VAL][8];
    float acc8[Q_LEN_VAL][8];
    float m_cur[Q_LEN_VAL];
    float l_cur[Q_LEN_VAL];
    for (uint qi = 0; qi < Q_LEN_VAL; ++qi) {
        uint head_idx = qi * N_Q_VAL + h_q;
        uint q_off = head_idx * 256 + lane * 8;
        m_cur[qi] = -1e30f;
        l_cur[qi] = 0.0f;
        for (uint j = 0; j < 8; ++j) {
            q8[qi][j] = float(q_rot[q_off + j]);
            acc8[qi][j] = 0.0f;
        }
    }

    uint grp = lane >> 3;
    uint kv_row_base = kv_h * FAR_CAP_VAL;
    uint sh_off = lane * 8;
    constexpr float INV127 = 1.0f / 127.0f;

    for (int t0 = t_start; t0 < t_end; t0 += GQA_VAL) {
        int t_me = t0 + int(g_i);
        if (t_me < t_end) {
            uint tok_idx = kv_row_base + uint(t_me);
            uint k_off = tok_idx * 256 + sh_off;
            float ksc = float(k_sc[tok_idx * 4 + grp]) * INV127;
            for (uint j = 0; j < 8; ++j) k_sh[g_i][sh_off + j] = half(float(k_i8[k_off + j]) * ksc);
            uint pv = v_u32[tok_idx * 32 + lane];
            float vsc = float(v_sc[tok_idx * 4 + grp]);
            for (uint j = 0; j < 8; ++j) {
                v_sh[g_i][sh_off + j] = half(dec_nib(pv & 15u) * vsc);
                pv >>= 4;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int n_blk = min(int(GQA_VAL), t_end - t0);
        for (int b = 0; b < n_blk; ++b) {
            float kv0 = float(k_sh[b][sh_off + 0]), kv1 = float(k_sh[b][sh_off + 1]), kv2 = float(k_sh[b][sh_off + 2]), kv3 = float(k_sh[b][sh_off + 3]);
            float kv4 = float(k_sh[b][sh_off + 4]), kv5 = float(k_sh[b][sh_off + 5]), kv6 = float(k_sh[b][sh_off + 6]), kv7 = float(k_sh[b][sh_off + 7]);
            float vv0 = float(v_sh[b][sh_off + 0]), vv1 = float(v_sh[b][sh_off + 1]), vv2 = float(v_sh[b][sh_off + 2]), vv3 = float(v_sh[b][sh_off + 3]);
            float vv4 = float(v_sh[b][sh_off + 4]), vv5 = float(v_sh[b][sh_off + 5]), vv6 = float(v_sh[b][sh_off + 6]), vv7 = float(v_sh[b][sh_off + 7]);

            for (uint qi = 0; qi < Q_LEN_VAL; ++qi) {
                float d = fma(kv0, q8[qi][0], fma(kv1, q8[qi][1], fma(kv2, q8[qi][2], fma(kv3, q8[qi][3],
                          fma(kv4, q8[qi][4], fma(kv5, q8[qi][5], fma(kv6, q8[qi][6], kv7 * q8[qi][7])))))));
                float sc = simd_sum(d) * SM_SCALE_VAL;
                float m_new = fmax(m_cur[qi], sc);
                float alpha = (m_cur[qi] > -1e29f) ? exp(m_cur[qi] - m_new) : 0.0f;
                float p = exp(sc - m_new);
                l_cur[qi] = l_cur[qi] * alpha + p;
                acc8[qi][0] = fma(vv0, p, acc8[qi][0] * alpha);
                acc8[qi][1] = fma(vv1, p, acc8[qi][1] * alpha);
                acc8[qi][2] = fma(vv2, p, acc8[qi][2] * alpha);
                acc8[qi][3] = fma(vv3, p, acc8[qi][3] * alpha);
                acc8[qi][4] = fma(vv4, p, acc8[qi][4] * alpha);
                acc8[qi][5] = fma(vv5, p, acc8[qi][5] * alpha);
                acc8[qi][6] = fma(vv6, p, acc8[qi][6] * alpha);
                acc8[qi][7] = fma(vv7, p, acc8[qi][7] * alpha);
                m_cur[qi] = m_new;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint qi = 0; qi < Q_LEN_VAL; ++qi) {
        uint head_idx = qi * N_Q_VAL + h_q;
        uint out_idx = head_idx * SPLIT_K_VAL + split_id;
        uint out_off = out_idx * 256 + lane * 8;
        if (lane == 0) {
            pm[out_idx] = m_cur[qi];
            pl[out_idx] = l_cur[qi];
        }
        for (uint j = 0; j < 8; ++j) pacc[out_off + j] = acc8[qi][j];
    }
"""


_METAL_TKV_K4V4_GQA_SPARSE_SRC = """
    uint kv_h     = threadgroup_position_in_grid.x;   // 0 .. N_KV - 1
    uint split_id = threadgroup_position_in_grid.y;   // 0 .. SPLIT_K - 1
    uint lane     = thread_position_in_threadgroup.x; // 0 .. 31
    uint g_i      = thread_position_in_threadgroup.y; // 0 .. GQA - 1 (6)

    threadgroup float s_lut[16];
    threadgroup half k_sh[GQA_VAL][256];
    threadgroup half v_sh[GQA_VAL][256];

    if (g_i == 0 && lane < 16) s_lut[lane] = lut16[lane];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int n_sel_blks = meta_buf[0];
    int tail_start = meta_buf[1];
    int far_len    = meta_buf[2];
    int tb_stride  = meta_buf[3];
    int v_blk_tok  = n_sel_blks * 64;
    int tail_len   = max(0, far_len - tail_start);
    int total_v    = v_blk_tok + tail_len;
    int chunk      = (total_v + SPLIT_K_VAL - 1) / SPLIT_K_VAL;
    int v_start    = int(split_id) * chunk;
    int v_end      = min(total_v, v_start + chunk);

    uint h_q = kv_h * GQA_VAL + g_i;

    if (total_v <= 0 || v_start >= v_end) {
        for (uint qi = 0; qi < Q_LEN_VAL; ++qi) {
            uint head_idx = qi * N_Q_VAL + h_q;
            uint out_idx = head_idx * SPLIT_K_VAL + split_id;
            uint out_off = out_idx * 256 + lane * 8;
            if (lane == 0) {
                pm[out_idx] = -1e30f;
                pl[out_idx] = 0.0f;
            }
            for (uint j = 0; j < 8; ++j) pacc[out_off + j] = 0.0f;
        }
        return;
    }

    float q8[Q_LEN_VAL][8];
    float acc8[Q_LEN_VAL][8];
    float m_cur[Q_LEN_VAL];
    float l_cur[Q_LEN_VAL];
    for (uint qi = 0; qi < Q_LEN_VAL; ++qi) {
        uint head_idx = qi * N_Q_VAL + h_q;
        uint q_off = head_idx * 256 + lane * 8;
        m_cur[qi] = -1e30f;
        l_cur[qi] = 0.0f;
        for (uint j = 0; j < 8; ++j) {
            q8[qi][j] = float(q_rot[q_off + j]);
            acc8[qi][j] = 0.0f;
        }
    }

    uint grp = lane >> 3;
    uint kv_row_base = kv_h * FAR_CAP_VAL;
    uint sh_off = lane * 8;
    int tb_row = int(kv_h) * tb_stride;
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float SM_LOG2E = SM_SCALE_VAL * LOG2E;

    for (int v0 = v_start; v0 < v_end; v0 += GQA_VAL) {
        int v_me = v0 + int(g_i);
        if (v_me < v_end) {
            int t_phys;
            if (v_me < v_blk_tok) {
                int blk_id = top_blks[tb_row + (v_me >> 6)];
                t_phys = (blk_id << 6) + (v_me & 63);
            } else {
                t_phys = tail_start + (v_me - v_blk_tok);
            }
            uint tok_idx = kv_row_base + uint(t_phys);
            uint pk = k_u32[tok_idx * 32 + lane];
            float ksc = float(k_sc[tok_idx * 4 + grp]);
            k_sh[g_i][sh_off + 0] = half(s_lut[pk & 15u] * ksc); pk >>= 4;
            k_sh[g_i][sh_off + 1] = half(s_lut[pk & 15u] * ksc); pk >>= 4;
            k_sh[g_i][sh_off + 2] = half(s_lut[pk & 15u] * ksc); pk >>= 4;
            k_sh[g_i][sh_off + 3] = half(s_lut[pk & 15u] * ksc); pk >>= 4;
            k_sh[g_i][sh_off + 4] = half(s_lut[pk & 15u] * ksc); pk >>= 4;
            k_sh[g_i][sh_off + 5] = half(s_lut[pk & 15u] * ksc); pk >>= 4;
            k_sh[g_i][sh_off + 6] = half(s_lut[pk & 15u] * ksc); pk >>= 4;
            k_sh[g_i][sh_off + 7] = half(s_lut[pk & 15u] * ksc);
            uint pv = v_u32[tok_idx * 32 + lane];
            float vsc = float(v_sc[tok_idx * 4 + grp]);
            v_sh[g_i][sh_off + 0] = half(s_lut[pv & 15u] * vsc); pv >>= 4;
            v_sh[g_i][sh_off + 1] = half(s_lut[pv & 15u] * vsc); pv >>= 4;
            v_sh[g_i][sh_off + 2] = half(s_lut[pv & 15u] * vsc); pv >>= 4;
            v_sh[g_i][sh_off + 3] = half(s_lut[pv & 15u] * vsc); pv >>= 4;
            v_sh[g_i][sh_off + 4] = half(s_lut[pv & 15u] * vsc); pv >>= 4;
            v_sh[g_i][sh_off + 5] = half(s_lut[pv & 15u] * vsc); pv >>= 4;
            v_sh[g_i][sh_off + 6] = half(s_lut[pv & 15u] * vsc); pv >>= 4;
            v_sh[g_i][sh_off + 7] = half(s_lut[pv & 15u] * vsc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int n_blk = min(int(GQA_VAL), v_end - v0);
        float sc_blk[Q_LEN_VAL][GQA_VAL];
        float m_blk[Q_LEN_VAL];
        for (uint qi = 0; qi < Q_LEN_VAL; ++qi) m_blk[qi] = -1e30f;

        for (int b = 0; b < n_blk; ++b) {
            float kv0 = float(k_sh[b][sh_off + 0]), kv1 = float(k_sh[b][sh_off + 1]), kv2 = float(k_sh[b][sh_off + 2]), kv3 = float(k_sh[b][sh_off + 3]);
            float kv4 = float(k_sh[b][sh_off + 4]), kv5 = float(k_sh[b][sh_off + 5]), kv6 = float(k_sh[b][sh_off + 6]), kv7 = float(k_sh[b][sh_off + 7]);
            for (uint qi = 0; qi < Q_LEN_VAL; ++qi) {
                float d = fma(kv0, q8[qi][0], fma(kv1, q8[qi][1], fma(kv2, q8[qi][2], fma(kv3, q8[qi][3],
                          fma(kv4, q8[qi][4], fma(kv5, q8[qi][5], fma(kv6, q8[qi][6], kv7 * q8[qi][7])))))));
                float sc = simd_sum(d) * SM_LOG2E;
                sc_blk[qi][b] = sc;
                m_blk[qi] = fmax(m_blk[qi], sc);
            }
        }

        for (uint qi = 0; qi < Q_LEN_VAL; ++qi) {
            float m_new = fmax(m_cur[qi], m_blk[qi]);
            float alpha = (m_cur[qi] > -1e29f) ? fast::exp2(m_cur[qi] - m_new) : 0.0f;
            l_cur[qi] *= alpha;
            for (uint j = 0; j < 8; ++j) acc8[qi][j] *= alpha;
            m_cur[qi] = m_new;
        }

        for (int b = 0; b < n_blk; ++b) {
            float vv0 = float(v_sh[b][sh_off + 0]), vv1 = float(v_sh[b][sh_off + 1]), vv2 = float(v_sh[b][sh_off + 2]), vv3 = float(v_sh[b][sh_off + 3]);
            float vv4 = float(v_sh[b][sh_off + 4]), vv5 = float(v_sh[b][sh_off + 5]), vv6 = float(v_sh[b][sh_off + 6]), vv7 = float(v_sh[b][sh_off + 7]);
            for (uint qi = 0; qi < Q_LEN_VAL; ++qi) {
                float p = fast::exp2(sc_blk[qi][b] - m_cur[qi]);
                l_cur[qi] += p;
                acc8[qi][0] = fma(vv0, p, acc8[qi][0]);
                acc8[qi][1] = fma(vv1, p, acc8[qi][1]);
                acc8[qi][2] = fma(vv2, p, acc8[qi][2]);
                acc8[qi][3] = fma(vv3, p, acc8[qi][3]);
                acc8[qi][4] = fma(vv4, p, acc8[qi][4]);
                acc8[qi][5] = fma(vv5, p, acc8[qi][5]);
                acc8[qi][6] = fma(vv6, p, acc8[qi][6]);
                acc8[qi][7] = fma(vv7, p, acc8[qi][7]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    constexpr float LN2 = 0.6931471805599453f;
    for (uint qi = 0; qi < Q_LEN_VAL; ++qi) {
        uint head_idx = qi * N_Q_VAL + h_q;
        uint out_idx = head_idx * SPLIT_K_VAL + split_id;
        uint out_off = out_idx * 256 + lane * 8;
        if (lane == 0) {
            pm[out_idx] = (m_cur[qi] > -1e29f) ? (m_cur[qi] * LN2) : -1e30f;
            pl[out_idx] = l_cur[qi];
        }
        for (uint j = 0; j < 8; ++j) pacc[out_off + j] = acc8[qi][j];
    }
"""

_METAL_TKV_K8V4_GQA_SPARSE_SRC = """
    uint kv_h     = threadgroup_position_in_grid.x;
    uint split_id = threadgroup_position_in_grid.y;
    uint lane     = thread_position_in_threadgroup.x;
    uint g_i      = thread_position_in_threadgroup.y;

    threadgroup float s_lut[16];
    threadgroup half k_sh[GQA_VAL][256];
    threadgroup half v_sh[GQA_VAL][256];

    if (g_i == 0 && lane < 16) s_lut[lane] = lut16[lane];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int n_sel_blks = meta_buf[0];
    int tail_start = meta_buf[1];
    int far_len    = meta_buf[2];
    int tb_stride  = meta_buf[3];
    int v_blk_tok  = n_sel_blks * 64;
    int tail_len   = max(0, far_len - tail_start);
    int total_v    = v_blk_tok + tail_len;
    int chunk      = (total_v + SPLIT_K_VAL - 1) / SPLIT_K_VAL;
    int v_start    = int(split_id) * chunk;
    int v_end      = min(total_v, v_start + chunk);

    uint h_q = kv_h * GQA_VAL + g_i;

    if (total_v <= 0 || v_start >= v_end) {
        for (uint qi = 0; qi < Q_LEN_VAL; ++qi) {
            uint head_idx = qi * N_Q_VAL + h_q;
            uint out_idx = head_idx * SPLIT_K_VAL + split_id;
            uint out_off = out_idx * 256 + lane * 8;
            if (lane == 0) {
                pm[out_idx] = -1e30f;
                pl[out_idx] = 0.0f;
            }
            for (uint j = 0; j < 8; ++j) pacc[out_off + j] = 0.0f;
        }
        return;
    }

    float q8[Q_LEN_VAL][8];
    float acc8[Q_LEN_VAL][8];
    float m_cur[Q_LEN_VAL];
    float l_cur[Q_LEN_VAL];
    for (uint qi = 0; qi < Q_LEN_VAL; ++qi) {
        uint head_idx = qi * N_Q_VAL + h_q;
        uint q_off = head_idx * 256 + lane * 8;
        m_cur[qi] = -1e30f;
        l_cur[qi] = 0.0f;
        for (uint j = 0; j < 8; ++j) {
            q8[qi][j] = float(q_rot[q_off + j]);
            acc8[qi][j] = 0.0f;
        }
    }

    uint grp = lane >> 3;
    uint kv_row_base = kv_h * FAR_CAP_VAL;
    uint sh_off = lane * 8;
    int tb_row = int(kv_h) * tb_stride;
    constexpr float INV127 = 1.0f / 127.0f;
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float SM_LOG2E = SM_SCALE_VAL * LOG2E;

    for (int v0 = v_start; v0 < v_end; v0 += GQA_VAL) {
        int v_me = v0 + int(g_i);
        if (v_me < v_end) {
            int t_phys;
            if (v_me < v_blk_tok) {
                int blk_id = top_blks[tb_row + (v_me >> 6)];
                t_phys = (blk_id << 6) + (v_me & 63);
            } else {
                t_phys = tail_start + (v_me - v_blk_tok);
            }
            uint tok_idx = kv_row_base + uint(t_phys);
            uint k_off = tok_idx * 256 + sh_off;
            float ksc = float(k_sc[tok_idx * 4 + grp]) * INV127;
            for (uint j = 0; j < 8; ++j) k_sh[g_i][sh_off + j] = half(float(k_i8[k_off + j]) * ksc);
            uint pv = v_u32[tok_idx * 32 + lane];
            float vsc = float(v_sc[tok_idx * 4 + grp]);
            v_sh[g_i][sh_off + 0] = half(s_lut[pv & 15u] * vsc); pv >>= 4;
            v_sh[g_i][sh_off + 1] = half(s_lut[pv & 15u] * vsc); pv >>= 4;
            v_sh[g_i][sh_off + 2] = half(s_lut[pv & 15u] * vsc); pv >>= 4;
            v_sh[g_i][sh_off + 3] = half(s_lut[pv & 15u] * vsc); pv >>= 4;
            v_sh[g_i][sh_off + 4] = half(s_lut[pv & 15u] * vsc); pv >>= 4;
            v_sh[g_i][sh_off + 5] = half(s_lut[pv & 15u] * vsc); pv >>= 4;
            v_sh[g_i][sh_off + 6] = half(s_lut[pv & 15u] * vsc); pv >>= 4;
            v_sh[g_i][sh_off + 7] = half(s_lut[pv & 15u] * vsc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int n_blk = min(int(GQA_VAL), v_end - v0);
        float sc_blk[Q_LEN_VAL][GQA_VAL];
        float m_blk[Q_LEN_VAL];
        for (uint qi = 0; qi < Q_LEN_VAL; ++qi) m_blk[qi] = -1e30f;

        for (int b = 0; b < n_blk; ++b) {
            float kv0 = float(k_sh[b][sh_off + 0]), kv1 = float(k_sh[b][sh_off + 1]), kv2 = float(k_sh[b][sh_off + 2]), kv3 = float(k_sh[b][sh_off + 3]);
            float kv4 = float(k_sh[b][sh_off + 4]), kv5 = float(k_sh[b][sh_off + 5]), kv6 = float(k_sh[b][sh_off + 6]), kv7 = float(k_sh[b][sh_off + 7]);
            for (uint qi = 0; qi < Q_LEN_VAL; ++qi) {
                float d = fma(kv0, q8[qi][0], fma(kv1, q8[qi][1], fma(kv2, q8[qi][2], fma(kv3, q8[qi][3],
                          fma(kv4, q8[qi][4], fma(kv5, q8[qi][5], fma(kv6, q8[qi][6], kv7 * q8[qi][7])))))));
                float sc = simd_sum(d) * SM_LOG2E;
                sc_blk[qi][b] = sc;
                m_blk[qi] = fmax(m_blk[qi], sc);
            }
        }

        for (uint qi = 0; qi < Q_LEN_VAL; ++qi) {
            float m_new = fmax(m_cur[qi], m_blk[qi]);
            float alpha = (m_cur[qi] > -1e29f) ? fast::exp2(m_cur[qi] - m_new) : 0.0f;
            l_cur[qi] *= alpha;
            for (uint j = 0; j < 8; ++j) acc8[qi][j] *= alpha;
            m_cur[qi] = m_new;
        }

        for (int b = 0; b < n_blk; ++b) {
            float vv0 = float(v_sh[b][sh_off + 0]), vv1 = float(v_sh[b][sh_off + 1]), vv2 = float(v_sh[b][sh_off + 2]), vv3 = float(v_sh[b][sh_off + 3]);
            float vv4 = float(v_sh[b][sh_off + 4]), vv5 = float(v_sh[b][sh_off + 5]), vv6 = float(v_sh[b][sh_off + 6]), vv7 = float(v_sh[b][sh_off + 7]);
            for (uint qi = 0; qi < Q_LEN_VAL; ++qi) {
                float p = fast::exp2(sc_blk[qi][b] - m_cur[qi]);
                l_cur[qi] += p;
                acc8[qi][0] = fma(vv0, p, acc8[qi][0]);
                acc8[qi][1] = fma(vv1, p, acc8[qi][1]);
                acc8[qi][2] = fma(vv2, p, acc8[qi][2]);
                acc8[qi][3] = fma(vv3, p, acc8[qi][3]);
                acc8[qi][4] = fma(vv4, p, acc8[qi][4]);
                acc8[qi][5] = fma(vv5, p, acc8[qi][5]);
                acc8[qi][6] = fma(vv6, p, acc8[qi][6]);
                acc8[qi][7] = fma(vv7, p, acc8[qi][7]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    constexpr float LN2 = 0.6931471805599453f;
    for (uint qi = 0; qi < Q_LEN_VAL; ++qi) {
        uint head_idx = qi * N_Q_VAL + h_q;
        uint out_idx = head_idx * SPLIT_K_VAL + split_id;
        uint out_off = out_idx * 256 + lane * 8;
        if (lane == 0) {
            pm[out_idx] = (m_cur[qi] > -1e29f) ? (m_cur[qi] * LN2) : -1e30f;
            pl[out_idx] = l_cur[qi];
        }
        for (uint j = 0; j < 8; ++j) pacc[out_off + j] = acc8[qi][j];
    }
"""


class MetalSphericalKVContext:
    """Shared compiled GQA+MTP-fused Metal kernels + H64 + S63 LUT across all 16 FullAttn (+1 MTP) layers."""

    def __init__(
        self,
        n_q: int = 24,
        n_kv: int = 4,
        hd: int = 256,
        max_total_len: int = 36864,
        sink_n: int = 16,
        recent_n: int = 256,
        split_k: int = 16,
        anchor_top_b_prefill: int = 0,
        anchor_top_b_decode: int = 0,
        anchor_min_far: int = 2048,
    ):
        import mlx.core as mx
        self.mx = mx
        self.n_q = n_q
        self.n_kv = n_kv
        self.gqa = n_q // n_kv
        self.hd = hd
        self.sink_n = sink_n
        self.recent_n = recent_n
        self.far_cap = max(64, max_total_len - sink_n - recent_n + 64)
        self.split_k = split_k
        self.sm_scale = 1.0 / math.sqrt(float(hd))
        self.anchor_blk = 64
        self.nope_start = 64
        self.nope_dim = hd - 64
        self.max_far_blks = max(1, (self.far_cap + 63) // 64)
        self.anchor_top_b_prefill = int(anchor_top_b_prefill)
        self.anchor_top_b_decode = int(anchor_top_b_decode)
        self.anchor_min_far = int(anchor_min_far)

        self.h64_f32 = mx.array(build_h64_np(), dtype=mx.float32)
        self.h64_f16 = self.h64_f32.astype(mx.float16)
        self.lut16_f32 = mx.array(S63_LUT_NP, dtype=mx.float32)
        self.mids15_f32 = mx.array(S63_MIDS_NP, dtype=mx.float32)
        self.shifts_u32 = mx.array([0, 4, 8, 12, 16, 20, 24, 28], dtype=mx.uint32)
        mx.eval(self.h64_f32, self.h64_f16, self.lut16_f32, self.mids15_f32, self.shifts_u32)

        self.kern_k4v4 = {}
        self.kern_k8v4 = {}
        self.kern_k4v4_sparse = {}
        self.kern_k8v4_sparse = {}
        for ql in (1, 2):
            rep = lambda s, qv=ql: (
                s.replace("N_Q_VAL", str(n_q))
                .replace("GQA_VAL", str(self.gqa))
                .replace("FAR_CAP_VAL", str(self.far_cap))
                .replace("SPLIT_K_VAL", str(split_k))
                .replace("Q_LEN_VAL", str(qv))
                .replace("SM_SCALE_VAL", f"{self.sm_scale:.8f}f")
            )
            self.kern_k4v4[ql] = mx.fast.metal_kernel(
                name=f"tkv_k4v4_gqa_q{ql}_fc{self.far_cap}_sk{split_k}",
                input_names=["q_rot", "k_u32", "k_sc", "v_u32", "v_sc", "lut16", "far_len_buf"],
                output_names=["pm", "pl", "pacc"],
                source=rep(_METAL_TKV_K4V4_GQA_SRC),
            )
            self.kern_k8v4[ql] = mx.fast.metal_kernel(
                name=f"tkv_k8v4_gqa_q{ql}_fc{self.far_cap}_sk{split_k}",
                input_names=["q_rot", "k_i8", "k_sc", "v_u32", "v_sc", "lut16", "far_len_buf"],
                output_names=["pm", "pl", "pacc"],
                source=rep(_METAL_TKV_K8V4_GQA_SRC),
            )

        h64_f = self.h64_f32
        lut_f = self.lut16_f32
        mids_f = self.mids15_f32
        sh_u = self.shifts_u32
        sm_sc = self.sm_scale
        gqa = self.gqa

        @mx.compile
        def _fwht64_f32(x):
            return mx.matmul(x.astype(mx.float32).reshape(-1, 64), h64_f).reshape(x.shape)

        @mx.compile
        def _quant_s63_64_u32(x_raw):
            sh = x_raw.shape[:-1]
            xr = mx.matmul(x_raw.astype(mx.float32).reshape(-1, 64), h64_f)
            amax = mx.maximum(mx.max(mx.abs(xr), axis=-1, keepdims=True), 1e-7)
            sc0 = mx.maximum((amax * 0.95).astype(mx.float16).astype(mx.float32), 1e-7)
            sc1 = mx.maximum(amax.astype(mx.float16).astype(mx.float32), 1e-7)
            u0 = mx.clip(xr / sc0, -1.0, 1.0)
            idx0 = mx.sum((u0[..., None] > mids_f[None, None, :]).astype(mx.int32), axis=-1)
            err0 = mx.sum(mx.square(xr - mx.take(lut_f, idx0, axis=0) * sc0), axis=-1)
            u1 = mx.clip(xr / sc1, -1.0, 1.0)
            idx1 = mx.sum((u1[..., None] > mids_f[None, None, :]).astype(mx.int32), axis=-1)
            err1 = mx.sum(mx.square(xr - mx.take(lut_f, idx1, axis=0) * sc1), axis=-1)
            use0 = (err0 < err1)
            idx = mx.where(use0[:, None], idx0, idx1).astype(mx.uint32)
            sc = mx.where(use0, sc0[:, 0], sc1[:, 0]).astype(mx.float16)
            idx8 = idx.reshape(*sh, 32, 8)
            u32 = mx.sum(idx8 << sh_u[None, None, None, :], axis=-1).astype(mx.uint32)
            return u32, sc.reshape(*sh, 4)

        @mx.compile
        def _quant_s255_64_i8(x_raw):
            sh = x_raw.shape[:-1]
            xr = mx.matmul(x_raw.astype(mx.float32).reshape(-1, 64), h64_f)
            sc = mx.maximum(mx.max(mx.abs(xr), axis=-1, keepdims=True), 1e-7).astype(mx.float16)
            step = mx.maximum(sc.astype(mx.float32), 1e-7) * (1.0 / 127.0)
            q = mx.clip(mx.round(xr / step), -127.0, 127.0).astype(mx.int8)
            return q.reshape(*sh, 256), sc.reshape(*sh, 4)

        @mx.compile
        def _hot_and_merge_f(q, hk, hv, pm, pl, pacc, m_ca_f):
            # q: [1, N_Q, Q_LEN, 256] fp16, hk/hv: [N_KV, H_TOT, 256] fp16
            # pm/pl: [Q_LEN * N_Q, SPLIT_K] fp32, pacc: [Q_LEN * N_Q, SPLIT_K, 256] fp32
            # m_ca_f: [1, Q_LEN, 1, H_TOT] float32 (0.0 or -1e30)
            Q_LEN = q.shape[2]
            h_tot = hk.shape[1]
            # Hot tier in FP16 matmul -> FP32 softmax
            q_g = q[0].reshape(n_kv, gqa, Q_LEN, hd).transpose(0, 2, 1, 3)  # [N_KV, Q_LEN, GQA, 256]
            sc_h = mx.matmul(q_g.reshape(n_kv, Q_LEN * gqa, hd), hk.transpose(0, 2, 1)).astype(mx.float32) * sm_sc
            sc_h = sc_h.reshape(n_kv, Q_LEN, gqa, h_tot) + m_ca_f
            hot_m = mx.max(sc_h, axis=-1)
            p_h = mx.exp(sc_h - hot_m[..., None])
            hot_l = mx.sum(p_h, axis=-1)
            hot_acc = mx.matmul(p_h.astype(mx.float16).reshape(n_kv, Q_LEN * gqa, h_tot), hv).astype(mx.float32).reshape(n_kv, Q_LEN, gqa, hd)

            # Split-K far merge + single FWHT-64
            m_max = mx.max(pm, axis=1, keepdims=True)
            w = mx.where(pm > -1e29, mx.exp(pm - mx.where(m_max > -1e29, m_max, mx.zeros_like(m_max))), mx.zeros_like(pm))
            l_far = mx.sum(pl * w, axis=1)
            acc_rot = mx.sum(pacc * w[..., None], axis=1)
            far_acc = mx.matmul(acc_rot.reshape(-1, 64), h64_f).reshape(Q_LEN, n_kv, gqa, hd).transpose(1, 0, 2, 3)
            far_m = m_max[:, 0].reshape(Q_LEN, n_kv, gqa).transpose(1, 0, 2)
            far_l = l_far.reshape(Q_LEN, n_kv, gqa).transpose(1, 0, 2)

            # Exact FP32 LSE merge
            m_fin = mx.maximum(far_m, hot_m)
            w_far = mx.where(far_m > -1e29, mx.exp(far_m - m_fin), mx.zeros_like(far_m))
            w_hot = mx.exp(hot_m - m_fin)
            denom = mx.maximum(far_l * w_far + hot_l * w_hot, 1e-30)
            out = (far_acc * w_far[..., None] + hot_acc * w_hot[..., None]) / denom[..., None]
            return out.transpose(0, 2, 1, 3).reshape(1, n_q, Q_LEN, hd).astype(mx.float16)

        @mx.compile
        def _compute_triad_poles(x_blk):
            # 3-Pole Triad (c_b, x_1, x_2) in raw NoPE-192 [64..255] space:
            # x_blk: [n_kv, n_full, 64, 192] -> [n_kv, n_full, 3, 192] (fp16)
            xf = x_blk.astype(mx.float32)
            c_b = mx.mean(xf, axis=2, keepdims=True)
            r = xf - c_b
            n2 = mx.sum(r * r, axis=-1)
            i1 = mx.argmax(n2, axis=-1)
            x1 = mx.take_along_axis(xf, i1[:, :, None, None], axis=2)
            u1 = x1 - c_b
            u1_n2 = mx.maximum(mx.sum(u1 * u1, axis=-1), 1e-12)
            proj = mx.sum(r * u1, axis=-1)
            n2_perp = mx.maximum(n2 - (proj * proj) / u1_n2, 0.0)
            t_ar = mx.arange(64, dtype=i1.dtype)[None, None, :]
            n2_perp = mx.where(t_ar == i1[:, :, None], mx.array(-1.0, dtype=mx.float32), n2_perp)
            i2 = mx.argmax(n2_perp, axis=-1)
            x2 = mx.take_along_axis(xf, i2[:, :, None, None], axis=2)
            return mx.concatenate([c_b, x1, x2], axis=2).astype(mx.float16)

        @mx.compile
        def _select_poles_f(q_nope_flat, kp_flat_slice, top_b_kth: int):
            sc3 = mx.matmul(q_nope_flat, kp_flat_slice.swapaxes(-1, -2)).astype(mx.float32)
            sc3 = sc3.reshape(self.n_kv, q_nope_flat.shape[1], -1, 3)
            sc = mx.max(sc3, axis=-1) * self.sm_scale
            pr = mx.softmax(sc, axis=-1)
            blk_score = mx.max(pr, axis=1)
            top_idx = mx.argpartition(-blk_score, kth=top_b_kth, axis=-1)[:, :top_b_kth + 1]
            return mx.sort(top_idx, axis=-1).astype(mx.int32)

        self.fwht64_f32 = _fwht64_f32
        self.quant_s63_64_u32 = _quant_s63_64_u32
        self.quant_s255_64_i8 = _quant_s255_64_i8
        self._hot_and_merge_f = _hot_and_merge_f
        self.compute_triad_poles = _compute_triad_poles
        self._select_poles_f = _select_poles_f

    def get_sparse_kern(self, mode: str, ql: int):
        """Lazily compile P1 NoPE-192 Block-Anchor GQA+MTP-Fused Metal sparse Far kernel."""
        tbl = self.kern_k4v4_sparse if mode == "k4v4_s63" else self.kern_k8v4_sparse
        if ql not in tbl:
            src_tpl = _METAL_TKV_K4V4_GQA_SPARSE_SRC if mode == "k4v4_s63" else _METAL_TKV_K8V4_GQA_SPARSE_SRC
            k_name = "k_u32" if mode == "k4v4_s63" else "k_i8"
            src = (
                src_tpl.replace("N_Q_VAL", str(self.n_q))
                .replace("GQA_VAL", str(self.gqa))
                .replace("FAR_CAP_VAL", str(self.far_cap))
                .replace("SPLIT_K_VAL", str(self.split_k))
                .replace("Q_LEN_VAL", str(ql))
                .replace("SM_SCALE_VAL", f"{self.sm_scale:.8f}f")
            )
            tbl[ql] = self.mx.fast.metal_kernel(
                name=f"tkv_{mode[:4]}_gqa_sp_q{ql}_fc{self.far_cap}_sk{self.split_k}",
                input_names=["q_rot", k_name, "k_sc", "v_u32", "v_sc", "lut16", "top_blks", "meta_buf"],
                output_names=["pm", "pl", "pacc"],
                source=src,
            )
        return tbl[ql]


class MetalSphericalTieredKVLayer:
    """Single FullAttn layer Zero-Rollback-Safe Spherical TieredKV in MLX Unified Memory."""

    def __init__(self, ctx: MetalSphericalKVContext, mode: str = "k4v4_s63"):
        assert mode in ("k4v4_s63", "k8v4_s63")
        self.ctx = ctx
        self.mx = ctx.mx
        self.mode = mode
        self.seq_len = 0

        mx = self.mx
        self.sink_k = mx.zeros((ctx.n_kv, ctx.sink_n, ctx.hd), dtype=mx.float16)
        self.sink_v = mx.zeros((ctx.n_kv, ctx.sink_n, ctx.hd), dtype=mx.float16)
        self.rec_k = mx.zeros((ctx.n_kv, ctx.recent_n, ctx.hd), dtype=mx.float16)
        self.rec_v = mx.zeros((ctx.n_kv, ctx.recent_n, ctx.hd), dtype=mx.float16)
        if mode == "k4v4_s63":
            self.k_code = mx.zeros((ctx.n_kv, ctx.far_cap, 32), dtype=mx.uint32)
        else:
            self.k_code = mx.zeros((ctx.n_kv, ctx.far_cap, ctx.hd), dtype=mx.int8)
        self.k_sc = mx.zeros((ctx.n_kv, ctx.far_cap, 4), dtype=mx.float16)
        self.v_code = mx.zeros((ctx.n_kv, ctx.far_cap, 32), dtype=mx.uint32)
        self.v_sc = mx.zeros((ctx.n_kv, ctx.far_cap, 4), dtype=mx.float16)

        # P1 v2.2 NoPE-192 [64..255] 3-Pole Triad (c_b, x_1, x_2) Block-Anchor index
        # Stored flat `[n_kv, max_far_blks * 3, 192]` for zero-copy GEMM in `_select_anchor_blocks`.
        if ctx.anchor_top_b_prefill > 0 or ctx.anchor_top_b_decode > 0:
            self._k_blk_poles_flat = mx.zeros((ctx.n_kv, ctx.max_far_blks * 3, ctx.nope_dim), dtype=mx.float16)
            self.k_tail_buf = mx.zeros((ctx.n_kv, 64, ctx.nope_dim), dtype=mx.float16)
            mx.eval(
                self.sink_k, self.sink_v, self.rec_k, self.rec_v,
                self.k_code, self.k_sc, self.v_code, self.v_sc,
                self._k_blk_poles_flat, self.k_tail_buf,
            )
        else:
            self._k_blk_poles_flat = None
            self.k_tail_buf = None
            mx.eval(self.sink_k, self.sink_v, self.rec_k, self.rec_v, self.k_code, self.k_sc, self.v_code, self.v_sc)

    @property
    def k_blk_poles(self):
        """4D view `[n_kv, max_far_blks, 3, 192]` over flat pole buffer."""
        if self._k_blk_poles_flat is None:
            return None
        return self._k_blk_poles_flat.reshape(self.ctx.n_kv, self.ctx.max_far_blks, 3, self.ctx.nope_dim)

    @property
    def k_blk_mean(self):
        """Backwards-compatible view of the centroid pole c_b (`[n_kv, max_far_blks, 192]`)."""
        return None if self._k_blk_poles_flat is None else self._k_blk_poles_flat[:, 0::3, :]

    def nbytes(self) -> int:
        ts = [self.sink_k, self.sink_v, self.rec_k, self.rec_v, self.k_code, self.k_sc, self.v_code, self.v_sc]
        if self._k_blk_poles_flat is not None:
            ts.extend([self._k_blk_poles_flat, self.k_tail_buf])
        return sum(int(t.nbytes) for t in ts)

    def _update_far_anchors(self, k_raw_evict, f_base: int) -> None:
        """
        Maintain exact 64-token NoPE-192 [64..255] 3-Pole Triad `(c_b, x_1, x_2)` in raw unrotated domain.
        100% invariant to chunk sizes, start_pos > 0, single-token commit, and R_K mode (H64/h256/rope192).
        """
        if self._k_blk_poles_flat is None:
            return
        evict_n = int(k_raw_evict.shape[1])
        if evict_n <= 0:
            return
        mx = self.mx
        kn_16 = k_raw_evict[:, :, self.ctx.nope_start:].astype(mx.float16)
        rem_in_blk = f_base & 63
        blk_idx = f_base >> 6
        pos = 0

        if rem_in_blk > 0:
            need = 64 - rem_in_blk
            if evict_n < need:
                self.k_tail_buf[:, rem_in_blk:rem_in_blk + evict_n, :] = kn_16
                return
            full_blk = mx.concatenate([self.k_tail_buf[:, :rem_in_blk, :], kn_16[:, :need, :]], axis=1)[:, None, :, :]
            poles1 = self.ctx.compute_triad_poles(full_blk).reshape(self.ctx.n_kv, 3, self.ctx.nope_dim)
            self._k_blk_poles_flat[:, blk_idx * 3:(blk_idx + 1) * 3, :] = poles1
            pos = need
            blk_idx += 1

        n_full = (evict_n - pos) >> 6
        if n_full > 0:
            end = pos + (n_full << 6)
            blks = kn_16[:, pos:end, :].reshape(self.ctx.n_kv, n_full, 64, self.ctx.nope_dim)
            poles_n = self.ctx.compute_triad_poles(blks).reshape(self.ctx.n_kv, n_full * 3, self.ctx.nope_dim)
            self._k_blk_poles_flat[:, blk_idx * 3:(blk_idx + n_full) * 3, :] = poles_n
            pos = end

        if pos < evict_n:
            tail_n = evict_n - pos
            self.k_tail_buf[:, :tail_n, :] = kn_16[:, pos:, :]

    def _select_anchor_blocks(self, q_raw, n_blks: int, top_b: int):
        """
        Select Top-B 64-token far blocks using NoPE-192 [64..255] 3-Pole Triad peak attention mass:
        `max_{g, t} softmax_b(max_{p in {c_b, x_1, x_2}} <q_nope, pole_p(b)> * sm_scale)`.
        Immune to 1/64 single-token needle dilution, thematic decoys, ||q|| outliers & GQA bias.
        Returns sorted `top_blks` of shape `[n_kv, min(top_b, n_blks)]` (`int32`).
        """
        mx = self.mx
        ctx = self.ctx
        n_sel = min(int(top_b), int(n_blks))
        if n_sel >= n_blks:
            return mx.broadcast_to(mx.arange(n_blks, dtype=mx.int32)[None, :], (ctx.n_kv, n_blks))

        # q_raw: [1, n_q, Q_LEN, 256]; kp_slice: [n_kv, n_blks*3, 192]
        Q_LEN = int(q_raw.shape[2])
        kp_slice = self._k_blk_poles_flat[:, :n_blks * 3, :]

        # Fast compiled path for decode & medium prefill chunks (Q_LEN <= 128)
        if Q_LEN <= 128:
            qs = q_raw[0, :, :, ctx.nope_start:].reshape(ctx.n_kv, ctx.gqa * Q_LEN, ctx.nope_dim)
            return ctx._select_poles_f(qs, kp_slice, n_sel - 1)

        q_nope = q_raw[0, :, :, ctx.nope_start:].reshape(ctx.n_kv, ctx.gqa, Q_LEN, ctx.nope_dim).transpose(0, 2, 1, 3)
        kp_T = kp_slice.swapaxes(-1, -2)
        blk_score = None
        q_tile = 128
        for q0 in range(0, Q_LEN, q_tile):
            q1 = min(Q_LEN, q0 + q_tile)
            nq_t = (q1 - q0) * ctx.gqa
            qs = q_nope[:, q0:q1, :, :].reshape(ctx.n_kv, nq_t, ctx.nope_dim)
            sc3 = mx.matmul(qs, kp_T).astype(mx.float32).reshape(ctx.n_kv, nq_t, n_blks, 3)
            sc = mx.max(sc3, axis=-1) * ctx.sm_scale
            pr = mx.softmax(sc, axis=-1)
            s_max = mx.max(pr, axis=1)
            blk_score = s_max if blk_score is None else mx.maximum(blk_score, s_max)

        top_idx = mx.argpartition(-blk_score, kth=n_sel - 1, axis=-1)[:, :n_sel]
        return mx.sort(top_idx, axis=-1).astype(mx.int32)

    def _decode_far_indices(self, far_idx):
        """Decode arbitrary per-head far indices `far_idx [n_kv, F_sel]` back to raw domain (`H64`/`h256`/`rope192` safe!)."""
        mx = self.mx
        ctx = self.ctx
        fl = int(far_idx.shape[1])
        idx3 = far_idx[:, :, None]
        if self.mode == "k4v4_s63":
            ku = mx.take_along_axis(self.k_code, idx3, axis=1)
            ks = mx.take_along_axis(self.k_sc, idx3, axis=1).astype(mx.float32)
            nib = ((ku[..., None] >> ctx.shifts_u32) & mx.array(0xF, dtype=mx.uint32)).reshape(ctx.n_kv, fl, 4, 64)
            k_rot = (mx.take(ctx.lut16_f32, nib.astype(mx.int32), axis=0) * ks[..., None]).reshape(ctx.n_kv, fl, 256)
        else:
            ki = mx.take_along_axis(self.k_code, idx3, axis=1).astype(mx.float32).reshape(ctx.n_kv, fl, 4, 64)
            ks = mx.take_along_axis(self.k_sc, idx3, axis=1).astype(mx.float32)
            k_rot = (ki * (ks[..., None] * (1.0 / 127.0))).reshape(ctx.n_kv, fl, 256)
        vu = mx.take_along_axis(self.v_code, idx3, axis=1)
        vs = mx.take_along_axis(self.v_sc, idx3, axis=1).astype(mx.float32)
        vnib = ((vu[..., None] >> ctx.shifts_u32) & mx.array(0xF, dtype=mx.uint32)).reshape(ctx.n_kv, fl, 4, 64)
        v_rot = (mx.take(ctx.lut16_f32, vnib.astype(mx.int32), axis=0) * vs[..., None]).reshape(ctx.n_kv, fl, 256)
        rot_v = getattr(ctx, "_rot_v_f32", ctx.fwht64_f32)
        return ctx.fwht64_f32(k_rot).astype(mx.float16), rot_v(v_rot).astype(mx.float16)

    def _encode_k(self, k_raw):
        if self.mode == "k4v4_s63":
            return self.ctx.quant_s63_64_u32(k_raw)
        return self.ctx.quant_s255_64_i8(k_raw)

    def _encode_v(self, v_raw):
        return self.ctx.quant_s63_64_u32(v_raw)

    def _decode_far_slice(self, f0: int, f1: int):
        mx = self.mx
        fl = f1 - f0
        if self.mode == "k4v4_s63":
            ku = self.k_code[:, f0:f1, :]
            nib = ((ku[..., None] >> self.ctx.shifts_u32) & mx.array(0xF, dtype=mx.uint32)).reshape(self.ctx.n_kv, fl, 4, 64)
            k_rot = (mx.take(self.ctx.lut16_f32, nib.astype(mx.int32), axis=0) * self.k_sc[:, f0:f1, :].astype(mx.float32)[..., None]).reshape(self.ctx.n_kv, fl, 256)
        else:
            ki = self.k_code[:, f0:f1, :].astype(mx.float32).reshape(self.ctx.n_kv, fl, 4, 64)
            k_rot = (ki * (self.k_sc[:, f0:f1, :].astype(mx.float32)[..., None] * (1.0 / 127.0))).reshape(self.ctx.n_kv, fl, 256)
        vu = self.v_code[:, f0:f1, :]
        vnib = ((vu[..., None] >> self.ctx.shifts_u32) & mx.array(0xF, dtype=mx.uint32)).reshape(self.ctx.n_kv, fl, 4, 64)
        v_rot = (mx.take(self.ctx.lut16_f32, vnib.astype(mx.int32), axis=0) * self.v_sc[:, f0:f1, :].astype(mx.float32)[..., None]).reshape(self.ctx.n_kv, fl, 256)
        return self.ctx.fwht64_f32(k_rot).astype(mx.float16), self.ctx.fwht64_f32(v_rot).astype(mx.float16)

    def append_prefill_chunk(self, k_chunk, v_chunk) -> None:
        mx = self.mx
        Tc = int(k_chunk.shape[1])
        if Tc == 0:
            return
        cur_p = self.seq_len
        new_p = cur_p + Tc
        sn, rn = self.ctx.sink_n, self.ctx.recent_n

        c_off = 0
        if cur_p < sn:
            take = min(Tc, sn - cur_p)
            self.sink_k[:, cur_p:cur_p + take, :] = k_chunk[:, :take, :]
            self.sink_v[:, cur_p:cur_p + take, :] = v_chunk[:, :take, :]
            cur_p += take
            c_off += take

        rem = Tc - c_off
        if rem > 0:
            old_rec_n = min(max(0, cur_p - sn), rn)
            old_rec_start = cur_p - old_rec_n
            if old_rec_n > 0:
                old_rslots = mx.array([(p - sn) % rn for p in range(old_rec_start, cur_p)], dtype=mx.int32)
                comb_k = mx.concatenate([self.rec_k[:, old_rslots, :], k_chunk[:, c_off:, :]], axis=1)
                comb_v = mx.concatenate([self.rec_v[:, old_rslots, :], v_chunk[:, c_off:, :]], axis=1)
            else:
                comb_k = k_chunk[:, c_off:, :]
                comb_v = v_chunk[:, c_off:, :]

            tot_comb = int(comb_k.shape[1])
            evict_n = max(0, tot_comb - rn)
            if evict_n > 0:
                f_base = old_rec_start - sn
                ev_k_raw = comb_k[:, :evict_n, :]
                kc, ks = self._encode_k(ev_k_raw)
                vc, vs = self._encode_v(comb_v[:, :evict_n, :])
                self.k_code[:, f_base:f_base + evict_n, :] = kc
                self.k_sc[:, f_base:f_base + evict_n, :] = ks
                self.v_code[:, f_base:f_base + evict_n, :] = vc
                self.v_sc[:, f_base:f_base + evict_n, :] = vs
                self._update_far_anchors(ev_k_raw, f_base)

            keep_k = comb_k[:, evict_n:, :]
            keep_v = comb_v[:, evict_n:, :]
            keep_start = new_p - int(keep_k.shape[1])
            keep_rslots = mx.array([(p - sn) % rn for p in range(keep_start, new_p)], dtype=mx.int32)
            self.rec_k[:, keep_rslots, :] = keep_k
            self.rec_v[:, keep_rslots, :] = keep_v

        self.seq_len = new_p

    def prefill_attend_chunk(self, q_chunk, k_chunk, v_chunk, tile_far: int = 2048, exact_tail: bool = False):
        mx = self.mx
        ctx = self.ctx
        Tc = int(q_chunk.shape[2])
        cur_l = self.seq_len
        if cur_l == 0:
            return mx.fast.scaled_dot_product_attention(
                q_chunk, k_chunk[None, :, :, :], v_chunk[None, :, :, :],
                scale=ctx.sm_scale, mask="causal" if Tc > 1 else None,
            )

        sn, rn = ctx.sink_n, ctx.recent_n
        far_n = max(0, cur_l - sn - rn)
        n_s = min(cur_l, sn)
        n_r = min(max(0, cur_l - sn), rn)

        # P1 v2.2 NoPE-192 3-Pole Triad Block-Anchor fast path: kills O(T^2) attention + O(T^2) FWHT dequant on long prefill!
        if self.k_blk_poles is not None and ctx.anchor_top_b_prefill > 0 and (not exact_tail) and far_n > ctx.anchor_min_far:
            n_blks = far_n >> 6
            tail_start = n_blks << 6
            top_blks = self._select_anchor_blocks(q_chunk, n_blks, ctx.anchor_top_b_prefill)
            idx_parts = []
            if int(top_blks.shape[1]) > 0:
                blk_toks = (top_blks[:, :, None] * 64 + mx.arange(64, dtype=mx.int32)[None, None, :]).reshape(ctx.n_kv, -1)
                idx_parts.append(blk_toks)
            if tail_start < far_n:
                tail_idx = mx.broadcast_to(mx.arange(tail_start, far_n, dtype=mx.int32)[None, :], (ctx.n_kv, far_n - tail_start))
                idx_parts.append(tail_idx)
            k_parts, v_parts = [], []
            if idx_parts:
                far_idx = idx_parts[0] if len(idx_parts) == 1 else mx.concatenate(idx_parts, axis=1)
                kf_sel, vf_sel = self._decode_far_indices(far_idx)
                k_parts.append(kf_sel)
                v_parts.append(vf_sel)
            if n_s > 0:
                k_parts.append(self.sink_k[:, :n_s, :])
                v_parts.append(self.sink_v[:, :n_s, :])
            if n_r > 0:
                k_parts.append(self.rec_k[:, :n_r, :])
                v_parts.append(self.rec_v[:, :n_r, :])
            k_parts.append(k_chunk)
            v_parts.append(v_chunk)
            k_all = mx.concatenate(k_parts, axis=1)
            v_all = mx.concatenate(v_parts, axis=1)
            T_tot = int(k_all.shape[1])
            if Tc == 1:
                mk = None
            else:
                F_past = T_tot - Tc
                qi = mx.arange(Tc, dtype=mx.int32)[:, None] + F_past
                ki = mx.arange(T_tot, dtype=mx.int32)[None, :]
                mk = mx.where(ki <= qi, mx.array(0.0, dtype=mx.float16), mx.array(-60000.0, dtype=mx.float16))[None, None, :, :]
            return mx.fast.scaled_dot_product_attention(
                q_chunk, k_all[None, :, :, :], v_all[None, :, :, :], scale=ctx.sm_scale, mask=mk,
            )

        q_f = q_chunk[0].astype(mx.float32).reshape(self.ctx.n_kv, self.ctx.gqa, Tc, self.ctx.hd)
        m_cur = mx.full((self.ctx.n_kv, self.ctx.gqa, Tc), -1e30, dtype=mx.float32)
        l_cur = mx.zeros((self.ctx.n_kv, self.ctx.gqa, Tc), dtype=mx.float32)
        acc = mx.zeros((self.ctx.n_kv, self.ctx.gqa, Tc, self.ctx.hd), dtype=mx.float32)

        def _merge_block(kb, vb, causal: bool = False):
            nonlocal m_cur, l_cur, acc
            Tb = int(kb.shape[1])
            if Tb == 0:
                return
            kf = kb.astype(mx.float32)
            vf = vb.astype(mx.float32)
            sc = mx.matmul(q_f.reshape(self.ctx.n_kv, self.ctx.gqa * Tc, self.ctx.hd), kf.transpose(0, 2, 1))
            sc = (sc * self.ctx.sm_scale).reshape(self.ctx.n_kv, self.ctx.gqa, Tc, Tb)
            if causal:
                qi = mx.arange(Tc, dtype=mx.int32)[:, None]
                ki = mx.arange(Tb, dtype=mx.int32)[None, :]
                sc = mx.where(ki <= qi, sc, mx.array(-1e30, dtype=mx.float32))
            mb = mx.max(sc, axis=-1)
            m_new = mx.maximum(m_cur, mb)
            alpha = mx.where(m_cur > -1e29, mx.exp(m_cur - m_new), mx.zeros_like(m_new))
            p = mx.exp(sc - m_new[..., None])
            l_cur = l_cur * alpha + mx.sum(p, axis=-1)
            pv = mx.matmul(p.reshape(self.ctx.n_kv, self.ctx.gqa * Tc, Tb), vf).reshape(self.ctx.n_kv, self.ctx.gqa, Tc, self.ctx.hd)
            acc = acc * alpha[..., None] + pv
            m_cur = m_new

        for f0 in range(0, far_n, tile_far):
            f1 = min(far_n, f0 + tile_far)
            kf, vf = self._decode_far_slice(f0, f1)
            _merge_block(kf, vf, causal=False)

        hk_parts, hv_parts = [], []
        if n_s > 0:
            hk_parts.append(self.sink_k[:, :n_s, :])
            hv_parts.append(self.sink_v[:, :n_s, :])
        if n_r > 0:
            hk_parts.append(self.rec_k[:, :n_r, :])
            hv_parts.append(self.rec_v[:, :n_r, :])
        if hk_parts:
            _merge_block(mx.concatenate(hk_parts, axis=1), mx.concatenate(hv_parts, axis=1), causal=False)

        _merge_block(k_chunk, v_chunk, causal=True)
        out = (acc / mx.maximum(l_cur, 1e-30)[..., None]).reshape(1, self.ctx.n_q, Tc, self.ctx.hd)
        return out.astype(mx.float16)

    def commit_tokens(self, k_new, v_new, n_acc: int) -> None:
        sn, rn = self.ctx.sink_n, self.ctx.recent_n
        for ti in range(n_acc):
            p = self.seq_len
            kt = k_new[:, ti:ti + 1, :]
            vt = v_new[:, ti:ti + 1, :]
            if p < sn:
                self.sink_k[:, p:p + 1, :] = kt
                self.sink_v[:, p:p + 1, :] = vt
            else:
                rslot = (p - sn) % rn
                if p >= sn + rn:
                    f_idx = p - sn - rn
                    ev_k_raw = self.rec_k[:, rslot:rslot + 1, :]
                    kc, ks = self._encode_k(ev_k_raw)
                    vc, vs = self._encode_v(self.rec_v[:, rslot:rslot + 1, :])
                    self.k_code[:, f_idx:f_idx + 1, :] = kc
                    self.k_sc[:, f_idx:f_idx + 1, :] = ks
                    self.v_code[:, f_idx:f_idx + 1, :] = vc
                    self.v_sc[:, f_idx:f_idx + 1, :] = vs
                    self._update_far_anchors(ev_k_raw, f_idx)
                self.rec_k[:, rslot:rslot + 1, :] = kt
                self.rec_v[:, rslot:rslot + 1, :] = vt
            self.seq_len = p + 1

    def attend_with_staged(self, q, k_stage, v_stage, force_exact: bool = False):
        """
        Zero-Rollback-Safe GQA+MTP-Fused Attention for `Q_LEN in {1, 2}`:
          `q`:       `[1, N_Q, Q_LEN, 256]` (fp16)
          `k_stage`: `[N_KV, Q_LEN, 256]` (fp16)
          `v_stage`: `[N_KV, Q_LEN, 256]` (fp16)
        Returns `[1, N_Q, Q_LEN, 256]` (fp16).
        """
        mx = self.mx
        ctx = self.ctx
        Q_LEN = int(q.shape[2])
        cur_l = self.seq_len
        sn, rn = ctx.sink_n, ctx.recent_n
        far_len = max(0, cur_l - sn - rn)
        n_s = min(cur_l, sn)
        n_r = min(max(0, cur_l - sn), rn)

        hk_list, hv_list = [], []
        if n_s > 0:
            hk_list.append(self.sink_k[:, :n_s, :])
            hv_list.append(self.sink_v[:, :n_s, :])
        if n_r > 0:
            hk_list.append(self.rec_k[:, :n_r, :])
            hv_list.append(self.rec_v[:, :n_r, :])
        hk_list.append(k_stage)
        hv_list.append(v_stage)
        hk = mx.concatenate(hk_list, axis=1)
        hv = mx.concatenate(hv_list, axis=1)
        h_tot = int(hk.shape[1])

        if far_len <= 0:
            if Q_LEN == 1:
                return mx.fast.scaled_dot_product_attention(q, hk[None, :, :, :], hv[None, :, :, :], scale=ctx.sm_scale, mask=None)
            h_past = h_tot - Q_LEN
            qi = mx.arange(Q_LEN, dtype=mx.int32)[:, None] + h_past
            ki = mx.arange(h_tot, dtype=mx.int32)[None, :]
            mk = mx.where(ki <= qi, mx.array(0.0, dtype=mx.float16), mx.array(-60000.0, dtype=mx.float16))[None, None, :, :]
            return mx.fast.scaled_dot_product_attention(q, hk[None, :, :, :], hv[None, :, :, :], scale=ctx.sm_scale, mask=mk)

        # Far tier: GQA+MTP-Fused Metal Kernel (dense OR P1 NoPE-192 Block-Anchor sparse!)
        q_rot = ctx.fwht64_f32(q[0].transpose(1, 0, 2)).reshape(Q_LEN * ctx.n_q, ctx.hd)
        n_heads = Q_LEN * ctx.n_q
        sk = ctx.split_k
        use_sparse = (
            (not force_exact)
            and self.k_blk_poles is not None
            and ctx.anchor_top_b_decode > 0
            and far_len > ctx.anchor_min_far
        )
        if use_sparse:
            n_blks = far_len >> 6
            tail_start = n_blks << 6
            top_blks = self._select_anchor_blocks(q, n_blks, ctx.anchor_top_b_decode)
            n_sel = int(top_blks.shape[1])
            meta_buf = mx.array([n_sel, tail_start, far_len, n_sel], dtype=mx.int32)
            kern = ctx.get_sparse_kern(self.mode, Q_LEN)
            pm, pl, pacc = kern(
                inputs=[q_rot, self.k_code, self.k_sc, self.v_code, self.v_sc, ctx.lut16_f32, top_blks, meta_buf],
                grid=(ctx.n_kv * 32, sk * ctx.gqa, 1),
                threadgroup=(32, ctx.gqa, 1),
                output_shapes=[(n_heads, sk), (n_heads, sk), (n_heads, sk, ctx.hd)],
                output_dtypes=[mx.float32, mx.float32, mx.float32],
            )
        else:
            far_buf = mx.array([far_len], dtype=mx.int32)
            kern = ctx.kern_k4v4[Q_LEN] if self.mode == "k4v4_s63" else ctx.kern_k8v4[Q_LEN]
            pm, pl, pacc = kern(
                inputs=[q_rot, self.k_code, self.k_sc, self.v_code, self.v_sc, ctx.lut16_f32, far_buf],
                grid=(ctx.n_kv * 32, sk * ctx.gqa, 1),
                threadgroup=(32, ctx.gqa, 1),
                output_shapes=[(n_heads, sk), (n_heads, sk), (n_heads, sk, ctx.hd)],
                output_dtypes=[mx.float32, mx.float32, mx.float32],
            )

        if Q_LEN == 1:
            m_ca_f = mx.zeros((1, 1, 1, h_tot), dtype=mx.float32)
        else:
            h_past = h_tot - Q_LEN
            qi = mx.arange(Q_LEN, dtype=mx.int32)[:, None] + h_past
            ki = mx.arange(h_tot, dtype=mx.int32)[None, :]
            m_ca_f = mx.where(ki <= qi, mx.array(0.0, dtype=mx.float32), mx.array(-1e30, dtype=mx.float32))[None, :, None, :]

        return ctx._hot_and_merge_f(q, hk, hv, pm, pl, pacc, m_ca_f)


def run_metal_self_test() -> None:
    import mlx.core as mx
    np.random.seed(42)
    ctx = MetalSphericalKVContext(n_q=24, n_kv=4, hd=256, max_total_len=4096, split_k=16)
    for mode in ("k4v4_s63", "k8v4_s63"):
        ctx32 = MetalSphericalKVContext(n_q=24, n_kv=4, hd=256, max_total_len=32768, split_k=16)
        kv32 = MetalSphericalTieredKVLayer(ctx32, mode=mode)
        gib32 = kv32.nbytes() * 16 / (1024 ** 3)

        kv = MetalSphericalTieredKVLayer(ctx, mode=mode)
        L = 2048
        ch_sc = np.exp(np.random.randn(1, 1, 256).astype(np.float32) * 0.5)
        k0 = mx.array((np.random.randn(4, L, 256).astype(np.float32) * ch_sc).astype(np.float16))
        v0 = mx.array((np.random.randn(4, L, 256).astype(np.float32) * ch_sc).astype(np.float16))
        kv.append_prefill_chunk(k0[:, :500, :], v0[:, :500, :])
        kv.append_prefill_chunk(k0[:, 500:1200, :], v0[:, 500:1200, :])
        kv.append_prefill_chunk(k0[:, 1200:, :], v0[:, 1200:, :])
        mx.eval(kv.k_code, kv.v_code, kv.rec_k, kv.sink_k)

        q2 = mx.array(np.random.randn(1, 24, 2, 256).astype(np.float16))
        ks2 = mx.array(np.random.randn(4, 2, 256).astype(np.float16))
        vs2 = mx.array(np.random.randn(4, 2, 256).astype(np.float16))
        out2 = kv.attend_with_staged(q2, ks2, vs2)
        mx.eval(out2)

        k_full = mx.concatenate([k0, ks2], axis=1)[None, :, :, :]
        v_full = mx.concatenate([v0, vs2], axis=1)[None, :, :, :]
        qi = mx.array([L, L + 1], dtype=mx.int32)[:, None]
        ki = mx.arange(L + 2, dtype=mx.int32)[None, :]
        mk = mx.where(ki <= qi, mx.array(0.0, dtype=mx.float16), mx.array(-60000.0, dtype=mx.float16))[None, None, :, :]
        ref2 = mx.fast.scaled_dot_product_attention(q2, k_full, v_full, scale=ctx.sm_scale, mask=mk)
        mx.eval(ref2)

        a = np.array(out2, dtype=np.float32).reshape(-1)
        b = np.array(ref2, dtype=np.float32).reshape(-1)
        cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))

        kv_twin = MetalSphericalTieredKVLayer(ctx, mode=mode)
        kv_twin.append_prefill_chunk(k0, v0)
        kv.commit_tokens(ks2, vs2, 1)
        kv_twin.commit_tokens(ks2[:, :1, :], vs2[:, :1, :], 1)
        qn = mx.array(np.random.randn(1, 24, 1, 256).astype(np.float16))
        kn = mx.array(np.random.randn(4, 1, 256).astype(np.float16))
        vn = mx.array(np.random.randn(4, 1, 256).astype(np.float16))
        o1 = kv.attend_with_staged(qn, kn, vn)
        o2 = kv_twin.attend_with_staged(qn, kn, vn)
        mx.eval(o1, o2)
        zr_diff = float(np.max(np.abs(np.array(o1, dtype=np.float32) - np.array(o2, dtype=np.float32))))

        # 32K pipelined speed benchmark across 16 FullAttn layers!
        kv32.seq_len = 32768 - 4
        for _ in range(3):
            mx.eval(kv32.attend_with_staged(q2, ks2, vs2))
        t0 = time.perf_counter()
        outs = [kv32.attend_with_staged(q2, ks2, vs2) for _ in range(16)]
        mx.eval(*outs)
        ms_32k = (time.perf_counter() - t0) * 1000 / 16
        del kv32, ctx32

        print(f"[METAL GQA-FUSED {mode}] 32K_16L={gib32:.3f} GiB | Q=2_cos={cos:.6f} | zero_rollback_diff={zr_diff:.1e} | 32K_Q2={ms_32k:.3f} ms/L ({ms_32k*16:.2f} ms all 16L!)", flush=True)
        assert cos > (0.985 if mode == "k4v4_s63" else 0.995) and zr_diff == 0.0, f"FAIL: cos={cos} zr={zr_diff}"
    print("ALL METAL GQA-FUSED SPHERICAL TIERED KV SELF-TESTS PASSED!", flush=True)


if __name__ == "__main__":
    run_metal_self_test()
