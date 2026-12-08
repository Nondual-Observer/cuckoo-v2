#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
04b_spherical_tiered_kv_triton.py
================================================================================
Spherical `TieredKV` (`FWHT-64 + S63 4-bit / S255 8-bit`, `0` bias, `sg=64`)
with Zero-Rollback `MTP` Staging + GQA/MTP-Fused Triton Split-K Hadamard Attention
for `Qwen3.8-27B` (`16` FullAttn layers, `n_kv=4`, `gqa=6`, `hd=256 = RoPE-64 + NoPE-192`).

Validated 27B 64-layer ablation (`23_research_4bit_spherical_kv_ablation_27b.json`):
  - `k4v4_s63` (`3.58x`, `0.558 GiB/seq @ 32K`, `4.29 GiB @ 262K`):
      mean KL = `0.000114`, top1 = `100.0%` (48/48), NIAH 4K = `PASS`
      (31x better than naive 4-bit, 23.5% better than asymmetric affine FWHT-64!)
  - `k8v4_s63` (`2.48x`, `0.806 GiB/seq @ 32K`, `6.28 GiB @ 262K`):
      mean KL = `0.000020`, top1 = `100.0%` (48/48), NIAH 4K = `PASS`

Design highlights:
  1. `sink_n = 16` initial tokens + `recent_n = 256` hot ring tokens stay in exact `BF16/FP16`.
  2. Zero-Rollback `MTP` verification: `attend_with_staged(..., Q_LEN=2)` NEVER mutates the
     committed ring or far tier; only `commit_tokens_batch(...)` writes accepted tokens and
     evicts displaced ring tokens into the compressed far tier.
  3. GQA+MTP-Fused Triton Split-K kernel packs all `Q_LEN * GQA` (`6` or `12`) queries sharing
     each `(slot, kv_h)` into ONE `BLOCK_M=16` Tensor-Core tile -> reads compressed K/V from
     HBM ONLY ONCE per KV head (**6x..12x less KV HBM traffic** on top of 3.58x 4-bit packing!).
  4. Orthogonal `FWHT-64` (`4 x 64` blocks, zero cross-mixing across `RoPE-64 | NoPE-192`):
     inner products and V accumulation execute natively in the Hadamard domain, applying ONE
     `FWHT-64` per query head before exact FP32 online-softmax LSE merging with the hot tier.
================================================================================
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F

S63_POS_NP = np.array([0.04814, 0.14543, 0.24589, 0.35224, 0.46844, 0.60124, 0.76462, 1.00000], dtype=np.float32)
S63_LUT_NP = np.concatenate([-S63_POS_NP[::-1], S63_POS_NP]).astype(np.float32)
S63_MIDS_NP = (0.5 * (S63_LUT_NP[:-1] + S63_LUT_NP[1:])).astype(np.float32)

_HAS_TRITON = False
try:
    import triton
    import triton.language as tl

    @triton.jit
    def _tkv_s63_far_attn_gqa_kernel(
        qe_ptr, qo_ptr,          # [Ba, N_KV, M_Q, 128] fp16/bf16 (contiguous, M_Q = Q_LEN * GQA <= 16)
        ku4_ptr, ksc_ptr,        # [B_POOL, N_KV, FAR_CAP, 128] u8, [B_POOL, N_KV, FAR_CAP, 4] f16
        vu4_ptr, vsc_ptr,        # [B_POOL, N_KV, FAR_CAP, 128] u8, [B_POOL, N_KV, FAR_CAP, 4] f16
        lut_ptr,                 # [16] fp32 (64B = 1 L1 cache line!)
        slot_ptr, farlen_ptr,    # [Ba] int32
        pm_ptr, pl_ptr, pae_ptr, pao_ptr,  # [Ba * N_KV, SPLIT_K, M_Q (, 128)] fp32
        sm_scale,
        FAR_CAP: tl.constexpr,
        N_KV: tl.constexpr,
        M_Q: tl.constexpr,
        SPLIT_K: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        """GQA+MTP-Fused Zero-Unpack 4-bit S63 Hadamard-Domain Split-K Far-Tier Attention (Tensor-Core FP16/BF16 + L1 LUT)."""
        pid_bk = tl.program_id(0)   # 0 .. Ba * N_KV - 1
        pid_s = tl.program_id(1)    # 0 .. SPLIT_K - 1

        kv_h = pid_bk % N_KV
        b_i = pid_bk // N_KV

        slot = tl.load(slot_ptr + b_i).to(tl.int64)
        far_len = tl.load(farlen_ptr + b_i)

        chunk = (far_len + SPLIT_K - 1) // SPLIT_K
        t_start = pid_s * chunk
        t_end = tl.minimum(far_len, t_start + chunk)

        offs_m = tl.arange(0, BLOCK_M)
        m_mask = offs_m < M_Q
        offs_d = tl.arange(0, 128)
        offs_d64 = offs_d.to(tl.int64)
        blk_id = (offs_d // 32).to(tl.int64)

        out_base = (pid_bk * SPLIT_K + pid_s) * M_Q

        if far_len <= 0 or t_start >= t_end:
            tl.store(pm_ptr + out_base + offs_m, tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32), mask=m_mask)
            tl.store(pl_ptr + out_base + offs_m, tl.zeros((BLOCK_M,), dtype=tl.float32), mask=m_mask)
            tl.store(pae_ptr + (out_base + offs_m[:, None]) * 128 + offs_d[None, :],
                     tl.zeros((BLOCK_M, 128), dtype=tl.float32), mask=m_mask[:, None])
            tl.store(pao_ptr + (out_base + offs_m[:, None]) * 128 + offs_d[None, :],
                     tl.zeros((BLOCK_M, 128), dtype=tl.float32), mask=m_mask[:, None])
            return

        q_base = pid_bk * M_Q
        qe = tl.load(qe_ptr + (q_base + offs_m[:, None]) * 128 + offs_d[None, :], mask=m_mask[:, None], other=0.0)
        qo = tl.load(qo_ptr + (q_base + offs_m[:, None]) * 128 + offs_d[None, :], mask=m_mask[:, None], other=0.0)
        tc_dt = qe.dtype

        kv_base = (slot * N_KV + kv_h) * FAR_CAP
        m_cur = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
        l_cur = tl.zeros((BLOCK_M,), dtype=tl.float32)
        acc_e = tl.zeros((BLOCK_M, 128), dtype=tl.float32)
        acc_o = tl.zeros((BLOCK_M, 128), dtype=tl.float32)

        for t0 in range(t_start, t_end, BLOCK_T):
            offs_t = t0 + tl.arange(0, BLOCK_T)
            t_mask = offs_t < t_end
            row_64 = kv_base + offs_t.to(tl.int64)[:, None]

            k_u4 = tl.load(ku4_ptr + row_64 * 128 + offs_d64[None, :], mask=t_mask[:, None], other=0)
            k_sc = tl.load(ksc_ptr + row_64 * 4 + blk_id[None, :], mask=t_mask[:, None], other=0.0).to(tl.float32)
            k_lo = (tl.load(lut_ptr + (k_u4 & 15).to(tl.int32)) * k_sc).to(tc_dt)
            sc = tl.dot(qe, tl.trans(k_lo))
            k_hi = (tl.load(lut_ptr + (k_u4 >> 4).to(tl.int32)) * k_sc).to(tc_dt)
            sc = (sc + tl.dot(qo, tl.trans(k_hi))) * sm_scale
            sc = tl.where(t_mask[None, :], sc, float("-inf"))

            m_blk = tl.max(sc, axis=1)
            m_new = tl.maximum(m_cur, m_blk)
            alpha = tl.where(m_cur > -1e30, tl.exp(m_cur - m_new), 0.0)
            p = tl.where(t_mask[None, :], tl.exp(sc - m_new[:, None]), 0.0)
            l_cur = l_cur * alpha + tl.sum(p, axis=1)
            p_tc = p.to(tc_dt)

            v_u4 = tl.load(vu4_ptr + row_64 * 128 + offs_d64[None, :], mask=t_mask[:, None], other=0)
            v_sc = tl.load(vsc_ptr + row_64 * 4 + blk_id[None, :], mask=t_mask[:, None], other=0.0).to(tl.float32)
            v_lo = (tl.load(lut_ptr + (v_u4 & 15).to(tl.int32)) * v_sc).to(tc_dt)
            acc_e = acc_e * alpha[:, None] + tl.dot(p_tc, v_lo)
            v_hi = (tl.load(lut_ptr + (v_u4 >> 4).to(tl.int32)) * v_sc).to(tc_dt)
            acc_o = acc_o * alpha[:, None] + tl.dot(p_tc, v_hi)
            m_cur = m_new

        tl.store(pm_ptr + out_base + offs_m, m_cur, mask=m_mask)
        tl.store(pl_ptr + out_base + offs_m, l_cur, mask=m_mask)
        tl.store(pae_ptr + (out_base + offs_m[:, None]) * 128 + offs_d[None, :], acc_e, mask=m_mask[:, None])
        tl.store(pao_ptr + (out_base + offs_m[:, None]) * 128 + offs_d[None, :], acc_o, mask=m_mask[:, None])

    @triton.jit
    def _tkv_k8v4_far_attn_gqa_kernel(
        q_ptr,                   # [Ba, N_KV, M_Q, 256] fp16/bf16
        ki8_ptr, ksc_ptr,        # [B_POOL, N_KV, FAR_CAP, 256] i8, [B_POOL, N_KV, FAR_CAP, 4] f16
        vu4_ptr, vsc_ptr,        # [B_POOL, N_KV, FAR_CAP, 128] u8, [B_POOL, N_KV, FAR_CAP, 4] f16
        lut_ptr,                 # [16] fp32
        slot_ptr, farlen_ptr,    # [Ba] int32
        pm_ptr, pl_ptr, pae_ptr, pao_ptr,
        sm_scale,
        FAR_CAP: tl.constexpr,
        N_KV: tl.constexpr,
        M_Q: tl.constexpr,
        SPLIT_K: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        """GQA+MTP-Fused Zero-Unpack K8(S255)/V4(S63) Hadamard-Domain Split-K Far-Tier Attention."""
        pid_bk = tl.program_id(0)
        pid_s = tl.program_id(1)

        kv_h = pid_bk % N_KV
        b_i = pid_bk // N_KV

        slot = tl.load(slot_ptr + b_i).to(tl.int64)
        far_len = tl.load(farlen_ptr + b_i)

        chunk = (far_len + SPLIT_K - 1) // SPLIT_K
        t_start = pid_s * chunk
        t_end = tl.minimum(far_len, t_start + chunk)

        offs_m = tl.arange(0, BLOCK_M)
        m_mask = offs_m < M_Q
        offs_d128 = tl.arange(0, 128)
        offs_d256 = tl.arange(0, 256)
        offs_d128_64 = offs_d128.to(tl.int64)
        offs_d256_64 = offs_d256.to(tl.int64)
        blk_128 = (offs_d128 // 32).to(tl.int64)
        blk_256 = (offs_d256 // 64).to(tl.int64)

        out_base = (pid_bk * SPLIT_K + pid_s) * M_Q

        if far_len <= 0 or t_start >= t_end:
            tl.store(pm_ptr + out_base + offs_m, tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32), mask=m_mask)
            tl.store(pl_ptr + out_base + offs_m, tl.zeros((BLOCK_M,), dtype=tl.float32), mask=m_mask)
            tl.store(pae_ptr + (out_base + offs_m[:, None]) * 128 + offs_d128[None, :],
                     tl.zeros((BLOCK_M, 128), dtype=tl.float32), mask=m_mask[:, None])
            tl.store(pao_ptr + (out_base + offs_m[:, None]) * 128 + offs_d128[None, :],
                     tl.zeros((BLOCK_M, 128), dtype=tl.float32), mask=m_mask[:, None])
            return

        q_base = pid_bk * M_Q
        qv = tl.load(q_ptr + (q_base + offs_m[:, None]) * 256 + offs_d256[None, :], mask=m_mask[:, None], other=0.0)
        tc_dt = qv.dtype

        kv_base = (slot * N_KV + kv_h) * FAR_CAP
        m_cur = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
        l_cur = tl.zeros((BLOCK_M,), dtype=tl.float32)
        acc_e = tl.zeros((BLOCK_M, 128), dtype=tl.float32)
        acc_o = tl.zeros((BLOCK_M, 128), dtype=tl.float32)

        for t0 in range(t_start, t_end, BLOCK_T):
            offs_t = t0 + tl.arange(0, BLOCK_T)
            t_mask = offs_t < t_end
            row_64 = kv_base + offs_t.to(tl.int64)[:, None]

            k_i8 = tl.load(ki8_ptr + row_64 * 256 + offs_d256_64[None, :], mask=t_mask[:, None], other=0).to(tl.float32)
            k_sc = tl.load(ksc_ptr + row_64 * 4 + blk_256[None, :], mask=t_mask[:, None], other=0.0).to(tl.float32) * (1.0 / 127.0)
            sc = tl.dot(qv, tl.trans((k_i8 * k_sc).to(tc_dt))) * sm_scale
            sc = tl.where(t_mask[None, :], sc, float("-inf"))

            m_blk = tl.max(sc, axis=1)
            m_new = tl.maximum(m_cur, m_blk)
            alpha = tl.where(m_cur > -1e30, tl.exp(m_cur - m_new), 0.0)
            p = tl.where(t_mask[None, :], tl.exp(sc - m_new[:, None]), 0.0)
            l_cur = l_cur * alpha + tl.sum(p, axis=1)
            p_tc = p.to(tc_dt)

            v_u4 = tl.load(vu4_ptr + row_64 * 128 + offs_d128_64[None, :], mask=t_mask[:, None], other=0)
            v_sc = tl.load(vsc_ptr + row_64 * 4 + blk_128[None, :], mask=t_mask[:, None], other=0.0).to(tl.float32)
            v_lo = (tl.load(lut_ptr + (v_u4 & 15).to(tl.int32)) * v_sc).to(tc_dt)
            acc_e = acc_e * alpha[:, None] + tl.dot(p_tc, v_lo)
            v_hi = (tl.load(lut_ptr + (v_u4 >> 4).to(tl.int32)) * v_sc).to(tc_dt)
            acc_o = acc_o * alpha[:, None] + tl.dot(p_tc, v_hi)
            m_cur = m_new

        tl.store(pm_ptr + out_base + offs_m, m_cur, mask=m_mask)
        tl.store(pl_ptr + out_base + offs_m, l_cur, mask=m_mask)
        tl.store(pae_ptr + (out_base + offs_m[:, None]) * 128 + offs_d128[None, :], acc_e, mask=m_mask[:, None])
        tl.store(pao_ptr + (out_base + offs_m[:, None]) * 128 + offs_d128[None, :], acc_o, mask=m_mask[:, None])

    @triton.jit
    def _tkv_s63_far_attn_gqa_sparse_kernel(
        qe_ptr, qo_ptr,          # [Ba, N_KV, M_Q, 128] fp16/bf16
        ku4_ptr, ksc_ptr,        # [B_POOL, N_KV, FAR_CAP, 128] u8, [B_POOL, N_KV, FAR_CAP, 4] f16
        vu4_ptr, vsc_ptr,        # [B_POOL, N_KV, FAR_CAP, 128] u8, [B_POOL, N_KV, FAR_CAP, 4] f16
        lut_ptr,                 # [16] fp32
        slot_ptr, farlen_ptr,    # [Ba] int32
        top_blks_ptr,            # [Ba, N_KV, top_b_stride] int32
        nsel_ptr, tail_start_ptr,# [Ba] int32
        top_b_stride,            # int32 runtime stride
        pm_ptr, pl_ptr, pae_ptr, pao_ptr,
        sm_scale,
        FAR_CAP: tl.constexpr,
        N_KV: tl.constexpr,
        M_Q: tl.constexpr,
        SPLIT_K: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_T: tl.constexpr,   # MUST divide 64 (32) -> every tile stays inside 1 contiguous block!
    ):
        """P1 NoPE-192 Block-Anchor GQA+MTP-Fused Sparse 4-bit S63 Far-Tier Attention (100% coalesced 32-tok tiles!)."""
        pid_bk = tl.program_id(0)
        pid_s = tl.program_id(1)

        kv_h = pid_bk % N_KV
        b_i = pid_bk // N_KV

        slot = tl.load(slot_ptr + b_i).to(tl.int64)
        far_len = tl.load(farlen_ptr + b_i)
        n_sel = tl.load(nsel_ptr + b_i)
        tail_start = tl.load(tail_start_ptr + b_i)

        v_blk_tok = n_sel * 64
        tail_len = tl.maximum(0, far_len - tail_start)
        total_v = v_blk_tok + tail_len

        n_tiles = (total_v + BLOCK_T - 1) // BLOCK_T
        tiles_per_split = (n_tiles + SPLIT_K - 1) // SPLIT_K
        v_start = pid_s * tiles_per_split * BLOCK_T
        v_end = tl.minimum(total_v, v_start + tiles_per_split * BLOCK_T)

        offs_m = tl.arange(0, BLOCK_M)
        m_mask = offs_m < M_Q
        offs_d = tl.arange(0, 128)
        offs_d64 = offs_d.to(tl.int64)
        blk_id_d = (offs_d // 32).to(tl.int64)

        out_base = (pid_bk * SPLIT_K + pid_s) * M_Q

        if total_v <= 0 or v_start >= v_end:
            tl.store(pm_ptr + out_base + offs_m, tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32), mask=m_mask)
            tl.store(pl_ptr + out_base + offs_m, tl.zeros((BLOCK_M,), dtype=tl.float32), mask=m_mask)
            tl.store(pae_ptr + (out_base + offs_m[:, None]) * 128 + offs_d[None, :],
                     tl.zeros((BLOCK_M, 128), dtype=tl.float32), mask=m_mask[:, None])
            tl.store(pao_ptr + (out_base + offs_m[:, None]) * 128 + offs_d[None, :],
                     tl.zeros((BLOCK_M, 128), dtype=tl.float32), mask=m_mask[:, None])
            return

        q_base = pid_bk * M_Q
        qe = tl.load(qe_ptr + (q_base + offs_m[:, None]) * 128 + offs_d[None, :], mask=m_mask[:, None], other=0.0)
        qo = tl.load(qo_ptr + (q_base + offs_m[:, None]) * 128 + offs_d[None, :], mask=m_mask[:, None], other=0.0)
        tc_dt = qe.dtype

        kv_base = (slot * N_KV + kv_h) * FAR_CAP
        tb_base = pid_bk.to(tl.int64) * top_b_stride
        m_cur = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
        l_cur = tl.zeros((BLOCK_M,), dtype=tl.float32)
        acc_e = tl.zeros((BLOCK_M, 128), dtype=tl.float32)
        acc_o = tl.zeros((BLOCK_M, 128), dtype=tl.float32)

        for v0 in range(v_start, v_end, BLOCK_T):
            offs_v = v0 + tl.arange(0, BLOCK_T)
            t_mask = offs_v < v_end
            if v0 < v_blk_tok:
                blk_slot = v0 // 64
                half_off = v0 & 63
                blk_phys = tl.load(top_blks_ptr + tb_base + blk_slot)
                offs_t = blk_phys * 64 + half_off + tl.arange(0, BLOCK_T)
            else:
                offs_t = tail_start + (v0 - v_blk_tok) + tl.arange(0, BLOCK_T)
            row_64 = kv_base + offs_t.to(tl.int64)[:, None]

            k_u4 = tl.load(ku4_ptr + row_64 * 128 + offs_d64[None, :], mask=t_mask[:, None], other=0)
            k_sc = tl.load(ksc_ptr + row_64 * 4 + blk_id_d[None, :], mask=t_mask[:, None], other=0.0).to(tl.float32)
            k_lo = (tl.load(lut_ptr + (k_u4 & 15).to(tl.int32)) * k_sc).to(tc_dt)
            sc = tl.dot(qe, tl.trans(k_lo))
            k_hi = (tl.load(lut_ptr + (k_u4 >> 4).to(tl.int32)) * k_sc).to(tc_dt)
            sc = (sc + tl.dot(qo, tl.trans(k_hi))) * sm_scale
            sc = tl.where(t_mask[None, :], sc, float("-inf"))

            m_blk = tl.max(sc, axis=1)
            m_new = tl.maximum(m_cur, m_blk)
            alpha = tl.where(m_cur > -1e30, tl.exp(m_cur - m_new), 0.0)
            p = tl.where(t_mask[None, :], tl.exp(sc - m_new[:, None]), 0.0)
            l_cur = l_cur * alpha + tl.sum(p, axis=1)
            p_tc = p.to(tc_dt)

            v_u4 = tl.load(vu4_ptr + row_64 * 128 + offs_d64[None, :], mask=t_mask[:, None], other=0)
            v_sc = tl.load(vsc_ptr + row_64 * 4 + blk_id_d[None, :], mask=t_mask[:, None], other=0.0).to(tl.float32)
            v_lo = (tl.load(lut_ptr + (v_u4 & 15).to(tl.int32)) * v_sc).to(tc_dt)
            acc_e = acc_e * alpha[:, None] + tl.dot(p_tc, v_lo)
            v_hi = (tl.load(lut_ptr + (v_u4 >> 4).to(tl.int32)) * v_sc).to(tc_dt)
            acc_o = acc_o * alpha[:, None] + tl.dot(p_tc, v_hi)
            m_cur = m_new

        tl.store(pm_ptr + out_base + offs_m, m_cur, mask=m_mask)
        tl.store(pl_ptr + out_base + offs_m, l_cur, mask=m_mask)
        tl.store(pae_ptr + (out_base + offs_m[:, None]) * 128 + offs_d[None, :], acc_e, mask=m_mask[:, None])
        tl.store(pao_ptr + (out_base + offs_m[:, None]) * 128 + offs_d[None, :], acc_o, mask=m_mask[:, None])

    @triton.jit
    def _tkv_k8v4_far_attn_gqa_sparse_kernel(
        q_ptr,                   # [Ba, N_KV, M_Q, 256] fp16/bf16
        ki8_ptr, ksc_ptr,        # [B_POOL, N_KV, FAR_CAP, 256] i8, [B_POOL, N_KV, FAR_CAP, 4] f16
        vu4_ptr, vsc_ptr,        # [B_POOL, N_KV, FAR_CAP, 128] u8, [B_POOL, N_KV, FAR_CAP, 4] f16
        lut_ptr,                 # [16] fp32
        slot_ptr, farlen_ptr,    # [Ba] int32
        top_blks_ptr,            # [Ba, N_KV, top_b_stride] int32
        nsel_ptr, tail_start_ptr,# [Ba] int32
        top_b_stride,            # int32 runtime stride
        pm_ptr, pl_ptr, pae_ptr, pao_ptr,
        sm_scale,
        FAR_CAP: tl.constexpr,
        N_KV: tl.constexpr,
        M_Q: tl.constexpr,
        SPLIT_K: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        """P1 NoPE-192 Block-Anchor GQA+MTP-Fused Sparse K8(S255)/V4(S63) Far-Tier Attention."""
        pid_bk = tl.program_id(0)
        pid_s = tl.program_id(1)

        kv_h = pid_bk % N_KV
        b_i = pid_bk // N_KV

        slot = tl.load(slot_ptr + b_i).to(tl.int64)
        far_len = tl.load(farlen_ptr + b_i)
        n_sel = tl.load(nsel_ptr + b_i)
        tail_start = tl.load(tail_start_ptr + b_i)

        v_blk_tok = n_sel * 64
        tail_len = tl.maximum(0, far_len - tail_start)
        total_v = v_blk_tok + tail_len

        n_tiles = (total_v + BLOCK_T - 1) // BLOCK_T
        tiles_per_split = (n_tiles + SPLIT_K - 1) // SPLIT_K
        v_start = pid_s * tiles_per_split * BLOCK_T
        v_end = tl.minimum(total_v, v_start + tiles_per_split * BLOCK_T)

        offs_m = tl.arange(0, BLOCK_M)
        m_mask = offs_m < M_Q
        offs_d128 = tl.arange(0, 128)
        offs_d256 = tl.arange(0, 256)
        offs_d128_64 = offs_d128.to(tl.int64)
        offs_d256_64 = offs_d256.to(tl.int64)
        blk_128 = (offs_d128 // 32).to(tl.int64)
        blk_256 = (offs_d256 // 64).to(tl.int64)

        out_base = (pid_bk * SPLIT_K + pid_s) * M_Q

        if total_v <= 0 or v_start >= v_end:
            tl.store(pm_ptr + out_base + offs_m, tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32), mask=m_mask)
            tl.store(pl_ptr + out_base + offs_m, tl.zeros((BLOCK_M,), dtype=tl.float32), mask=m_mask)
            tl.store(pae_ptr + (out_base + offs_m[:, None]) * 128 + offs_d128[None, :],
                     tl.zeros((BLOCK_M, 128), dtype=tl.float32), mask=m_mask[:, None])
            tl.store(pao_ptr + (out_base + offs_m[:, None]) * 128 + offs_d128[None, :],
                     tl.zeros((BLOCK_M, 128), dtype=tl.float32), mask=m_mask[:, None])
            return

        q_base = pid_bk * M_Q
        qv = tl.load(q_ptr + (q_base + offs_m[:, None]) * 256 + offs_d256[None, :], mask=m_mask[:, None], other=0.0)
        tc_dt = qv.dtype

        kv_base = (slot * N_KV + kv_h) * FAR_CAP
        tb_base = pid_bk.to(tl.int64) * top_b_stride
        m_cur = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
        l_cur = tl.zeros((BLOCK_M,), dtype=tl.float32)
        acc_e = tl.zeros((BLOCK_M, 128), dtype=tl.float32)
        acc_o = tl.zeros((BLOCK_M, 128), dtype=tl.float32)

        for v0 in range(v_start, v_end, BLOCK_T):
            offs_v = v0 + tl.arange(0, BLOCK_T)
            t_mask = offs_v < v_end
            if v0 < v_blk_tok:
                blk_slot = v0 // 64
                half_off = v0 & 63
                blk_phys = tl.load(top_blks_ptr + tb_base + blk_slot)
                offs_t = blk_phys * 64 + half_off + tl.arange(0, BLOCK_T)
            else:
                offs_t = tail_start + (v0 - v_blk_tok) + tl.arange(0, BLOCK_T)
            row_64 = kv_base + offs_t.to(tl.int64)[:, None]

            k_i8 = tl.load(ki8_ptr + row_64 * 256 + offs_d256_64[None, :], mask=t_mask[:, None], other=0).to(tl.float32)
            k_sc = tl.load(ksc_ptr + row_64 * 4 + blk_256[None, :], mask=t_mask[:, None], other=0.0).to(tl.float32) * (1.0 / 127.0)
            sc = tl.dot(qv, tl.trans((k_i8 * k_sc).to(tc_dt))) * sm_scale
            sc = tl.where(t_mask[None, :], sc, float("-inf"))

            m_blk = tl.max(sc, axis=1)
            m_new = tl.maximum(m_cur, m_blk)
            alpha = tl.where(m_cur > -1e30, tl.exp(m_cur - m_new), 0.0)
            p = tl.where(t_mask[None, :], tl.exp(sc - m_new[:, None]), 0.0)
            l_cur = l_cur * alpha + tl.sum(p, axis=1)
            p_tc = p.to(tc_dt)

            v_u4 = tl.load(vu4_ptr + row_64 * 128 + offs_d128_64[None, :], mask=t_mask[:, None], other=0)
            v_sc = tl.load(vsc_ptr + row_64 * 4 + blk_128[None, :], mask=t_mask[:, None], other=0.0).to(tl.float32)
            v_lo = (tl.load(lut_ptr + (v_u4 & 15).to(tl.int32)) * v_sc).to(tc_dt)
            acc_e = acc_e * alpha[:, None] + tl.dot(p_tc, v_lo)
            v_hi = (tl.load(lut_ptr + (v_u4 >> 4).to(tl.int32)) * v_sc).to(tc_dt)
            acc_o = acc_o * alpha[:, None] + tl.dot(p_tc, v_hi)
            m_cur = m_new

        tl.store(pm_ptr + out_base + offs_m, m_cur, mask=m_mask)
        tl.store(pl_ptr + out_base + offs_m, l_cur, mask=m_mask)
        tl.store(pae_ptr + (out_base + offs_m[:, None]) * 128 + offs_d128[None, :], acc_e, mask=m_mask[:, None])
        tl.store(pao_ptr + (out_base + offs_m[:, None]) * 128 + offs_d128[None, :], acc_o, mask=m_mask[:, None])

    _HAS_TRITON = True
except Exception:
    _HAS_TRITON = False


def make_h64_f32(device: torch.device) -> torch.Tensor:
    h = torch.tensor([[1.0, 1.0], [1.0, -1.0]], dtype=torch.float32, device=device)
    for _ in range(5):
        h = torch.kron(h, torch.tensor([[1.0, 1.0], [1.0, -1.0]], dtype=torch.float32, device=device))
    return (h / 8.0).contiguous()


def build_sym_h256_np(seed: int = 20261202) -> np.ndarray:
    """Exact 256x256 symmetric involutory R_256 = diag(s) @ (H_256/16) @ diag(s) (R == R.T, R^2 == I)."""
    H = np.array([[1.0]], dtype=np.float64)
    for _ in range(8):
        H = np.block([[H, H], [H, -H]])
    H /= 16.0
    s = np.random.default_rng(seed).choice([-1.0, 1.0], size=256)
    R = (s[:, None] * H) * s[None, :]
    return np.ascontiguousarray(R, dtype=np.float32)


def build_sym_rope64_nope192_np(seed: int = 20261202) -> np.ndarray:
    """
    RoPE-Aware Symmetric Involutory KV Key Matrix (256 = 64 RoPE + 192 NoPE):
      - Channels 0..63  (RoPE): exact Sylvester H_64 / 8
      - Channels 64..255 (192 NoPE = 12 * 16): symmetric Paley-II H_12 ⊗ H_16 with Rademacher signs!
      Strictly symmetric (R == R.T) and self-inverse (R^2 == I_256), cuts real 27B KV KLD by -41.6%!
    """
    H64 = np.array([[1.0]], dtype=np.float64)
    for _ in range(6):
        H64 = np.block([[H64, H64], [H64, -H64]])
    H64 /= 8.0
    Q5 = np.zeros((5, 5), dtype=np.float64)
    for i in range(5):
        for j in range(5):
            d = (i - j) % 5
            Q5[i, j] = 0.0 if d == 0 else (1.0 if d in (1, 4) else -1.0)
    S6 = np.zeros((6, 6), dtype=np.float64)
    S6[0, 1:] = 1.0
    S6[1:, 0] = 1.0
    S6[1:, 1:] = Q5
    H12 = (
        np.kron(S6, np.array([[1.0, 1.0], [1.0, -1.0]]))
        + np.kron(np.eye(6), np.array([[1.0, -1.0], [-1.0, -1.0]]))
    ) / math.sqrt(12.0)
    H16 = np.array([[1.0]], dtype=np.float64)
    for _ in range(4):
        H16 = np.block([[H16, H16], [H16, -H16]])
    H16 /= 4.0
    H192 = np.kron(H12, H16)
    s192 = np.random.default_rng(seed).choice([-1.0, 1.0], size=192)
    R = np.zeros((256, 256), dtype=np.float64)
    R[:64, :64] = H64
    R[64:, 64:] = (s192[:, None] * H192) * s192[None, :]
    return np.ascontiguousarray(R, dtype=np.float32)


@torch.no_grad()
def fwht64_f32(x: torch.Tensor, H64: torch.Tensor) -> torch.Tensor:
    sh = x.shape
    if H64.shape[-1] == 256:
        return torch.matmul(x.float().reshape(-1, 256), H64).reshape(sh)
    return torch.matmul(x.float().reshape(-1, 64), H64).reshape(sh)


@torch.no_grad()
def quantize_s63_64_torch(x_rot: torch.Tensor, lut16: torch.Tensor, mids15: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Fast GPU-vectorized S63_FP16 4-bit spherical quantizer (`sg=64`, `0` bias):
      Input:  x_rot [..., 256] (already in FWHT-64 domain)
      Output: u4 [..., 128] uint8 (packed lo/hi nibbles), sc [..., 4] float16
    Uses fast 2-candidate optimal scale (`amax * {0.95, 1.00}`).
    """
    orig = x_rot.shape[:-1]
    g = x_rot.float().reshape(-1, 64)
    amax = g.abs().amax(dim=-1, keepdim=True).clamp_min(1e-7)
    sc0 = (amax * 0.95).to(torch.float16).float().clamp_min(1e-7)
    sc1 = amax.to(torch.float16).float().clamp_min(1e-7)

    idx0 = torch.bucketize((g / sc0).clamp(-1.0, 1.0), mids15)
    err0 = (g - lut16[idx0] * sc0).pow(2).sum(dim=-1)
    idx1 = torch.bucketize((g / sc1).clamp(-1.0, 1.0), mids15)
    err1 = (g - lut16[idx1] * sc1).pow(2).sum(dim=-1)

    use0 = (err0 < err1)
    idx = torch.where(use0.unsqueeze(-1), idx0, idx1).to(torch.uint8)
    sc = torch.where(use0, sc0.squeeze(-1), sc1.squeeze(-1)).to(torch.float16)

    idx_pairs = idx.reshape(*orig, 128, 2)
    u4 = (idx_pairs[..., 0] | (idx_pairs[..., 1] << 4)).contiguous()
    return u4, sc.reshape(*orig, 4).contiguous()


@torch.no_grad()
def quantize_s255_64_torch(x_rot: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Fast GPU-vectorized S255_FP16 8-bit spherical quantizer (`sg=64`, `0` bias)."""
    orig = x_rot.shape[:-1]
    g = x_rot.float().reshape(-1, 64)
    sc = g.abs().amax(dim=-1, keepdim=True).clamp_min(1e-7).to(torch.float16)
    step = sc.float().clamp_min(1e-7) * (1.0 / 127.0)
    q = torch.round(g / step).clamp(-127.0, 127.0).to(torch.int8)
    return q.reshape(*orig, 256).contiguous(), sc.reshape(*orig, 4).contiguous()


@torch.no_grad()
def _compute_triad_poles_torch(x_blk: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    """
    3-Pole Triad `(c_b, x_1, x_2)` in raw NoPE-192 [64..255] space (1-pass Pythagorean projection):
      c_b = mean(k_t)
      x_1 = k_{argmax ||k_t - c_b||^2}
      x_2 = k_{argmax ||(k_t - c_b)_perp||^2}  (orthogonal residual to u_1 = x_1 - c_b)
    Input:  x_blk [..., 64, 192]
    Output: poles [..., 3, 192] (`out_dtype`)
    """
    xf = x_blk.float()
    c_b = xf.mean(dim=-2, keepdim=True)
    r = xf - c_b
    n2 = (r * r).sum(dim=-1)
    i1 = n2.argmax(dim=-1)
    i1_exp = i1.unsqueeze(-1).unsqueeze(-1).expand(*xf.shape[:-2], 1, xf.shape[-1])
    x1 = xf.gather(dim=-2, index=i1_exp)
    u1 = x1 - c_b
    u1_n2 = (u1 * u1).sum(dim=-1).clamp_min(1e-12)
    proj = (r * u1).sum(dim=-1)
    n2_perp = (n2 - (proj * proj) / u1_n2).clamp_min(0.0)
    n2_perp.scatter_(dim=-1, index=i1.unsqueeze(-1), value=-1.0)
    i2 = n2_perp.argmax(dim=-1)
    i2_exp = i2.unsqueeze(-1).unsqueeze(-1).expand(*xf.shape[:-2], 1, xf.shape[-1])
    x2 = xf.gather(dim=-2, index=i2_exp)
    return torch.cat((c_b, x1, x2), dim=-2).to(out_dtype)


class SphericalTieredKVLayer:
    """One FullAttention layer's Zero-Rollback-Safe Spherical TieredKV Pool."""

    VALID_MODES = (
        "k4v4_s63", "k8v4_s63",
        "k4v4_h256_s63", "k8v4_h256_s63",
        "k4v4_rope192_s63", "k8v4_rope192_s63",
    )

    def __init__(
        self,
        B: int,
        n_kv: int,
        max_total_len: int,
        device: torch.device,
        mat_dtype: torch.dtype,
        mode: str = "k4v4_rope192_s63",
        sink_n: int = 16,
        recent_n: int = 256,
        H64: torch.Tensor | None = None,
        lut16: torch.Tensor | None = None,
        mids15: torch.Tensor | None = None,
        rot_seed: int = 20261202,
        rk_mat: torch.Tensor | None = None,
        rv_mat: torch.Tensor | None = None,
        anchor_top_b_prefill: int = 0,
        anchor_top_b_decode: int = 0,
        anchor_min_far: int = 2048,
    ):
        assert mode in self.VALID_MODES, f"Unsupported KV mode: {mode}"
        self.B = B
        self.n_kv = n_kv
        self.hd = 256
        self.mode = mode
        self.is_k4 = mode.startswith("k4v4_")
        self.sink_n = sink_n
        self.recent_n = recent_n
        self.max_total_len = max_total_len
        self.far_cap = max(64, max_total_len - sink_n - recent_n + 64)
        self.anchor_blk = 64
        self.nope_start = 64
        self.nope_dim = 192
        self.max_far_blks = max(1, (self.far_cap + 63) // 64)
        self.anchor_top_b_prefill = int(anchor_top_b_prefill)
        self.anchor_top_b_decode = int(anchor_top_b_decode)
        self.anchor_min_far = int(anchor_min_far)
        self.device = device
        self.mat_dtype = mat_dtype
        self.H64 = H64 if H64 is not None else make_h64_f32(device)
        if rk_mat is not None and rv_mat is not None:
            self.rk_mat = rk_mat
            self.rv_mat = rv_mat
        elif "_rope192_" in mode:
            self.rk_mat = torch.from_numpy(build_sym_rope64_nope192_np(rot_seed)).to(device=device, dtype=torch.float32)
            self.rv_mat = torch.from_numpy(build_sym_h256_np(rot_seed + 1)).to(device=device, dtype=torch.float32)
        elif "_h256_" in mode:
            self.rk_mat = torch.from_numpy(build_sym_h256_np(rot_seed)).to(device=device, dtype=torch.float32)
            self.rv_mat = torch.from_numpy(build_sym_h256_np(rot_seed + 1)).to(device=device, dtype=torch.float32)
        else:
            self.rk_mat = self.H64
            self.rv_mat = self.H64
        self.lut16 = lut16 if lut16 is not None else torch.from_numpy(S63_LUT_NP).to(device=device, dtype=torch.float32)
        self.mids15 = mids15 if mids15 is not None else torch.from_numpy(S63_MIDS_NP).to(device=device, dtype=torch.float32)

        # Hot tier (exact BF16/FP16): sink [sink_n] + committed ring [recent_n]
        self.sink_k = torch.zeros((B, n_kv, sink_n, 256), dtype=mat_dtype, device=device)
        self.sink_v = torch.zeros((B, n_kv, sink_n, 256), dtype=mat_dtype, device=device)
        self.rec_k = torch.zeros((B, n_kv, recent_n, 256), dtype=mat_dtype, device=device)
        self.rec_v = torch.zeros((B, n_kv, recent_n, 256), dtype=mat_dtype, device=device)

        # Far tier (compressed):
        if self.is_k4:
            self.k_code = torch.zeros((B, n_kv, self.far_cap, 128), dtype=torch.uint8, device=device)
        else:
            self.k_code = torch.zeros((B, n_kv, self.far_cap, 256), dtype=torch.int8, device=device)
        self.k_sc = torch.zeros((B, n_kv, self.far_cap, 4), dtype=torch.float16, device=device)
        self.v_code = torch.zeros((B, n_kv, self.far_cap, 128), dtype=torch.uint8, device=device)
        self.v_sc = torch.zeros((B, n_kv, self.far_cap, 4), dtype=torch.float16, device=device)

        # P1 v2.2 NoPE-192 [64..255] 3-Pole Triad (c_b, x_1, x_2) Block-Anchor index
        # (allocated only when anchor_top_b > 0; immune to 1/64 single-token needle dilution!)
        if self.anchor_top_b_prefill > 0 or self.anchor_top_b_decode > 0:
            self.k_blk_poles: torch.Tensor | None = torch.zeros(
                (B, n_kv, self.max_far_blks, 3, self.nope_dim), dtype=mat_dtype, device=device
            )
            self.k_tail_buf: torch.Tensor | None = torch.zeros(
                (B, n_kv, 64, self.nope_dim), dtype=mat_dtype, device=device
            )
        else:
            self.k_blk_poles = None
            self.k_tail_buf = None

        self.seq_len = [0] * B
        self._hot_pos_s = torch.arange(sink_n, device=device).view(1, 1, 1, 1, sink_n)
        self._hot_pos_r = torch.arange(recent_n, device=device).view(1, 1, 1, 1, recent_n)

    @property
    def k_blk_mean(self) -> torch.Tensor | None:
        """Backwards-compatible view of the centroid pole c_b (`[B, n_kv, max_far_blks, 192]`)."""
        return None if self.k_blk_poles is None else self.k_blk_poles[:, :, :, 0, :]

    def nbytes(self) -> int:
        ts = [self.sink_k, self.sink_v, self.rec_k, self.rec_v, self.k_code, self.k_sc, self.v_code, self.v_sc]
        if self.k_blk_poles is not None:
            ts.append(self.k_blk_poles)
        if self.k_tail_buf is not None:
            ts.append(self.k_tail_buf)
        return sum(t.numel() * t.element_size() for t in ts)

    def reset_slot(self, slot: int) -> None:
        self.seq_len[slot] = 0
        if self.k_tail_buf is not None:
            self.k_tail_buf[slot].zero_()

    @torch.no_grad()
    def clone_slot(self, src: int, dst: int) -> None:
        """Bit-exact GPU-to-GPU copy of committed KV state from `src` to `dst` (for shared-prefix caching)."""
        cur_l = self.seq_len[src]
        self.seq_len[dst] = cur_l
        if src == dst:
            return
        if cur_l == 0:
            if self.k_tail_buf is not None:
                self.k_tail_buf[dst].zero_()
            return
        sn, rn = self.sink_n, self.recent_n
        n_s = min(cur_l, sn)
        self.sink_k[dst, :, :n_s, :].copy_(self.sink_k[src, :, :n_s, :])
        self.sink_v[dst, :, :n_s, :].copy_(self.sink_v[src, :, :n_s, :])
        n_r = min(max(0, cur_l - sn), rn)
        if n_r > 0:
            self.rec_k[dst, :, :n_r, :].copy_(self.rec_k[src, :, :n_r, :])
            self.rec_v[dst, :, :n_r, :].copy_(self.rec_v[src, :, :n_r, :])
        far_n = max(0, cur_l - sn - rn)
        if far_n > 0:
            self.k_code[dst, :, :far_n, :].copy_(self.k_code[src, :, :far_n, :])
            self.k_sc[dst, :, :far_n, :].copy_(self.k_sc[src, :, :far_n, :])
            self.v_code[dst, :, :far_n, :].copy_(self.v_code[src, :, :far_n, :])
            self.v_sc[dst, :, :far_n, :].copy_(self.v_sc[src, :, :far_n, :])
        if self.k_blk_poles is not None:
            n_blks = far_n >> 6
            if n_blks > 0:
                self.k_blk_poles[dst, :, :n_blks, :, :].copy_(self.k_blk_poles[src, :, :n_blks, :, :])
            assert self.k_tail_buf is not None
            rem_t = far_n & 63
            if rem_t > 0:
                self.k_tail_buf[dst, :, :rem_t, :].copy_(self.k_tail_buf[src, :, :rem_t, :])

    @torch.no_grad()
    def _update_far_anchors(self, slot: int, k_raw_evict: torch.Tensor, f_base: int) -> None:
        """
        Maintain exact 64-token NoPE-192 [64..255] 3-Pole Triad `(c_b, x_1, x_2)` in raw unrotated domain.
        100% invariant to chunk sizes, start_pos > 0, commit batching, and R_K mode (H64/h256/rope192).
        """
        if self.k_blk_poles is None or self.k_tail_buf is None:
            return
        evict_n = int(k_raw_evict.shape[1])
        if evict_n <= 0:
            return
        kn = k_raw_evict[:, :, self.nope_start:].to(self.mat_dtype)  # [n_kv, evict_n, 192]
        rem_in_blk = f_base & 63
        blk_idx = f_base >> 6
        pos = 0

        if rem_in_blk > 0:
            need = 64 - rem_in_blk
            if evict_n < need:
                self.k_tail_buf[slot, :, rem_in_blk:rem_in_blk + evict_n, :].copy_(kn)
                return
            self.k_tail_buf[slot, :, rem_in_blk:64, :].copy_(kn[:, :need, :])
            poles1 = _compute_triad_poles_torch(self.k_tail_buf[slot], self.mat_dtype)  # [n_kv, 3, 192]
            self.k_blk_poles[slot, :, blk_idx, :, :].copy_(poles1)
            pos = need
            blk_idx += 1

        n_full = (evict_n - pos) >> 6
        if n_full > 0:
            end = pos + (n_full << 6)
            blks = kn[:, pos:end, :].reshape(self.n_kv, n_full, 64, self.nope_dim)
            poles = _compute_triad_poles_torch(blks, self.mat_dtype)
            self.k_blk_poles[slot, :, blk_idx:blk_idx + n_full, :, :].copy_(poles)
            pos = end

        if pos < evict_n:
            tail_n = evict_n - pos
            self.k_tail_buf[slot, :, :tail_n, :].copy_(kn[:, pos:, :])

    @torch.no_grad()
    def _decode_far_indices(self, slot: int, far_idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Dequantize arbitrary per-head far indices `far_idx [n_kv, F_sel]` (long) back to raw domain."""
        fl = int(far_idx.shape[1])
        h_ar = torch.arange(self.n_kv, device=self.device)[:, None]
        if self.is_k4:
            ku = self.k_code[slot][h_ar, far_idx]
            ks = self.k_sc[slot][h_ar, far_idx].float()
            k_rot = (torch.stack((self.lut16[(ku & 15).long()], self.lut16[(ku >> 4).long()]), dim=-1)
                     .reshape(self.n_kv, fl, 4, 64) * ks.unsqueeze(-1)).reshape(self.n_kv, fl, 256)
        else:
            ki = self.k_code[slot][h_ar, far_idx].float()
            ks = self.k_sc[slot][h_ar, far_idx].float() * (1.0 / 127.0)
            k_rot = (ki.reshape(self.n_kv, fl, 4, 64) * ks.unsqueeze(-1)).reshape(self.n_kv, fl, 256)
        vu = self.v_code[slot][h_ar, far_idx]
        vs = self.v_sc[slot][h_ar, far_idx].float()
        v_rot = (torch.stack((self.lut16[(vu & 15).long()], self.lut16[(vu >> 4).long()]), dim=-1)
                 .reshape(self.n_kv, fl, 4, 64) * vs.unsqueeze(-1)).reshape(self.n_kv, fl, 256)
        return fwht64_f32(k_rot, self.rk_mat).to(self.mat_dtype), fwht64_f32(v_rot, self.rv_mat).to(self.mat_dtype)

    @torch.no_grad()
    def _select_anchor_blocks_prefill(
        self,
        slot: int,
        q_chunk: torch.Tensor,  # [1, n_q, Tc, 256]
        n_blks: int,
        top_b: int,
        sm_scale: float,
    ) -> torch.Tensor:
        """Select sorted Top-B 64-tok blocks `[n_kv, min(top_b, n_blks)]` (long) via NoPE-192 3-Pole Triad mass."""
        assert self.k_blk_poles is not None
        n_sel = min(int(top_b), int(n_blks))
        if n_sel >= n_blks:
            return torch.arange(n_blks, device=self.device, dtype=torch.long).unsqueeze(0).expand(self.n_kv, n_blks).contiguous()
        _, n_q, Tc, _ = q_chunk.shape
        gqa = n_q // self.n_kv
        q_nope = q_chunk[0, :, :, self.nope_start:].view(self.n_kv, gqa, Tc, self.nope_dim).transpose(1, 2)  # [n_kv, Tc, gqa, 192]
        kp_T = self.k_blk_poles[slot, :, :n_blks, :, :].reshape(self.n_kv, n_blks * 3, self.nope_dim).transpose(1, 2)
        blk_score: torch.Tensor | None = None
        for q0 in range(0, Tc, 128):
            q1 = min(Tc, q0 + 128)
            nq_t = (q1 - q0) * gqa
            qs = q_nope[:, q0:q1, :, :].reshape(self.n_kv, nq_t, self.nope_dim)
            sc3 = torch.bmm(qs, kp_T).float().view(self.n_kv, nq_t, n_blks, 3)
            sc = sc3.amax(dim=-1) * sm_scale
            s_max = torch.softmax(sc, dim=-1).amax(dim=1)
            blk_score = s_max if blk_score is None else torch.maximum(blk_score, s_max)
        assert blk_score is not None
        top_idx = torch.topk(blk_score, k=n_sel, dim=-1, largest=True, sorted=False).indices
        return top_idx.sort(dim=-1).values

    @torch.no_grad()
    def _select_anchor_blocks_batch(
        self,
        q_raw: torch.Tensor,      # [Ba, Q_LEN, N_KV, GQA, 256]
        slots_l: torch.Tensor,    # [Ba] long
        far_lens_t: torch.Tensor, # [Ba] int32
        max_far_py: int,
        top_b: int,
        sm_scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Batched heterogeneous-slot Top-B NoPE-192 3-Pole Triad block selector (ZERO GPU->CPU sync!).
        Returns `(top_blks [Ba, N_KV, top_b_eff] int32, n_sel_t [Ba] int32, tail_start_t [Ba] int32)`.
        Sorting ascending guarantees that any short slot (`n_blks_i <= top_b_eff`) gets exact `{0..n_blks_i-1}` in `[:n_sel_t]`.
        """
        assert self.k_blk_poles is not None
        Ba, Q_LEN, N_KV, GQA, _ = q_raw.shape
        max_blks = max_far_py >> 6
        n_blks_t = (far_lens_t >> 6).to(torch.int32)
        tail_start_t = (n_blks_t << 6).to(torch.int32)
        top_b_eff = min(int(top_b), max_blks)
        n_sel_t = n_blks_t.clamp_max(top_b_eff).to(torch.int32)

        if top_b_eff <= 0:
            return torch.zeros((Ba, N_KV, 1), dtype=torch.int32, device=self.device), n_sel_t, tail_start_t

        kp = self.k_blk_poles.index_select(0, slots_l)[:, :, :max_blks, :, :]  # [Ba, N_KV, max_blks, 3, 192]
        q_nope = q_raw[..., self.nope_start:].permute(0, 2, 1, 3, 4).reshape(Ba * N_KV, Q_LEN * GQA, self.nope_dim)
        sc3 = torch.bmm(q_nope, kp.reshape(Ba * N_KV, max_blks * 3, self.nope_dim).transpose(1, 2)).float()
        sc = sc3.view(Ba, N_KV, Q_LEN * GQA, max_blks, 3).amax(dim=-1) * sm_scale

        b_ar = torch.arange(max_blks, device=self.device, dtype=torch.int32)
        valid_b = b_ar.view(1, 1, 1, max_blks) < n_blks_t.view(Ba, 1, 1, 1)
        # Guard n_blks==0 slots against all-(-inf) softmax NaN before masking score to -1.0
        has_any = (n_blks_t > 0).view(Ba, 1, 1, 1)
        sc_safe = torch.where(valid_b | (~has_any), sc, torch.full_like(sc, float("-inf")))
        blk_score = torch.softmax(sc_safe, dim=-1).amax(dim=2)
        blk_score = torch.where(valid_b.squeeze(2), blk_score, torch.full_like(blk_score, -1.0))

        top_blks = torch.topk(blk_score, k=top_b_eff, dim=-1, largest=True, sorted=False).indices
        top_blks = top_blks.sort(dim=-1).values.to(torch.int32).contiguous()
        return top_blks, n_sel_t, tail_start_t

    @torch.no_grad()
    def _encode_k(self, k_raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        kr = fwht64_f32(k_raw, self.rk_mat)
        if self.is_k4:
            return quantize_s63_64_torch(kr, self.lut16, self.mids15)
        return quantize_s255_64_torch(kr)

    @torch.no_grad()
    def _encode_v(self, v_raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        vr = fwht64_f32(v_raw, self.rv_mat)
        return quantize_s63_64_torch(vr, self.lut16, self.mids15)

    @torch.no_grad()
    def _decode_far_slice(self, slot: int, f0: int, f1: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Dequantize far-tier slice `[f0:f1]` back to original domain `[n_kv, f1-f0, 256]` (mat_dtype)."""
        fl = f1 - f0
        if self.is_k4:
            ku = self.k_code[slot, :, f0:f1, :]
            ks = self.k_sc[slot, :, f0:f1, :].float()
            k_rot = (torch.stack((self.lut16[(ku & 15).long()], self.lut16[(ku >> 4).long()]), dim=-1)
                     .reshape(self.n_kv, fl, 4, 64) * ks.unsqueeze(-1)).reshape(self.n_kv, fl, 256)
        else:
            ki = self.k_code[slot, :, f0:f1, :].float()
            ks = self.k_sc[slot, :, f0:f1, :].float() * (1.0 / 127.0)
            k_rot = (ki.reshape(self.n_kv, fl, 4, 64) * ks.unsqueeze(-1)).reshape(self.n_kv, fl, 256)
        vu = self.v_code[slot, :, f0:f1, :]
        vs = self.v_sc[slot, :, f0:f1, :].float()
        v_rot = (torch.stack((self.lut16[(vu & 15).long()], self.lut16[(vu >> 4).long()]), dim=-1)
                 .reshape(self.n_kv, fl, 4, 64) * vs.unsqueeze(-1)).reshape(self.n_kv, fl, 256)
        return fwht64_f32(k_rot, self.rk_mat).to(self.mat_dtype), fwht64_f32(v_rot, self.rv_mat).to(self.mat_dtype)

    @torch.no_grad()
    def write_prefill(self, slot: int, k_all: torch.Tensor, v_all: torch.Tensor) -> None:
        """
        Store an entire prefill sequence `k_all, v_all` of shape `[n_kv, Tp, 256]` into `slot`.
        Tokens `[0:sink_n]` -> exact sink; `[sink_n:Tp-recent_n]` -> compressed far tier;
        `[Tp-recent_n:Tp]` -> exact hot ring at indices `(pos - sink_n) % recent_n`.
        """
        Tp = k_all.shape[1]
        self.seq_len[slot] = Tp
        if self.k_tail_buf is not None:
            self.k_tail_buf[slot].zero_()
        sn, rn = self.sink_n, self.recent_n

        n_sink = min(Tp, sn)
        self.sink_k[slot, :, :n_sink, :].copy_(k_all[:, :n_sink, :])
        self.sink_v[slot, :, :n_sink, :].copy_(v_all[:, :n_sink, :])

        if Tp > sn:
            far_n = max(0, Tp - sn - rn)
            if far_n > 0:
                for f0 in range(0, far_n, 4096):
                    f1 = min(far_n, f0 + 4096)
                    k_ev = k_all[:, sn + f0:sn + f1, :]
                    kc, ks = self._encode_k(k_ev)
                    vc, vs = self._encode_v(v_all[:, sn + f0:sn + f1, :])
                    self.k_code[slot, :, f0:f1, :].copy_(kc)
                    self.k_sc[slot, :, f0:f1, :].copy_(ks)
                    self.v_code[slot, :, f0:f1, :].copy_(vc)
                    self.v_sc[slot, :, f0:f1, :].copy_(vs)
                    self._update_far_anchors(slot, k_ev, f0)

            rec_start = sn + far_n
            pos_idx = torch.arange(rec_start, Tp, device=self.device)
            rslots = (pos_idx - sn) % rn
            self.rec_k[slot][:, rslots, :] = k_all[:, rec_start:Tp, :]
            self.rec_v[slot][:, rslots, :] = v_all[:, rec_start:Tp, :]

    @torch.no_grad()
    def append_prefill_chunk(self, slot: int, k_chunk: torch.Tensor, v_chunk: torch.Tensor) -> None:
        """
        Append a prefill chunk `k_chunk, v_chunk` `[n_kv, Tc, 256]` to `slot` in chronological order,
        enabling arbitrary `262K` chunked prefill in tiny peak VRAM!
        """
        Tc = k_chunk.shape[1]
        if Tc == 0:
            return
        cur_p = self.seq_len[slot]
        new_p = cur_p + Tc
        sn, rn = self.sink_n, self.recent_n

        # 1. Fill remaining sink slots if cur_p < sn
        c_off = 0
        if cur_p < sn:
            take = min(Tc, sn - cur_p)
            self.sink_k[slot, :, cur_p:cur_p + take, :].copy_(k_chunk[:, :take, :])
            self.sink_v[slot, :, cur_p:cur_p + take, :].copy_(v_chunk[:, :take, :])
            cur_p += take
            c_off += take

        rem = Tc - c_off
        if rem > 0:
            # Ordered stream of non-sink tokens currently in ring (if any) + new chunk tokens
            old_rec_n = min(max(0, cur_p - sn), rn)
            old_rec_start = cur_p - old_rec_n
            if old_rec_n > 0:
                old_rslots = (torch.arange(old_rec_start, cur_p, device=self.device) - sn) % rn
                comb_k = torch.cat((self.rec_k[slot][:, old_rslots, :], k_chunk[:, c_off:, :]), dim=1)
                comb_v = torch.cat((self.rec_v[slot][:, old_rslots, :], v_chunk[:, c_off:, :]), dim=1)
            else:
                comb_k = k_chunk[:, c_off:, :]
                comb_v = v_chunk[:, c_off:, :]

            tot_comb = comb_k.shape[1]
            evict_n = max(0, tot_comb - rn)
            if evict_n > 0:
                f_base = old_rec_start - sn
                for f0 in range(0, evict_n, 4096):
                    f1 = min(evict_n, f0 + 4096)
                    k_ev = comb_k[:, f0:f1, :]
                    kc, ks = self._encode_k(k_ev)
                    vc, vs = self._encode_v(comb_v[:, f0:f1, :])
                    self.k_code[slot, :, f_base + f0:f_base + f1, :].copy_(kc)
                    self.k_sc[slot, :, f_base + f0:f_base + f1, :].copy_(ks)
                    self.v_code[slot, :, f_base + f0:f_base + f1, :].copy_(vc)
                    self.v_sc[slot, :, f_base + f0:f_base + f1, :].copy_(vs)
                    self._update_far_anchors(slot, k_ev, f_base + f0)

            keep_k = comb_k[:, evict_n:, :]
            keep_v = comb_v[:, evict_n:, :]
            keep_start = new_p - keep_k.shape[1]
            keep_rslots = (torch.arange(keep_start, new_p, device=self.device) - sn) % rn
            self.rec_k[slot][:, keep_rslots, :] = keep_k
            self.rec_v[slot][:, keep_rslots, :] = keep_v

        self.seq_len[slot] = new_p

    @torch.no_grad()
    def prefill_attend_chunk(
        self,
        slot: int,
        q_chunk: torch.Tensor,   # [1, n_q, Tc, 256] (mat_dtype)
        k_chunk: torch.Tensor,   # [n_kv, Tc, 256] (mat_dtype)
        v_chunk: torch.Tensor,   # [n_kv, Tc, 256] (mat_dtype)
        sm_scale: float,
        tile_far: int = 8192,
        far_cache: dict | None = None,
        exact_tail: bool = False,
    ) -> torch.Tensor:
        """
        Chunked-prefill causal attention for `q_chunk` attending to all ALREADY committed tokens
        in `slot` (far + sink + recent) PLUS causal `k_chunk, v_chunk`.
        Supports P1 NoPE-192 Block-Anchor fast path (`anchor_top_b_prefill > 0`, `far_n > anchor_min_far`,
        unless `exact_tail=True`) which kills O(T^2) attention + far_cache allocation on 32K..262K prefill!
        Returns `[1, Tc, n_q * 256]` (mat_dtype).
        """
        _, n_q, Tc, _ = q_chunk.shape
        gqa = n_q // self.n_kv
        cur_l = self.seq_len[slot]
        if cur_l == 0:
            try:
                o = F.scaled_dot_product_attention(
                    q_chunk, k_chunk.unsqueeze(0), v_chunk.unsqueeze(0),
                    is_causal=(Tc > 1), scale=sm_scale, enable_gqa=(gqa > 1),
                )
            except TypeError:
                k_e = k_chunk.unsqueeze(0).repeat_interleave(gqa, dim=1)
                v_e = v_chunk.unsqueeze(0).repeat_interleave(gqa, dim=1)
                o = F.scaled_dot_product_attention(q_chunk, k_e, v_e, is_causal=(Tc > 1), scale=sm_scale)
            return o.transpose(1, 2).reshape(1, Tc, n_q * 256)

        sn, rn = self.sink_n, self.recent_n
        far_n = max(0, cur_l - sn - rn)
        n_s = min(cur_l, sn)
        n_r = min(max(0, cur_l - sn), rn)

        hot_parts_k, hot_parts_v = [], []
        if n_s > 0:
            hot_parts_k.append(self.sink_k[slot, :, :n_s, :])
            hot_parts_v.append(self.sink_v[slot, :, :n_s, :])
        if n_r > 0:
            hot_parts_k.append(self.rec_k[slot, :, :n_r, :])
            hot_parts_v.append(self.rec_v[slot, :, :n_r, :])

        use_fa2 = (
            self.device.type == "cuda"
            and torch.cuda.get_device_capability(self.device)[0] >= 8
            and q_chunk.dtype in (torch.float16, torch.bfloat16)
        )

        # P1 v2.2 NoPE-192 3-Pole Triad Block-Anchor fast path: decode ONLY Top-B*64 + exact <64 tail tokens!
        if self.k_blk_poles is not None and self.anchor_top_b_prefill > 0 and (not exact_tail) and far_n > self.anchor_min_far:
            n_blks = far_n >> 6
            tail_start = n_blks << 6
            top_blks = self._select_anchor_blocks_prefill(slot, q_chunk, n_blks, self.anchor_top_b_prefill, sm_scale)
            idx_parts = []
            if top_blks.shape[1] > 0:
                blk_toks = (top_blks.unsqueeze(-1) * 64 + torch.arange(64, device=self.device, dtype=torch.long)).reshape(self.n_kv, -1)
                idx_parts.append(blk_toks)
            if tail_start < far_n:
                tail_idx = torch.arange(tail_start, far_n, device=self.device, dtype=torch.long).unsqueeze(0).expand(self.n_kv, far_n - tail_start)
                idx_parts.append(tail_idx)
            past_k_parts, past_v_parts = [], []
            if idx_parts:
                far_idx = idx_parts[0] if len(idx_parts) == 1 else torch.cat(idx_parts, dim=1)
                kf_sel, vf_sel = self._decode_far_indices(slot, far_idx)
                past_k_parts.append(kf_sel)
                past_v_parts.append(vf_sel)
            past_k_parts.extend(hot_parts_k)
            past_v_parts.extend(hot_parts_v)
            k_past = torch.cat(past_k_parts, dim=1)
            v_past = torch.cat(past_v_parts, dim=1)

            if use_fa2:
                q_fa = q_chunk.contiguous()
                kp_e = k_past.unsqueeze(0).repeat_interleave(gqa, dim=1).contiguous()
                vp_e = v_past.unsqueeze(0).repeat_interleave(gqa, dim=1).contiguous()
                op, lsep = torch.ops.aten._scaled_dot_product_flash_attention(q_fa, kp_e, vp_e, 0.0, False, False, scale=sm_scale)[:2]
                kc_e = k_chunk.unsqueeze(0).repeat_interleave(gqa, dim=1).contiguous()
                vc_e = v_chunk.unsqueeze(0).repeat_interleave(gqa, dim=1).contiguous()
                oc, lsec = torch.ops.aten._scaled_dot_product_flash_attention(q_fa, kc_e, vc_e, 0.0, True, False, scale=sm_scale)[:2]
                lsep = lsep[:, :, :Tc].float()
                lsec = lsec[:, :, :Tc].float()
                m = torch.maximum(lsep, lsec)
                w1, w2 = torch.exp(lsep - m), torch.exp(lsec - m)
                o = ((op.float() * w1.unsqueeze(-1) + oc.float() * w2.unsqueeze(-1)) / (w1 + w2).unsqueeze(-1)).to(self.mat_dtype)
                return o.transpose(1, 2).reshape(1, Tc, n_q * 256)

            k_all = torch.cat((k_past, k_chunk), dim=1)
            v_all = torch.cat((v_past, v_chunk), dim=1)
            F_past = k_past.shape[1]
            T_tot = F_past + Tc
            if Tc == 1:
                mk = None
            else:
                qi = torch.arange(Tc, device=self.device)[:, None] + F_past
                ki = torch.arange(T_tot, device=self.device)[None, :]
                mk = (ki <= qi).view(1, 1, Tc, T_tot)
            try:
                o = F.scaled_dot_product_attention(
                    q_chunk, k_all.unsqueeze(0), v_all.unsqueeze(0),
                    attn_mask=mk, scale=sm_scale, enable_gqa=(gqa > 1),
                )
            except TypeError:
                k_e = k_all.unsqueeze(0).repeat_interleave(gqa, dim=1)
                v_e = v_all.unsqueeze(0).repeat_interleave(gqa, dim=1)
                o = F.scaled_dot_product_attention(q_chunk, k_e, v_e, attn_mask=mk, scale=sm_scale)
            return o.transpose(1, 2).reshape(1, Tc, n_q * 256)

        # Incrementally populate optional layer-local decoded far-tier cache (each far token decoded ONCE!)
        use_fc = (far_cache is not None and far_n > 0 and far_n <= far_cache["k"].shape[1])
        if use_fc:
            prev_fl = int(far_cache["len"])
            if far_n > prev_fl:
                for df0 in range(prev_fl, far_n, 4096):
                    df1 = min(far_n, df0 + 4096)
                    dk, dv = self._decode_far_slice(slot, df0, df1)
                    far_cache["k"][:, df0:df1, :].copy_(dk)
                    far_cache["v"][:, df0:df1, :].copy_(dv)
                far_cache["len"] = far_n
        if use_fa2:
            q_fa = q_chunk.contiguous()
            o_acc: torch.Tensor | None = None
            lse_acc: torch.Tensor | None = None

            def _merge_fa2(kb: torch.Tensor, vb: torch.Tensor, causal: bool = False):
                nonlocal o_acc, lse_acc
                if kb.shape[1] == 0:
                    return
                kb_e = kb.unsqueeze(0).repeat_interleave(gqa, dim=1).contiguous()
                vb_e = vb.unsqueeze(0).repeat_interleave(gqa, dim=1).contiguous()
                ob, lseb = torch.ops.aten._scaled_dot_product_flash_attention(
                    q_fa, kb_e, vb_e, 0.0, causal, False, scale=sm_scale
                )[:2]
                lseb = lseb[:, :, :Tc].float()
                if o_acc is None:
                    o_acc, lse_acc = ob.float(), lseb
                else:
                    m = torch.maximum(lse_acc, lseb)
                    w1 = torch.exp(lse_acc - m)
                    w2 = torch.exp(lseb - m)
                    denom = w1 + w2
                    o_acc = (o_acc * w1.unsqueeze(-1) + ob.float() * w2.unsqueeze(-1)) / denom.unsqueeze(-1)
                    lse_acc = m + torch.log(denom)

            fa_tile = max(int(tile_far), 4096)
            for f0 in range(0, far_n, fa_tile):
                f1 = min(far_n, f0 + fa_tile)
                if use_fc:
                    kf = far_cache["k"][:, f0:f1, :]
                    vf = far_cache["v"][:, f0:f1, :]
                else:
                    kf, vf = self._decode_far_slice(slot, f0, f1)
                _merge_fa2(kf, vf, causal=False)

            if hot_parts_k:
                _merge_fa2(torch.cat(hot_parts_k, dim=1), torch.cat(hot_parts_v, dim=1), causal=False)

            _merge_fa2(k_chunk, v_chunk, causal=True)
            assert o_acc is not None
            return o_acc.to(self.mat_dtype).transpose(1, 2).reshape(1, Tc, n_q * 256)

        # Fallback: Online LSE merge across tiles in FP32 (CPU / pre-Ampere GPUs)
        q_f = q_chunk.float().view(self.n_kv, gqa, Tc, 256)  # [n_kv, gqa, Tc, 256]
        m_cur = torch.full((self.n_kv, gqa, Tc), float("-inf"), dtype=torch.float32, device=self.device)
        l_cur = torch.zeros((self.n_kv, gqa, Tc), dtype=torch.float32, device=self.device)
        acc = torch.zeros((self.n_kv, gqa, Tc, 256), dtype=torch.float32, device=self.device)

        def _merge_kv_block(kb: torch.Tensor, vb: torch.Tensor, causal: bool = False):
            nonlocal m_cur, l_cur, acc
            # kb, vb: [n_kv, Tb, 256]
            Tb = kb.shape[1]
            if Tb == 0:
                return
            # Sub-tile over queries (512) to keep score matrix [4, 6, 512, 4096] <= 200 MB
            kf = kb.float()
            vf = vb.float()
            for q0 in range(0, Tc, 512):
                q1 = min(Tc, q0 + 512)
                sc = torch.einsum("ngqd,nkd->ngqk", q_f[:, :, q0:q1, :], kf) * sm_scale
                if causal:
                    qi = torch.arange(q0, q1, device=self.device)[:, None]
                    ki = torch.arange(Tb, device=self.device)[None, :]
                    sc = sc.masked_fill(ki > qi, float("-inf"))
                mb = sc.max(dim=-1).values
                m_new = torch.maximum(m_cur[:, :, q0:q1], mb)
                alpha = torch.where(m_cur[:, :, q0:q1] > -1e30, torch.exp(m_cur[:, :, q0:q1] - m_new), torch.zeros_like(m_new))
                p = torch.exp(sc - m_new.unsqueeze(-1))
                l_cur[:, :, q0:q1] = l_cur[:, :, q0:q1] * alpha + p.sum(dim=-1)
                acc[:, :, q0:q1, :] = acc[:, :, q0:q1, :] * alpha.unsqueeze(-1) + torch.einsum("ngqk,nkd->ngqd", p, vf)
                m_cur[:, :, q0:q1] = m_new

        for f0 in range(0, far_n, tile_far):
            f1 = min(far_n, f0 + tile_far)
            if use_fc:
                kf = far_cache["k"][:, f0:f1, :]
                vf = far_cache["v"][:, f0:f1, :]
            else:
                kf, vf = self._decode_far_slice(slot, f0, f1)
            _merge_kv_block(kf, vf, causal=False)

        if hot_parts_k:
            _merge_kv_block(torch.cat(hot_parts_k, dim=1), torch.cat(hot_parts_v, dim=1), causal=False)

        _merge_kv_block(k_chunk, v_chunk, causal=True)
        out = (acc / l_cur.clamp_min(1e-30).unsqueeze(-1)).reshape(1, n_q, Tc, 256)
        return out.to(self.mat_dtype).transpose(1, 2).reshape(1, Tc, n_q * 256)

    @torch.no_grad()
    def commit_tokens(self, slot: int, k_new: torch.Tensor, v_new: torch.Tensor) -> None:
        """Single-slot commit of `1` or `2` accepted tokens `[n_kv, n_tok, 256]`."""
        self.commit_tokens_batch([slot], k_new.transpose(0, 1).unsqueeze(0), v_new.transpose(0, 1).unsqueeze(0), [k_new.shape[1]])

    @torch.no_grad()
    def commit_tokens_batch(
        self,
        slots: Sequence[int],
        k_new: torch.Tensor,        # [Ba, Q_MAX, n_kv, 256] (mat_dtype)
        v_new: torch.Tensor,        # [Ba, Q_MAX, n_kv, 256] (mat_dtype)
        n_accepts: Sequence[int],   # [Ba], each in {0, 1, 2, ...}
    ) -> None:
        """
        Single-Pass Batched Zero-Rollback commit of accepted tokens across all `Ba` active slots!
        Because `max(n_accepts) <= 8 << recent_n=256`, all evicted ring indices and new write indices
        within one commit step are strictly disjoint -> ONE eviction gather/encode/scatter and ONE ring write!
        """
        commit_kv_layers_batch([self], slots, [k_new], [v_new], n_accepts)

    @torch.no_grad()
    def make_step_meta(self, slots: Sequence[int], Q_LEN: int) -> dict:
        """Precompute slot/mask tensors ONCE per decode step to share across all 16 FullAttn layers."""
        Ba = len(slots)
        sn, rn = self.sink_n, self.recent_n
        cur_lens = [self.seq_len[s] for s in slots]
        far_lens_py = [max(0, c - sn - rn) for c in cur_lens]
        max_far_py = max(far_lens_py) if far_lens_py else 0
        # Single packed H2D transfer for [slots, far_lens, cur_lens]
        packed = torch.tensor([list(slots), far_lens_py, cur_lens], dtype=torch.long, device=self.device)
        slots_l = packed[0]
        slots_i32 = slots_l.to(torch.int32)
        far_lens_t = packed[1].to(torch.int32)
        cur_t = packed[2].view(Ba, 1, 1, 1, 1)
        m_sink = (self._hot_pos_s < cur_t.clamp_max(sn)).expand(Ba, Q_LEN, 1, 1, sn)
        n_rec = (cur_t - sn).clamp(0, rn)
        m_rec = (self._hot_pos_r < n_rec).expand(Ba, Q_LEN, 1, 1, rn)
        qi = torch.arange(Q_LEN, device=self.device)
        m_stage = (qi[None, :] <= qi[:, None]).view(1, Q_LEN, 1, 1, Q_LEN).expand(Ba, Q_LEN, 1, 1, Q_LEN)
        h_mask = torch.cat((m_sink, m_rec, m_stage), dim=-1)
        return {
            "slots_l": slots_l, "slots_i32": slots_i32,
            "far_lens_t": far_lens_t, "max_far_py": max_far_py,
            "h_mask": h_mask,
        }

    @torch.no_grad()
    def _far_attn(
        self,
        q_rot: torch.Tensor,      # [Ba, Q_LEN, N_KV, GQA, 256] fp32
        slots_t: torch.Tensor,    # [Ba] int32
        far_lens_t: torch.Tensor, # [Ba] int32
        sm_scale: float,
        max_far_py: int | None = None,
        q_raw: torch.Tensor | None = None,
        slots_l: torch.Tensor | None = None,
        force_exact: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        Ba, Q_LEN, N_KV, GQA, _ = q_rot.shape
        if max_far_py is not None:
            max_far = int(max_far_py)
        else:
            max_far = int(far_lens_t.max().item()) if Ba > 0 else 0
        if max_far <= 0:
            return (
                torch.full((Ba, Q_LEN, N_KV, GQA), float("-inf"), dtype=torch.float32, device=self.device),
                torch.zeros((Ba, Q_LEN, N_KV, GQA), dtype=torch.float32, device=self.device),
                torch.zeros((Ba, Q_LEN, N_KV, GQA, 256), dtype=torch.float32, device=self.device),
            )

        use_sparse = (
            (not force_exact)
            and q_raw is not None
            and self.k_blk_poles is not None
            and self.anchor_top_b_decode > 0
            and max_far > self.anchor_min_far
        )
        top_blks = n_sel_t = tail_start_t = None
        if use_sparse:
            sl_l = slots_l if slots_l is not None else slots_t.long()
            top_blks, n_sel_t, tail_start_t = self._select_anchor_blocks_batch(
                q_raw, sl_l, far_lens_t, max_far, self.anchor_top_b_decode, sm_scale,
            )

        M_Q = Q_LEN * GQA
        if _HAS_TRITON and self.device.type == "cuda" and M_Q <= 32:
            # Layout [Ba, N_KV, M_Q, 256] so each threadblock shares K/V across ALL GQA*Q_LEN queries (supports Q_LEN=1..5)!
            BM_Q = 16 if M_Q <= 16 else 32
            q_gqa = q_rot.permute(0, 2, 1, 3, 4).reshape(Ba, N_KV, M_Q, 256).to(self.mat_dtype).contiguous()
            eff_len = (int(top_blks.shape[2]) * 64 + 63) if use_sparse else max_far
            SPLIT_K = 32 if eff_len >= 32768 else (16 if eff_len >= 4096 else (8 if eff_len >= 512 else 1))
            n_bk = Ba * N_KV
            pm = torch.empty((n_bk, SPLIT_K, M_Q), dtype=torch.float32, device=self.device)
            pl = torch.empty((n_bk, SPLIT_K, M_Q), dtype=torch.float32, device=self.device)
            pae = torch.empty((n_bk, SPLIT_K, M_Q, 128), dtype=torch.float32, device=self.device)
            pao = torch.empty((n_bk, SPLIT_K, M_Q, 128), dtype=torch.float32, device=self.device)
            grid = (n_bk, SPLIT_K)
            if use_sparse:
                assert top_blks is not None and n_sel_t is not None and tail_start_t is not None
                tb_stride = int(top_blks.shape[2])
                if self.is_k4:
                    qe = q_gqa[..., 0::2].contiguous()
                    qo = q_gqa[..., 1::2].contiguous()
                    _tkv_s63_far_attn_gqa_sparse_kernel[grid](
                        qe, qo, self.k_code, self.k_sc, self.v_code, self.v_sc, self.lut16,
                        slots_t, far_lens_t, top_blks, n_sel_t, tail_start_t, tb_stride,
                        pm, pl, pae, pao, sm_scale,
                        FAR_CAP=self.far_cap, N_KV=N_KV, M_Q=M_Q, SPLIT_K=SPLIT_K, BLOCK_M=BM_Q, BLOCK_T=32,
                        num_warps=4, num_stages=2,
                    )
                else:
                    _tkv_k8v4_far_attn_gqa_sparse_kernel[grid](
                        q_gqa, self.k_code, self.k_sc, self.v_code, self.v_sc, self.lut16,
                        slots_t, far_lens_t, top_blks, n_sel_t, tail_start_t, tb_stride,
                        pm, pl, pae, pao, sm_scale,
                        FAR_CAP=self.far_cap, N_KV=N_KV, M_Q=M_Q, SPLIT_K=SPLIT_K, BLOCK_M=BM_Q, BLOCK_T=32,
                        num_warps=4, num_stages=2,
                    )
            else:
                if self.is_k4:
                    qe = q_gqa[..., 0::2].contiguous()
                    qo = q_gqa[..., 1::2].contiguous()
                    _tkv_s63_far_attn_gqa_kernel[grid](
                        qe, qo, self.k_code, self.k_sc, self.v_code, self.v_sc, self.lut16,
                        slots_t, far_lens_t, pm, pl, pae, pao, sm_scale,
                        FAR_CAP=self.far_cap, N_KV=N_KV, M_Q=M_Q, SPLIT_K=SPLIT_K, BLOCK_M=BM_Q, BLOCK_T=32,
                        num_warps=4, num_stages=2,
                    )
                else:
                    _tkv_k8v4_far_attn_gqa_kernel[grid](
                        q_gqa, self.k_code, self.k_sc, self.v_code, self.v_sc, self.lut16,
                        slots_t, far_lens_t, pm, pl, pae, pao, sm_scale,
                        FAR_CAP=self.far_cap, N_KV=N_KV, M_Q=M_Q, SPLIT_K=SPLIT_K, BLOCK_M=BM_Q, BLOCK_T=32,
                        num_warps=4, num_stages=2,
                    )
            # Exact FP32 Split-K merge: [n_bk, SPLIT_K, M_Q] -> [Ba, N_KV, Q_LEN, GQA] -> [Ba, Q_LEN, N_KV, GQA]
            m_max = pm.max(dim=1, keepdim=True).values
            valid = m_max > -1e30
            w = torch.where(pm > -1e30, torch.exp(pm - torch.where(valid, m_max, torch.zeros_like(m_max))), torch.zeros_like(pm))
            l_tot = (pl * w).sum(dim=1)
            ae = (pae * w.unsqueeze(-1)).sum(dim=1)
            ao = (pao * w.unsqueeze(-1)).sum(dim=1)
            acc_rot = torch.stack((ae, ao), dim=-1).reshape(Ba, N_KV, Q_LEN, GQA, 256).permute(0, 2, 1, 3, 4)
            acc = fwht64_f32(acc_rot, self.rv_mat)
            far_m = m_max.squeeze(1).view(Ba, N_KV, Q_LEN, GQA).permute(0, 2, 1, 3)
            far_l = l_tot.view(Ba, N_KV, Q_LEN, GQA).permute(0, 2, 1, 3)
            return far_m, far_l, acc

        # Exact PyTorch reference fallback (CPU/MPS unit tests & validation: mirrors sparse & dense identically!)
        far_m = torch.full((Ba, Q_LEN, N_KV, GQA), float("-inf"), dtype=torch.float32, device=self.device)
        far_l = torch.zeros((Ba, Q_LEN, N_KV, GQA), dtype=torch.float32, device=self.device)
        far_acc = torch.zeros((Ba, Q_LEN, N_KV, GQA, 256), dtype=torch.float32, device=self.device)
        h_ar = torch.arange(N_KV, device=self.device)[:, None]
        for bi in range(Ba):
            fl = int(far_lens_t[bi].item())
            if fl <= 0:
                continue
            sl = int(slots_t[bi].item())
            if use_sparse:
                assert top_blks is not None and n_sel_t is not None and tail_start_t is not None
                ns = int(n_sel_t[bi].item())
                ts = int(tail_start_t[bi].item())
                parts = []
                if ns > 0:
                    bt = (top_blks[bi, :, :ns].long().unsqueeze(-1) * 64 + torch.arange(64, device=self.device, dtype=torch.long)).reshape(N_KV, -1)
                    parts.append(bt)
                if ts < fl:
                    parts.append(torch.arange(ts, fl, device=self.device, dtype=torch.long).unsqueeze(0).expand(N_KV, fl - ts))
                if not parts:
                    continue
                fidx = parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)
                fl_eff = int(fidx.shape[1])
                if self.is_k4:
                    ku = self.k_code[sl][h_ar, fidx]
                    ks = self.k_sc[sl][h_ar, fidx].float()
                    k_rot = (torch.stack((self.lut16[(ku & 15).long()], self.lut16[(ku >> 4).long()]), dim=-1)
                             .reshape(N_KV, fl_eff, 4, 64) * ks.unsqueeze(-1)).reshape(N_KV, fl_eff, 256)
                else:
                    ki = self.k_code[sl][h_ar, fidx].float()
                    ks = self.k_sc[sl][h_ar, fidx].float() * (1.0 / 127.0)
                    k_rot = (ki.reshape(N_KV, fl_eff, 4, 64) * ks.unsqueeze(-1)).reshape(N_KV, fl_eff, 256)
                vu = self.v_code[sl][h_ar, fidx]
                vs = self.v_sc[sl][h_ar, fidx].float()
                v_rot = (torch.stack((self.lut16[(vu & 15).long()], self.lut16[(vu >> 4).long()]), dim=-1)
                         .reshape(N_KV, fl_eff, 4, 64) * vs.unsqueeze(-1)).reshape(N_KV, fl_eff, 256)
            else:
                # Tiled 4096-token online-LSE fallback (prevents OOM on CPU/non-Triton at 32K-128K!)
                tile_fb = 4096
                m_cur_b = torch.full((Q_LEN, N_KV, GQA), float("-inf"), dtype=torch.float32, device=self.device)
                l_cur_b = torch.zeros((Q_LEN, N_KV, GQA), dtype=torch.float32, device=self.device)
                ac_rot_b = torch.zeros((Q_LEN, N_KV, GQA, 256), dtype=torch.float32, device=self.device)
                for f0 in range(0, fl, tile_fb):
                    f1 = min(fl, f0 + tile_fb)
                    ft = f1 - f0
                    if self.is_k4:
                        ku = self.k_code[sl, :, f0:f1, :]
                        ks = self.k_sc[sl, :, f0:f1, :].float()
                        k_rot = (torch.stack((self.lut16[(ku & 15).long()], self.lut16[(ku >> 4).long()]), dim=-1)
                                 .reshape(N_KV, ft, 4, 64) * ks.unsqueeze(-1)).reshape(N_KV, ft, 256)
                    else:
                        ki = self.k_code[sl, :, f0:f1, :].float()
                        ks = self.k_sc[sl, :, f0:f1, :].float() * (1.0 / 127.0)
                        k_rot = (ki.reshape(N_KV, ft, 4, 64) * ks.unsqueeze(-1)).reshape(N_KV, ft, 256)
                    vu = self.v_code[sl, :, f0:f1, :]
                    vs = self.v_sc[sl, :, f0:f1, :].float()
                    v_rot = (torch.stack((self.lut16[(vu & 15).long()], self.lut16[(vu >> 4).long()]), dim=-1)
                             .reshape(N_KV, ft, 4, 64) * vs.unsqueeze(-1)).reshape(N_KV, ft, 256)
                    sc_t = torch.einsum("qngd,ntd->qngt", q_rot[bi], k_rot) * sm_scale
                    mb_t = sc_t.max(dim=-1).values
                    m_new = torch.maximum(m_cur_b, mb_t)
                    alpha = torch.where(m_cur_b > -1e30, torch.exp(m_cur_b - m_new), torch.zeros_like(m_new))
                    pr_t = torch.exp(sc_t - m_new.unsqueeze(-1))
                    l_cur_b = l_cur_b * alpha + pr_t.sum(dim=-1)
                    ac_rot_b = ac_rot_b * alpha.unsqueeze(-1) + torch.einsum("qngt,ntd->qngd", pr_t, v_rot)
                    m_cur_b = m_new
                far_m[bi] = m_cur_b
                far_l[bi] = l_cur_b
                far_acc[bi] = fwht64_f32(ac_rot_b, self.rv_mat)
                continue

            sc = torch.einsum("qngd,ntd->qngt", q_rot[bi], k_rot) * sm_scale
            mb = sc.max(dim=-1).values
            pr = torch.exp(sc - mb.unsqueeze(-1))
            lb = pr.sum(dim=-1)
            ac_rot = torch.einsum("qngt,ntd->qngd", pr, v_rot)
            far_m[bi] = mb
            far_l[bi] = lb
            far_acc[bi] = fwht64_f32(ac_rot, self.rv_mat)
        return far_m, far_l, far_acc

    @torch.no_grad()
    def attend_with_staged(
        self,
        q: torch.Tensor,         # [Ba, Q_LEN, N_KV, GQA, 256] (mat_dtype), Q_LEN in {1, 2, ...}
        k_stage: torch.Tensor,   # [Ba, Q_LEN, N_KV, 256] (mat_dtype) - NOT yet committed!
        v_stage: torch.Tensor,   # [Ba, Q_LEN, N_KV, 256] (mat_dtype) - NOT yet committed!
        slots: Sequence[int],
        sm_scale: float,
        step_meta: dict | None = None,
        force_exact: bool = False,
    ) -> torch.Tensor:
        """
        Zero-Rollback-Safe Vectorized Attention for Q_LEN in {1..5}:
          Attends over ALL committed tokens (far + sink + recent) PLUS causal staged tokens
          `k_stage[:, :q_i+1]`, returning `[Ba, Q_LEN, N_KV * GQA * 256]` (mat_dtype).
        Does NOT mutate committed ring or far tier! Call `commit_tokens_batch(...)` after accept/reject.
        """
        Ba, Q_LEN, N_KV, GQA, _ = q.shape
        meta = step_meta if step_meta is not None else self.make_step_meta(slots, Q_LEN)
        slots_l = meta["slots_l"]
        slots_i32 = meta["slots_i32"]
        far_lens_t = meta["far_lens_t"]
        max_far_py = meta["max_far_py"]
        h_mask = meta["h_mask"]

        # 1. Far-tier attention in rotated domain (GQA+MTP-Fused Triton Split-K, dense OR P1 NoPE-192 Block-Anchor!)
        if max_far_py > 0:
            q_rot = fwht64_f32(q, self.rk_mat)
            far_m, far_l, far_acc = self._far_attn(
                q_rot, slots_i32, far_lens_t, sm_scale,
                max_far_py=max_far_py, q_raw=q, slots_l=slots_l, force_exact=force_exact,
            )
        else:
            far_m = torch.full((Ba, Q_LEN, N_KV, GQA), float("-inf"), dtype=torch.float32, device=self.device)
            far_l = torch.zeros((Ba, Q_LEN, N_KV, GQA), dtype=torch.float32, device=self.device)
            far_acc = torch.zeros((Ba, Q_LEN, N_KV, GQA, 256), dtype=torch.float32, device=self.device)

        # 2. Fully vectorized hot-tier gather (ZERO Python per-slot copy loops!)
        sink_k_b = self.sink_k.index_select(0, slots_l)   # [Ba, N_KV, sn, 256]
        sink_v_b = self.sink_v.index_select(0, slots_l)
        rec_k_b = self.rec_k.index_select(0, slots_l)     # [Ba, N_KV, rn, 256]
        rec_v_b = self.rec_v.index_select(0, slots_l)
        st_k_b = k_stage.transpose(1, 2)                  # [Ba, N_KV, Q_LEN, 256]
        st_v_b = v_stage.transpose(1, 2)

        hk = torch.cat((sink_k_b, rec_k_b, st_k_b), dim=2)  # [Ba, N_KV, T_hot, 256]
        hv = torch.cat((sink_v_b, rec_v_b, st_v_b), dim=2)
        T_hot = hk.shape[2]

        # Fast batched Tensor-Core bmm for hot tier (<= 276 tokens) + exact FP32 online softmax!
        q_bmm = q.permute(0, 2, 1, 3, 4).reshape(Ba * N_KV, Q_LEN * GQA, 256)
        hk_bmm = hk.reshape(Ba * N_KV, T_hot, 256)
        hv_bmm = hv.reshape(Ba * N_KV, T_hot, 256)
        sc_hot = torch.bmm(q_bmm, hk_bmm.transpose(1, 2)).float().view(Ba, N_KV, Q_LEN, GQA, T_hot).permute(0, 2, 1, 3, 4) * sm_scale
        sc_hot = sc_hot.masked_fill(~h_mask, float("-inf"))
        hot_m = sc_hot.max(dim=-1).values
        p_hot = torch.exp(sc_hot - hot_m.unsqueeze(-1))
        hot_l = p_hot.sum(dim=-1)
        p_bmm = p_hot.permute(0, 2, 1, 3, 4).reshape(Ba * N_KV, Q_LEN * GQA, T_hot).to(hv.dtype)
        hot_acc = torch.bmm(p_bmm, hv_bmm).float().view(Ba, N_KV, Q_LEN, GQA, 256).permute(0, 2, 1, 3, 4)

        # 3. Exact FP32 Online-Softmax LSE Merge (far + hot)
        m_fin = torch.maximum(far_m, hot_m)
        w_far = torch.where(far_m > -1e30, torch.exp(far_m - m_fin), torch.zeros_like(far_m))
        w_hot = torch.exp(hot_m - m_fin)
        denom = (far_l * w_far + hot_l * w_hot).clamp_min(1e-30)
        out = (far_acc * w_far.unsqueeze(-1) + hot_acc * w_hot.unsqueeze(-1)) / denom.unsqueeze(-1)
        return out.to(self.mat_dtype).reshape(Ba, Q_LEN, N_KV * GQA * 256)

    @torch.no_grad()
    def attend_readonly_with_spec(
        self,
        q: torch.Tensor,         # [Ba, 1, N_KV, GQA, 256] (mat_dtype)
        k_spec: torch.Tensor,    # [Ba, S_d, N_KV, 256] (mat_dtype) - speculative MTP draft KV
        v_spec: torch.Tensor,    # [Ba, S_d, N_KV, 256] (mat_dtype)
        slots: Sequence[int],
        sm_scale: float,
        force_exact: bool = False,
    ) -> torch.Tensor:
        """
        Zero-Clone Read-Only Attention for Multi-Step MTP Speculative Drafting (`S_d >= 1`):
          1 query token attends over ALL committed tokens (far + sink + recent) PLUS all `S_d`
          speculative KV tokens in `k_spec/v_spec` with ZERO writes/copies to the main KV cache!
          Returns `[Ba, 1, N_KV * GQA * 256]` (mat_dtype).
        """
        Ba, Q_LEN, N_KV, GQA, _ = q.shape
        assert Q_LEN == 1
        S_d = k_spec.shape[1]
        sn, rn = self.sink_n, self.recent_n

        slots_l = torch.tensor(slots, dtype=torch.long, device=self.device)
        slots_i32 = slots_l.to(torch.int32)
        cur_lens = [self.seq_len[s] for s in slots]
        far_lens_py = [max(0, c - sn - rn) for c in cur_lens]
        max_far_py = max(far_lens_py) if far_lens_py else 0
        far_lens_t = torch.tensor(far_lens_py, dtype=torch.int32, device=self.device)

        if max_far_py > 0:
            q_rot = fwht64_f32(q, self.rk_mat)
            far_m, far_l, far_acc = self._far_attn(
                q_rot, slots_i32, far_lens_t, sm_scale,
                max_far_py=max_far_py, q_raw=q, slots_l=slots_l, force_exact=force_exact,
            )
        else:
            far_m = torch.full((Ba, 1, N_KV, GQA), float("-inf"), dtype=torch.float32, device=self.device)
            far_l = torch.zeros((Ba, 1, N_KV, GQA), dtype=torch.float32, device=self.device)
            far_acc = torch.zeros((Ba, 1, N_KV, GQA, 256), dtype=torch.float32, device=self.device)

        sink_k_b = self.sink_k.index_select(0, slots_l)
        sink_v_b = self.sink_v.index_select(0, slots_l)
        rec_k_b = self.rec_k.index_select(0, slots_l)
        rec_v_b = self.rec_v.index_select(0, slots_l)
        sp_k_b = k_spec.transpose(1, 2)  # [Ba, N_KV, S_d, 256]
        sp_v_b = v_spec.transpose(1, 2)

        hk = torch.cat((sink_k_b, rec_k_b, sp_k_b), dim=2)
        hv = torch.cat((sink_v_b, rec_v_b, sp_v_b), dim=2)
        T_hot = hk.shape[2]

        cur_t = torch.tensor(cur_lens, dtype=torch.long, device=self.device).view(Ba, 1, 1, 1, 1)
        m_sink = (self._hot_pos_s < cur_t.clamp_max(sn)).expand(Ba, 1, 1, 1, sn)
        n_rec = (cur_t - sn).clamp(0, rn)
        m_rec = (self._hot_pos_r < n_rec).expand(Ba, 1, 1, 1, rn)
        m_spec = torch.ones((Ba, 1, 1, 1, S_d), dtype=torch.bool, device=self.device)
        h_mask = torch.cat((m_sink, m_rec, m_spec), dim=-1)

        q_bmm = q.permute(0, 2, 1, 3, 4).reshape(Ba * N_KV, GQA, 256)
        hk_bmm = hk.reshape(Ba * N_KV, T_hot, 256)
        hv_bmm = hv.reshape(Ba * N_KV, T_hot, 256)
        sc_hot = torch.bmm(q_bmm, hk_bmm.transpose(1, 2)).float().view(Ba, N_KV, 1, GQA, T_hot).permute(0, 2, 1, 3, 4) * sm_scale
        sc_hot = sc_hot.masked_fill(~h_mask, float("-inf"))
        hot_m = sc_hot.max(dim=-1).values
        p_hot = torch.exp(sc_hot - hot_m.unsqueeze(-1))
        hot_l = p_hot.sum(dim=-1)
        p_bmm = p_hot.permute(0, 2, 1, 3, 4).reshape(Ba * N_KV, GQA, T_hot).to(hv.dtype)
        hot_acc = torch.bmm(p_bmm, hv_bmm).float().view(Ba, N_KV, 1, GQA, 256).permute(0, 2, 1, 3, 4)

        m_fin = torch.maximum(far_m, hot_m)
        w_far = torch.where(far_m > -1e30, torch.exp(far_m - m_fin), torch.zeros_like(far_m))
        w_hot = torch.exp(hot_m - m_fin)
        denom = (far_l * w_far + hot_l * w_hot).clamp_min(1e-30)
        out = (far_acc * w_far.unsqueeze(-1) + hot_acc * w_hot.unsqueeze(-1)) / denom.unsqueeze(-1)
        return out.to(self.mat_dtype).reshape(Ba, 1, N_KV * GQA * 256)


@torch.no_grad()
def commit_kv_layers_batch(
    kv_layers: Sequence[SphericalTieredKVLayer],
    slots: Sequence[int],
    k_list: Sequence[torch.Tensor],   # list of [Ba, Q_MAX, n_kv, 256]
    v_list: Sequence[torch.Tensor],   # list of [Ba, Q_MAX, n_kv, 256]
    n_accepts: Sequence[int],         # [Ba], each in {0..8}
) -> None:
    """
    Ultra-fast Cross-Layer Single-Pass Zero-Rollback Commit (cuts 16-layer commit from 102ms -> ~5ms!):
      - Computes all eviction & write index tensors ONCE across all layers (1 H2D copy instead of 288!).
      - Stacks evicted hot-ring vectors across all `L` layers and runs ONE vectorized `_encode_k` + `_encode_v`!
      - Scatters compressed far codes and writes all accepted hot tokens with zero inner Python token loops.
    """
    if not kv_layers or not slots or not n_accepts:
        return
    ref = kv_layers[0]
    sn, rn = ref.sink_n, ref.recent_n
    dev = ref.device

    ev_sl, ev_rs, ev_fi = [], [], []
    sk_bi, sk_ti, sk_sl, sk_po = [], [], [], []
    rc_bi, rc_ti, rc_sl, rc_rs = [], [], [], []
    new_lens: list[tuple[int, int]] = []

    for bi, sl in enumerate(slots):
        na = int(n_accepts[bi])
        if na <= 0:
            continue
        p0 = ref.seq_len[sl]
        assert na <= rn, f"commit n_accept={na} exceeds recent_n={rn}"
        for ti in range(na):
            p = p0 + ti
            if p >= sn + rn:
                ev_sl.append(sl)
                ev_rs.append((p - sn) % rn)
                ev_fi.append(p - sn - rn)
            if p < sn:
                sk_bi.append(bi); sk_ti.append(ti); sk_sl.append(sl); sk_po.append(p)
            else:
                rc_bi.append(bi); rc_ti.append(ti); rc_sl.append(sl); rc_rs.append((p - sn) % rn)
        new_lens.append((sl, p0 + na))

    # 1. Cross-layer batched eviction encode (ONE _encode_k + ONE _encode_v across ALL layers!)
    if ev_sl:
        ev_pack = torch.tensor([ev_sl, ev_rs, ev_fi], dtype=torch.long, device=dev)
        es_t, er_t, ef_t = ev_pack[0], ev_pack[1], ev_pack[2]
        if len(kv_layers) == 1:
            ek = ref.rec_k[es_t, :, er_t, :]
            ev = ref.rec_v[es_t, :, er_t, :]
            kc, ks = ref._encode_k(ek)
            vc, vs = ref._encode_v(ev)
            ref.k_code[es_t, :, ef_t, :] = kc
            ref.k_sc[es_t, :, ef_t, :] = ks
            ref.v_code[es_t, :, ef_t, :] = vc
            ref.v_sc[es_t, :, ef_t, :] = vs
            ek_per_layer = [ek]
        else:
            ek_all = torch.stack([kvl.rec_k[es_t, :, er_t, :] for kvl in kv_layers], dim=0)
            ev_all = torch.stack([kvl.rec_v[es_t, :, er_t, :] for kvl in kv_layers], dim=0)
            kc_all, ks_all = ref._encode_k(ek_all)
            vc_all, vs_all = ref._encode_v(ev_all)
            for li, kvl in enumerate(kv_layers):
                kvl.k_code[es_t, :, ef_t, :] = kc_all[li]
                kvl.k_sc[es_t, :, ef_t, :] = ks_all[li]
                kvl.v_code[es_t, :, ef_t, :] = vc_all[li]
                kvl.v_sc[es_t, :, ef_t, :] = vs_all[li]
            ek_per_layer = ek_all

        # Update P1 v2.2 NoPE-192 3-Pole Triad Block-Anchors in exact chronological order (ZERO GPU->CPU sync!)
        if any(kvl.k_blk_poles is not None for kvl in kv_layers):
            max_na = max((int(a) for a in n_accepts), default=0)
            if max_na < 64:
                crossed_slots: set[int] = set()
                pre_e, pre_sl, pre_pos = [], [], []
                done_sl, done_blk = [], []
                post_e, post_sl, post_pos = [], [], []
                for e_idx, (sl_i, fi_i) in enumerate(zip(ev_sl, ev_fi)):
                    if sl_i in crossed_slots:
                        post_e.append(e_idx); post_sl.append(sl_i); post_pos.append(fi_i & 63)
                    else:
                        pre_e.append(e_idx); pre_sl.append(sl_i); pre_pos.append(fi_i & 63)
                        if ((fi_i + 1) & 63) == 0:
                            done_sl.append(sl_i); done_blk.append(fi_i >> 6)
                            crossed_slots.add(sl_i)
                pre_e_t = torch.tensor(pre_e, dtype=torch.long, device=dev) if pre_e else None
                pre_sl_t = torch.tensor(pre_sl, dtype=torch.long, device=dev) if pre_sl else None
                pre_pos_t = torch.tensor(pre_pos, dtype=torch.long, device=dev) if pre_pos else None
                done_sl_t = torch.tensor(done_sl, dtype=torch.long, device=dev) if done_sl else None
                done_blk_t = torch.tensor(done_blk, dtype=torch.long, device=dev) if done_blk else None
                post_e_t = torch.tensor(post_e, dtype=torch.long, device=dev) if post_e else None
                post_sl_t = torch.tensor(post_sl, dtype=torch.long, device=dev) if post_sl else None
                post_pos_t = torch.tensor(post_pos, dtype=torch.long, device=dev) if post_pos else None
                for li, kvl in enumerate(kv_layers):
                    if kvl.k_blk_poles is None or kvl.k_tail_buf is None:
                        continue
                    ek_l = ek_per_layer[li]  # [E, n_kv, 256]
                    if pre_e_t is not None and pre_sl_t is not None and pre_pos_t is not None:
                        kvl.k_tail_buf[pre_sl_t, :, pre_pos_t, :] = ek_l[pre_e_t, :, kvl.nope_start:].to(kvl.mat_dtype)
                    if done_sl_t is not None and done_blk_t is not None:
                        poles_done = _compute_triad_poles_torch(kvl.k_tail_buf[done_sl_t], kvl.mat_dtype)
                        kvl.k_blk_poles[done_sl_t, :, done_blk_t, :, :] = poles_done
                    if post_e_t is not None and post_sl_t is not None and post_pos_t is not None:
                        kvl.k_tail_buf[post_sl_t, :, post_pos_t, :] = ek_l[post_e_t, :, kvl.nope_start:].to(kvl.mat_dtype)
            else:
                # Fallback when n_accepts >= 64 (can cross multiple 64-tok block boundaries per slot)
                by_slot: dict[int, tuple[list[int], int]] = {}
                for e_idx, (sl_i, fi_i) in enumerate(zip(ev_sl, ev_fi)):
                    if sl_i not in by_slot:
                        by_slot[sl_i] = ([e_idx], fi_i)
                    else:
                        by_slot[sl_i][0].append(e_idx)
                for li, kvl in enumerate(kv_layers):
                    if kvl.k_blk_poles is None:
                        continue
                    ek_l = ek_per_layer[li]
                    for sl_i, (e_ids, f0_i) in by_slot.items():
                        e_t = torch.tensor(e_ids, dtype=torch.long, device=dev)
                        kvl._update_far_anchors(sl_i, ek_l[e_t].transpose(0, 1), f0_i)

    # 2. Write new accepted tokens into exact hot sink & ring (1 H2D tensor each!)
    if sk_bi:
        sk_pack = torch.tensor([sk_bi, sk_ti, sk_sl, sk_po], dtype=torch.long, device=dev)
        bi_t, ti_t, sl_t, po_t = sk_pack[0], sk_pack[1], sk_pack[2], sk_pack[3]
        for li, kvl in enumerate(kv_layers):
            kvl.sink_k[sl_t, :, po_t, :] = k_list[li][bi_t, ti_t, :, :]
            kvl.sink_v[sl_t, :, po_t, :] = v_list[li][bi_t, ti_t, :, :]

    if rc_bi:
        rc_pack = torch.tensor([rc_bi, rc_ti, rc_sl, rc_rs], dtype=torch.long, device=dev)
        bi_t, ti_t, sl_t, rs_t = rc_pack[0], rc_pack[1], rc_pack[2], rc_pack[3]
        for li, kvl in enumerate(kv_layers):
            kvl.rec_k[sl_t, :, rs_t, :] = k_list[li][bi_t, ti_t, :, :]
            kvl.rec_v[sl_t, :, rs_t, :] = v_list[li][bi_t, ti_t, :, :]

    for kvl in kv_layers:
        for sl, nl in new_lens:
            kvl.seq_len[sl] = nl


def _dense_ref_attn(q, k_full, v_full, sm_scale):
    """Exact FP32 dense causal attention for unit test verification."""
    # q: [Q_LEN, N_KV, GQA, 256], k_full/v_full: [N_KV, T_past + Q_LEN, 256]
    Q_LEN, N_KV, GQA, _ = q.shape
    T_tot = k_full.shape[1]
    T_past = T_tot - Q_LEN
    sc = torch.einsum("qngd,ntd->qngt", q.float(), k_full.float()) * sm_scale
    for qi in range(Q_LEN):
        if T_past + qi + 1 < T_tot:
            sc[qi, :, :, T_past + qi + 1:] = float("-inf")
    p = torch.softmax(sc, dim=-1)
    out = torch.einsum("qngt,ntd->qngd", p, v_full.float())
    return out.reshape(Q_LEN, N_KV * GQA * 256)


def run_self_test(device_str: str = "auto") -> dict:
    if device_str == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    else:
        dev = torch.device(device_str)
    mat_dtype = torch.bfloat16 if dev.type == "cuda" else torch.float16
    torch.manual_seed(42)
    sm_scale = 1.0 / math.sqrt(256.0)
    res = {"device": str(dev), "has_triton": _HAS_TRITON, "modes": {}}

    for mode in ("k4v4_s63", "k8v4_s63", "k4v4_rope192_s63", "k8v4_rope192_s63"):
        is_k4_m = mode.startswith("k4v4_")
        # 1. Exact 32K memory check across 16 FullAttn layers
        kv32 = SphericalTieredKVLayer(B=1, n_kv=4, max_total_len=32768, device=torch.device("cpu"), mat_dtype=torch.bfloat16, mode=mode)
        gib_32k_16layers = kv32.nbytes() * 16 / (1024 ** 3)
        del kv32

        # 2. Heterogeneous batch test: sink-only (8), sink+rec (120), exact boundary (272), far-tier (1900)
        lens = [8, 120, 272, 1900]
        kv = SphericalTieredKVLayer(B=4, n_kv=4, max_total_len=2400, device=dev, mat_dtype=mat_dtype, mode=mode)
        ks_ref, vs_ref = [], []
        for s, L in enumerate(lens):
            # Realistic heavy-tailed channel magnitudes (like Qwen3.8-27B K/V!)
            ch_scale = torch.exp(torch.randn(1, 1, 256, device=dev) * 0.7)
            k0 = (torch.randn(4, L, 256, device=dev) * ch_scale).to(mat_dtype)
            v0 = (torch.randn(4, L, 256, device=dev) * ch_scale).to(mat_dtype)
            if s == 3:
                # Test chunked prefill on slot 3 (`1900 = 500 + 700 + 700`)!
                kv.append_prefill_chunk(s, k0[:, :500, :], v0[:, :500, :])
                kv.append_prefill_chunk(s, k0[:, 500:1200, :], v0[:, 500:1200, :])
                kv.append_prefill_chunk(s, k0[:, 1200:, :], v0[:, 1200:, :])
            else:
                kv.write_prefill(s, k0, v0)
            ks_ref.append(k0)
            vs_ref.append(v0)

        # 3. Test Q_LEN=2 (MTP Verify) across heterogeneous batch
        q2 = torch.randn(4, 2, 4, 6, 256, device=dev, dtype=mat_dtype)
        ks2 = torch.randn(4, 2, 4, 256, device=dev, dtype=mat_dtype)
        vs2 = torch.randn(4, 2, 4, 256, device=dev, dtype=mat_dtype)
        out2 = kv.attend_with_staged(q2, ks2, vs2, slots=[0, 1, 2, 3], sm_scale=sm_scale)

        cos_list = []
        for bi in range(4):
            kf = torch.cat((ks_ref[bi], ks2[bi].transpose(0, 1)), dim=1)
            vf = torch.cat((vs_ref[bi], vs2[bi].transpose(0, 1)), dim=1)
            ref = _dense_ref_attn(q2[bi], kf, vf, sm_scale)
            for qi in range(2):
                c = F.cosine_similarity(out2[bi, qi].float().unsqueeze(0), ref[qi].float().unsqueeze(0)).item()
                cos_list.append(c)

        # 4. ZERO-ROLLBACK MTP REJECT TEST:
        # Commit n_accepts = [1, 2, 1, 1] (rejecting token 2 on slots 0, 2, 3!),
        # and verify slot 3 is BIT-IDENTICAL to a clean twin that never saw rejected token 2!
        kv_twin = SphericalTieredKVLayer(B=1, n_kv=4, max_total_len=2400, device=dev, mat_dtype=mat_dtype, mode=mode)
        kv_twin.write_prefill(0, ks_ref[3], vs_ref[3])

        kv.commit_tokens_batch([0, 1, 2, 3], ks2, vs2, [1, 2, 1, 1])
        kv_twin.commit_tokens_batch([0], ks2[3:4, :1], vs2[3:4, :1], [1])

        q_next = torch.randn(1, 1, 4, 6, 256, device=dev, dtype=mat_dtype)
        k_next = torch.randn(1, 1, 4, 256, device=dev, dtype=mat_dtype)
        v_next = torch.randn(1, 1, 4, 256, device=dev, dtype=mat_dtype)
        o_main = kv.attend_with_staged(q_next, k_next, v_next, slots=[3], sm_scale=sm_scale)
        o_twin = kv_twin.attend_with_staged(q_next, k_next, v_next, slots=[0], sm_scale=sm_scale)
        zero_rollback_max_diff = float((o_main.float() - o_twin.float()).abs().max().item())

        # 5. Test 300 sequential decode commits on slot 3 (crossing full ring wrap-around!)
        for _ in range(300):
            kn = torch.randn(1, 1, 4, 256, device=dev, dtype=mat_dtype)
            vn = torch.randn(1, 1, 4, 256, device=dev, dtype=mat_dtype)
            kv.commit_tokens_batch([3], kn, vn, [1])
            ks_ref[3] = torch.cat((ks_ref[3], kn[0].transpose(0, 1)), dim=1)
            vs_ref[3] = torch.cat((vs_ref[3], vn[0].transpose(0, 1)), dim=1)
        ks_ref[3] = torch.cat((ks_ref[3][:, :-300], ks2[3, :1].transpose(0, 1), ks_ref[3][:, -300:]), dim=1)
        vs_ref[3] = torch.cat((vs_ref[3][:, :-300], vs2[3, :1].transpose(0, 1), vs_ref[3][:, -300:]), dim=1)
        o_wrap = kv.attend_with_staged(q_next, k_next, v_next, slots=[3], sm_scale=sm_scale)
        ref_wrap = _dense_ref_attn(
            q_next[0],
            torch.cat((ks_ref[3], k_next[0].transpose(0, 1)), dim=1),
            torch.cat((vs_ref[3], v_next[0].transpose(0, 1)), dim=1),
            sm_scale,
        )
        wrap_cos = F.cosine_similarity(o_wrap[0, 0].float().unsqueeze(0), ref_wrap[0].float().unsqueeze(0)).item()

        # 6. Test prefill_attend_chunk vs exact dense causal attention
        q_pc = torch.randn(1, 24, 64, 256, device=dev, dtype=mat_dtype)
        k_pc = torch.randn(4, 64, 256, device=dev, dtype=mat_dtype)
        v_pc = torch.randn(4, 64, 256, device=dev, dtype=mat_dtype)
        o_pc = kv.prefill_attend_chunk(3, q_pc, k_pc, v_pc, sm_scale)
        k_all_pc = torch.cat((ks_ref[3], k_pc), dim=1)
        v_all_pc = torch.cat((vs_ref[3], v_pc), dim=1)
        ref_pc = _dense_ref_attn(q_pc[0].view(4, 6, 64, 256).permute(2, 0, 1, 3), k_all_pc, v_all_pc, sm_scale)
        pc_cos = F.cosine_similarity(o_pc[0].float().reshape(1, -1), ref_pc.float().reshape(1, -1)).item()

        # Verify internal buffers are 100% untouched by attend_with_staged alone
        k_code_snap = kv.k_code[3].clone()
        rec_k_snap = kv.rec_k[3].clone()
        _ = kv.attend_with_staged(q_next, k_next, v_next, slots=[3], sm_scale=sm_scale)
        staged_mutated = bool((kv.k_code[3] != k_code_snap).any().item() or (kv.rec_k[3] != rec_k_snap).any().item())

        # 7. Test Q_LEN=4 (M=4 Chain Verify -> BLOCK_M=32 Triton kernel!) + attend_readonly_with_spec (S_d=3)!
        q4 = torch.randn(4, 4, 4, 6, 256, device=dev, dtype=mat_dtype)
        ks4 = torch.randn(4, 4, 4, 256, device=dev, dtype=mat_dtype)
        vs4 = torch.randn(4, 4, 4, 256, device=dev, dtype=mat_dtype)
        out4 = kv.attend_with_staged(q4, ks4, vs4, slots=[0, 1, 2, 3], sm_scale=sm_scale)
        kf3_4 = torch.cat((ks_ref[3], ks4[3].transpose(0, 1)), dim=1)
        vf3_4 = torch.cat((vs_ref[3], vs4[3].transpose(0, 1)), dim=1)
        ref4_3 = _dense_ref_attn(q4[3], kf3_4, vf3_4, sm_scale)
        q4_cos = min(F.cosine_similarity(out4[3, qi].float().unsqueeze(0), ref4_3[qi].float().unsqueeze(0)).item() for qi in range(4))

        q1_sp = torch.randn(1, 1, 4, 6, 256, device=dev, dtype=mat_dtype)
        k_sp = torch.randn(1, 3, 4, 256, device=dev, dtype=mat_dtype)
        v_sp = torch.randn(1, 3, 4, 256, device=dev, dtype=mat_dtype)
        o_sp = kv.attend_readonly_with_spec(q1_sp, k_sp, v_sp, slots=[3], sm_scale=sm_scale)
        spec_mutated = bool((kv.k_code[3] != k_code_snap).any().item() or (kv.rec_k[3] != rec_k_snap).any().item())
        ref_sp = _dense_ref_attn(
            q1_sp[0],
            torch.cat((ks_ref[3], k_sp[0].transpose(0, 1)), dim=1),
            torch.cat((vs_ref[3], v_sp[0].transpose(0, 1)), dim=1),
            sm_scale,
        )
        spec_cos = F.cosine_similarity(o_sp[0, 0].float().unsqueeze(0), ref_sp[0].float().unsqueeze(0)).item()

        res["modes"][mode] = {
            "gib_32k_16layers": round(gib_32k_16layers, 4),
            "min_cos_q2_het": round(min(cos_list), 6),
            "mean_cos_q2_het": round(sum(cos_list) / len(cos_list), 6),
            "min_cos_q4_far": round(q4_cos, 6),
            "readonly_spec_cos": round(spec_cos, 6),
            "zero_rollback_max_diff": zero_rollback_max_diff,
            "staged_mutated": staged_mutated or spec_mutated,
            "wrap300_cos": round(wrap_cos, 6),
            "chunked_prefill_cos": round(pc_cos, 6),
            "PASS": (min(cos_list) > (0.980 if is_k4_m else 0.995)
                     and (sum(cos_list) / len(cos_list)) > (0.995 if is_k4_m else 0.999)
                     and q4_cos > (0.980 if is_k4_m else 0.995)
                     and spec_cos > (0.980 if is_k4_m else 0.995)
                     and zero_rollback_max_diff == 0.0
                     and not staged_mutated and not spec_mutated
                     and wrap_cos > (0.980 if is_k4_m else 0.995)
                     and pc_cos > (0.980 if is_k4_m else 0.995)),
        }
        print(f"[{mode}] 32K_16L={gib_32k_16layers:.3f} GiB | q2_mean={res['modes'][mode]['mean_cos_q2_het']:.6f} "
              f"q4_far={q4_cos:.6f} spec_ro={spec_cos:.6f} | zr_diff={zero_rollback_max_diff:.1e} mut={staged_mutated or spec_mutated} | "
              f"wrap300={wrap_cos:.6f} | PASS={res['modes'][mode]['PASS']}", flush=True)
    return res


if __name__ == "__main__":
    out = run_self_test()
    assert all(v["PASS"] for v in out["modes"].values()), f"Self-test FAILED: {out}"
    print("ALL SPHERICAL TIERED KV SELF-TESTS PASSED!", flush=True)
