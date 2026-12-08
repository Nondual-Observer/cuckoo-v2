#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
07_cuckoo_27b_metal_engine.py
================================================================================
Native Apple Silicon (Metal / MLX) Zero-Unpack `SPH_V3 / S63_FP16` Engine +
Zero-Rollback 2-Token `MTP` Self-Speculative Decoder for `Qwen/Qwen3.8-27B` (~13.4 GiB!).

Fits cleanly in 32 GiB Unified Memory (Mac M1/M2/M3/M4 Max) with ~13.6 GiB resident
weights + ~12 GiB free headroom for KV-cache and GDN states!
Optimizations:
  - 1024-tiled `2 KB / 4 KB` threadgroup-SRAM Zero-Unpack 128-bit `S63_FP16` Metal GEMV/GEMM
    for ALL `K_DIM in {5120, 6144, 10240}` (max GPU occupancy, reads weights ONCE for M=2!)
  - 1-tok & 2-tok Split-K=4 `W_down [17408, 5120]` Metal kernels (`4352` K-rows/split)
  - Register-resident 48-head 1-step & 2-step `GatedDeltaNet` Metal kernels (`S1, S2` in 1 pass!)
  - `@mx.compile` fused RMSNorm+FWHT64, SwiGLU, FullAttn QKV+RoPE, and GDN pre/post subgraphs
  - Zero-copy flat KV scatter + Single-Graph `mx.async_eval` pipelined Zero-Rollback MTP!
  - Official Qwen3.8 `chat_template.jinja` (`reasoning_effort = xhigh | medium | low`)
================================================================================
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import math
import struct
import time
from pathlib import Path
from typing import Any

import numpy as np
from tokenizers import Tokenizer


def _load_metal_tkv():
    p = Path(__file__).resolve().parent / "07b_metal_spherical_tiered_kv.py"
    if not p.exists():
        return None
    s = importlib.util.spec_from_file_location("metal_tkv_07b", str(p))
    if s is None or s.loader is None:
        return None
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


_MTKV_MOD = _load_metal_tkv()

SPH3_MAGIC = b"SPH3V30\0"
EOS_IDS = {248044, 248046}
THINK_CLOSE_ID = 248069

REASONING_EFFORT_PROMPTS = {
    "xhigh": "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.",
    "medium": "",
    "low": "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.",
}


def format_qwen38_prompt(user_prompt: str, system_prompt: str = "", enable_thinking: bool = True, reasoning_effort: str = "xhigh") -> str:
    r_inst = REASONING_EFFORT_PROMPTS.get(reasoning_effort, "") if enable_thinking else ""
    parts: list[str] = []
    sys_parts = [p for p in (r_inst, system_prompt.strip()) if p]
    if sys_parts:
        parts.append("<|im_start|>system\n" + "\n\n".join(sys_parts) + "<|im_end|>\n")
    parts.append(f"<|im_start|>user\n{user_prompt.strip()}<|im_end|>\n")
    parts.append("<|im_start|>assistant\n" + ("<think>\n" if enable_thinking else "<think>\n\n</think>\n\n"))
    return "".join(parts)


def build_h64_np() -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float32)
    for _ in range(6):
        h = np.block([[h, h], [h, -h]]) / math.sqrt(2.0)
    return np.ascontiguousarray(h, dtype=np.float32)


def sample_token_np(
    logits_1d: np.ndarray,
    temperature: float = 1.0,
    top_p: float = 0.95,
    top_k: int = 20,
    presence_penalty: float = 0.0,
    seen_ids: set[int] | None = None,
    rng: np.random.Generator | None = None,
) -> int:
    lg = np.array(logits_1d, dtype=np.float32, copy=True)
    if presence_penalty != 0.0 and seen_ids:
        idx_seen = np.fromiter(seen_ids, dtype=np.int64, count=len(seen_ids))
        lg[idx_seen] -= np.float32(presence_penalty)
    if temperature <= 1e-7:
        return int(np.argmax(lg))
    inv_t = np.float32(1.0 / temperature)
    if 0 < top_k < lg.shape[0]:
        part_idx = np.argpartition(lg, -top_k)[-top_k:]
        sub_lg = lg[part_idx] * inv_t
        order = np.argsort(-sub_lg)
        cand_idx = part_idx[order]
        cand_lg = sub_lg[order].astype(np.float64)
    else:
        order = np.argsort(-lg)
        cand_idx = order
        cand_lg = (lg[order] * inv_t).astype(np.float64)
    cand_lg -= cand_lg[0]
    probs_c = np.exp(cand_lg)
    probs_c /= probs_c.sum()
    if 0.0 < top_p < 1.0:
        csum = np.cumsum(probs_c)
        keep = (csum - probs_c) < top_p
        keep[0] = True
        probs_c = np.where(keep, probs_c, 0.0)
        probs_c /= probs_c.sum()
    g = rng if rng is not None else np.random.default_rng()
    pick_pos = min(int(np.searchsorted(np.cumsum(probs_c), float(g.random()), side="right")), len(cand_idx) - 1)
    return int(cand_idx[pick_pos])


def sparse_dist_np(
    logits_1d: np.ndarray,
    temperature: float,
    top_p: float,
    top_k: int,
    presence_penalty: float,
    seen_ids: set[int],
) -> tuple[np.ndarray, np.ndarray, dict[int, float]]:
    lg = np.array(logits_1d, dtype=np.float32, copy=True)
    if presence_penalty != 0.0 and seen_ids:
        idx_seen = np.fromiter(seen_ids, dtype=np.int64, count=len(seen_ids))
        lg[idx_seen] -= np.float32(presence_penalty)
    inv_t = np.float32(1.0 / max(temperature, 1e-8))
    if 0 < top_k < lg.shape[0]:
        part_idx = np.argpartition(lg, -top_k)[-top_k:]
        sub_lg = lg[part_idx] * inv_t
        order = np.argsort(-sub_lg)
        cand_idx = part_idx[order]
        cand_lg = sub_lg[order].astype(np.float64)
    else:
        order = np.argsort(-lg)
        cand_idx = order
        cand_lg = (lg[order] * inv_t).astype(np.float64)
    cand_lg -= cand_lg[0]
    probs_c = np.exp(cand_lg)
    probs_c /= probs_c.sum()
    if 0.0 < top_p < 1.0:
        csum = np.cumsum(probs_c)
        keep = (csum - probs_c) < top_p
        keep[0] = True
        cand_idx = cand_idx[keep]
        probs_c = probs_c[keep]
        probs_c /= probs_c.sum()
    p_map = {int(i): float(p) for i, p in zip(cand_idx, probs_c)}
    return cand_idx, probs_c, p_map


# Direct-L1 2-rows/warp float4 Zero-Unpack S63_FP16 Metal GEMV/GEMM (0 smem, 0 barriers, constant float LUT[16] in header):
_METAL_S63_DIRECT_M1_SRC = """
    uint lane = thread_position_in_threadgroup.x; // 0..31
    uint wy   = thread_position_in_threadgroup.y; // 0..3
    uint row0 = threadgroup_position_in_grid.x * 8u + wy * 2u;
    uint row1 = row0 + 1u;
    uint n_rows = (uint)w_u32_shape[0];
    bool v0 = (row0 < n_rows);
    bool v1 = (row1 < n_rows);

    constexpr uint U4_PER_ROW = K_DIM / 32u;
    constexpr uint G_PER_ROW  = K_DIM / 64u;
    device const uint4* w_r0 = (device const uint4*)(w_u32 + (uint64_t)row0 * (K_DIM / 8u));
    device const half*  g_r0 = gam + (uint64_t)row0 * G_PER_ROW;
    device const uint4* w_r1 = (device const uint4*)(w_u32 + (uint64_t)row1 * (K_DIM / 8u));
    device const half*  g_r1 = gam + (uint64_t)row1 * G_PER_ROW;
    device const half4* x_h4 = (device const half4*)x_in;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (uint idx4 = lane; idx4 < U4_PER_ROW; idx4 += 32u) {
        uint x4 = idx4 << 3;
        float4 xv0 = float4(x_h4[x4 + 0]); float4 xv1 = float4(x_h4[x4 + 1]);
        float4 xv2 = float4(x_h4[x4 + 2]); float4 xv3 = float4(x_h4[x4 + 3]);
        float4 xv4 = float4(x_h4[x4 + 4]); float4 xv5 = float4(x_h4[x4 + 5]);
        float4 xv6 = float4(x_h4[x4 + 6]); float4 xv7 = float4(x_h4[x4 + 7]);

        if (v0) {
            uint4 wv = w_r0[idx4];
            float sc = float(g_r0[idx4 >> 1]);
            uint w0 = wv.x, w1 = wv.y, w2 = wv.z, w3 = wv.w;
            float4 d0 = float4(LUT[(w0 >>  0) & 0xFu], LUT[(w0 >>  4) & 0xFu], LUT[(w0 >>  8) & 0xFu], LUT[(w0 >> 12) & 0xFu]);
            float4 d1 = float4(LUT[(w0 >> 16) & 0xFu], LUT[(w0 >> 20) & 0xFu], LUT[(w0 >> 24) & 0xFu], LUT[(w0 >> 28) & 0xFu]);
            float4 d2 = float4(LUT[(w1 >>  0) & 0xFu], LUT[(w1 >>  4) & 0xFu], LUT[(w1 >>  8) & 0xFu], LUT[(w1 >> 12) & 0xFu]);
            float4 d3 = float4(LUT[(w1 >> 16) & 0xFu], LUT[(w1 >> 20) & 0xFu], LUT[(w1 >> 24) & 0xFu], LUT[(w1 >> 28) & 0xFu]);
            float4 d4 = float4(LUT[(w2 >>  0) & 0xFu], LUT[(w2 >>  4) & 0xFu], LUT[(w2 >>  8) & 0xFu], LUT[(w2 >> 12) & 0xFu]);
            float4 d5 = float4(LUT[(w2 >> 16) & 0xFu], LUT[(w2 >> 20) & 0xFu], LUT[(w2 >> 24) & 0xFu], LUT[(w2 >> 28) & 0xFu]);
            float4 d6 = float4(LUT[(w3 >>  0) & 0xFu], LUT[(w3 >>  4) & 0xFu], LUT[(w3 >>  8) & 0xFu], LUT[(w3 >> 12) & 0xFu]);
            float4 d7 = float4(LUT[(w3 >> 16) & 0xFu], LUT[(w3 >> 20) & 0xFu], LUT[(w3 >> 24) & 0xFu], LUT[(w3 >> 28) & 0xFu]);
            float4 s = d0 * xv0;
            s = fma(d1, xv1, s); s = fma(d2, xv2, s); s = fma(d3, xv3, s);
            s = fma(d4, xv4, s); s = fma(d5, xv5, s); s = fma(d6, xv6, s); s = fma(d7, xv7, s);
            acc0 = fma((s.x + s.y) + (s.z + s.w), sc, acc0);
        }
        if (v1) {
            uint4 wv = w_r1[idx4];
            float sc = float(g_r1[idx4 >> 1]);
            uint w0 = wv.x, w1 = wv.y, w2 = wv.z, w3 = wv.w;
            float4 d0 = float4(LUT[(w0 >>  0) & 0xFu], LUT[(w0 >>  4) & 0xFu], LUT[(w0 >>  8) & 0xFu], LUT[(w0 >> 12) & 0xFu]);
            float4 d1 = float4(LUT[(w0 >> 16) & 0xFu], LUT[(w0 >> 20) & 0xFu], LUT[(w0 >> 24) & 0xFu], LUT[(w0 >> 28) & 0xFu]);
            float4 d2 = float4(LUT[(w1 >>  0) & 0xFu], LUT[(w1 >>  4) & 0xFu], LUT[(w1 >>  8) & 0xFu], LUT[(w1 >> 12) & 0xFu]);
            float4 d3 = float4(LUT[(w1 >> 16) & 0xFu], LUT[(w1 >> 20) & 0xFu], LUT[(w1 >> 24) & 0xFu], LUT[(w1 >> 28) & 0xFu]);
            float4 d4 = float4(LUT[(w2 >>  0) & 0xFu], LUT[(w2 >>  4) & 0xFu], LUT[(w2 >>  8) & 0xFu], LUT[(w2 >> 12) & 0xFu]);
            float4 d5 = float4(LUT[(w2 >> 16) & 0xFu], LUT[(w2 >> 20) & 0xFu], LUT[(w2 >> 24) & 0xFu], LUT[(w2 >> 28) & 0xFu]);
            float4 d6 = float4(LUT[(w3 >>  0) & 0xFu], LUT[(w3 >>  4) & 0xFu], LUT[(w3 >>  8) & 0xFu], LUT[(w3 >> 12) & 0xFu]);
            float4 d7 = float4(LUT[(w3 >> 16) & 0xFu], LUT[(w3 >> 20) & 0xFu], LUT[(w3 >> 24) & 0xFu], LUT[(w3 >> 28) & 0xFu]);
            float4 s = d0 * xv0;
            s = fma(d1, xv1, s); s = fma(d2, xv2, s); s = fma(d3, xv3, s);
            s = fma(d4, xv4, s); s = fma(d5, xv5, s); s = fma(d6, xv6, s); s = fma(d7, xv7, s);
            acc1 = fma((s.x + s.y) + (s.z + s.w), sc, acc1);
        }
    }

    if (v0) {
        float r = simd_sum(acc0);
        if (lane == 0) y_out[row0] = half(r);
    }
    if (v1) {
        float r = simd_sum(acc1);
        if (lane == 0) y_out[row1] = half(r);
    }
"""

_METAL_S63_DIRECT_M2_SRC = """
    uint lane = thread_position_in_threadgroup.x; // 0..31
    uint wy   = thread_position_in_threadgroup.y; // 0..3
    uint row0 = threadgroup_position_in_grid.x * 8u + wy * 2u;
    uint row1 = row0 + 1u;
    uint n_rows = (uint)w_u32_shape[0];
    bool v0 = (row0 < n_rows);
    bool v1 = (row1 < n_rows);

    constexpr uint U4_PER_ROW = K_DIM / 32u;
    constexpr uint G_PER_ROW  = K_DIM / 64u;
    device const uint4* w_r0 = (device const uint4*)(w_u32 + (uint64_t)row0 * (K_DIM / 8u));
    device const half*  g_r0 = gam + (uint64_t)row0 * G_PER_ROW;
    device const uint4* w_r1 = (device const uint4*)(w_u32 + (uint64_t)row1 * (K_DIM / 8u));
    device const half*  g_r1 = gam + (uint64_t)row1 * G_PER_ROW;
    device const half4* x0_h4 = (device const half4*)x_in;
    device const half4* x1_h4 = (device const half4*)(x_in + K_DIM);

    float acc0_0 = 0.0f, acc0_1 = 0.0f;
    float acc1_0 = 0.0f, acc1_1 = 0.0f;

    for (uint idx4 = lane; idx4 < U4_PER_ROW; idx4 += 32u) {
        uint x4 = idx4 << 3;
        float4 a0 = float4(x0_h4[x4 + 0]); float4 a1 = float4(x0_h4[x4 + 1]);
        float4 a2 = float4(x0_h4[x4 + 2]); float4 a3 = float4(x0_h4[x4 + 3]);
        float4 a4 = float4(x0_h4[x4 + 4]); float4 a5 = float4(x0_h4[x4 + 5]);
        float4 a6 = float4(x0_h4[x4 + 6]); float4 a7 = float4(x0_h4[x4 + 7]);

        float4 b0 = float4(x1_h4[x4 + 0]); float4 b1 = float4(x1_h4[x4 + 1]);
        float4 b2 = float4(x1_h4[x4 + 2]); float4 b3 = float4(x1_h4[x4 + 3]);
        float4 b4 = float4(x1_h4[x4 + 4]); float4 b5 = float4(x1_h4[x4 + 5]);
        float4 b6 = float4(x1_h4[x4 + 6]); float4 b7 = float4(x1_h4[x4 + 7]);

        if (v0) {
            uint4 wv = w_r0[idx4];
            float sc = float(g_r0[idx4 >> 1]);
            uint w0 = wv.x, w1 = wv.y, w2 = wv.z, w3 = wv.w;
            float4 d0 = float4(LUT[(w0 >>  0) & 0xFu], LUT[(w0 >>  4) & 0xFu], LUT[(w0 >>  8) & 0xFu], LUT[(w0 >> 12) & 0xFu]);
            float4 d1 = float4(LUT[(w0 >> 16) & 0xFu], LUT[(w0 >> 20) & 0xFu], LUT[(w0 >> 24) & 0xFu], LUT[(w0 >> 28) & 0xFu]);
            float4 d2 = float4(LUT[(w1 >>  0) & 0xFu], LUT[(w1 >>  4) & 0xFu], LUT[(w1 >>  8) & 0xFu], LUT[(w1 >> 12) & 0xFu]);
            float4 d3 = float4(LUT[(w1 >> 16) & 0xFu], LUT[(w1 >> 20) & 0xFu], LUT[(w1 >> 24) & 0xFu], LUT[(w1 >> 28) & 0xFu]);
            float4 d4 = float4(LUT[(w2 >>  0) & 0xFu], LUT[(w2 >>  4) & 0xFu], LUT[(w2 >>  8) & 0xFu], LUT[(w2 >> 12) & 0xFu]);
            float4 d5 = float4(LUT[(w2 >> 16) & 0xFu], LUT[(w2 >> 20) & 0xFu], LUT[(w2 >> 24) & 0xFu], LUT[(w2 >> 28) & 0xFu]);
            float4 d6 = float4(LUT[(w3 >>  0) & 0xFu], LUT[(w3 >>  4) & 0xFu], LUT[(w3 >>  8) & 0xFu], LUT[(w3 >> 12) & 0xFu]);
            float4 d7 = float4(LUT[(w3 >> 16) & 0xFu], LUT[(w3 >> 20) & 0xFu], LUT[(w3 >> 24) & 0xFu], LUT[(w3 >> 28) & 0xFu]);
            float4 sa = d0 * a0; sa = fma(d1, a1, sa); sa = fma(d2, a2, sa); sa = fma(d3, a3, sa);
            sa = fma(d4, a4, sa); sa = fma(d5, a5, sa); sa = fma(d6, a6, sa); sa = fma(d7, a7, sa);
            float4 sb = d0 * b0; sb = fma(d1, b1, sb); sb = fma(d2, b2, sb); sb = fma(d3, b3, sb);
            sb = fma(d4, b4, sb); sb = fma(d5, b5, sb); sb = fma(d6, b6, sb); sb = fma(d7, b7, sb);
            acc0_0 = fma((sa.x + sa.y) + (sa.z + sa.w), sc, acc0_0);
            acc0_1 = fma((sb.x + sb.y) + (sb.z + sb.w), sc, acc0_1);
        }
        if (v1) {
            uint4 wv = w_r1[idx4];
            float sc = float(g_r1[idx4 >> 1]);
            uint w0 = wv.x, w1 = wv.y, w2 = wv.z, w3 = wv.w;
            float4 d0 = float4(LUT[(w0 >>  0) & 0xFu], LUT[(w0 >>  4) & 0xFu], LUT[(w0 >>  8) & 0xFu], LUT[(w0 >> 12) & 0xFu]);
            float4 d1 = float4(LUT[(w0 >> 16) & 0xFu], LUT[(w0 >> 20) & 0xFu], LUT[(w0 >> 24) & 0xFu], LUT[(w0 >> 28) & 0xFu]);
            float4 d2 = float4(LUT[(w1 >>  0) & 0xFu], LUT[(w1 >>  4) & 0xFu], LUT[(w1 >>  8) & 0xFu], LUT[(w1 >> 12) & 0xFu]);
            float4 d3 = float4(LUT[(w1 >> 16) & 0xFu], LUT[(w1 >> 20) & 0xFu], LUT[(w1 >> 24) & 0xFu], LUT[(w1 >> 28) & 0xFu]);
            float4 d4 = float4(LUT[(w2 >>  0) & 0xFu], LUT[(w2 >>  4) & 0xFu], LUT[(w2 >>  8) & 0xFu], LUT[(w2 >> 12) & 0xFu]);
            float4 d5 = float4(LUT[(w2 >> 16) & 0xFu], LUT[(w2 >> 20) & 0xFu], LUT[(w2 >> 24) & 0xFu], LUT[(w2 >> 28) & 0xFu]);
            float4 d6 = float4(LUT[(w3 >>  0) & 0xFu], LUT[(w3 >>  4) & 0xFu], LUT[(w3 >>  8) & 0xFu], LUT[(w3 >> 12) & 0xFu]);
            float4 d7 = float4(LUT[(w3 >> 16) & 0xFu], LUT[(w3 >> 20) & 0xFu], LUT[(w3 >> 24) & 0xFu], LUT[(w3 >> 28) & 0xFu]);
            float4 sa = d0 * a0; sa = fma(d1, a1, sa); sa = fma(d2, a2, sa); sa = fma(d3, a3, sa);
            sa = fma(d4, a4, sa); sa = fma(d5, a5, sa); sa = fma(d6, a6, sa); sa = fma(d7, a7, sa);
            float4 sb = d0 * b0; sb = fma(d1, b1, sb); sb = fma(d2, b2, sb); sb = fma(d3, b3, sb);
            sb = fma(d4, b4, sb); sb = fma(d5, b5, sb); sb = fma(d6, b6, sb); sb = fma(d7, b7, sb);
            acc1_0 = fma((sa.x + sa.y) + (sa.z + sa.w), sc, acc1_0);
            acc1_1 = fma((sb.x + sb.y) + (sb.z + sb.w), sc, acc1_1);
        }
    }

    if (v0) {
        float r0 = simd_sum(acc0_0); float r1 = simd_sum(acc0_1);
        if (lane == 0) { y_out[row0] = half(r0); y_out[n_rows + row0] = half(r1); }
    }
    if (v1) {
        float r0 = simd_sum(acc1_0); float r1 = simd_sum(acc1_1);
        if (lane == 0) { y_out[row1] = half(r0); y_out[n_rows + row1] = half(r1); }
    }
"""

# 1024-tiled Zero-Unpack S255_FP16 (8-bit Hadamard H64) Metal GEMV/GEMM (SPH v3.3 Mixed-Sphere):
_METAL_S255_TILED_SRC = """
    uint row  = threadgroup_position_in_grid.x * 8 + thread_position_in_threadgroup.y;
    uint lane = thread_position_in_threadgroup.x; // 0..31
    uint tid  = thread_position_in_threadgroup.y * 32 + lane; // 0..255
    uint n_rows = (uint)w_i8_shape[0];

    threadgroup half s_x[M_TOK][1024];
    float acc[M_TOK];
    #pragma unroll
    for (uint b = 0; b < M_TOK; ++b) acc[b] = 0.0f;

    device const char4* w_row = (device const char4*)(w_i8 + (uint64_t)row * K_DIM);
    device const half*  g_row = gam + (uint64_t)row * (K_DIM / 64);

    for (uint it = 0; it < (K_DIM / 1024); ++it) {
        uint k_base = it * 1024u;
        uint total_u4 = M_TOK * 128u;
        for (uint i = tid; i < total_u4; i += 256u) {
            uint b = i >> 7;
            uint j = i & 127u;
            device const uint4* src = (device const uint4*)(x_in + b * K_DIM + k_base);
            threadgroup uint4*  dst = (threadgroup uint4*)(s_x[b]);
            dst[j] = src[j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (row < n_rows) {
            uint idx4 = it * 32u + lane;
            float sc  = float(g_row[idx4 >> 1]) * (1.0f / 127.0f);
            uint xo   = lane << 5;
            uint c4b  = idx4 << 3; // 8 x char4 = 32 int8 weights

            float st[M_TOK];
            #pragma unroll
            for (uint b = 0; b < M_TOK; ++b) st[b] = 0.0f;

            #pragma unroll
            for (uint wi = 0; wi < 8; ++wi) {
                char4 cw = w_row[c4b + wi];
                float d0 = float(cw.x), d1 = float(cw.y), d2 = float(cw.z), d3 = float(cw.w);
                uint xw = xo + (wi << 2);
                #pragma unroll
                for (uint b = 0; b < M_TOK; ++b) {
                    float sb = st[b];
                    sb = fma(d0, float(s_x[b][xw + 0]), sb);
                    sb = fma(d1, float(s_x[b][xw + 1]), sb);
                    sb = fma(d2, float(s_x[b][xw + 2]), sb);
                    sb = fma(d3, float(s_x[b][xw + 3]), sb);
                    st[b] = sb;
                }
            }
            #pragma unroll
            for (uint b = 0; b < M_TOK; ++b) acc[b] = fma(st[b], sc, acc[b]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row < n_rows) {
        #pragma unroll
        for (uint b = 0; b < M_TOK; ++b) {
            float v = simd_sum(acc[b]);
            if (lane == 0) y_out[b * n_rows + row] = half(v);
        }
    }
"""

_METAL_WDOWN_I8_SRC = """
    uint gid_x = threadgroup_position_in_grid.x;
    uint gid_y = threadgroup_position_in_grid.y;
    uint tid = thread_index_in_threadgroup;
    uint tx = tid & 7;
    uint ty = tid >> 3;

    uint k_start = gid_y * K_SPLIT + ty;
    uint k_end   = (gid_y + 1) * K_SPLIT;
    uint gam_col = gid_x;
    uint c4_col  = (gid_x << 4) + (tx << 1);
    device const char4* w_c4 = (device const char4*)w_i8;

    float a0=0.f, a1=0.f, a2=0.f, a3=0.f, a4=0.f, a5=0.f, a6=0.f, a7=0.f;
    for (uint k = k_start; k < k_end; k += 32) {
        float cv = float(c_in[k]);
        if (cv != 0.0f) {
            float cg = cv * float(gam[(uint64_t)k * N_GAM_ROW + gam_col]) * (1.0f / 127.0f);
            uint64_t rbase = (uint64_t)k * (D_MODEL_VAL / 4) + c4_col;
            char4 w0 = w_c4[rbase];
            char4 w1 = w_c4[rbase + 1];
            a0 = fma(float(w0.x), cg, a0);
            a1 = fma(float(w0.y), cg, a1);
            a2 = fma(float(w0.z), cg, a2);
            a3 = fma(float(w0.w), cg, a3);
            a4 = fma(float(w1.x), cg, a4);
            a5 = fma(float(w1.y), cg, a5);
            a6 = fma(float(w1.z), cg, a6);
            a7 = fma(float(w1.w), cg, a7);
        }
    }

    threadgroup float smem[32][64];
    uint oc = tx << 3;
    smem[ty][oc+0]=a0; smem[ty][oc+1]=a1; smem[ty][oc+2]=a2; smem[ty][oc+3]=a3;
    smem[ty][oc+4]=a4; smem[ty][oc+5]=a5; smem[ty][oc+6]=a6; smem[ty][oc+7]=a7;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 64) {
        float s = 0.0f;
        for (uint r = 0; r < 32; ++r) s += smem[r][tid];
        out_part[gid_y * D_MODEL_VAL + (gid_x << 6) + tid] = s;
    }
"""

_METAL_WDOWN_I8_2TOK_SRC = """
    uint gid_x = threadgroup_position_in_grid.x;
    uint gid_y = threadgroup_position_in_grid.y;
    uint tid = thread_index_in_threadgroup;
    uint tx = tid & 7;
    uint ty = tid >> 3;

    uint k_start = gid_y * K_SPLIT + ty;
    uint k_end   = (gid_y + 1) * K_SPLIT;
    uint gam_col = gid_x;
    uint c4_col  = (gid_x << 4) + (tx << 1);
    device const char4* w_c4 = (device const char4*)w_i8;

    float a0=0.f, a1=0.f, a2=0.f, a3=0.f, a4=0.f, a5=0.f, a6=0.f, a7=0.f;
    float b0=0.f, b1=0.f, b2=0.f, b3=0.f, b4=0.f, b5=0.f, b6=0.f, b7=0.f;
    for (uint k = k_start; k < k_end; k += 32) {
        float c0 = float(c_in[k]);
        float c1 = float(c_in[D_FFN_VAL + k]);
        if (c0 != 0.0f || c1 != 0.0f) {
            float gv = float(gam[(uint64_t)k * N_GAM_ROW + gam_col]) * (1.0f / 127.0f);
            float cg0 = c0 * gv, cg1 = c1 * gv;
            uint64_t rbase = (uint64_t)k * (D_MODEL_VAL / 4) + c4_col;
            char4 w0 = w_c4[rbase];
            char4 w1 = w_c4[rbase + 1];
            float d0=float(w0.x), d1=float(w0.y), d2=float(w0.z), d3=float(w0.w);
            float d4=float(w1.x), d5=float(w1.y), d6=float(w1.z), d7=float(w1.w);
            a0 = fma(d0, cg0, a0); b0 = fma(d0, cg1, b0);
            a1 = fma(d1, cg0, a1); b1 = fma(d1, cg1, b1);
            a2 = fma(d2, cg0, a2); b2 = fma(d2, cg1, b2);
            a3 = fma(d3, cg0, a3); b3 = fma(d3, cg1, b3);
            a4 = fma(d4, cg0, a4); b4 = fma(d4, cg1, b4);
            a5 = fma(d5, cg0, a5); b5 = fma(d5, cg1, b5);
            a6 = fma(d6, cg0, a6); b6 = fma(d6, cg1, b6);
            a7 = fma(d7, cg0, a7); b7 = fma(d7, cg1, b7);
        }
    }

    threadgroup float smem0[32][64];
    threadgroup float smem1[32][64];
    uint oc = tx << 3;
    smem0[ty][oc+0]=a0; smem0[ty][oc+1]=a1; smem0[ty][oc+2]=a2; smem0[ty][oc+3]=a3;
    smem0[ty][oc+4]=a4; smem0[ty][oc+5]=a5; smem0[ty][oc+6]=a6; smem0[ty][oc+7]=a7;
    smem1[ty][oc+0]=b0; smem1[ty][oc+1]=b1; smem1[ty][oc+2]=b2; smem1[ty][oc+3]=b3;
    smem1[ty][oc+4]=b4; smem1[ty][oc+5]=b5; smem1[ty][oc+6]=b6; smem1[ty][oc+7]=b7;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 64) {
        float s0 = 0.0f, s1 = 0.0f;
        for (uint r = 0; r < 32; ++r) { s0 += smem0[r][tid]; s1 += smem1[r][tid]; }
        uint col_out = (gid_x << 6) + tid;
        out_part[(gid_y * 2 + 0) * D_MODEL_VAL + col_out] = s0;
        out_part[(gid_y * 2 + 1) * D_MODEL_VAL + col_out] = s1;
    }
"""

_METAL_WDOWN_SRC = """
    LUT_DECL
    uint gid_x = threadgroup_position_in_grid.x;
    uint gid_y = threadgroup_position_in_grid.y;
    uint tid = thread_index_in_threadgroup;
    uint tx = tid & 7;
    uint ty = tid >> 3;

    uint k_start = gid_y * K_SPLIT + ty;
    uint k_end   = (gid_y + 1) * K_SPLIT;
    uint gam_col = gid_x;
    uint w_col = (gid_x << 3) + tx;

    float a0=0.f, a1=0.f, a2=0.f, a3=0.f, a4=0.f, a5=0.f, a6=0.f, a7=0.f;
    for (uint k = k_start; k < k_end; k += 32) {
        float cv = float(c_in[k]);
        if (cv != 0.0f) {
            float cg = cv * float(gam[(uint64_t)k * N_GAM_ROW + gam_col]);
            uint w = w_u32[(uint64_t)k * U32_PER_ROW + w_col];
            a0 = fma(LUT[(w >>  0) & 0xFu], cg, a0);
            a1 = fma(LUT[(w >>  4) & 0xFu], cg, a1);
            a2 = fma(LUT[(w >>  8) & 0xFu], cg, a2);
            a3 = fma(LUT[(w >> 12) & 0xFu], cg, a3);
            a4 = fma(LUT[(w >> 16) & 0xFu], cg, a4);
            a5 = fma(LUT[(w >> 20) & 0xFu], cg, a5);
            a6 = fma(LUT[(w >> 24) & 0xFu], cg, a6);
            a7 = fma(LUT[(w >> 28) & 0xFu], cg, a7);
        }
    }

    threadgroup float smem[32][64];
    uint oc = tx << 3;
    smem[ty][oc+0]=a0; smem[ty][oc+1]=a1; smem[ty][oc+2]=a2; smem[ty][oc+3]=a3;
    smem[ty][oc+4]=a4; smem[ty][oc+5]=a5; smem[ty][oc+6]=a6; smem[ty][oc+7]=a7;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 64) {
        float s = 0.0f;
        for (uint r = 0; r < 32; ++r) s += smem[r][tid];
        out_part[gid_y * D_MODEL_VAL + (gid_x << 6) + tid] = s;
    }
"""

_METAL_WDOWN_2TOK_SRC = """
    LUT_DECL
    uint gid_x = threadgroup_position_in_grid.x;
    uint gid_y = threadgroup_position_in_grid.y;
    uint tid = thread_index_in_threadgroup;
    uint tx = tid & 7;
    uint ty = tid >> 3;

    uint k_start = gid_y * K_SPLIT + ty;
    uint k_end   = (gid_y + 1) * K_SPLIT;
    uint gam_col = gid_x;
    uint w_col = (gid_x << 3) + tx;

    float a0=0.f, a1=0.f, a2=0.f, a3=0.f, a4=0.f, a5=0.f, a6=0.f, a7=0.f;
    float b0=0.f, b1=0.f, b2=0.f, b3=0.f, b4=0.f, b5=0.f, b6=0.f, b7=0.f;
    for (uint k = k_start; k < k_end; k += 32) {
        float c0 = float(c_in[k]);
        float c1 = float(c_in[D_FFN_VAL + k]);
        if (c0 != 0.0f || c1 != 0.0f) {
            float gv = float(gam[(uint64_t)k * N_GAM_ROW + gam_col]);
            float cg0 = c0 * gv, cg1 = c1 * gv;
            uint w = w_u32[(uint64_t)k * U32_PER_ROW + w_col];
            float d0 = LUT[(w >>  0) & 0xFu], d1 = LUT[(w >>  4) & 0xFu];
            float d2 = LUT[(w >>  8) & 0xFu], d3 = LUT[(w >> 12) & 0xFu];
            float d4 = LUT[(w >> 16) & 0xFu], d5 = LUT[(w >> 20) & 0xFu];
            float d6 = LUT[(w >> 24) & 0xFu], d7 = LUT[(w >> 28) & 0xFu];
            a0 = fma(d0, cg0, a0); b0 = fma(d0, cg1, b0);
            a1 = fma(d1, cg0, a1); b1 = fma(d1, cg1, b1);
            a2 = fma(d2, cg0, a2); b2 = fma(d2, cg1, b2);
            a3 = fma(d3, cg0, a3); b3 = fma(d3, cg1, b3);
            a4 = fma(d4, cg0, a4); b4 = fma(d4, cg1, b4);
            a5 = fma(d5, cg0, a5); b5 = fma(d5, cg1, b5);
            a6 = fma(d6, cg0, a6); b6 = fma(d6, cg1, b6);
            a7 = fma(d7, cg0, a7); b7 = fma(d7, cg1, b7);
        }
    }

    threadgroup float smem0[32][64];
    threadgroup float smem1[32][64];
    uint oc = tx << 3;
    smem0[ty][oc+0]=a0; smem0[ty][oc+1]=a1; smem0[ty][oc+2]=a2; smem0[ty][oc+3]=a3;
    smem0[ty][oc+4]=a4; smem0[ty][oc+5]=a5; smem0[ty][oc+6]=a6; smem0[ty][oc+7]=a7;
    smem1[ty][oc+0]=b0; smem1[ty][oc+1]=b1; smem1[ty][oc+2]=b2; smem1[ty][oc+3]=b3;
    smem1[ty][oc+4]=b4; smem1[ty][oc+5]=b5; smem1[ty][oc+6]=b6; smem1[ty][oc+7]=b7;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 64) {
        float s0 = 0.0f, s1 = 0.0f;
        for (uint r = 0; r < 32; ++r) { s0 += smem0[r][tid]; s1 += smem1[r][tid]; }
        uint col_out = (gid_x << 6) + tid;
        out_part[(gid_y * 2 + 0) * D_MODEL_VAL + col_out] = s0;
        out_part[(gid_y * 2 + 1) * D_MODEL_VAL + col_out] = s1;
    }
"""

_METAL_DN_STEP1_SRC = """
    uint tile_x = threadgroup_position_in_grid.x;
    uint bh     = threadgroup_position_in_grid.y;
    uint tid    = thread_index_in_threadgroup;
    uint tx     = tid & 31;
    uint ty     = tid >> 5;

    uint col_v  = (tile_x << 5) + tx;
    uint r_base = ty << 5;
    uint s_base = bh * 16384 + r_base * 128 + col_v;
    uint v_off  = bh * 128;

    threadgroup float smem[4][32];
    threadgroup float k_sh[128];
    threadgroup float q_sh[128];
    k_sh[tid] = kr[v_off + tid];
    q_sh[tid] = qr[v_off + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float d = dec[bh];
    float b = bet[bh];
    float s[32];
    float p_kv = 0.0f;
    for (uint r = 0; r < 32; ++r) {
        float sr = S0[s_base + r * 128] * d;
        s[r] = sr;
        p_kv = fma(sr, k_sh[r_base + r], p_kv);
    }
    smem[ty][tx] = p_kv;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float kv = smem[0][tx] + smem[1][tx] + smem[2][tx] + smem[3][tx];
    float dv = (vr[v_off + col_v] - kv) * b;

    float p_ot = 0.0f;
    for (uint r = 0; r < 32; ++r) {
        float sr = fma(k_sh[r_base + r], dv, s[r]);
        p_ot = fma(sr, q_sh[r_base + r], p_ot);
        S_out[s_base + r * 128] = sr;
    }
    smem[ty][tx] = p_ot;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (ty == 0) {
        ot_out[v_off + col_v] = smem[0][tx] + smem[1][tx] + smem[2][tx] + smem[3][tx];
    }
"""

_METAL_DN_VERIFY2_SRC = """
    uint tile_x = threadgroup_position_in_grid.x;
    uint h      = threadgroup_position_in_grid.y;
    uint tid    = thread_index_in_threadgroup;
    uint tx     = tid & 31;
    uint ty     = tid >> 5;

    uint col_v  = (tile_x << 5) + tx;
    uint r_base = ty << 5;
    uint s_base = h * 16384 + r_base * 128 + col_v;

    float s[32];
    for (uint r = 0; r < 32; ++r) s[r] = S0[s_base + r * 128];

    threadgroup float smem[4][32];
    threadgroup float k_sh[128];
    threadgroup float q_sh[128];

    for (uint step = 0; step < 2; ++step) {
        uint sh_idx = step * DN_VH + h;
        uint v_off  = sh_idx * 128;
        k_sh[tid] = kr[v_off + tid];
        q_sh[tid] = qr[v_off + tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float d = dec[sh_idx];
        float b = bet[sh_idx];
        float p_kv = 0.0f;
        for (uint r = 0; r < 32; ++r) {
            float sr = s[r] * d;
            s[r] = sr;
            p_kv = fma(sr, k_sh[r_base + r], p_kv);
        }
        smem[ty][tx] = p_kv;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float kv = smem[0][tx] + smem[1][tx] + smem[2][tx] + smem[3][tx];
        float dv = (vr[v_off + col_v] - kv) * b;

        float p_ot = 0.0f;
        uint out_step_base = step * (DN_VH * 16384) + s_base;
        for (uint r = 0; r < 32; ++r) {
            float sr = fma(k_sh[r_base + r], dv, s[r]);
            s[r] = sr;
            p_ot = fma(sr, q_sh[r_base + r], p_ot);
            S_out[out_step_base + r * 128] = sr;
        }
        smem[ty][tx] = p_ot;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (ty == 0) {
            ot_out[v_off + col_v] = smem[0][tx] + smem[1][tx] + smem[2][tx] + smem[3][tx];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""


class Cuckoo27BMetalEngine:
    def __init__(self, sph_path: Path, tokenizer_path: Path, mtp_path: Path | None = None):
        import mlx.core as mx
        self.mx = mx
        # Keep weights pinned in wired Metal GPU memory (prevents macOS page-out bandwidth collapse!)
        try:
            dev_info = mx.device_info()
            ws = int(dev_info.get("max_recommended_working_set_size", 0))
            if ws > 0 and hasattr(mx, "set_wired_limit"):
                mx.set_wired_limit(ws)
            if hasattr(mx, "set_cache_limit"):
                mx.set_cache_limit(1024 * 1024 * 1024)
        except Exception:
            pass

        t0 = time.time()
        self.tok = Tokenizer.from_file(str(tokenizer_path))

        with sph_path.open("rb") as f:
            magic = f.read(8)
            ver, hdr_len = struct.unpack("<II", f.read(8))
            assert magic == SPH3_MAGIC and ver == 3
            self.header = json.loads(f.read(hdr_len).decode("utf-8"))
            data_base = 16 + hdr_len
            toc = {e["name"]: e for e in self.header["toc"]}

            arch = self.header["arch"]
            self.N_LAYERS = int(arch["n_layers"])
            self.FULL_LAYERS = set(int(x) for x in arch["full_layers"])
            self.D_MODEL = int(arch["d_model"])
            self.D_FFN = int(arch["d_ffn"])
            self.N_ATTN_HEADS = int(arch["n_attn_heads"])
            self.N_KV_HEADS = int(arch["n_kv_heads"])
            self.ATTN_HD = int(arch["attn_hd"])
            self.FULL_O_DIM = self.N_ATTN_HEADS * self.ATTN_HD
            self.ROTARY_DIM = int(arch["rotary_dim"])
            self.ROPE_BASE = float(arch["rope_base"])
            self.ATTN_SCALE = 1.0 / math.sqrt(self.ATTN_HD)
            self.DN_KEY_HEADS = int(arch["dn_key_heads"])
            self.DN_VAL_HEADS = int(arch["dn_val_heads"])
            self.DN_HD = int(arch["dn_hd"])
            self.DN_GQA_REP = self.DN_VAL_HEADS // self.DN_KEY_HEADS
            self.DN_Q_DIM = self.DN_KEY_HEADS * self.DN_HD
            self.DN_K_DIM = self.DN_KEY_HEADS * self.DN_HD
            self.DN_V_DIM = self.DN_VAL_HEADS * self.DN_HD
            self.DN_QKV_DIM = self.DN_Q_DIM + self.DN_K_DIM + self.DN_V_DIM
            self.DN_O_DIM = self.DN_V_DIM
            self.DN_Q_SCALE = 1.0 / math.sqrt(self.DN_HD)
            self.RMS_EPS = float(arch.get("rms_eps", 1e-6))

            self.lut16_list = [float(x) for x in self.header["lut16"]]
            self.lut16_mx = mx.array(np.array(self.lut16_list, dtype=np.float16), dtype=mx.float16)
            self.h64_f32 = mx.array(build_h64_np())
            self.h64_mx = self.h64_f32.astype(mx.float16)

            lut_header = "constant float LUT[16] = {" + ", ".join(f"{v:.6f}f" for v in self.lut16_list) + "};\n"
            self._kern_tiled: dict[tuple[int, int], Any] = {}
            self._kern_tiled_i8: dict[tuple[int, int], Any] = {}
            for kd in sorted({self.D_MODEL, self.FULL_O_DIM, 2 * self.D_MODEL}):
                assert kd % 1024 == 0
                for mt in (1, 2):
                    src_u4 = _METAL_S63_DIRECT_M1_SRC if mt == 1 else _METAL_S63_DIRECT_M2_SRC
                    self._kern_tiled[(kd, mt)] = mx.fast.metal_kernel(
                        name=f"sph3_27b_direct_k{kd}_m{mt}",
                        input_names=["x_in", "w_u32", "gam"],
                        output_names=["y_out"],
                        header=lut_header,
                        source=src_u4.replace("K_DIM", str(kd)),
                    )
                    self._kern_tiled_i8[(kd, mt)] = mx.fast.metal_kernel(
                        name=f"sph3_27b_tiled_i8_k{kd}_m{mt}",
                        input_names=["x_in", "w_i8", "gam"],
                        output_names=["y_out"],
                        source=_METAL_S255_TILED_SRC.replace("K_DIM", str(kd)).replace("M_TOK", str(mt)),
                    )

            assert self.D_FFN % 4 == 0 and self.D_MODEL % 64 == 0
            wd_repl = lambda s: (
                s.replace("LUT_DECL", "")
                .replace("K_SPLIT", str(self.D_FFN // 4))
                .replace("N_GAM_ROW", str(self.D_MODEL // 64))
                .replace("U32_PER_ROW", str(self.D_MODEL // 8))
                .replace("D_MODEL_VAL", str(self.D_MODEL))
                .replace("D_FFN_VAL", str(self.D_FFN))
            )
            self._kern_wd = mx.fast.metal_kernel(
                name=f"sph3_27b_wd_{self.D_FFN}_{self.D_MODEL}",
                input_names=["c_in", "w_u32", "gam"],
                output_names=["out_part"],
                header=lut_header,
                source=wd_repl(_METAL_WDOWN_SRC),
            )
            self._kern_wd2 = mx.fast.metal_kernel(
                name=f"sph3_27b_wd2_{self.D_FFN}_{self.D_MODEL}",
                input_names=["c_in", "w_u32", "gam"],
                output_names=["out_part"],
                header=lut_header,
                source=wd_repl(_METAL_WDOWN_2TOK_SRC),
            )
            self._kern_wd_i8 = mx.fast.metal_kernel(
                name=f"sph3_27b_wd_i8_{self.D_FFN}_{self.D_MODEL}",
                input_names=["c_in", "w_i8", "gam"],
                output_names=["out_part"],
                source=wd_repl(_METAL_WDOWN_I8_SRC),
            )
            self._kern_wd2_i8 = mx.fast.metal_kernel(
                name=f"sph3_27b_wd2_i8_{self.D_FFN}_{self.D_MODEL}",
                input_names=["c_in", "w_i8", "gam"],
                output_names=["out_part"],
                source=wd_repl(_METAL_WDOWN_I8_2TOK_SRC),
            )
            self._kern_dn1 = mx.fast.metal_kernel(
                name="sph3_27b_dn_step1",
                input_names=["S0", "qr", "kr", "vr", "dec", "bet"],
                output_names=["S_out", "ot_out"],
                source=_METAL_DN_STEP1_SRC,
            )
            self._kern_dn2 = mx.fast.metal_kernel(
                name=f"sph3_27b_dn_verify2_h{self.DN_VAL_HEADS}",
                input_names=["S0", "qr", "kr", "vr", "dec", "bet"],
                output_names=["S_out", "ot_out"],
                source=_METAL_DN_VERIFY2_SRC.replace("DN_VH", str(self.DN_VAL_HEADS)),
            )

            # @mx.compile fused subgraphs (cuts ~1000 Python dispatches/step!)
            rms_eps = self.RMS_EPS
            d_ffn = self.D_FFN
            full_o = self.FULL_O_DIM
            n_ah, n_kv, a_hd = self.N_ATTN_HEADS, self.N_KV_HEADS, self.ATTN_HD
            rot_d = self.ROTARY_DIM
            half_r = rot_d // 2
            dn_qkv, dn_q, dn_k = self.DN_QKV_DIM, self.DN_Q_DIM, self.DN_K_DIM
            dn_kh, dn_vh, dn_hd, dn_rep, dn_qs = self.DN_KEY_HEADS, self.DN_VAL_HEADS, self.DN_HD, self.DN_GQA_REP, self.DN_Q_SCALE

            @mx.compile
            def _rms_rot64(h, w_ln, h64):
                x = mx.fast.rms_norm(h, w_ln, rms_eps)
                xh = x.astype(mx.float16)
                xr = mx.matmul(xh.reshape(-1, 64), h64).reshape(xh.shape)
                return x, xr

            @mx.compile
            def _rot64_only(x, h64):
                xh = x.astype(mx.float16)
                return mx.matmul(xh.reshape(-1, 64), h64).reshape(xh.shape)

            @mx.compile
            def _swiglu_act(gu):
                g1 = gu[..., :d_ffn].astype(mx.float32)
                u1 = gu[..., d_ffn:].astype(mx.float32)
                return (g1 * mx.sigmoid(g1) * u1).astype(mx.float16)

            @mx.compile
            def _fullattn_qkv_prep(qkv, qn, kn, cos_p, sin_p):
                Kt = qkv.shape[1]
                qg = qkv[..., :2 * full_o].reshape(1, Kt, n_ah, 2 * a_hd)
                q = mx.fast.rms_norm(qg[..., :a_hd], qn, rms_eps).transpose(0, 2, 1, 3)
                ga = mx.sigmoid(qg[..., a_hd:].reshape(1, Kt, full_o))
                k = mx.fast.rms_norm(qkv[..., 2 * full_o:2 * full_o + n_kv * a_hd].reshape(1, Kt, n_kv, a_hd), kn, rms_eps).transpose(0, 2, 1, 3)
                v = qkv[..., 2 * full_o + n_kv * a_hd:].reshape(1, Kt, n_kv, a_hd).transpose(0, 2, 1, 3)
                qr, qn_p = q[..., :rot_d], q[..., rot_d:]
                kr, kn_p = k[..., :rot_d], k[..., rot_d:]
                qr = qr * cos_p + mx.concatenate([-qr[..., half_r:], qr[..., :half_r]], axis=-1) * sin_p
                kr = kr * cos_p + mx.concatenate([-kr[..., half_r:], kr[..., :half_r]], axis=-1) * sin_p
                return mx.concatenate([qr, qn_p], axis=-1).astype(mx.float16), mx.concatenate([kr, kn_p], axis=-1).astype(mx.float16), v, ga

            @mx.compile
            def _dn_prep_k(qkvz, ab, ch0, cw, dt_b, neg_exp_A):
                Kt = qkvz.shape[1]
                qkv = qkvz[:, :, :dn_qkv]
                z = qkvz[:, :, dn_qkv:].reshape(1, Kt, dn_vh, dn_hd)
                a_raw = ab[:, :, :dn_vh].astype(mx.float32)
                b_raw = ab[:, :, dn_vh:].astype(mx.float32)
                xp = mx.concatenate([ch0, qkv], axis=1)
                co = (
                    xp[:, 0:Kt] * cw[:, 0][None, None, :]
                    + xp[:, 1:Kt + 1] * cw[:, 1][None, None, :]
                    + xp[:, 2:Kt + 2] * cw[:, 2][None, None, :]
                    + xp[:, 3:Kt + 3] * cw[:, 3][None, None, :]
                )
                ca = co * mx.sigmoid(co)
                qr = mx.repeat(ca[:, :, :dn_q].reshape(1, Kt, dn_kh, 1, dn_hd).astype(mx.float32), dn_rep, axis=3).reshape(1, Kt, dn_vh, dn_hd)
                kr = mx.repeat(ca[:, :, dn_q:dn_q + dn_k].reshape(1, Kt, dn_kh, 1, dn_hd).astype(mx.float32), dn_rep, axis=3).reshape(1, Kt, dn_vh, dn_hd)
                vr = ca[:, :, dn_q + dn_k:].reshape(1, Kt, dn_vh, dn_hd).astype(mx.float32)
                qr = qr * mx.rsqrt(mx.sum(qr * qr, axis=-1, keepdims=True) + rms_eps) * dn_qs
                kr = kr * mx.rsqrt(mx.sum(kr * kr, axis=-1, keepdims=True) + rms_eps)
                xsp = a_raw + dt_b[None, :, :]
                sp_v = mx.maximum(xsp, 0.0) + mx.log1p(mx.exp(-mx.abs(xsp)))
                dec = mx.exp(neg_exp_A[None, :, :] * sp_v)
                bet = mx.sigmoid(b_raw)
                return qr, kr, vr, dec, bet, z, xp

            @mx.compile
            def _dn_post_k(ot, z, la_n):
                Kt = ot.shape[1]
                normed = mx.fast.rms_norm(ot, la_n, rms_eps)
                zf = z.astype(mx.float32)
                return (normed * (zf * mx.sigmoid(zf))).astype(mx.float16).reshape(1, Kt, full_o)

            @mx.compile
            def _fullattn_kv_only_prep(kv, kn, cos_p, sin_p):
                Kt = kv.shape[1]
                k = mx.fast.rms_norm(kv[..., :n_kv * a_hd].reshape(1, Kt, n_kv, a_hd), kn, rms_eps).transpose(0, 2, 1, 3)
                v = kv[..., n_kv * a_hd:].reshape(1, Kt, n_kv, a_hd).transpose(0, 2, 1, 3)
                kr, kn_p = k[..., :rot_d], k[..., rot_d:]
                kr = kr * cos_p + mx.concatenate([-kr[..., half_r:], kr[..., :half_r]], axis=-1) * sin_p
                return mx.concatenate([kr, kn_p], axis=-1).astype(mx.float16), v

            @mx.compile
            def _fullattn_q_only_prep(qg_flat, qn, cos_p, sin_p):
                Kt = qg_flat.shape[1]
                qg = qg_flat.reshape(1, Kt, n_ah, 2 * a_hd)
                q = mx.fast.rms_norm(qg[..., :a_hd], qn, rms_eps).transpose(0, 2, 1, 3)
                ga = mx.sigmoid(qg[..., a_hd:].reshape(1, Kt, full_o))
                qr, qn_p = q[..., :rot_d], q[..., rot_d:]
                qr = qr * cos_p + mx.concatenate([-qr[..., half_r:], qr[..., :half_r]], axis=-1) * sin_p
                return mx.concatenate([qr, qn_p], axis=-1).astype(mx.float16), ga

            @mx.compile
            def _dn_prep_prefill_k(qkvz, ab, ch0, cw, dt_b, neg_exp_A):
                Kt = qkvz.shape[1]
                qkv = qkvz[:, :, :dn_qkv]
                z = qkvz[:, :, dn_qkv:].reshape(1, Kt, dn_vh, dn_hd)
                a_raw = ab[:, :, :dn_vh].astype(mx.float32)
                b_raw = ab[:, :, dn_vh:].astype(mx.float32)
                xp = mx.concatenate([ch0, qkv], axis=1)
                co = (
                    xp[:, 0:Kt] * cw[:, 0][None, None, :]
                    + xp[:, 1:Kt + 1] * cw[:, 1][None, None, :]
                    + xp[:, 2:Kt + 2] * cw[:, 2][None, None, :]
                    + xp[:, 3:Kt + 3] * cw[:, 3][None, None, :]
                )
                ca = co * mx.sigmoid(co)
                # Keep `qr_kh, kr_kh` at `dn_kh=16` heads (3x fewer matmuls for `kk, qk` in WY-DeltaNet!)
                qr_kh = ca[:, :, :dn_q].reshape(1, Kt, dn_kh, dn_hd).astype(mx.float32)
                kr_kh = ca[:, :, dn_q:dn_q + dn_k].reshape(1, Kt, dn_kh, dn_hd).astype(mx.float32)
                vr = ca[:, :, dn_q + dn_k:].reshape(1, Kt, dn_vh, dn_hd).astype(mx.float32)
                qr_kh = qr_kh * mx.rsqrt(mx.sum(qr_kh * qr_kh, axis=-1, keepdims=True) + rms_eps) * dn_qs
                kr_kh = kr_kh * mx.rsqrt(mx.sum(kr_kh * kr_kh, axis=-1, keepdims=True) + rms_eps)
                xsp = a_raw + dt_b[None, :, :]
                sp_v = mx.maximum(xsp, 0.0) + mx.log1p(mx.exp(-mx.abs(xsp)))
                g_log = neg_exp_A[None, :, :] * sp_v
                bet = mx.sigmoid(b_raw)
                return qr_kh, kr_kh, vr, g_log, bet, z, xp

            _wy_tril_strict = mx.array(np.tril(np.ones((64, 64), dtype=bool), k=-1))
            _wy_tril_incl = mx.array(np.tril(np.ones((64, 64), dtype=bool), k=0))
            _wy_eye2 = mx.eye(2, dtype=mx.float32)
            _wy_eye64 = mx.eye(64, dtype=mx.float32)
            mx.eval(_wy_tril_strict, _wy_tril_incl, _wy_eye2, _wy_eye64)
            _wy_compiled_cache: dict[int, Any] = {}

            def _get_wy_chunk_fn(nc: int):
                fn = _wy_compiled_cache.get(nc)
                if fn is not None:
                    return fn

                @mx.compile
                def _wy_run(q_kh, k_kh, v_vh, g_vh, b_vh, S0):
                    # q_kh, k_kh: [1, nc*64, dn_kh, 128]; v_vh: [1, nc*64, dn_vh, 128]
                    # g_vh, b_vh: [1, nc*64, dn_vh]; S0: [1, dn_vh, 128, 128]
                    C = 64
                    qc_kh = q_kh[0].transpose(1, 0, 2).reshape(dn_kh, nc, C, dn_hd)
                    kc_kh = k_kh[0].transpose(1, 0, 2).reshape(dn_kh, nc, C, dn_hd)
                    vc = v_vh[0].transpose(1, 0, 2).reshape(dn_vh, nc, C, dn_hd)
                    gc = g_vh[0].transpose(1, 0).reshape(dn_vh, nc, C)
                    bc = b_vh[0].transpose(1, 0).reshape(dn_vh, nc, C)

                    g_cum = mx.cumsum(gc, axis=-1)
                    g_diff = g_cum[..., :, None] - g_cum[..., None, :]
                    decay = mx.where(_wy_tril_incl, mx.exp(mx.minimum(g_diff, 0.0)), 0.0)

                    # 3x fewer matmuls: compute `kk` and `qk` on `dn_kh=16` heads, then broadcast to `dn_vh=48`!
                    kk_kh = mx.matmul(kc_kh, kc_kh.swapaxes(-1, -2))
                    qk_kh = mx.matmul(qc_kh, kc_kh.swapaxes(-1, -2))
                    kk = mx.repeat(kk_kh, dn_rep, axis=0)
                    qk = mx.repeat(qk_kh, dn_rep, axis=0) * decay

                    A = mx.where(_wy_tril_strict, (bc[..., None] * decay) * kk, 0.0)
                    M = _wy_eye64 + A  # [dn_vh, nc, 64, 64]

                    # 100% GPU-native exact recursive 2x2 Block-Schur inversion of unit lower-tri 64x64 M
                    # (0 CPU roundtrips, strided ::(nb+1) diagonal slice -> fully fusible in @mx.compile!)
                    M_blk2 = M.reshape(dn_vh, nc, 32, 2, 32, 2).transpose(0, 1, 2, 4, 3, 5).reshape(dn_vh, nc, 1024, 2, 2)
                    diag2 = M_blk2[:, :, ::33, :, :]
                    inv = 2.0 * _wy_eye2 - diag2  # [dn_vh, nc, 32, 2, 2]
                    for b_sz in (2, 4, 8, 16, 32):
                        nb = 64 // (2 * b_sz)
                        inv_pair = inv.reshape(dn_vh, nc, nb, 2, b_sz, b_sz)
                        L11_i = inv_pair[:, :, :, 0, :, :]
                        L22_i = inv_pair[:, :, :, 1, :, :]
                        M_pair = M.reshape(dn_vh, nc, nb, 2, b_sz, nb, 2, b_sz).transpose(0, 1, 2, 5, 3, 6, 4, 7)
                        L21 = M_pair.reshape(dn_vh, nc, nb * nb, 2, 2, b_sz, b_sz)[:, :, ::(nb + 1), 1, 0, :, :]
                        off = -mx.matmul(mx.matmul(L22_i, L21), L11_i)
                        top = mx.concatenate([L11_i, mx.zeros_like(L11_i)], axis=-1)
                        bot = mx.concatenate([off, L22_i], axis=-1)
                        inv = mx.concatenate([top, bot], axis=-2)
                    M_inv = inv[:, :, 0, :, :]  # [dn_vh, nc, 64, 64]

                    kc = mx.repeat(kc_kh, dn_rep, axis=0)
                    qc = mx.repeat(qc_kh, dn_rep, axis=0)
                    exp_g = mx.exp(g_cum)[..., None]
                    rhs = mx.concatenate([vc * bc[..., None], kc * (bc[..., None] * exp_g)], axis=-1)
                    uv_wy = mx.matmul(M_inv, rhs)
                    v_wy = uv_wy[..., :dn_hd]
                    k_wy = uv_wy[..., dn_hd:]

                    g_last = g_cum[..., -1:]
                    exp_g_last = mx.exp(g_last)[..., None]
                    k_dec_t = (kc * mx.exp(mx.minimum(g_last - g_cum, 0.0))[..., None]).swapaxes(-1, -2)
                    q_exp = qc * exp_g

                    S = S0[0]  # [dn_vh, 128, 128]
                    out_chunks = []
                    for ci in range(nc):
                        v_corr = v_wy[:, ci] - mx.matmul(k_wy[:, ci], S)
                        oc = mx.matmul(qk[:, ci], v_corr) + mx.matmul(q_exp[:, ci], S)
                        S = S * exp_g_last[:, ci] + mx.matmul(k_dec_t[:, ci], v_corr)
                        out_chunks.append(oc)
                    outs = mx.concatenate(out_chunks, axis=1).transpose(1, 0, 2)[None, :, :, :]  # [1, nc*64, dn_vh, 128]
                    return outs, S[None, :, :, :]

                _wy_compiled_cache[nc] = _wy_run
                return _wy_run

            def _dn_prefill_wy(q_kh, k_kh, v_vh, g_vh, b_vh, S0):
                Tc = int(v_vh.shape[1])
                pad = (64 - (Tc % 64)) % 64
                if pad > 0:
                    q_kh = mx.concatenate([q_kh, mx.zeros((1, pad, dn_kh, dn_hd), dtype=mx.float32)], axis=1)
                    k_kh = mx.concatenate([k_kh, mx.zeros((1, pad, dn_kh, dn_hd), dtype=mx.float32)], axis=1)
                    v_vh = mx.concatenate([v_vh, mx.zeros((1, pad, dn_vh, dn_hd), dtype=mx.float32)], axis=1)
                    g_vh = mx.concatenate([g_vh, mx.zeros((1, pad, dn_vh), dtype=mx.float32)], axis=1)
                    b_vh = mx.concatenate([b_vh, mx.zeros((1, pad, dn_vh), dtype=mx.float32)], axis=1)
                nc = (Tc + pad) // 64
                outs_pad, S_out = _get_wy_chunk_fn(nc)(q_kh, k_kh, v_vh, g_vh, b_vh, S0)
                return (outs_pad[:, :Tc, :, :] if pad > 0 else outs_pad), S_out

            self._rms_rot64 = _rms_rot64
            self._rot64_only = _rot64_only
            self._swiglu_act = _swiglu_act
            self._fullattn_qkv_prep = _fullattn_qkv_prep
            self._fullattn_kv_only_prep = _fullattn_kv_only_prep
            self._fullattn_q_only_prep = _fullattn_q_only_prep
            self._dn_prep_k = _dn_prep_k
            self._dn_prep_prefill_k = _dn_prep_prefill_k
            self._dn_prefill_wy = _dn_prefill_wy
            self._dn_post_k = _dn_post_k

            def read_raw(name: str, dt=mx.float32):
                e = toc[name]
                f.seek(data_base + e["offset"])
                arr = np.frombuffer(f.read(e["nbytes"]), dtype=np.float32).copy().reshape(e["shape"])
                a = mx.array(arr).astype(dt)
                mx.eval(a)
                return a

            def _read_q_group(g_names: list[str], fmt: str):
                u_parts, s_parts = [], []
                for nm in g_names:
                    e = toc[nm]
                    R_s, C_s = e["stored_shape"]
                    f.seek(data_base + e["off_w"])
                    if fmt == "sph3_i8_fp16":
                        u_parts.append(np.frombuffer(f.read(e["len_w"]), dtype=np.int8).copy().reshape(R_s, C_s))
                    else:
                        u_parts.append(np.frombuffer(f.read(e["len_w"]), dtype=np.uint32).copy().reshape(R_s, C_s // 8))
                    f.seek(data_base + e["off_sc"])
                    s_parts.append(np.frombuffer(f.read(e["len_sc"]), dtype=np.float16).copy().reshape(R_s, C_s // 64))
                w_mx = mx.array(np.concatenate(u_parts, axis=0) if len(u_parts) > 1 else u_parts[0])
                sc_mx = mx.array(np.concatenate(s_parts, axis=0) if len(s_parts) > 1 else s_parts[0], dtype=mx.float16)
                mx.eval(w_mx, sc_mx)
                return {"fmt": "i8" if fmt == "sph3_i8_fp16" else "u4", "w": w_mx, "sc": sc_mx}

            def read_q(names: list[str]):
                groups: list[tuple[str, list[str]]] = []
                for nm in names:
                    fmt = toc[nm]["fmt"]
                    if groups and groups[-1][0] == fmt:
                        groups[-1][1].append(nm)
                    else:
                        groups.append((fmt, [nm]))
                if len(groups) == 1:
                    return _read_q_group(groups[0][1], groups[0][0])
                return {"fmt": "mixed", "parts": [_read_q_group(gn, gf) for gf, gn in groups]}

            print(f"[METAL-27B] Loading {sph_path.name} ({sph_path.stat().st_size/(1024**3):.3f} GiB) into Unified Memory...", flush=True)
            self.embed_q = read_q(["embed_tokens"])
            self.lm_head_q = read_q(["lm_head"])
            self.final_ln = read_raw("final_ln", mx.float32)

            self.layers: list[dict[str, Any]] = []
            for l in range(self.N_LAYERS):
                is_full = (l in self.FULL_LAYERS)
                lp: dict[str, Any] = {
                    "is_full": is_full,
                    "in_ln": read_raw(f"L{l}.in_ln"),
                    "po_ln": read_raw(f"L{l}.po_ln"),
                    "w_gu": read_q([f"L{l}.wg", f"L{l}.wu"]),
                    "wd": read_q([f"L{l}.wd"]),
                }
                if is_full:
                    lp.update({
                        "qn": read_raw(f"L{l}.qn"),
                        "kn": read_raw(f"L{l}.kn"),
                        "w_qkv": read_q([f"L{l}.wq", f"L{l}.wk", f"L{l}.wv"]),
                        "wo": read_q([f"L{l}.wo"]),
                    })
                else:
                    a_log = read_raw(f"L{l}.A_log")
                    w_ab = mx.concatenate([read_raw(f"L{l}.wa"), read_raw(f"L{l}.wb")], axis=0)
                    mx.eval(w_ab)
                    lp.update({
                        "w_qkvz": read_q([f"L{l}.wqkv", f"L{l}.wz"]),
                        "w_ab_T": w_ab.T.astype(mx.float16),
                        "wout": read_q([f"L{l}.wout"]),
                        "cw": read_raw(f"L{l}.conv_w", mx.float16),
                        "neg_exp_A": (-mx.exp(a_log))[None, :],
                        "dt_b": read_raw(f"L{l}.dt_bias")[None, :],
                        "la_n": read_raw(f"L{l}.la_n"),
                    })
                self.layers.append(lp)

        self.mtp = None
        self.mtp_emb_first = True
        self.mtp_rope_offset = 0
        if mtp_path is not None and mtp_path.exists():
            self._load_mtp(mtp_path)

        gc.collect()
        mx.clear_cache()
        act_gib = mx.get_active_memory() / (1024**3)
        self.resident_gib = act_gib
        print(f"[METAL-27B READY in {time.time()-t0:.1f}s] Active Unified Memory = {act_gib:.3f} GiB (MTP={self.mtp is not None})", flush=True)

    def _build_rope_tables(self, max_seq: int):
        mx = self.mx
        inv_f64 = 1.0 / (self.ROPE_BASE ** (np.arange(0, self.ROTARY_DIM, 2, dtype=np.float64) / self.ROTARY_DIM))
        ang = np.remainder(np.outer(np.arange(max_seq, dtype=np.float64), inv_f64), 2.0 * math.pi)
        emb = np.concatenate([ang, ang], axis=-1)
        c = mx.array(np.cos(emb).astype(np.float32))
        s = mx.array(np.sin(emb).astype(np.float32))
        mx.eval(c, s)
        return c, s

    def _load_mtp(self, mtp_path: Path) -> None:
        mx = self.mx
        with mtp_path.open("rb") as f:
            magic = f.read(8)
            ver, hlen = struct.unpack("<II", f.read(8))
            assert magic == SPH3_MAGIC and ver == 3
            hdr = json.loads(f.read(hlen).decode("utf-8"))
            dbase = 16 + hlen
            toc = {e["name"]: e for e in hdr["toc"]}
            self.mtp_emb_first = bool(hdr.get("emb_first", True))
            self.mtp_rope_offset = int(hdr.get("rope_offset", 0))

            def r_raw(nm: str):
                e = toc[nm]
                f.seek(dbase + e["offset"])
                a = mx.array(np.frombuffer(f.read(e["nbytes"]), dtype=np.float32).copy().reshape(e["shape"]))
                mx.eval(a)
                return a

            def r_q(names: list[str]):
                us, ss = [], []
                fmt0 = toc[names[0]]["fmt"]
                for nm in names:
                    e = toc[nm]
                    assert e["fmt"] == fmt0, f"Mixed MTP fmt in {names}"
                    R_s, C_s = e["stored_shape"]
                    f.seek(dbase + e["off_w"])
                    if fmt0 == "sph3_i8_fp16":
                        us.append(np.frombuffer(f.read(e["len_w"]), dtype=np.int8).copy().reshape(R_s, C_s))
                    else:
                        us.append(np.frombuffer(f.read(e["len_w"]), dtype=np.uint32).copy().reshape(R_s, C_s // 8))
                    f.seek(dbase + e["off_sc"])
                    ss.append(np.frombuffer(f.read(e["len_sc"]), dtype=np.float16).copy().reshape(R_s, C_s // 64))
                w = mx.array(np.concatenate(us, axis=0) if len(us) > 1 else us[0])
                s = mx.array(np.concatenate(ss, axis=0) if len(ss) > 1 else ss[0], dtype=mx.float16)
                mx.eval(w, s)
                return {"fmt": "i8" if fmt0 == "sph3_i8_fp16" else "u4", "w": w, "sc": s}

            self.mtp = {
                "pre_e": r_raw("mtp.pre_fc_norm_embedding"),
                "pre_h": r_raw("mtp.pre_fc_norm_hidden"),
                "in_ln": r_raw("mtp.in_ln"),
                "po_ln": r_raw("mtp.po_ln"),
                "qn": r_raw("mtp.qn"),
                "kn": r_raw("mtp.kn"),
                "norm": r_raw("mtp.norm"),
                "fc": r_q(["mtp.fc"]),
                "w_qkv": r_q(["mtp.wq", "mtp.wk", "mtp.wv"]),
                "wo": r_q(["mtp.wo"]),
                "w_gu": r_q(["mtp.wg", "mtp.wu"]),
                "wd": r_q(["mtp.wd"]),
            }

    def _dequant_rows(self, w_arr, sc_f16, fmt: str = "u4"):
        mx = self.mx
        if fmt == "i8":
            R, C = int(w_arr.shape[0]), int(w_arr.shape[1])
            return (w_arr.reshape(R, C // 64, 64).astype(mx.float32) * (sc_f16.astype(mx.float32)[..., None] * (1.0 / 127.0))).astype(mx.float16).reshape(R, C)
        R, cw = int(w_arr.shape[0]), int(w_arr.shape[1])
        C = cw * 8
        shifts = mx.array([0, 4, 8, 12, 16, 20, 24, 28], dtype=mx.uint32)
        nib = ((w_arr[..., None] >> shifts) & mx.array(0xF, dtype=mx.uint32)).reshape(R, C // 64, 64)
        return (mx.take(self.lut16_mx, nib.astype(mx.int32), axis=0) * sc_f16[..., None]).reshape(R, C)

    def embed_lookup(self, idx_arr):
        flat = idx_arr.reshape(-1)
        rot = self._dequant_rows(self.embed_q["w"][flat], self.embed_q["sc"][flat], self.embed_q.get("fmt", "u4"))
        return self._rot64_only(rot, self.h64_mx).reshape(*idx_arr.shape, self.D_MODEL)

    def qmm(self, xr, qspec):
        mx = self.mx
        fmt = qspec.get("fmt", "u4")
        if fmt == "mixed":
            return mx.concatenate([self.qmm(xr, p) for p in qspec["parts"]], axis=-1)
        orig = xr.shape
        C = int(orig[-1])
        M = int(xr.size // C)
        xh = xr.reshape(M, C).astype(mx.float16)
        R = int(qspec["w"].shape[0])
        ktbl = self._kern_tiled_i8 if fmt == "i8" else self._kern_tiled
        if (C, M) in ktbl:
            gx = ((R + 7) // 8) * 32
            tg_y = 8 if fmt == "i8" else 4
            y = ktbl[(C, M)](
                inputs=[xh, qspec["w"], qspec["sc"]],
                grid=(gx, tg_y, 1), threadgroup=(32, tg_y, 1),
                output_shapes=[(M, R)], output_dtypes=[mx.float16],
            )[0]
        else:
            if R <= 32768:
                y = mx.matmul(xh, self._dequant_rows(qspec["w"], qspec["sc"], fmt).T)
            else:
                parts = [mx.matmul(xh, self._dequant_rows(qspec["w"][r0:min(R, r0+32768)], qspec["sc"][r0:min(R, r0+32768)], fmt).T) for r0 in range(0, R, 32768)]
                y = mx.concatenate(parts, axis=-1)
        return y.reshape(*orig[:-1], R)

    def wdown(self, c_act, wd_spec):
        mx = self.mx
        fmt = wd_spec.get("fmt", "u4")
        if c_act.size == self.D_FFN:
            k1 = self._kern_wd_i8 if fmt == "i8" else self._kern_wd
            parts = k1(
                inputs=[c_act.reshape(1, self.D_FFN), wd_spec["w"], wd_spec["sc"]],
                grid=((self.D_MODEL // 64) * 256, 4, 1), threadgroup=(256, 1, 1),
                output_shapes=[(4, self.D_MODEL)], output_dtypes=[mx.float32],
            )[0]
            return self._rot64_only(mx.sum(parts, axis=0, keepdims=True), self.h64_mx).reshape(*c_act.shape[:-1], self.D_MODEL)
        if c_act.size == 2 * self.D_FFN:
            k2 = self._kern_wd2_i8 if fmt == "i8" else self._kern_wd2
            parts = k2(
                inputs=[c_act.reshape(2, self.D_FFN), wd_spec["w"], wd_spec["sc"]],
                grid=((self.D_MODEL // 64) * 256, 4, 1), threadgroup=(256, 1, 1),
                output_shapes=[(4, 2, self.D_MODEL)], output_dtypes=[mx.float32],
            )[0]
            return self._rot64_only(mx.sum(parts, axis=0), self.h64_mx).reshape(*c_act.shape[:-1], self.D_MODEL)
        orig = c_act.shape
        M = int(c_act.size // self.D_FFN)
        y_h = mx.matmul(c_act.reshape(M, self.D_FFN).astype(mx.float16), self._dequant_rows(wd_spec["w"], wd_spec["sc"], fmt))
        return self._rot64_only(y_h, self.h64_mx).reshape(*orig[:-1], self.D_MODEL)

    @staticmethod
    def _slice_qspec_rows(qspec: dict[str, Any], r0: int, r1: int) -> dict[str, Any]:
        """Zero-copy row slice `[r0:r1]` compatible with raw `07`, swizzled `49_turbo_v5`, and `mixed` qspecs."""
        fmt = qspec.get("fmt", "u4")
        if fmt == "mixed":
            parts = []
            cur = 0
            for p in qspec["parts"]:
                pr = int(p["r_orig"] if p.get("swz8") else p["w"].shape[0])
                a = max(0, r0 - cur)
                b = min(pr, r1 - cur)
                if b > a:
                    parts.append(Cuckoo27BMetalEngine._slice_qspec_rows(p, a, b))
                cur += pr
            return parts[0] if len(parts) == 1 else {"fmt": "mixed", "parts": parts}
        if qspec.get("swz8"):
            assert (r0 % 8 == 0), f"swz8 row slice requires r0 % 8 == 0, got {r0}"
            rb0 = r0 // 8
            rb1 = (r1 + 7) // 8
            return {
                **qspec,
                "w_swz": qspec["w_swz"][rb0:rb1],
                "sc_swz": qspec["sc_swz"][rb0:rb1],
                "r_orig": r1 - r0,
            }
        return {**qspec, "w": qspec["w"][r0:r1], "sc": qspec["sc"][r0:r1]}

    def _prefill_chunked(
        self, pids: list[int], k_flat, v_flat, max_seq: int, dn_S, dn_c, cos_tbl, sin_tbl,
        chunk: int = 256, return_all_h: bool = False, kv_layers=None, mtp_window: int | None = None,
    ):
        mx = self.mx
        Tp = len(pids)
        h_parts = []
        h_base = (mx.arange(self.N_KV_HEADS, dtype=mx.int32) * max_seq)[:, None]
        q_rows = 2 * self.FULL_O_DIM
        kv_rows = 2 * self.N_KV_HEADS * self.ATTN_HD
        for c0 in range(0, Tp, chunk):
            c1 = min(Tp, c0 + chunk)
            Tc = c1 - c0
            h = self.embed_lookup(mx.array(pids[c0:c1], dtype=mx.int32))[None, :, :]
            cp = cos_tbl[c0:c1][None, None, :, :]
            sp = sin_tbl[c0:c1][None, None, :, :]
            fidx = (h_base + mx.arange(c0, c1, dtype=mx.int32)[None, :]).reshape(-1)
            fi = di = 0
            last_layer_idx = self.N_LAYERS - 1
            for l_idx, lp in enumerate(self.layers):
                x, xr = self._rms_rot64(h, lp["in_ln"], self.h64_mx)
                if lp["is_full"]:
                    # Exact M103 on final layer L63:
                    #   - When `not return_all_h`: skip Q/SDPA/O/MLP on all `0..Tp-2`, run ONLY on `Tp-1` (`KLD = 0.000000`!).
                    #   - When `return_all_h` with `mtp_window`: skip Q/SDPA/O/MLP on chunks strictly before `Tp - mtp_window`.
                    l63_kv_only = (
                        l_idx == last_layer_idx
                        and (
                            (not return_all_h)
                            or (mtp_window is not None and c1 <= max(0, Tp - mtp_window))
                        )
                    )
                    if l63_kv_only:
                        wk_wv = self._slice_qspec_rows(lp["w_qkv"], q_rows, q_rows + kv_rows)
                        k, v = self._fullattn_kv_only_prep(self.qmm(xr, wk_wv), lp["kn"], cp, sp)
                        if not return_all_h and c1 == Tp:
                            # Final chunk of L63 without MTP: commit 0..Tc-2, attend ONLY last token `Tc-1`!
                            wq_spec = self._slice_qspec_rows(lp["w_qkv"], 0, q_rows)
                            q_l, ga_l = self._fullattn_q_only_prep(
                                self.qmm(xr[:, -1:, :], wq_spec), lp["qn"], cp[:, :, -1:, :], sp[:, :, -1:, :]
                            )
                            if kv_layers is not None:
                                if Tc > 1:
                                    kv_layers[fi].append_prefill_chunk(k[0][:, :-1, :], v[0][:, :-1, :])
                                att_l = kv_layers[fi].attend_with_staged(q_l, k[0][:, -1:, :], v[0][:, -1:, :], force_exact=True)
                                kv_layers[fi].commit_tokens(k[0][:, -1:, :], v[0][:, -1:, :], 1)
                            else:
                                k_flat[fi][fidx] = k.reshape(-1, self.ATTN_HD)
                                v_flat[fi][fidx] = v.reshape(-1, self.ATTN_HD)
                                kv_k_v = k_flat[fi].reshape(1, self.N_KV_HEADS, max_seq, self.ATTN_HD)[:, :, :c1, :]
                                kv_v_v = v_flat[fi].reshape(1, self.N_KV_HEADS, max_seq, self.ATTN_HD)[:, :, :c1, :]
                                att_l = mx.fast.scaled_dot_product_attention(q_l, kv_k_v, kv_v_v, scale=self.ATTN_SCALE, mask=None)
                            att_l = att_l.transpose(0, 2, 1, 3).reshape(1, 1, self.FULL_O_DIM) * ga_l
                            h_l = h[:, -1:, :] + self.qmm(self._rot64_only(att_l, self.h64_mx), lp["wo"])
                            _, xfr_l = self._rms_rot64(h_l, lp["po_ln"], self.h64_mx)
                            h = h_l + self.wdown(self._swiglu_act(self.qmm(xfr_l, lp["w_gu"])), lp["wd"])
                            fi += 1
                            continue
                        # Non-final chunk of L63 (only KV cache needed!):
                        if kv_layers is not None:
                            kv_layers[fi].append_prefill_chunk(k[0], v[0])
                        else:
                            k_flat[fi][fidx] = k.reshape(-1, self.ATTN_HD)
                            v_flat[fi][fidx] = v.reshape(-1, self.ATTN_HD)
                        fi += 1
                        continue

                    q, k, v, ga = self._fullattn_qkv_prep(self.qmm(xr, lp["w_qkv"]), lp["qn"], lp["kn"], cp, sp)
                    if kv_layers is not None:
                        att = kv_layers[fi].prefill_attend_chunk(q, k[0], v[0], exact_tail=((Tp - c1) < 64))
                        kv_layers[fi].append_prefill_chunk(k[0], v[0])
                    else:
                        k_flat[fi][fidx] = k.reshape(-1, self.ATTN_HD)
                        v_flat[fi][fidx] = v.reshape(-1, self.ATTN_HD)
                        kv_k_v = k_flat[fi].reshape(1, self.N_KV_HEADS, max_seq, self.ATTN_HD)[:, :, :c1, :]
                        kv_v_v = v_flat[fi].reshape(1, self.N_KV_HEADS, max_seq, self.ATTN_HD)[:, :, :c1, :]
                        if c0 == 0:
                            att = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.ATTN_SCALE, mask="causal" if Tc > 1 else None)
                        else:
                            q_pos = mx.arange(c0, c1, dtype=mx.int32)[:, None]
                            k_pos = mx.arange(c1, dtype=mx.int32)[None, :]
                            m_c = mx.where(k_pos <= q_pos, mx.array(0.0, dtype=mx.float16), mx.array(-60000.0, dtype=mx.float16))[None, None, :, :]
                            att = mx.fast.scaled_dot_product_attention(q, kv_k_v, kv_v_v, scale=self.ATTN_SCALE, mask=m_c)
                    att = att.transpose(0, 2, 1, 3).reshape(1, Tc, self.FULL_O_DIM) * ga
                    y_a = self.qmm(self._rot64_only(att, self.h64_mx), lp["wo"])
                    fi += 1
                else:
                    qkvz = self.qmm(xr, lp["w_qkvz"])
                    ab = mx.matmul(x.astype(mx.float16), lp["w_ab_T"])
                    if Tc <= 8:
                        qr, kr, vr, dec, bet, z, xp = self._dn_prep_k(qkvz, ab, dn_c[di], lp["cw"], lp["dt_b"], lp["neg_exp_A"])
                        dn_c[di] = xp[:, Tc:Tc + 3, :]
                        S_cur = dn_S[di]
                        ots = []
                        for t_i in range(Tc):
                            S_cur, ot_t = self._kern_dn1(
                                inputs=[S_cur, qr[:, t_i], kr[:, t_i], vr[:, t_i], dec[:, t_i], bet[:, t_i]],
                                grid=(4 * 128, self.DN_VAL_HEADS, 1), threadgroup=(128, 1, 1),
                                output_shapes=[(1, self.DN_VAL_HEADS, self.DN_HD, self.DN_HD), (1, self.DN_VAL_HEADS, self.DN_HD)],
                                output_dtypes=[mx.float32, mx.float32],
                            )
                            ots.append(ot_t)
                        dn_S[di] = S_cur
                        ot_all = mx.stack(ots, axis=1)
                    else:
                        # P0.1: 100% GPU-native Block-Schur WY-DeltaNet (kills 12,288 serial kernel launches/chunk, KLD=0.000000!)
                        qr_kh, kr_kh, vr, g_log, bet, z, xp = self._dn_prep_prefill_k(
                            qkvz, ab, dn_c[di], lp["cw"], lp["dt_b"], lp["neg_exp_A"]
                        )
                        dn_c[di] = xp[:, Tc:Tc + 3, :]
                        ot_all, dn_S[di] = self._dn_prefill_wy(qr_kh, kr_kh, vr, g_log, bet, dn_S[di])
                    gated = self._dn_post_k(ot_all, z, lp["la_n"])
                    y_a = self.qmm(self._rot64_only(gated, self.h64_mx), lp["wout"])
                    di += 1
                h = h + y_a
                _, xfr = self._rms_rot64(h, lp["po_ln"], self.h64_mx)
                h = h + self.wdown(self._swiglu_act(self.qmm(xfr, lp["w_gu"])), lp["wd"])
            if kv_layers is not None:
                ev_list = [h, dn_S, dn_c, *[kv.k_code for kv in kv_layers], *[kv.rec_k for kv in kv_layers]]
                if kv_layers and kv_layers[0].k_blk_poles is not None:
                    ev_list.extend([kv.k_blk_poles for kv in kv_layers])
                    ev_list.extend([kv.k_tail_buf for kv in kv_layers])
                mx.eval(*ev_list)
            else:
                mx.eval(h, k_flat, v_flat, dn_S, dn_c)
            if return_all_h or c1 == Tp:
                h_parts.append(h)

        h_all = mx.concatenate(h_parts, axis=1) if return_all_h else h_parts[-1]
        _, hlr = self._rms_rot64(h_all[:, -1:, :], self.final_ln, self.h64_mx)
        logits = self.qmm(hlr[:, 0, :], self.lm_head_q)
        mx.eval(logits)
        return logits, h_all

    def _mtp_forward_tiered(self, tok_ids_1d, h_prev_3d, pos_start: int, mtp_kv, cos_tbl, sin_tbl, chunk: int = 256):
        """MTP forward using Spherical TieredKV (exact M103 prefill priming for 262K + 1-2 tok decode!)."""
        mx = self.mx
        mp = self.mtp
        assert mp is not None
        Km = int(tok_ids_1d.shape[0])
        if Km <= 2:
            emb = self.embed_lookup(tok_ids_1d)[None, :, :]
            _, er = self._rms_rot64(emb, mp["pre_e"], self.h64_mx)
            _, hr = self._rms_rot64(h_prev_3d, mp["pre_h"], self.h64_mx)
            fc_in = mx.concatenate([er, hr], axis=-1) if self.mtp_emb_first else mx.concatenate([hr, er], axis=-1)
            u = self.qmm(fc_in, mp["fc"])
            _, xr = self._rms_rot64(u, mp["in_ln"], self.h64_mx)
            r0 = pos_start + self.mtp_rope_offset
            cp = cos_tbl[r0:r0 + Km][None, None, :, :]
            sp = sin_tbl[r0:r0 + Km][None, None, :, :]
            q, k, v, ga = self._fullattn_qkv_prep(self.qmm(xr, mp["w_qkv"]), mp["qn"], mp["kn"], cp, sp)
            att = mtp_kv.attend_with_staged(q, k[0], v[0])
            mtp_kv.commit_tokens(k[0], v[0], Km)
            att = att.transpose(0, 2, 1, 3).reshape(1, Km, self.FULL_O_DIM) * ga
            u = u + self.qmm(self._rot64_only(att, self.h64_mx), mp["wo"])
            _, xfr = self._rms_rot64(u[:, -1:, :], mp["po_ln"], self.h64_mx)
            u_l = u[:, -1:, :] + self.wdown(self._swiglu_act(self.qmm(xfr, mp["w_gu"])), mp["wd"])
            _, hlr = self._rms_rot64(u_l, mp["norm"], self.h64_mx)
            return self.qmm(hlr[:, 0, :], self.lm_head_q)[0]

        # P0.2 Exact M103 chunked prefill priming: ONLY K/V on `0..Km-2`, Q/SDPA(1xKm)/O/MLP ONLY on `Km-1` (`KLD = 0.000000`!)
        q_rows = 2 * self.FULL_O_DIM
        kv_rows = 2 * self.N_KV_HEADS * self.ATTN_HD
        wk_wv = self._slice_qspec_rows(mp["w_qkv"], q_rows, q_rows + kv_rows)
        wq_spec = self._slice_qspec_rows(mp["w_qkv"], 0, q_rows)
        u_last = None
        for c0 in range(0, Km, chunk):
            c1 = min(Km, c0 + chunk)
            Tc = c1 - c0
            emb = self.embed_lookup(tok_ids_1d[c0:c1])[None, :, :]
            _, er = self._rms_rot64(emb, mp["pre_e"], self.h64_mx)
            _, hr = self._rms_rot64(h_prev_3d[:, c0:c1, :], mp["pre_h"], self.h64_mx)
            fc_in = mx.concatenate([er, hr], axis=-1) if self.mtp_emb_first else mx.concatenate([hr, er], axis=-1)
            u = self.qmm(fc_in, mp["fc"])
            _, xr = self._rms_rot64(u, mp["in_ln"], self.h64_mx)
            r0 = pos_start + c0 + self.mtp_rope_offset
            cp = cos_tbl[r0:r0 + Tc][None, None, :, :]
            sp = sin_tbl[r0:r0 + Tc][None, None, :, :]
            k, v = self._fullattn_kv_only_prep(self.qmm(xr, wk_wv), mp["kn"], cp, sp)
            if c1 < Km:
                mtp_kv.append_prefill_chunk(k[0], v[0])
            else:
                if Tc > 1:
                    mtp_kv.append_prefill_chunk(k[0][:, :-1, :], v[0][:, :-1, :])
                q_l, ga_l = self._fullattn_q_only_prep(
                    self.qmm(xr[:, -1:, :], wq_spec), mp["qn"], cp[:, :, -1:, :], sp[:, :, -1:, :]
                )
                att_l = mtp_kv.attend_with_staged(q_l, k[0][:, -1:, :], v[0][:, -1:, :], force_exact=True)
                mtp_kv.commit_tokens(k[0][:, -1:, :], v[0][:, -1:, :], 1)
                att_l = att_l.transpose(0, 2, 1, 3).reshape(1, 1, self.FULL_O_DIM) * ga_l
                u_last = u[:, -1:, :] + self.qmm(self._rot64_only(att_l, self.h64_mx), mp["wo"])
            if mtp_kv.k_blk_poles is not None:
                mx.eval(mtp_kv.k_code, mtp_kv.rec_k, mtp_kv.k_blk_poles, mtp_kv.k_tail_buf)
            else:
                mx.eval(mtp_kv.k_code, mtp_kv.rec_k)
        assert u_last is not None
        _, xfr = self._rms_rot64(u_last, mp["po_ln"], self.h64_mx)
        u_last = u_last + self.wdown(self._swiglu_act(self.qmm(xfr, mp["w_gu"])), mp["wd"])
        _, hlr = self._rms_rot64(u_last, mp["norm"], self.h64_mx)
        return self.qmm(hlr[:, 0, :], self.lm_head_q)[0]

    def _mtp_forward_flat(self, tok_ids_1d, h_prev_3d, pos_start: int, mtp_k_flat, mtp_v_flat, max_seq: int, cos_tbl, sin_tbl):
        mx = self.mx
        mp = self.mtp
        assert mp is not None
        Km = int(tok_ids_1d.shape[0])
        emb = self.embed_lookup(tok_ids_1d)[None, :, :]
        _, er = self._rms_rot64(emb, mp["pre_e"], self.h64_mx)
        _, hr = self._rms_rot64(h_prev_3d, mp["pre_h"], self.h64_mx)
        fc_in = mx.concatenate([er, hr], axis=-1) if self.mtp_emb_first else mx.concatenate([hr, er], axis=-1)
        u = self.qmm(fc_in, mp["fc"])
        _, xr = self._rms_rot64(u, mp["in_ln"], self.h64_mx)
        r0 = pos_start + self.mtp_rope_offset
        cp = cos_tbl[r0:r0 + Km][None, None, :, :]
        sp = sin_tbl[r0:r0 + Km][None, None, :, :]
        h_base = (mx.arange(self.N_KV_HEADS, dtype=mx.int32) * max_seq)[:, None]
        fidx = (h_base + mx.arange(pos_start, pos_start + Km, dtype=mx.int32)[None, :]).reshape(-1)
        tot_k = pos_start + Km
        if Km == 1:
            q, k, v, ga = self._fullattn_qkv_prep(self.qmm(xr, mp["w_qkv"]), mp["qn"], mp["kn"], cp, sp)
            mtp_k_flat[fidx] = k.reshape(-1, self.ATTN_HD)
            mtp_v_flat[fidx] = v.reshape(-1, self.ATTN_HD)
            mk_v = mtp_k_flat.reshape(1, self.N_KV_HEADS, max_seq, self.ATTN_HD)[:, :, :tot_k, :]
            mv_v = mtp_v_flat.reshape(1, self.N_KV_HEADS, max_seq, self.ATTN_HD)[:, :, :tot_k, :]
            att = mx.fast.scaled_dot_product_attention(q, mk_v, mv_v, scale=self.ATTN_SCALE, mask=None)
            att = att.transpose(0, 2, 1, 3).reshape(1, 1, self.FULL_O_DIM) * ga
            u_last = u + self.qmm(self._rot64_only(att, self.h64_mx), mp["wo"])
        else:
            # P0.2 Exact M103: K/V on `0..Km-1`, Q/SDPA(1xTot)/O/MLP ONLY on last token `Km-1` (`KLD = 0.000000`!)
            q_rows = 2 * self.FULL_O_DIM
            kv_rows = 2 * self.N_KV_HEADS * self.ATTN_HD
            wk_wv = self._slice_qspec_rows(mp["w_qkv"], q_rows, q_rows + kv_rows)
            wq_spec = self._slice_qspec_rows(mp["w_qkv"], 0, q_rows)
            k, v = self._fullattn_kv_only_prep(self.qmm(xr, wk_wv), mp["kn"], cp, sp)
            mtp_k_flat[fidx] = k.reshape(-1, self.ATTN_HD)
            mtp_v_flat[fidx] = v.reshape(-1, self.ATTN_HD)
            mk_v = mtp_k_flat.reshape(1, self.N_KV_HEADS, max_seq, self.ATTN_HD)[:, :, :tot_k, :]
            mv_v = mtp_v_flat.reshape(1, self.N_KV_HEADS, max_seq, self.ATTN_HD)[:, :, :tot_k, :]
            q_l, ga_l = self._fullattn_q_only_prep(
                self.qmm(xr[:, -1:, :], wq_spec), mp["qn"], cp[:, :, -1:, :], sp[:, :, -1:, :]
            )
            att_l = mx.fast.scaled_dot_product_attention(q_l, mk_v, mv_v, scale=self.ATTN_SCALE, mask=None)
            att_l = att_l.transpose(0, 2, 1, 3).reshape(1, 1, self.FULL_O_DIM) * ga_l
            u_last = u[:, -1:, :] + self.qmm(self._rot64_only(att_l, self.h64_mx), mp["wo"])
        _, xfr = self._rms_rot64(u_last, mp["po_ln"], self.h64_mx)
        u_last = u_last + self.wdown(self._swiglu_act(self.qmm(xfr, mp["w_gu"])), mp["wd"])
        _, hlr = self._rms_rot64(u_last, mp["norm"], self.h64_mx)
        return self.qmm(hlr[:, 0, :], self.lm_head_q)[0], u_last

    def _build_gpu_sampler_helpers(self, vocab_size: int, temperature: float, top_p: float, top_k: int, presence_penalty: float):
        mx = self.mx
        k_eff = min(max(1, int(top_k)), int(vocab_size))
        inv_t = mx.array(1.0 / max(float(temperature), 1e-7), dtype=mx.float32)
        top_p_f = float(top_p)
        use_top_p = (0.0 < top_p_f < 1.0)
        top_p_mx = mx.array(top_p_f, dtype=mx.float32)
        has_pp = (float(presence_penalty) > 0.0)
        pp_mx = mx.array(float(presence_penalty), dtype=mx.float32)
        ar_k = mx.arange(k_eff, dtype=mx.int32)
        one_f32 = mx.array(1.0, dtype=mx.float32)
        eps_f32 = mx.array(1e-12, dtype=mx.float32)
        zero_f32 = mx.array(0.0, dtype=mx.float32)

        def _topk_dist(logits_1d, seen_m):
            lg = logits_1d.reshape(-1).astype(mx.float32)
            if has_pp and seen_m is not None:
                lg = lg - pp_mx * seen_m
            part_idx = mx.argpartition(-lg, kth=k_eff - 1)[:k_eff]
            part_v = lg[part_idx]
            ord_k = mx.argsort(-part_v)
            ids = part_idx[ord_k].astype(mx.int32)
            vals = part_v[ord_k]
            probs = mx.exp((vals - vals[0]) * inv_t)
            probs = probs / mx.maximum(mx.sum(probs), eps_f32)
            if use_top_p:
                cs = mx.cumsum(probs)
                keep = ((cs - probs) < top_p_mx) | (ar_k == 0)
                probs = mx.where(keep, probs, zero_f32)
                probs = probs / mx.maximum(mx.sum(probs), eps_f32)
            return ids, probs

        def _pick(ids, probs, u_scalar):
            cs = mx.cumsum(probs)
            idx = mx.minimum(mx.sum((cs <= u_scalar).astype(mx.int32)), k_eff - 1)
            return ids[idx]

        def _mark_seen(seen_m, tok_i32):
            if (not has_pp) or seen_m is None:
                return seen_m
            return mx.minimum(seen_m.at[tok_i32].add(one_f32), one_f32)

        def _argmax_seen(logits_1d, seen_m):
            lg = logits_1d.reshape(-1).astype(mx.float32)
            if has_pp and seen_m is not None:
                lg = lg - pp_mx * seen_m
            return mx.argmax(lg, axis=-1).astype(mx.int32)

        return k_eff, has_pp, _topk_dist, _pick, _mark_seen, _argmax_seen

    def generate_single(
        self, prompt: str, max_new_tokens: int = 512, temperature: float = 1.0,
        top_p: float = 0.95, top_k: int = 20, presence_penalty: float = 0.0,
        seed: int = 42, reasoning_effort: str = "xhigh", enable_thinking: bool = True,
        raw_prompt: bool = False, kv_mode: str = "dense",
        anchor_top_b_prefill: int = 0, anchor_top_b_decode: int = 0, anchor_min_far: int = 2048,
    ) -> dict[str, Any]:
        mx = self.mx
        fmt = prompt if raw_prompt else format_qwen38_prompt(prompt, enable_thinking=enable_thinking, reasoning_effort=reasoning_effort)
        pids = self.tok.encode(fmt, add_special_tokens=False).ids
        Tp = len(pids)
        max_seq = Tp + max_new_tokens + 16
        n_full = len(self.FULL_LAYERS)
        n_gdn = self.N_LAYERS - n_full
        kv_layers = None
        if kv_mode == "dense":
            k_flat = [mx.zeros((self.N_KV_HEADS * max_seq, self.ATTN_HD), dtype=mx.float16) for _ in range(n_full)]
            v_flat = [mx.zeros((self.N_KV_HEADS * max_seq, self.ATTN_HD), dtype=mx.float16) for _ in range(n_full)]
        else:
            assert _MTKV_MOD is not None, "07b_metal_spherical_tiered_kv.py not found!"
            k_flat = v_flat = None
            tkv_ctx = _MTKV_MOD.MetalSphericalKVContext(
                n_q=self.N_ATTN_HEADS, n_kv=self.N_KV_HEADS, hd=self.ATTN_HD, max_total_len=max_seq,
                anchor_top_b_prefill=anchor_top_b_prefill, anchor_top_b_decode=anchor_top_b_decode, anchor_min_far=anchor_min_far,
            )
            kv_layers = [_MTKV_MOD.MetalSphericalTieredKVLayer(tkv_ctx, mode=kv_mode) for _ in range(n_full)]
        dn_S = [mx.zeros((1, self.DN_VAL_HEADS, self.DN_HD, self.DN_HD), dtype=mx.float32) for _ in range(n_gdn)]
        dn_c = [mx.zeros((1, 3, self.DN_QKV_DIM), dtype=mx.float16) for _ in range(n_gdn)]
        cos_tbl, sin_tbl = self._build_rope_tables(max_seq + 8)
        h_base = (mx.arange(self.N_KV_HEADS, dtype=mx.int32) * max_seq)

        t0 = time.perf_counter()
        logits, _ = self._prefill_chunked(pids, k_flat, v_flat, max_seq, dn_S, dn_c, cos_tbl, sin_tbl, chunk=256, return_all_h=False, kv_layers=kv_layers)
        ttft = time.perf_counter() - t0

        rng = np.random.default_rng(seed)
        gen_ids: list[int] = []
        t_dec = time.perf_counter()
        greedy = (temperature <= 1e-7)
        use_gpu_samp = greedy or (temperature > 1e-7 and top_k > 0)

        if use_gpu_samp:
            vocab_n = int(logits.shape[-1])
            _, has_pp, _topk_dist, _pick, _mark_seen, _argmax_seen = self._build_gpu_sampler_helpers(
                vocab_n, temperature, top_p, max(1, top_k), presence_penalty
            )
            seen_m = mx.zeros((vocab_n,), dtype=mx.float32) if has_pp else None

            def _sample_on_gpu(lg_1d, sm):
                if greedy:
                    tk = _argmax_seen(lg_1d, sm)
                else:
                    ids_k, pr_k = _topk_dist(lg_1d, sm)
                    tk = _pick(ids_k, pr_k, mx.array(float(rng.random()), dtype=mx.float32))
                return tk, _mark_seen(sm, tk)

            def _step_graph(tok_mx, pos_i: int, sm, S_in, c_in):
                fidx = h_base + pos_i
                cp = cos_tbl[pos_i:pos_i + 1][None, None, :, :]
                sp = sin_tbl[pos_i:pos_i + 1][None, None, :, :]
                h = self.embed_lookup(tok_mx.reshape(1))[:, None, :]
                S_out, c_out = [], []
                fi = di = 0
                for lp in self.layers:
                    x, xr = self._rms_rot64(h, lp["in_ln"], self.h64_mx)
                    if lp["is_full"]:
                        q, k, v, ga = self._fullattn_qkv_prep(self.qmm(xr, lp["w_qkv"]), lp["qn"], lp["kn"], cp, sp)
                        if kv_layers is not None:
                            att = kv_layers[fi].attend_with_staged(q, k[0], v[0])
                            kv_layers[fi].commit_tokens(k[0], v[0], 1)
                        else:
                            k_flat[fi][fidx] = k.reshape(-1, self.ATTN_HD)
                            v_flat[fi][fidx] = v.reshape(-1, self.ATTN_HD)
                            kv_k_v = k_flat[fi].reshape(1, self.N_KV_HEADS, max_seq, self.ATTN_HD)[:, :, :pos_i + 1, :]
                            kv_v_v = v_flat[fi].reshape(1, self.N_KV_HEADS, max_seq, self.ATTN_HD)[:, :, :pos_i + 1, :]
                            att = mx.fast.scaled_dot_product_attention(q, kv_k_v, kv_v_v, scale=self.ATTN_SCALE, mask=None)
                        att = att.transpose(0, 2, 1, 3).reshape(1, 1, self.FULL_O_DIM) * ga
                        y_a = self.qmm(self._rot64_only(att, self.h64_mx), lp["wo"])
                        fi += 1
                    else:
                        qkvz = self.qmm(xr, lp["w_qkvz"])
                        ab = mx.matmul(x.astype(mx.float16), lp["w_ab_T"])
                        qr, kr, vr, dec, bet, z, xp = self._dn_prep_k(qkvz, ab, c_in[di], lp["cw"], lp["dt_b"], lp["neg_exp_A"])
                        c_out.append(xp[:, 1:4, :])
                        S_n, ot = self._kern_dn1(
                            inputs=[S_in[di], qr[:, 0], kr[:, 0], vr[:, 0], dec[:, 0], bet[:, 0]],
                            grid=(4 * 128, self.DN_VAL_HEADS, 1), threadgroup=(128, 1, 1),
                            output_shapes=[(1, self.DN_VAL_HEADS, self.DN_HD, self.DN_HD), (1, self.DN_VAL_HEADS, self.DN_HD)],
                            output_dtypes=[mx.float32, mx.float32],
                        )
                        S_out.append(S_n)
                        gated = self._dn_post_k(ot[:, None, :, :], z, lp["la_n"])
                        y_a = self.qmm(self._rot64_only(gated, self.h64_mx), lp["wout"])
                        di += 1
                    h = h + y_a
                    _, xfr = self._rms_rot64(h, lp["po_ln"], self.h64_mx)
                    h = h + self.wdown(self._swiglu_act(self.qmm(xfr, lp["w_gu"])), lp["wd"])
                _, hlr = self._rms_rot64(h, self.final_ln, self.h64_mx)
                lg_nxt = self.qmm(hlr[:, 0, :], self.lm_head_q)
                nxt_mx, sm_nxt = _sample_on_gpu(lg_nxt[0], sm)
                if kv_layers is None:
                    ev = [nxt_mx, S_out, c_out, k_flat, v_flat]
                else:
                    ev = [nxt_mx, S_out, c_out]
                if sm_nxt is not None:
                    ev.append(sm_nxt)
                mx.async_eval(*ev)
                return nxt_mx, sm_nxt, S_out, c_out

            tok_cur_mx, seen_m = _sample_on_gpu(logits[0], seen_m)
            mx.eval(tok_cur_mx) if seen_m is None else mx.eval(tok_cur_mx, seen_m)
            pend_tok = tok_cur_mx
            for step in range(max_new_tokens):
                can_pipe = (step + 1 < max_new_tokens) and (kv_layers is None)
                if can_pipe:
                    nxt_pend, seen_m, dn_S, dn_c = _step_graph(pend_tok, Tp + step, seen_m, dn_S, dn_c)
                else:
                    nxt_pend = None
                nxt = int(pend_tok.item())
                gen_ids.append(nxt)
                if nxt in EOS_IDS or len(gen_ids) >= max_new_tokens:
                    break
                if nxt_pend is not None:
                    pend_tok = nxt_pend
                else:
                    pend_tok, seen_m, dn_S, dn_c = _step_graph(pend_tok, Tp + step, seen_m, dn_S, dn_c)
        else:
            seen: set[int] = set()
            for step in range(max_new_tokens):
                nxt = sample_token_np(np.array(logits[0], dtype=np.float32), temperature, top_p, top_k, presence_penalty, seen, rng)
                gen_ids.append(nxt)
                seen.add(nxt)
                if nxt in EOS_IDS or len(gen_ids) >= max_new_tokens:
                    break
                pos = Tp + step
                fidx = h_base + pos
                cp = cos_tbl[pos:pos + 1][None, None, :, :]
                sp = sin_tbl[pos:pos + 1][None, None, :, :]
                h = self.embed_lookup(mx.array([nxt], dtype=mx.int32))[:, None, :]
                fi = di = 0
                for lp in self.layers:
                    x, xr = self._rms_rot64(h, lp["in_ln"], self.h64_mx)
                    if lp["is_full"]:
                        q, k, v, ga = self._fullattn_qkv_prep(self.qmm(xr, lp["w_qkv"]), lp["qn"], lp["kn"], cp, sp)
                        if kv_layers is not None:
                            att = kv_layers[fi].attend_with_staged(q, k[0], v[0])
                            kv_layers[fi].commit_tokens(k[0], v[0], 1)
                        else:
                            k_flat[fi][fidx] = k.reshape(-1, self.ATTN_HD)
                            v_flat[fi][fidx] = v.reshape(-1, self.ATTN_HD)
                            kv_k_v = k_flat[fi].reshape(1, self.N_KV_HEADS, max_seq, self.ATTN_HD)[:, :, :pos + 1, :]
                            kv_v_v = v_flat[fi].reshape(1, self.N_KV_HEADS, max_seq, self.ATTN_HD)[:, :, :pos + 1, :]
                            att = mx.fast.scaled_dot_product_attention(q, kv_k_v, kv_v_v, scale=self.ATTN_SCALE, mask=None)
                        att = att.transpose(0, 2, 1, 3).reshape(1, 1, self.FULL_O_DIM) * ga
                        y_a = self.qmm(self._rot64_only(att, self.h64_mx), lp["wo"])
                        fi += 1
                    else:
                        qkvz = self.qmm(xr, lp["w_qkvz"])
                        ab = mx.matmul(x.astype(mx.float16), lp["w_ab_T"])
                        qr, kr, vr, dec, bet, z, xp = self._dn_prep_k(qkvz, ab, dn_c[di], lp["cw"], lp["dt_b"], lp["neg_exp_A"])
                        dn_c[di] = xp[:, 1:4, :]
                        S_n, ot = self._kern_dn1(
                            inputs=[dn_S[di], qr[:, 0], kr[:, 0], vr[:, 0], dec[:, 0], bet[:, 0]],
                            grid=(4 * 128, self.DN_VAL_HEADS, 1), threadgroup=(128, 1, 1),
                            output_shapes=[(1, self.DN_VAL_HEADS, self.DN_HD, self.DN_HD), (1, self.DN_VAL_HEADS, self.DN_HD)],
                            output_dtypes=[mx.float32, mx.float32],
                        )
                        dn_S[di] = S_n
                        gated = self._dn_post_k(ot[:, None, :, :], z, lp["la_n"])
                        y_a = self.qmm(self._rot64_only(gated, self.h64_mx), lp["wout"])
                        di += 1
                    h = h + y_a
                    _, xfr = self._rms_rot64(h, lp["po_ln"], self.h64_mx)
                    h = h + self.wdown(self._swiglu_act(self.qmm(xfr, lp["w_gu"])), lp["wd"])
                _, hlr = self._rms_rot64(h, self.final_ln, self.h64_mx)
                logits = self.qmm(hlr[:, 0, :], self.lm_head_q)
                mx.eval(logits)
        dec_s = time.perf_counter() - t_dec
        kv_gib = (sum(k.nbytes() for k in kv_layers) / (1024**3)) if kv_layers is not None else (sum(int(k.nbytes) + int(v.nbytes) for k, v in zip(k_flat, v_flat)) / (1024**3))
        return {
            "mode": "standard_b1", "kv_mode": kv_mode, "kv_gib": round(kv_gib, 3),
            "prompt_tokens": Tp, "gen_tokens": len(gen_ids),
            "ttft_s": round(ttft, 2), "decode_tok_s": round(max(1, len(gen_ids) - 1) / max(dec_s, 1e-6), 2),
            "peak_gib": round(mx.get_peak_memory() / (1024**3), 3),
            "output_text": self.tok.decode(gen_ids, skip_special_tokens=False), "gen_ids": gen_ids,
        }

    def generate_speculative_k1(
        self, prompt: str, max_new_tokens: int = 512, temperature: float = 1.0,
        top_p: float = 0.95, top_k: int = 20, presence_penalty: float = 0.0,
        seed: int = 42, reasoning_effort: str = "xhigh", enable_thinking: bool = True,
        raw_prompt: bool = False, kv_mode: str = "dense",
        anchor_top_b_prefill: int = 0, anchor_top_b_decode: int = 0, anchor_min_far: int = 2048,
    ) -> dict[str, Any]:
        """Zero-Rollback MTP K=1 Decoder (lossless T=0 & T>0, supporting dense AND 4-bit/8-bit Spherical TieredKV!)."""
        assert self.mtp is not None, "Load --mtp sidecar!"
        mx = self.mx
        mp = self.mtp
        fmt = prompt if raw_prompt else format_qwen38_prompt(prompt, enable_thinking=enable_thinking, reasoning_effort=reasoning_effort)
        pids = self.tok.encode(fmt, add_special_tokens=False).ids
        Tp = len(pids)
        max_seq = Tp + max_new_tokens + 16
        n_full = len(self.FULL_LAYERS)
        n_gdn = self.N_LAYERS - n_full

        if kv_mode != "dense":
            assert _MTKV_MOD is not None, "07b_metal_spherical_tiered_kv.py not found!"
            tkv_ctx = _MTKV_MOD.MetalSphericalKVContext(
                n_q=self.N_ATTN_HEADS, n_kv=self.N_KV_HEADS, hd=self.ATTN_HD, max_total_len=max_seq,
                anchor_top_b_prefill=anchor_top_b_prefill, anchor_top_b_decode=anchor_top_b_decode, anchor_min_far=anchor_min_far,
            )
            kv_layers = [_MTKV_MOD.MetalSphericalTieredKVLayer(tkv_ctx, mode=kv_mode) for _ in range(n_full)]
            mtp_kv = _MTKV_MOD.MetalSphericalTieredKVLayer(tkv_ctx, mode=kv_mode)
            dn_S = [mx.zeros((1, self.DN_VAL_HEADS, self.DN_HD, self.DN_HD), dtype=mx.float32) for _ in range(n_gdn)]
            dn_c = [mx.zeros((1, 3, self.DN_QKV_DIM), dtype=mx.float16) for _ in range(n_gdn)]
            cos_tbl, sin_tbl = self._build_rope_tables(max_seq + 8)
            mx.eval(dn_S, dn_c)

            t0 = time.perf_counter()
            logits0, h_all = self._prefill_chunked(pids, None, None, max_seq, dn_S, dn_c, cos_tbl, sin_tbl, chunk=256, return_all_h=True, kv_layers=kv_layers)
            rng = np.random.default_rng(seed)
            seen: set[int] = set()
            greedy = (temperature <= 1e-7)
            tok_cur = sample_token_np(np.array(logits0[0], dtype=np.float32), temperature, top_p, top_k, presence_penalty, seen, rng)
            gen_ids = [tok_cur]
            seen.add(tok_cur)
            kv_gib = (sum(k.nbytes() for k in kv_layers) + mtp_kv.nbytes()) / (1024**3)
            if tok_cur in EOS_IDS or max_new_tokens <= 1:
                return {
                    "mode": "mtp_k1_spec", "kv_mode": kv_mode, "kv_gib": round(kv_gib, 3),
                    "prompt_tokens": Tp, "gen_tokens": len(gen_ids),
                    "ttft_s": round(time.perf_counter() - t0, 2), "decode_tok_s": 0.0,
                    "mtp_accept_rate": 0.0, "avg_toks_per_step": 1.0,
                    "peak_gib": round(mx.get_peak_memory() / (1024**3), 3),
                    "output_text": self.tok.decode(gen_ids, skip_special_tokens=False), "gen_ids": gen_ids,
                }
            lg_m0 = self._mtp_forward_tiered(mx.array(pids[1:] + [tok_cur], dtype=mx.int32), h_all, 0, mtp_kv, cos_tbl, sin_tbl)
            mx.eval(lg_m0)
            ttft = time.perf_counter() - t0

            use_gpu_tkv = greedy or (temperature > 1e-7 and top_k > 0)
            if use_gpu_tkv:
                vocab_n = int(logits0.shape[-1])
                _, has_pp, _topk_dist, _pick, _mark_seen, _argmax_seen = self._build_gpu_sampler_helpers(
                    vocab_n, temperature, top_p, max(1, top_k), presence_penalty
                )
                seen_m = mx.zeros((vocab_n,), dtype=mx.float32) if has_pp else None
                seen_m = _mark_seen(seen_m, mx.array(tok_cur, dtype=mx.int32))
                eps_f32 = mx.array(1e-12, dtype=mx.float32)
                zero_f32 = mx.array(0.0, dtype=mx.float32)
                one_f32 = mx.array(1.0, dtype=mx.float32)
                if greedy:
                    draft_mx = _argmax_seen(lg_m0, seen_m)
                    mx.eval(draft_mx) if seen_m is None else mx.eval(draft_mx, seen_m)
                    draft_tok = int(draft_mx.item())
                    q_ids_mx = q_probs_mx = None
                else:
                    q_ids_mx, q_probs_mx = _topk_dist(lg_m0, seen_m)
                    draft_mx = _pick(q_ids_mx, q_probs_mx, mx.array(float(rng.random()), dtype=mx.float32))
                    ev0 = [draft_mx, q_ids_mx, q_probs_mx] + ([seen_m] if seen_m is not None else [])
                    mx.eval(*ev0)
                    draft_tok = int(draft_mx.item())
            else:
                q_ids, q_probs, q_map = sparse_dist_np(np.array(lg_m0, dtype=np.float32), temperature, top_p, top_k, presence_penalty, seen)
                draft_tok = int(q_ids[0]) if greedy else int(q_ids[min(int(np.searchsorted(np.cumsum(q_probs), float(rng.random()), side="right")), len(q_ids) - 1)])
            pos = Tp
            t_dec = time.perf_counter()
            last_p = t_dec
            last_g = 1
            n_steps = n_drafted = n_accepted = 0

            while len(gen_ids) < max_new_tokens:
                idx2 = mx.array([pos, pos + 1], dtype=mx.int32)
                cp = cos_tbl[idx2][None, None, :, :]
                sp = sin_tbl[idx2][None, None, :, :]
                h_s = self.embed_lookup(mx.array([tok_cur, draft_tok], dtype=mx.int32))[None, :, :]
                S1_l, c1_l, S2_l, c2_l = [], [], [], []
                st_k, st_v = [], []
                fi = di = 0
                for lp in self.layers:
                    x, xr = self._rms_rot64(h_s, lp["in_ln"], self.h64_mx)
                    if lp["is_full"]:
                        q, k, v, ga = self._fullattn_qkv_prep(self.qmm(xr, lp["w_qkv"]), lp["qn"], lp["kn"], cp, sp)
                        st_k.append(k[0]); st_v.append(v[0])
                        att = kv_layers[fi].attend_with_staged(q, k[0], v[0])
                        att = att.transpose(0, 2, 1, 3).reshape(1, 2, self.FULL_O_DIM) * ga
                        y_a = self.qmm(self._rot64_only(att, self.h64_mx), lp["wo"])
                        fi += 1
                    else:
                        qkvz = self.qmm(xr, lp["w_qkvz"])
                        ab = mx.matmul(x.astype(mx.float16), lp["w_ab_T"])
                        qr, kr, vr, dec, bet, z, xp = self._dn_prep_k(qkvz, ab, dn_c[di], lp["cw"], lp["dt_b"], lp["neg_exp_A"])
                        S_st, ot = self._kern_dn2(
                            inputs=[dn_S[di], qr, kr, vr, dec, bet],
                            grid=(4 * 128, self.DN_VAL_HEADS, 1), threadgroup=(128, 1, 1),
                            output_shapes=[(2, 1, self.DN_VAL_HEADS, self.DN_HD, self.DN_HD), (1, 2, self.DN_VAL_HEADS, self.DN_HD)],
                            output_dtypes=[mx.float32, mx.float32],
                        )
                        S1_l.append(S_st[0]); c1_l.append(xp[:, 1:4, :])
                        S2_l.append(S_st[1]); c2_l.append(xp[:, 2:5, :])
                        gated = self._dn_post_k(ot, z, lp["la_n"])
                        y_a = self.qmm(self._rot64_only(gated, self.h64_mx), lp["wout"])
                        di += 1
                    h_s = h_s + y_a
                    _, xfr = self._rms_rot64(h_s, lp["po_ln"], self.h64_mx)
                    h_s = h_s + self.wdown(self._swiglu_act(self.qmm(xfr, lp["w_gu"])), lp["wd"])

                _, hlr = self._rms_rot64(h_s, self.final_ln, self.h64_mx)
                lg2 = self.qmm(hlr[0], self.lm_head_q)

                n_steps += 1
                n_drafted += 1
                if use_gpu_tkv:
                    # Zero-copy GPU verification & sampling (reads 12 bytes instead of 2 MB logits!)
                    d_mx = mx.array(draft_tok, dtype=mx.int32)
                    if greedy:
                        t0_mx = _argmax_seen(lg2[0], seen_m)
                        acc_mx = (t0_mx == d_mx)
                        sm_after_d = _mark_seen(seen_m, d_mx)
                        t_bon_mx = _argmax_seen(lg2[1], sm_after_d)
                        sm_acc = _mark_seen(sm_after_d, t_bon_mx)
                        sm_rej = _mark_seen(seen_m, t0_mx)
                        seen_m = mx.where(acc_mx, sm_acc, sm_rej) if seen_m is not None else None
                        meta_tkv = mx.stack([acc_mx.astype(mx.int32), t0_mx, t_bon_mx], axis=0)
                    else:
                        u_acc = mx.array(float(rng.random()), dtype=mx.float32)
                        u_bon = mx.array(float(rng.random()), dtype=mx.float32)
                        u_res = mx.array(float(rng.random()), dtype=mx.float32)
                        p_ids, p_probs = _topk_dist(lg2[0], seen_m)
                        p_d = mx.sum(mx.where(p_ids == d_mx, p_probs, zero_f32))
                        q_d = mx.sum(mx.where(q_ids_mx == d_mx, q_probs_mx, zero_f32))
                        acc_prob = mx.minimum(one_f32, p_d / mx.maximum(q_d, eps_f32))
                        acc_mx = (q_d > zero_f32) & (u_acc < acc_prob)
                        sm_after_d = _mark_seen(seen_m, d_mx)
                        b_ids, b_probs = _topk_dist(lg2[1], sm_after_d)
                        t_bon_mx = _pick(b_ids, b_probs, u_bon)
                        eq_pq = (p_ids[:, None] == q_ids_mx[None, :])
                        q_for_p = mx.sum(mx.where(eq_pq, q_probs_mx[None, :], zero_f32), axis=1)
                        res = mx.maximum(p_probs - q_for_p, zero_f32)
                        rs = mx.sum(res)
                        res_p = mx.where(rs > eps_f32, res / mx.maximum(rs, eps_f32), p_probs)
                        t_ver_mx = _pick(p_ids, res_p, u_res)
                        sm_acc = _mark_seen(sm_after_d, t_bon_mx)
                        sm_rej = _mark_seen(seen_m, t_ver_mx)
                        seen_m = mx.where(acc_mx, sm_acc, sm_rej) if seen_m is not None else None
                        meta_tkv = mx.stack([acc_mx.astype(mx.int32), t_ver_mx, t_bon_mx], axis=0)
                    ev_v = [meta_tkv] + ([seen_m] if seen_m is not None else [])
                    mx.eval(*ev_v)
                    acc_v, t_ver_v, t_bon_v = meta_tkv.tolist()
                    if acc_v:
                        n_accepted += 1
                        dn_S, dn_c = S2_l, c2_l
                        for fi_i in range(n_full):
                            kv_layers[fi_i].commit_tokens(st_k[fi_i], st_v[fi_i], 2)
                        gen_ids.append(draft_tok); seen.add(draft_tok)
                        if draft_tok in EOS_IDS or len(gen_ids) >= max_new_tokens:
                            break
                        gen_ids.append(t_bon_v); seen.add(t_bon_v)
                        if t_bon_v in EOS_IDS or len(gen_ids) >= max_new_tokens:
                            break
                        lg_m = self._mtp_forward_tiered(mx.array([draft_tok, t_bon_v], dtype=mx.int32), h_s, pos, mtp_kv, cos_tbl, sin_tbl)
                        tok_cur = t_bon_v
                        pos += 2
                    else:
                        dn_S, dn_c = S1_l, c1_l
                        for fi_i in range(n_full):
                            kv_layers[fi_i].commit_tokens(st_k[fi_i], st_v[fi_i], 1)
                        gen_ids.append(t_ver_v); seen.add(t_ver_v)
                        if t_ver_v in EOS_IDS or len(gen_ids) >= max_new_tokens:
                            break
                        lg_m = self._mtp_forward_tiered(mx.array([t_ver_v], dtype=mx.int32), h_s[:, 0:1, :], pos, mtp_kv, cos_tbl, sin_tbl)
                        tok_cur = t_ver_v
                        pos += 1
                    if greedy:
                        draft_mx = _argmax_seen(lg_m, seen_m)
                        mx.eval(draft_mx)
                        draft_tok = int(draft_mx.item())
                    else:
                        q_ids_mx, q_probs_mx = _topk_dist(lg_m, seen_m)
                        draft_mx = _pick(q_ids_mx, q_probs_mx, mx.array(float(rng.random()), dtype=mx.float32))
                        mx.eval(draft_mx, q_ids_mx, q_probs_mx)
                        draft_tok = int(draft_mx.item())
                else:
                    mx.eval(lg2)
                    lg2_np = np.array(lg2, dtype=np.float32)
                    p_ids, p_probs, p_map = sparse_dist_np(lg2_np[0], temperature, top_p, top_k, presence_penalty, seen)
                    p_d = p_map.get(draft_tok, 0.0)
                    q_d = q_map.get(draft_tok, 1e-12)
                    accepted = (float(rng.random()) < min(1.0, p_d / max(q_d, 1e-12)))

                    if accepted:
                        n_accepted += 1
                        dn_S, dn_c = S2_l, c2_l
                        for fi_i in range(n_full):
                            kv_layers[fi_i].commit_tokens(st_k[fi_i], st_v[fi_i], 2)
                        gen_ids.append(draft_tok); seen.add(draft_tok)
                        if draft_tok in EOS_IDS or len(gen_ids) >= max_new_tokens:
                            break
                        t_bonus = sample_token_np(lg2_np[1], temperature, top_p, top_k, presence_penalty, seen, rng)
                        gen_ids.append(t_bonus); seen.add(t_bonus)
                        if t_bonus in EOS_IDS or len(gen_ids) >= max_new_tokens:
                            break
                        lg_m = self._mtp_forward_tiered(mx.array([draft_tok, t_bonus], dtype=mx.int32), h_s, pos, mtp_kv, cos_tbl, sin_tbl)
                        tok_cur = t_bonus
                        pos += 2
                    else:
                        dn_S, dn_c = S1_l, c1_l
                        for fi_i in range(n_full):
                            kv_layers[fi_i].commit_tokens(st_k[fi_i], st_v[fi_i], 1)
                        res = np.array([max(0.0, float(pr) - q_map.get(int(idx), 0.0)) for idx, pr in zip(p_ids, p_probs)], dtype=np.float64)
                        rs = float(res.sum())
                        res = (res / rs) if rs > 1e-12 else p_probs
                        t_ver = int(p_ids[min(int(np.searchsorted(np.cumsum(res), float(rng.random()), side="right")), len(p_ids) - 1)])
                        gen_ids.append(t_ver); seen.add(t_ver)
                        if t_ver in EOS_IDS or len(gen_ids) >= max_new_tokens:
                            break
                        lg_m = self._mtp_forward_tiered(mx.array([t_ver], dtype=mx.int32), h_s[:, 0:1, :], pos, mtp_kv, cos_tbl, sin_tbl)
                        tok_cur = t_ver
                        pos += 1
                    mx.eval(lg_m)
                    q_ids, q_probs, q_map = sparse_dist_np(np.array(lg_m, dtype=np.float32), temperature, top_p, top_k, presence_penalty, seen)
                    draft_tok = int(q_ids[min(int(np.searchsorted(np.cumsum(q_probs), float(rng.random()), side="right")), len(q_ids) - 1)])
                now_p = time.perf_counter()
                if now_p - last_p >= 45.0:
                    inst_tps = (len(gen_ids) - last_g) / max(now_p - last_p, 1e-6)
                    pk_g = mx.get_peak_memory() / (1024**3)
                    print(f"    [MTP-{kv_mode} {now_p-t_dec:5.0f}s] gen={len(gen_ids):5d} | closed={THINK_CLOSE_ID in seen} | inst={inst_tps:5.2f} tok/s | acc={100*n_accepted/max(n_drafted,1):4.1f}% | peak={pk_g:.2f}G", flush=True)
                    last_p = now_p
                    last_g = len(gen_ids)

            dec_s = time.perf_counter() - t_dec
            dec_toks = max(0, len(gen_ids) - 1)
            pk_g = round(mx.get_peak_memory() / (1024**3), 3)
            del kv_layers, mtp_kv, dn_S, dn_c, tkv_ctx, cos_tbl, sin_tbl, h_all
            gc.collect()
            mx.clear_cache()
            return {
                "mode": "mtp_k1_spec", "kv_mode": kv_mode, "kv_gib": round(kv_gib, 3),
                "prompt_tokens": Tp, "gen_tokens": len(gen_ids),
                "ttft_s": round(ttft, 2), "decode_tok_s": round(dec_toks / max(dec_s, 1e-6), 2),
                "mtp_accept_rate": round(n_accepted / max(n_drafted, 1), 4),
                "avg_toks_per_step": round(dec_toks / max(n_steps, 1), 3),
                "verify_steps": n_steps,
                "peak_gib": pk_g,
                "output_text": self.tok.decode(gen_ids, skip_special_tokens=False), "gen_ids": gen_ids,
            }

        k_flat = [mx.zeros((self.N_KV_HEADS * max_seq, self.ATTN_HD), dtype=mx.float16) for _ in range(n_full)]
        v_flat = [mx.zeros((self.N_KV_HEADS * max_seq, self.ATTN_HD), dtype=mx.float16) for _ in range(n_full)]
        dn_S = [mx.zeros((1, self.DN_VAL_HEADS, self.DN_HD, self.DN_HD), dtype=mx.float32) for _ in range(n_gdn)]
        dn_c = [mx.zeros((1, 3, self.DN_QKV_DIM), dtype=mx.float16) for _ in range(n_gdn)]
        mtp_k_flat = mx.zeros((self.N_KV_HEADS * max_seq, self.ATTN_HD), dtype=mx.float16)
        mtp_v_flat = mx.zeros((self.N_KV_HEADS * max_seq, self.ATTN_HD), dtype=mx.float16)
        cos_tbl, sin_tbl = self._build_rope_tables(max_seq + 8)
        mx.eval(k_flat, v_flat, dn_S, dn_c, mtp_k_flat, mtp_v_flat)

        t0 = time.perf_counter()
        logits0, h_all = self._prefill_chunked(pids, k_flat, v_flat, max_seq, dn_S, dn_c, cos_tbl, sin_tbl, chunk=256, return_all_h=True)
        rng = np.random.default_rng(seed)
        seen: set[int] = set()
        greedy = (temperature <= 1e-7)
        tok_cur = sample_token_np(np.array(logits0[0], dtype=np.float32), temperature, top_p, top_k, presence_penalty, seen, rng)
        gen_ids = [tok_cur]
        seen.add(tok_cur)
        kv_gib = (
            sum(int(k.nbytes) + int(v.nbytes) for k, v in zip(k_flat, v_flat))
            + int(mtp_k_flat.nbytes) + int(mtp_v_flat.nbytes)
        ) / (1024**3)
        if tok_cur in EOS_IDS or max_new_tokens <= 1:
            pk_g = round(mx.get_peak_memory() / (1024**3), 3)
            del k_flat, v_flat, dn_S, dn_c, mtp_k_flat, mtp_v_flat, cos_tbl, sin_tbl, h_all
            gc.collect()
            mx.clear_cache()
            return {
                "mode": "mtp_k1_spec", "kv_mode": "dense", "kv_gib": round(kv_gib, 3),
                "prompt_tokens": Tp, "gen_tokens": len(gen_ids),
                "ttft_s": round(time.perf_counter() - t0, 2), "decode_tok_s": 0.0,
                "mtp_accept_rate": 0.0, "avg_toks_per_step": 1.0,
                "peak_gib": pk_g,
                "output_text": self.tok.decode(gen_ids, skip_special_tokens=False), "gen_ids": gen_ids,
            }

        lg_m0, _ = self._mtp_forward_flat(mx.array(pids[1:] + [tok_cur], dtype=mx.int32), h_all, 0, mtp_k_flat, mtp_v_flat, max_seq, cos_tbl, sin_tbl)
        mx.eval(lg_m0, mtp_k_flat, mtp_v_flat)
        ttft = time.perf_counter() - t0

        h_base = (mx.arange(self.N_KV_HEADS, dtype=mx.int32) * max_seq)[:, None]
        ar2 = mx.array([0, 1], dtype=mx.int32)
        ar_seq = mx.arange(max_seq, dtype=mx.int32)[None, :]
        zero_f16 = mx.array(0.0, dtype=mx.float16)
        ninf_f16 = mx.array(-60000.0, dtype=mx.float16)
        one_i32 = mx.array([1], dtype=mx.int32)
        two_i32 = mx.array([2], dtype=mx.int32)
        rope_off = mx.array([self.mtp_rope_offset], dtype=mx.int32)

        t_dec = time.perf_counter()
        last_p = t_dec
        last_g = 1
        n_steps = n_drafted = n_accepted = 0

        if greedy:
            # ZERO-MID-SYNC FUSED PIPELINED GRAPH (matches cuckoo_mtp_speculative.py!)
            d0_mx = mx.argmax(lg_m0, axis=-1).astype(mx.int32).reshape(1)
            tok_pair = mx.concatenate([mx.array([tok_cur], dtype=mx.int32), d0_mx], axis=0)
            pos_mx = mx.array([Tp], dtype=mx.int32)
            mx.eval(tok_pair, pos_mx)

            def _submit_greedy(step_num: int, tok_p, pos_m, S_in, c_in):
                tot_kv = min(max_seq, Tp + 2 * step_num + 2)
                idx2 = pos_m + ar2
                fidx = (h_base + idx2[None, :]).reshape(-1)
                cp = cos_tbl[idx2][None, None, :, :]
                sp = sin_tbl[idx2][None, None, :, :]
                mk = mx.where(ar_seq[:, :tot_kv] <= idx2[:, None], zero_f16, ninf_f16)[None, None, :, :]
                h_s = self.embed_lookup(tok_p)[None, :, :]
                S1_l, c1_l, S2_l, c2_l = [], [], [], []
                fi = di = 0
                for lp in self.layers:
                    x, xr = self._rms_rot64(h_s, lp["in_ln"], self.h64_mx)
                    if lp["is_full"]:
                        q, k, v, ga = self._fullattn_qkv_prep(self.qmm(xr, lp["w_qkv"]), lp["qn"], lp["kn"], cp, sp)
                        k_flat[fi][fidx] = k.reshape(-1, self.ATTN_HD)
                        v_flat[fi][fidx] = v.reshape(-1, self.ATTN_HD)
                        kv_k_v = k_flat[fi].reshape(1, self.N_KV_HEADS, max_seq, self.ATTN_HD)[:, :, :tot_kv, :]
                        kv_v_v = v_flat[fi].reshape(1, self.N_KV_HEADS, max_seq, self.ATTN_HD)[:, :, :tot_kv, :]
                        att = mx.fast.scaled_dot_product_attention(q, kv_k_v, kv_v_v, scale=self.ATTN_SCALE, mask=mk)
                        att = att.transpose(0, 2, 1, 3).reshape(1, 2, self.FULL_O_DIM) * ga
                        y_a = self.qmm(self._rot64_only(att, self.h64_mx), lp["wo"])
                        fi += 1
                    else:
                        qkvz = self.qmm(xr, lp["w_qkvz"])
                        ab = mx.matmul(x.astype(mx.float16), lp["w_ab_T"])
                        qr, kr, vr, dec, bet, z, xp = self._dn_prep_k(qkvz, ab, c_in[di], lp["cw"], lp["dt_b"], lp["neg_exp_A"])
                        S_st, ot = self._kern_dn2(
                            inputs=[S_in[di], qr, kr, vr, dec, bet],
                            grid=(4 * 128, self.DN_VAL_HEADS, 1), threadgroup=(128, 1, 1),
                            output_shapes=[(2, 1, self.DN_VAL_HEADS, self.DN_HD, self.DN_HD), (1, 2, self.DN_VAL_HEADS, self.DN_HD)],
                            output_dtypes=[mx.float32, mx.float32],
                        )
                        S1_l.append(S_st[0]); c1_l.append(xp[:, 1:4, :])
                        S2_l.append(S_st[1]); c2_l.append(xp[:, 2:5, :])
                        gated = self._dn_post_k(ot, z, lp["la_n"])
                        y_a = self.qmm(self._rot64_only(gated, self.h64_mx), lp["wout"])
                        di += 1
                    h_s = h_s + y_a
                    _, xfr = self._rms_rot64(h_s, lp["po_ln"], self.h64_mx)
                    h_s = h_s + self.wdown(self._swiglu_act(self.qmm(xfr, lp["w_gu"])), lp["wd"])

                _, hlr = self._rms_rot64(h_s, self.final_ln, self.h64_mx)
                top2 = mx.argmax(self.qmm(hlr[0], self.lm_head_q), axis=-1).astype(mx.int32)
                draft_prev = tok_p[1]
                acc_mx = (top2[0] == draft_prev)
                S_nxt = [mx.where(acc_mx, S2_l[i], S1_l[i]) for i in range(n_gdn)]
                c_nxt = [mx.where(acc_mx, c2_l[i], c1_l[i]) for i in range(n_gdn)]

                # Causal 2-token MTP fused inside SAME Metal graph!
                emb_m = self.embed_lookup(top2)[None, :, :]
                _, er = self._rms_rot64(emb_m, mp["pre_e"], self.h64_mx)
                _, hr = self._rms_rot64(h_s, mp["pre_h"], self.h64_mx)
                fc_in = mx.concatenate([er, hr], axis=-1) if self.mtp_emb_first else mx.concatenate([hr, er], axis=-1)
                u = self.qmm(fc_in, mp["fc"])
                _, xmr = self._rms_rot64(u, mp["in_ln"], self.h64_mx)
                idx2_m = idx2 + rope_off
                mq, mk_m, mv_m, mgs = self._fullattn_qkv_prep(self.qmm(xmr, mp["w_qkv"]), mp["qn"], mp["kn"], cos_tbl[idx2_m][None, None, :, :], sin_tbl[idx2_m][None, None, :, :])
                mtp_k_flat[fidx] = mk_m.reshape(-1, self.ATTN_HD)
                mtp_v_flat[fidx] = mv_m.reshape(-1, self.ATTN_HD)
                mk_v = mtp_k_flat.reshape(1, self.N_KV_HEADS, max_seq, self.ATTN_HD)[:, :, :tot_kv, :]
                mv_v = mtp_v_flat.reshape(1, self.N_KV_HEADS, max_seq, self.ATTN_HD)[:, :, :tot_kv, :]
                matt = mx.fast.scaled_dot_product_attention(mq, mk_v, mv_v, scale=self.ATTN_SCALE, mask=mk)
                matt = matt.transpose(0, 2, 1, 3).reshape(1, 2, self.FULL_O_DIM) * mgs
                u = u + self.qmm(self._rot64_only(matt, self.h64_mx), mp["wo"])
                _, xmfr = self._rms_rot64(u, mp["po_ln"], self.h64_mx)
                u = u + self.wdown(self._swiglu_act(self.qmm(xmfr, mp["w_gu"])), mp["wd"])
                u_pick = mx.where(acc_mx, u[:, 1:2, :], u[:, 0:1, :])
                _, mlr = self._rms_rot64(u_pick, mp["norm"], self.h64_mx)
                nxt_draft = mx.argmax(self.qmm(mlr[:, 0, :], self.lm_head_q), axis=-1).astype(mx.int32).reshape(1)
                nxt_cur = mx.where(acc_mx, top2[1], top2[0]).reshape(1)
                tok_p_nxt = mx.concatenate([nxt_cur, nxt_draft], axis=0)
                pos_nxt = pos_m + mx.where(acc_mx, two_i32, one_i32)
                meta_o = mx.stack([top2[0], top2[1], draft_prev, acc_mx.astype(mx.int32)], axis=0)
                mx.async_eval(meta_o, tok_p_nxt, pos_nxt, S_nxt, c_nxt, k_flat, v_flat, mtp_k_flat, mtp_v_flat)
                return meta_o, tok_p_nxt, pos_nxt, S_nxt, c_nxt

            step_sub = 1
            pend_meta, tok_pair, pos_mx, dn_S, dn_c = _submit_greedy(step_sub, tok_pair, pos_mx, dn_S, dn_c)
            while len(gen_ids) < max_new_tokens:
                can_pipe = (len(gen_ids) + 2 < max_new_tokens)
                if can_pipe:
                    step_sub += 1
                    nxt_meta, tok_pair, pos_mx, dn_S, dn_c = _submit_greedy(step_sub, tok_pair, pos_mx, dn_S, dn_c)
                else:
                    nxt_meta = None
                t0_v, t1_v, dp_v, acc_v = pend_meta.tolist()
                n_steps += 1
                n_drafted += 1
                if acc_v:
                    n_accepted += 1
                    gen_ids.append(t0_v)
                    if t0_v in EOS_IDS or len(gen_ids) >= max_new_tokens:
                        break
                    gen_ids.append(t1_v)
                    if t1_v in EOS_IDS or len(gen_ids) >= max_new_tokens:
                        break
                else:
                    gen_ids.append(t0_v)
                    if t0_v in EOS_IDS or len(gen_ids) >= max_new_tokens:
                        break
                if nxt_meta is not None:
                    pend_meta = nxt_meta
                else:
                    step_sub += 1
                    pend_meta, tok_pair, pos_mx, dn_S, dn_c = _submit_greedy(step_sub, tok_pair, pos_mx, dn_S, dn_c)
        elif temperature > 1e-7 and top_k > 0:
            # ZERO-MID-SYNC FUSED PIPELINED STOCHASTIC GRAPH (Leviathan-Chen exact GPU sampling + MTP in 1 mx.async_eval!)
            vocab_n = int(logits0.shape[-1])
            _, has_pp, _topk_dist, _pick, _mark_seen, _ = self._build_gpu_sampler_helpers(
                vocab_n, temperature, top_p, top_k, presence_penalty
            )
            seen_m = mx.zeros((vocab_n,), dtype=mx.float32) if has_pp else None
            seen_m = _mark_seen(seen_m, mx.array(tok_cur, dtype=mx.int32))
            eps_f32 = mx.array(1e-12, dtype=mx.float32)
            zero_f32 = mx.array(0.0, dtype=mx.float32)
            one_f32 = mx.array(1.0, dtype=mx.float32)

            q_ids_mx, q_probs_mx = _topk_dist(lg_m0, seen_m)
            d0_mx = _pick(q_ids_mx, q_probs_mx, mx.array(float(rng.random()), dtype=mx.float32)).reshape(1)
            tok_pair = mx.concatenate([mx.array([tok_cur], dtype=mx.int32), d0_mx], axis=0)
            pos_mx = mx.array([Tp], dtype=mx.int32)
            ev_init = [tok_pair, pos_mx, q_ids_mx, q_probs_mx] + ([seen_m] if seen_m is not None else [])
            mx.eval(*ev_init)

            def _submit_stoch(step_num: int, tok_p, pos_m, S_in, c_in, q_ids_in, q_pr_in, sm_in):
                u4 = rng.random(size=4)
                u_acc = mx.array(float(u4[0]), dtype=mx.float32)
                u_bon = mx.array(float(u4[1]), dtype=mx.float32)
                u_res = mx.array(float(u4[2]), dtype=mx.float32)
                u_dr  = mx.array(float(u4[3]), dtype=mx.float32)

                tot_kv = min(max_seq, Tp + 2 * step_num + 2)
                idx2 = pos_m + ar2
                fidx = (h_base + idx2[None, :]).reshape(-1)
                cp = cos_tbl[idx2][None, None, :, :]
                sp = sin_tbl[idx2][None, None, :, :]
                mk = mx.where(ar_seq[:, :tot_kv] <= idx2[:, None], zero_f16, ninf_f16)[None, None, :, :]
                h_s = self.embed_lookup(tok_p)[None, :, :]
                S1_l, c1_l, S2_l, c2_l = [], [], [], []
                fi = di = 0
                for lp in self.layers:
                    x, xr = self._rms_rot64(h_s, lp["in_ln"], self.h64_mx)
                    if lp["is_full"]:
                        q, k, v, ga = self._fullattn_qkv_prep(self.qmm(xr, lp["w_qkv"]), lp["qn"], lp["kn"], cp, sp)
                        k_flat[fi][fidx] = k.reshape(-1, self.ATTN_HD)
                        v_flat[fi][fidx] = v.reshape(-1, self.ATTN_HD)
                        kv_k_v = k_flat[fi].reshape(1, self.N_KV_HEADS, max_seq, self.ATTN_HD)[:, :, :tot_kv, :]
                        kv_v_v = v_flat[fi].reshape(1, self.N_KV_HEADS, max_seq, self.ATTN_HD)[:, :, :tot_kv, :]
                        att = mx.fast.scaled_dot_product_attention(q, kv_k_v, kv_v_v, scale=self.ATTN_SCALE, mask=mk)
                        att = att.transpose(0, 2, 1, 3).reshape(1, 2, self.FULL_O_DIM) * ga
                        y_a = self.qmm(self._rot64_only(att, self.h64_mx), lp["wo"])
                        fi += 1
                    else:
                        qkvz = self.qmm(xr, lp["w_qkvz"])
                        ab = mx.matmul(x.astype(mx.float16), lp["w_ab_T"])
                        qr, kr, vr, dec, bet, z, xp = self._dn_prep_k(qkvz, ab, c_in[di], lp["cw"], lp["dt_b"], lp["neg_exp_A"])
                        S_st, ot = self._kern_dn2(
                            inputs=[S_in[di], qr, kr, vr, dec, bet],
                            grid=(4 * 128, self.DN_VAL_HEADS, 1), threadgroup=(128, 1, 1),
                            output_shapes=[(2, 1, self.DN_VAL_HEADS, self.DN_HD, self.DN_HD), (1, 2, self.DN_VAL_HEADS, self.DN_HD)],
                            output_dtypes=[mx.float32, mx.float32],
                        )
                        S1_l.append(S_st[0]); c1_l.append(xp[:, 1:4, :])
                        S2_l.append(S_st[1]); c2_l.append(xp[:, 2:5, :])
                        gated = self._dn_post_k(ot, z, lp["la_n"])
                        y_a = self.qmm(self._rot64_only(gated, self.h64_mx), lp["wout"])
                        di += 1
                    h_s = h_s + y_a
                    _, xfr = self._rms_rot64(h_s, lp["po_ln"], self.h64_mx)
                    h_s = h_s + self.wdown(self._swiglu_act(self.qmm(xfr, lp["w_gu"])), lp["wd"])

                _, hlr = self._rms_rot64(h_s, self.final_ln, self.h64_mx)
                lg2 = self.qmm(hlr[0], self.lm_head_q)
                draft_prev = tok_p[1]

                # Exact GPU Leviathan-Chen speculative verification + residual & bonus sampling
                p_ids, p_probs = _topk_dist(lg2[0], sm_in)
                p_d = mx.sum(mx.where(p_ids == draft_prev, p_probs, zero_f32))
                q_d = mx.sum(mx.where(q_ids_in == draft_prev, q_pr_in, zero_f32))
                acc_prob = mx.minimum(one_f32, p_d / mx.maximum(q_d, eps_f32))
                acc_mx = (q_d > zero_f32) & (u_acc < acc_prob)

                sm_after_d = _mark_seen(sm_in, draft_prev)
                b_ids, b_probs = _topk_dist(lg2[1], sm_after_d)
                t_bon = _pick(b_ids, b_probs, u_bon)

                eq_pq = (p_ids[:, None] == q_ids_in[None, :])
                q_for_p = mx.sum(mx.where(eq_pq, q_pr_in[None, :], zero_f32), axis=1)
                res = mx.maximum(p_probs - q_for_p, zero_f32)
                rs = mx.sum(res)
                res_p = mx.where(rs > eps_f32, res / mx.maximum(rs, eps_f32), p_probs)
                t_ver = _pick(p_ids, res_p, u_res)

                sm_acc = _mark_seen(sm_after_d, t_bon)
                sm_rej = _mark_seen(sm_in, t_ver)
                sm_nxt = mx.where(acc_mx, sm_acc, sm_rej) if sm_in is not None else None

                S_nxt = [mx.where(acc_mx, S2_l[i], S1_l[i]) for i in range(n_gdn)]
                c_nxt = [mx.where(acc_mx, c2_l[i], c1_l[i]) for i in range(n_gdn)]

                # Causal 2-token MTP fused inside SAME Metal graph!
                tok_m0 = mx.where(acc_mx, draft_prev, t_ver)
                mtp_in_toks = mx.stack([tok_m0, t_bon], axis=0)
                emb_m = self.embed_lookup(mtp_in_toks)[None, :, :]
                _, er = self._rms_rot64(emb_m, mp["pre_e"], self.h64_mx)
                _, hr = self._rms_rot64(h_s, mp["pre_h"], self.h64_mx)
                fc_in = mx.concatenate([er, hr], axis=-1) if self.mtp_emb_first else mx.concatenate([hr, er], axis=-1)
                u = self.qmm(fc_in, mp["fc"])
                _, xmr = self._rms_rot64(u, mp["in_ln"], self.h64_mx)
                idx2_m = idx2 + rope_off
                mq, mk_m, mv_m, mgs = self._fullattn_qkv_prep(self.qmm(xmr, mp["w_qkv"]), mp["qn"], mp["kn"], cos_tbl[idx2_m][None, None, :, :], sin_tbl[idx2_m][None, None, :, :])
                mtp_k_flat[fidx] = mk_m.reshape(-1, self.ATTN_HD)
                mtp_v_flat[fidx] = mv_m.reshape(-1, self.ATTN_HD)
                mk_v = mtp_k_flat.reshape(1, self.N_KV_HEADS, max_seq, self.ATTN_HD)[:, :, :tot_kv, :]
                mv_v = mtp_v_flat.reshape(1, self.N_KV_HEADS, max_seq, self.ATTN_HD)[:, :, :tot_kv, :]
                matt = mx.fast.scaled_dot_product_attention(mq, mk_v, mv_v, scale=self.ATTN_SCALE, mask=mk)
                matt = matt.transpose(0, 2, 1, 3).reshape(1, 2, self.FULL_O_DIM) * mgs
                u = u + self.qmm(self._rot64_only(matt, self.h64_mx), mp["wo"])
                _, xmfr = self._rms_rot64(u, mp["po_ln"], self.h64_mx)
                u = u + self.wdown(self._swiglu_act(self.qmm(xmfr, mp["w_gu"])), mp["wd"])
                u_pick = mx.where(acc_mx, u[:, 1:2, :], u[:, 0:1, :])
                _, mlr = self._rms_rot64(u_pick, mp["norm"], self.h64_mx)
                q_ids_nxt, q_pr_nxt = _topk_dist(self.qmm(mlr[:, 0, :], self.lm_head_q), sm_nxt)
                nxt_draft = _pick(q_ids_nxt, q_pr_nxt, u_dr).reshape(1)
                nxt_cur = mx.where(acc_mx, t_bon, t_ver).reshape(1)
                tok_p_nxt = mx.concatenate([nxt_cur, nxt_draft], axis=0)
                pos_nxt = pos_m + mx.where(acc_mx, two_i32, one_i32)
                meta_o = mx.stack([tok_m0, t_bon, draft_prev, acc_mx.astype(mx.int32)], axis=0)
                ev_o = [meta_o, tok_p_nxt, pos_nxt, q_ids_nxt, q_pr_nxt, S_nxt, c_nxt, k_flat, v_flat, mtp_k_flat, mtp_v_flat]
                if sm_nxt is not None:
                    ev_o.append(sm_nxt)
                mx.async_eval(*ev_o)
                return meta_o, tok_p_nxt, pos_nxt, q_ids_nxt, q_pr_nxt, S_nxt, c_nxt, sm_nxt

            step_sub = 1
            pend_meta, tok_pair, pos_mx, q_ids_mx, q_probs_mx, dn_S, dn_c, seen_m = _submit_stoch(
                step_sub, tok_pair, pos_mx, dn_S, dn_c, q_ids_mx, q_probs_mx, seen_m
            )
            while len(gen_ids) < max_new_tokens:
                can_pipe = (len(gen_ids) + 2 < max_new_tokens)
                if can_pipe:
                    step_sub += 1
                    nxt_meta, tok_pair, pos_mx, q_ids_mx, q_probs_mx, dn_S, dn_c, seen_m = _submit_stoch(
                        step_sub, tok_pair, pos_mx, dn_S, dn_c, q_ids_mx, q_probs_mx, seen_m
                    )
                else:
                    nxt_meta = None
                t0_v, t1_v, dp_v, acc_v = pend_meta.tolist()
                n_steps += 1
                n_drafted += 1
                if acc_v:
                    n_accepted += 1
                    gen_ids.append(t0_v); seen.add(t0_v)
                    if t0_v in EOS_IDS or len(gen_ids) >= max_new_tokens:
                        break
                    gen_ids.append(t1_v); seen.add(t1_v)
                    if t1_v in EOS_IDS or len(gen_ids) >= max_new_tokens:
                        break
                else:
                    gen_ids.append(t0_v); seen.add(t0_v)
                    if t0_v in EOS_IDS or len(gen_ids) >= max_new_tokens:
                        break
                now_p = time.perf_counter()
                if now_p - last_p >= 45.0:
                    inst_tps = (len(gen_ids) - last_g) / max(now_p - last_p, 1e-6)
                    pk_g = mx.get_peak_memory() / (1024**3)
                    print(f"    [MTP-PULSE {now_p-t_dec:5.0f}s] gen={len(gen_ids):5d} | closed={THINK_CLOSE_ID in seen} | inst={inst_tps:5.2f} tok/s | acc={100*n_accepted/max(n_drafted,1):4.1f}% | peak={pk_g:.2f}G", flush=True)
                    last_p = now_p
                    last_g = len(gen_ids)
                if nxt_meta is not None:
                    pend_meta = nxt_meta
                else:
                    step_sub += 1
                    pend_meta, tok_pair, pos_mx, q_ids_mx, q_probs_mx, dn_S, dn_c, seen_m = _submit_stoch(
                        step_sub, tok_pair, pos_mx, dn_S, dn_c, q_ids_mx, q_probs_mx, seen_m
                    )
        else:
            # Exact lossless speculative sampling fallback when top_k <= 0 (full-vocab sort)
            q_ids, q_probs, q_map = sparse_dist_np(np.array(lg_m0, dtype=np.float32), temperature, top_p, top_k, presence_penalty, seen)
            draft_tok = int(q_ids[min(int(np.searchsorted(np.cumsum(q_probs), float(rng.random()), side="right")), len(q_ids) - 1)])
            pos = Tp
            while len(gen_ids) < max_new_tokens:
                tot_kv = pos + 2
                idx2 = mx.array([pos, pos + 1], dtype=mx.int32)
                fidx = (h_base + idx2[None, :]).reshape(-1)
                cp = cos_tbl[idx2][None, None, :, :]
                sp = sin_tbl[idx2][None, None, :, :]
                mk = mx.where(ar_seq[:, :tot_kv] <= idx2[:, None], zero_f16, ninf_f16)[None, None, :, :]
                h_s = self.embed_lookup(mx.array([tok_cur, draft_tok], dtype=mx.int32))[None, :, :]
                S1_l, c1_l, S2_l, c2_l = [], [], [], []
                fi = di = 0
                for lp in self.layers:
                    x, xr = self._rms_rot64(h_s, lp["in_ln"], self.h64_mx)
                    if lp["is_full"]:
                        q, k, v, ga = self._fullattn_qkv_prep(self.qmm(xr, lp["w_qkv"]), lp["qn"], lp["kn"], cp, sp)
                        k_flat[fi][fidx] = k.reshape(-1, self.ATTN_HD)
                        v_flat[fi][fidx] = v.reshape(-1, self.ATTN_HD)
                        kv_k_v = k_flat[fi].reshape(1, self.N_KV_HEADS, max_seq, self.ATTN_HD)[:, :, :tot_kv, :]
                        kv_v_v = v_flat[fi].reshape(1, self.N_KV_HEADS, max_seq, self.ATTN_HD)[:, :, :tot_kv, :]
                        att = mx.fast.scaled_dot_product_attention(q, kv_k_v, kv_v_v, scale=self.ATTN_SCALE, mask=mk)
                        att = att.transpose(0, 2, 1, 3).reshape(1, 2, self.FULL_O_DIM) * ga
                        y_a = self.qmm(self._rot64_only(att, self.h64_mx), lp["wo"])
                        fi += 1
                    else:
                        qkvz = self.qmm(xr, lp["w_qkvz"])
                        ab = mx.matmul(x.astype(mx.float16), lp["w_ab_T"])
                        qr, kr, vr, dec, bet, z, xp = self._dn_prep_k(qkvz, ab, dn_c[di], lp["cw"], lp["dt_b"], lp["neg_exp_A"])
                        S_st, ot = self._kern_dn2(
                            inputs=[dn_S[di], qr, kr, vr, dec, bet],
                            grid=(4 * 128, self.DN_VAL_HEADS, 1), threadgroup=(128, 1, 1),
                            output_shapes=[(2, 1, self.DN_VAL_HEADS, self.DN_HD, self.DN_HD), (1, 2, self.DN_VAL_HEADS, self.DN_HD)],
                            output_dtypes=[mx.float32, mx.float32],
                        )
                        S1_l.append(S_st[0]); c1_l.append(xp[:, 1:4, :])
                        S2_l.append(S_st[1]); c2_l.append(xp[:, 2:5, :])
                        gated = self._dn_post_k(ot, z, lp["la_n"])
                        y_a = self.qmm(self._rot64_only(gated, self.h64_mx), lp["wout"])
                        di += 1
                    h_s = h_s + y_a
                    _, xfr = self._rms_rot64(h_s, lp["po_ln"], self.h64_mx)
                    h_s = h_s + self.wdown(self._swiglu_act(self.qmm(xfr, lp["w_gu"])), lp["wd"])

                _, hlr = self._rms_rot64(h_s, self.final_ln, self.h64_mx)
                lg2 = self.qmm(hlr[0], self.lm_head_q)
                mx.eval(lg2)
                lg2_np = np.array(lg2, dtype=np.float32)

                n_steps += 1
                n_drafted += 1
                p_ids, p_probs, p_map = sparse_dist_np(lg2_np[0], temperature, top_p, top_k, presence_penalty, seen)
                p_d = p_map.get(draft_tok, 0.0)
                q_d = q_map.get(draft_tok, 0.0)
                if q_d > 0.0 and float(rng.random()) < min(1.0, p_d / q_d):
                    n_accepted += 1
                    dn_S, dn_c = S2_l, c2_l
                    gen_ids.append(draft_tok); seen.add(draft_tok)
                    if draft_tok in EOS_IDS or len(gen_ids) >= max_new_tokens:
                        break
                    t_bonus = sample_token_np(lg2_np[1], temperature, top_p, top_k, presence_penalty, seen, rng)
                    gen_ids.append(t_bonus); seen.add(t_bonus)
                    if t_bonus in EOS_IDS or len(gen_ids) >= max_new_tokens:
                        break
                    lg_m, _ = self._mtp_forward_flat(mx.array([draft_tok, t_bonus], dtype=mx.int32), h_s, pos, mtp_k_flat, mtp_v_flat, max_seq, cos_tbl, sin_tbl)
                    tok_cur = t_bonus
                    pos += 2
                else:
                    dn_S, dn_c = S1_l, c1_l
                    res = np.array([max(0.0, float(pr) - q_map.get(int(idx), 0.0)) for idx, pr in zip(p_ids, p_probs)], dtype=np.float64)
                    rs = float(res.sum())
                    res = (res / rs) if rs > 1e-12 else p_probs
                    t_ver = int(p_ids[min(int(np.searchsorted(np.cumsum(res), float(rng.random()), side="right")), len(p_ids) - 1)])
                    gen_ids.append(t_ver); seen.add(t_ver)
                    if t_ver in EOS_IDS or len(gen_ids) >= max_new_tokens:
                        break
                    lg_m, _ = self._mtp_forward_flat(mx.array([t_ver], dtype=mx.int32), h_s[:, 0:1, :], pos, mtp_k_flat, mtp_v_flat, max_seq, cos_tbl, sin_tbl)
                    tok_cur = t_ver
                    pos += 1
                mx.eval(lg_m, mtp_k_flat, mtp_v_flat)
                q_ids, q_probs, q_map = sparse_dist_np(np.array(lg_m, dtype=np.float32), temperature, top_p, top_k, presence_penalty, seen)
                draft_tok = int(q_ids[min(int(np.searchsorted(np.cumsum(q_probs), float(rng.random()), side="right")), len(q_ids) - 1)])
                now_p = time.perf_counter()
                if now_p - last_p >= 45.0:
                    inst_tps = (len(gen_ids) - last_g) / max(now_p - last_p, 1e-6)
                    pk_g = mx.get_peak_memory() / (1024**3)
                    closed_now = (THINK_CLOSE_ID in seen)
                    print(f"    [MTP-PULSE {now_p-t_dec:5.0f}s] gen={len(gen_ids):5d} | closed={closed_now} | inst={inst_tps:5.2f} tok/s | acc={100*n_accepted/max(n_drafted,1):4.1f}% | peak={pk_g:.2f}G", flush=True)
                    last_p = now_p
                    last_g = len(gen_ids)

        dec_s = time.perf_counter() - t_dec
        dec_toks = max(0, len(gen_ids) - 1)
        pk_g = round(mx.get_peak_memory() / (1024**3), 3)
        del k_flat, v_flat, dn_S, dn_c, mtp_k_flat, mtp_v_flat, cos_tbl, sin_tbl, h_all
        gc.collect()
        mx.clear_cache()
        return {
            "mode": "mtp_k1_spec", "kv_mode": "dense", "kv_gib": round(kv_gib, 3),
            "prompt_tokens": Tp, "gen_tokens": len(gen_ids),
            "ttft_s": round(ttft, 2), "decode_tok_s": round(dec_toks / max(dec_s, 1e-6), 2),
            "mtp_accept_rate": round(n_accepted / max(n_drafted, 1), 4),
            "avg_toks_per_step": round(dec_toks / max(n_steps, 1), 3),
            "verify_steps": n_steps,
            "peak_gib": pk_g,
            "output_text": self.tok.decode(gen_ids, skip_special_tokens=False), "gen_ids": gen_ids,
        }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sph", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--mtp", type=Path, default=None)
    ap.add_argument("--prompt", type=str, default="Compute 17 * 23 and put the answer in \\boxed{}.")
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--T", type=float, default=1.0)
    ap.add_argument("--pp", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--effort", type=str, default="xhigh", choices=["xhigh", "medium", "low"])
    ap.add_argument("--kv-mode", type=str, default="dense", choices=["dense", "k4v4_s63", "k8v4_s63"])
    ap.add_argument("--fast-prefill", type=int, default=0, choices=[0, 1], help="0: exact P0; 1: P1 NoPE-192 Block-Anchor (Top-B=16 prefill+decode in kv_layers & mtp_kv)")
    ap.add_argument("--anchor-top-b-prefill", type=int, default=None)
    ap.add_argument("--anchor-top-b-decode", type=int, default=None)
    ap.add_argument("--anchor-min-far", type=int, default=2048)
    ap.add_argument("--verify-parity", action="store_true", help="Run BOTH standard and MTP at T=0 to prove exact bit-identical parity + speedup!")
    args = ap.parse_args()
    ab_p = args.anchor_top_b_prefill if args.anchor_top_b_prefill is not None else (16 if args.fast_prefill >= 1 else 0)
    ab_d = args.anchor_top_b_decode if args.anchor_top_b_decode is not None else (16 if args.fast_prefill >= 1 else 0)
    eng = Cuckoo27BMetalEngine(args.sph, args.tokenizer, args.mtp)
    if args.verify_parity and args.mtp:
        r0 = eng.generate_single(args.prompt, max_new_tokens=args.max_new, temperature=0.0, presence_penalty=0.0, seed=args.seed, reasoning_effort=args.effort, kv_mode=args.kv_mode, anchor_top_b_prefill=ab_p, anchor_top_b_decode=ab_d, anchor_min_far=args.anchor_min_far)
        r1 = eng.generate_speculative_k1(args.prompt, max_new_tokens=args.max_new, temperature=0.0, presence_penalty=0.0, seed=args.seed, reasoning_effort=args.effort, kv_mode=args.kv_mode, anchor_top_b_prefill=ab_p, anchor_top_b_decode=ab_d, anchor_min_far=args.anchor_min_far)
        match = (r0["gen_ids"] == r1["gen_ids"])
        print(json.dumps({
            "kv_mode": args.kv_mode, "kv_gib": r1.get("kv_gib"),
            "anchor_top_b": [ab_p, ab_d],
            "bit_identical_t0": match,
            "std_tok_s": r0["decode_tok_s"], "mtp_tok_s": r1["decode_tok_s"],
            "speedup": round(r1["decode_tok_s"] / max(r0["decode_tok_s"], 1e-6), 3),
            "mtp_accept_rate": r1["mtp_accept_rate"], "avg_toks_per_step": r1["avg_toks_per_step"],
            "peak_gib": r1["peak_gib"], "gen_tokens": r1["gen_tokens"],
        }, indent=2))
        return
    if args.mtp is not None and args.mtp.exists():
        res = eng.generate_speculative_k1(args.prompt, max_new_tokens=args.max_new, temperature=args.T, presence_penalty=args.pp, seed=args.seed, reasoning_effort=args.effort, kv_mode=args.kv_mode, anchor_top_b_prefill=ab_p, anchor_top_b_decode=ab_d, anchor_min_far=args.anchor_min_far)
    else:
        res = eng.generate_single(args.prompt, max_new_tokens=args.max_new, temperature=args.T, presence_penalty=args.pp, seed=args.seed, reasoning_effort=args.effort, kv_mode=args.kv_mode, anchor_top_b_prefill=ab_p, anchor_top_b_decode=ab_d, anchor_min_far=args.anchor_min_far)
    print(json.dumps({k: v for k, v in res.items() if k not in ("output_text", "gen_ids")}, indent=2))
    print("\n--- OUTPUT ---\n" + res["output_text"])


if __name__ == "__main__":
    main()
