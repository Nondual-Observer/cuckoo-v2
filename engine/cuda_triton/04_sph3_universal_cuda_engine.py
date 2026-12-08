#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
04_sph3_universal_cuda_engine.py
================================================================================
Self-contained Universal `.sph v3` (`SPH3V30\0`, `S63_FP16`, `sg=64`, `FP16` scales)
CUDA Inference Engine supporting BOTH Qwen3.5-9B (L=32) AND Qwen3.8-27B (L=64)
by reading every architectural dimension directly from the `.sph` header (`arch`).

Features:
  - Fused Triton 1-pass `uint4 -> S63 LUT16 * FP16` unpack into reusable scratch buffer
  - Native `BF16` Tensor Cores on Ampere/Ada/Hopper (`SM >= 8`), `FP16` on Turing (`SM 7.5`)
  - Exact `FP32` RMSNorm, `conv1d`, L2-norm, and GatedDeltaNet recurrent state `S`
  - Exact `FP64 rem2pi` partial NeoX RoPE (`rot_dim = 64`, `theta = 10M`) up to `262K`
  - Chunked prefill (`chunk=1024`) with Zero-Mask FlashAttention-2 + exact FP32 LSE merge
  - Continuous-Refill batched generation with exact `(T, presence_penalty, top_p, top_k, seed)`
  - Official Qwen3.8 chat template formatter (`reasoning_effort = xhigh | medium | low`)
  - Built-in `forward_prefill_hidden()` for layer-by-layer BF16-vs-SPH Gate 66 X-ray!
================================================================================
"""
from __future__ import annotations

import gc
import importlib.util
import json
import math
import os
import struct
import time
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer


def _load_tkv_module():
    p = Path(__file__).resolve().parent / "04b_spherical_tiered_kv_triton.py"
    if not p.exists():
        return None
    spec = importlib.util.spec_from_file_location("sph3_tkv_mod", str(p))
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_TKV_MOD = _load_tkv_module()


def _load_gdn_module():
    p = Path(__file__).resolve().parent / "04c_gdn_fused_triton.py"
    if not p.exists():
        return None
    spec = importlib.util.spec_from_file_location("sph3_gdn_mod", str(p))
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_GDN_MOD = _load_gdn_module()


def _load_w4a16_module():
    p = Path(__file__).resolve().parent / "04d_w4a16_tensorcore_triton.py"
    if not p.exists():
        return None
    spec = importlib.util.spec_from_file_location("sph3_w4a16_mod", str(p))
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_TC_MOD = _load_w4a16_module()

SPH3_MAGIC = b"SPH3V30\0"
S63_POS_NP = np.array([0.04814, 0.14543, 0.24589, 0.35224, 0.46844, 0.60124, 0.76462, 1.00000], dtype=np.float32)
S63_LUT_NP = np.concatenate([-S63_POS_NP[::-1], S63_POS_NP]).astype(np.float32)

EOS_IDS = {248044, 248046}
TID_THINK = 248068
TID_CLOSE = 248069

REASONING_EFFORT_PROMPTS = {
    "xhigh": "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.",
    "medium": "",
    "low": "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.",
}


def format_qwen38_prompt(
    user_prompt: str,
    system_prompt: str = "",
    enable_thinking: bool = True,
    reasoning_effort: str = "xhigh",
) -> str:
    """Exact replica of Qwen3.8-27B chat_template.jinja for single-turn text prompts."""
    r_inst = REASONING_EFFORT_PROMPTS.get(reasoning_effort, "") if enable_thinking else ""
    parts: list[str] = []
    sys_parts = [p for p in (r_inst, system_prompt.strip()) if p]
    if sys_parts:
        parts.append("<|im_start|>system\n" + "\n\n".join(sys_parts) + "<|im_end|>\n")
    parts.append(f"<|im_start|>user\n{user_prompt.strip()}<|im_end|>\n")
    parts.append("<|im_start|>assistant\n" + ("<think>\n" if enable_thinking else "<think>\n\n</think>\n\n"))
    return "".join(parts)


def make_fwht64_matrix(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    h = torch.tensor([[1.0, 1.0], [1.0, -1.0]], dtype=torch.float32, device=device)
    for _ in range(5):
        h = torch.kron(h, torch.tensor([[1.0, 1.0], [1.0, -1.0]], dtype=torch.float32, device=device))
    return (h / 8.0).to(dtype)


def fwht64_last(x: torch.Tensor, H64: torch.Tensor) -> torch.Tensor:
    return torch.matmul(x.reshape(-1, 64), H64.to(x.dtype)).reshape(x.shape)


def rms_norm_fp32(x: torch.Tensor, w_eff: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * w_eff).to(x.dtype)


def apply_partial_neox_rope_4d(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rot_dim: int = 64) -> torch.Tensor:
    xr = x[..., :rot_dim]
    xn = x[..., rot_dim:]
    half = rot_dim // 2
    x1, x2 = xr[..., :half], xr[..., half:]
    c = cos.to(x.dtype)
    s = sin.to(x.dtype)
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s, xn], dim=-1)


_DN_MASK_CACHE: dict[tuple[str, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _get_dn_chunk_masks(device: torch.device, C: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    key = (str(device), C)
    hit = _DN_MASK_CACHE.get(key)
    if hit is not None:
        return hit
    idx = torch.arange(C, device=device)
    tril_mask = idx[:, None] >= idx[None, :]
    strict_tril = idx[:, None] > idx[None, :]
    eye_c = torch.eye(C, dtype=torch.float32, device=device)
    _DN_MASK_CACHE[key] = (tril_mask, strict_tril, eye_c)
    return tril_mask, strict_tril, eye_c


def _check_sdpa_enable_gqa() -> bool:
    try:
        q = torch.zeros((1, 2, 1, 8), dtype=torch.float32)
        k = torch.zeros((1, 1, 1, 8), dtype=torch.float32)
        F.scaled_dot_product_attention(q, k, k, enable_gqa=True)
        return True
    except Exception:
        return False


_HAS_SDPA_GQA = _check_sdpa_enable_gqa()


def sdpa_gqa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    attn_mask: torch.Tensor | None = None,
    is_causal: bool = False,
    scale: float | None = None,
) -> torch.Tensor:
    """Zero-copy native GQA SDPA on PyTorch >= 2.5 (kills 6x K/V HBM copy!), with safe fallback."""
    if _HAS_SDPA_GQA or q.shape[1] == k.shape[1]:
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, is_causal=is_causal, scale=scale,
            enable_gqa=(q.shape[1] != k.shape[1]),
        )
    rep = q.shape[1] // k.shape[1]
    return F.scaled_dot_product_attention(
        q, k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1),
        attn_mask=attn_mask, is_causal=is_causal, scale=scale,
    )


def deltanet_prefill_chunkwise(q, k, v, g_log, beta, S_init=None, chunk_size: int = 64):
    """
    Batched WY-Representation Chunkwise DeltaNet Prefill (100% bit-exact to sequential chunks!):
      - Accepts BOTH unrepeated GQA `q, k` (`H_k = 16`, `H_v = 48` -> 3x fewer `kk/qk` matmuls!) and repeated `H_k == H_v`.
      - Solves ALL `N_c = T // chunk_size` lower-triangular WY systems `(U, W)` in ONE batched `solve_triangular` call!
      - Dispatches the `ci = 0..N_c-1` state recurrence through fused Triton `_gdn_chunk_recurrence_kernel` (`04c`)
        on CUDA (holding `S` 100% in registers -> kills `3 * NC * 48` Python launches!).
    """
    B, T, Hk, Dk = q.shape
    H = v.shape[2]
    Dv = v.shape[-1]
    gqa_rep = H // Hk
    assert H == Hk * gqa_rep, f"H={H} not divisible by Hk={Hk}"
    S = torch.zeros((B, H, Dk, Dv), dtype=torch.float32, device=q.device) if S_init is None else S_init.clone()
    outs = torch.empty((B, T, H, Dv), dtype=torch.float32, device=q.device)
    if T <= 8:
        q_e = q.repeat_interleave(gqa_rep, dim=2) if gqa_rep > 1 else q
        k_e = k.repeat_interleave(gqa_rep, dim=2) if gqa_rep > 1 else k
        for t in range(T):
            S = S * torch.exp(g_log[:, t, :])[:, :, None, None]
            kt, vt, bt = k_e[:, t], v[:, t], beta[:, t, :, None]
            kv_mem = torch.einsum("bhk,bhkv->bhv", kt, S)
            S = S + torch.einsum("bhk,bhv->bhkv", kt, (vt - kv_mem) * bt)
            outs[:, t] = torch.einsum("bhk,bhkv->bhv", q_e[:, t], S)
        return outs, S
    q_kh, k_kh, v_h = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    g_h, b_h = g_log.transpose(1, 2), beta.transpose(1, 2)

    n_full = T // chunk_size
    if n_full >= 2:
        C = chunk_size
        Tf = n_full * C
        tril_mask, strict_tril, eye_c = _get_dn_chunk_masks(q.device, C)
        qc_kh = q_kh[:, :, :Tf, :].reshape(B, Hk, n_full, C, Dk)
        kc_kh = k_kh[:, :, :Tf, :].reshape(B, Hk, n_full, C, Dk)
        vc = v_h[:, :, :Tf, :].reshape(B, H, n_full, C, Dv)
        gc = g_h[:, :, :Tf].reshape(B, H, n_full, C)
        bc = b_h[:, :, :Tf].reshape(B, H, n_full, C)

        L = torch.cumsum(gc, dim=-1)  # [B, H, n_full, C]
        diff = L.unsqueeze(-1) - L.unsqueeze(-2)
        gamma = torch.where(tril_mask, torch.exp(torch.where(tril_mask, diff, torch.zeros_like(diff))), torch.zeros_like(diff))
        # 3x fewer matmuls: compute `kk` and `qk` on `Hk=16` key heads, then expand to `H=48`!
        kk_kh = torch.matmul(kc_kh, kc_kh.transpose(-1, -2))
        qk_kh = torch.matmul(qc_kh, kc_kh.transpose(-1, -2))
        kk = kk_kh.repeat_interleave(gqa_rep, dim=1) if gqa_rep > 1 else kk_kh
        qk = (qk_kh.repeat_interleave(gqa_rep, dim=1) if gqa_rep > 1 else qk_kh) * gamma

        A = torch.where(strict_tril, bc.unsqueeze(-1) * gamma * kk, torch.zeros_like(kk))
        M = eye_c.view(1, 1, 1, C, C) + A
        exp_L = torch.exp(L)
        kc = kc_kh.repeat_interleave(gqa_rep, dim=1) if gqa_rep > 1 else kc_kh
        qc = qc_kh.repeat_interleave(gqa_rep, dim=1) if gqa_rep > 1 else qc_kh
        rhs = torch.cat((vc * bc.unsqueeze(-1), kc * (bc * exp_L).unsqueeze(-1)), dim=-1)  # [B, H, n_full, C, Dv+Dk]
        UW = torch.linalg.solve_triangular(M, rhs, upper=False, unitriangular=True)
        U = UW[..., :Dv]
        W = UW[..., Dv:]

        q_exp = qc * exp_L.unsqueeze(-1)
        L_last = L[..., -1:]
        exp_L_last = torch.exp(L_last).squeeze(-1)  # [B, H, n_full]
        k_dec = kc * torch.exp(L_last - L).unsqueeze(-1)  # [B, H, n_full, C, Dk]

        if _GDN_MOD is not None and hasattr(_GDN_MOD, "deltanet_chunk_recurrence_fused"):
            outs_f, S = _GDN_MOD.deltanet_chunk_recurrence_fused(U, W, qk, q_exp, k_dec, exp_L_last, S)
        else:
            outs_f = torch.empty((B, H, n_full, C, Dv), dtype=torch.float32, device=q.device)
            k_rem_t = k_dec.transpose(-1, -2)
            eg_v = exp_L_last.unsqueeze(-1).unsqueeze(-1)
            for ci in range(n_full):
                delta_c = U[:, :, ci] - torch.matmul(W[:, :, ci], S)
                outs_f[:, :, ci] = torch.matmul(q_exp[:, :, ci], S) + torch.matmul(qk[:, :, ci], delta_c)
                S = S * eg_v[:, :, ci] + torch.matmul(k_rem_t[:, :, ci], delta_c)
        outs[:, :Tf] = outs_f.reshape(B, H, Tf, Dv).transpose(1, 2)
        start_rem = Tf
    else:
        start_rem = 0

    for start in range(start_rem, T, chunk_size):
        end = min(start + chunk_size, T)
        C = end - start
        tril_mask, strict_tril, eye_c = _get_dn_chunk_masks(q.device, C)
        qc_kh, kc_kh = q_kh[:, :, start:end, :], k_kh[:, :, start:end, :]
        vc = v_h[:, :, start:end, :]
        gc, bc = g_h[:, :, start:end], b_h[:, :, start:end]
        L = torch.cumsum(gc, dim=-1)
        diff = L.unsqueeze(-1) - L.unsqueeze(-2)
        gamma = torch.where(tril_mask, torch.exp(torch.where(tril_mask, diff, torch.zeros_like(diff))), torch.zeros_like(diff))
        kk_kh = torch.matmul(kc_kh, kc_kh.transpose(-1, -2))
        qk_kh = torch.matmul(qc_kh, kc_kh.transpose(-1, -2))
        kk = kk_kh.repeat_interleave(gqa_rep, dim=1) if gqa_rep > 1 else kk_kh
        qk = (qk_kh.repeat_interleave(gqa_rep, dim=1) if gqa_rep > 1 else qk_kh) * gamma
        A = torch.where(strict_tril, bc.unsqueeze(-1) * gamma * kk, torch.zeros_like(kk))
        M = eye_c.view(1, 1, C, C) + A
        exp_L = torch.exp(L)
        kc = kc_kh.repeat_interleave(gqa_rep, dim=1) if gqa_rep > 1 else kc_kh
        qc = qc_kh.repeat_interleave(gqa_rep, dim=1) if gqa_rep > 1 else qc_kh
        rhs = torch.cat((vc * bc.unsqueeze(-1), kc * (bc * exp_L).unsqueeze(-1)), dim=-1)
        UW = torch.linalg.solve_triangular(M, rhs, upper=False, unitriangular=True)
        U, W = UW[..., :Dv], UW[..., Dv:]
        delta_c = U - torch.matmul(W, S)
        out_c = torch.matmul(qc * exp_L.unsqueeze(-1), S) + torch.matmul(qk, delta_c)
        outs[:, start:end] = out_c.transpose(1, 2)
        L_last = L[:, :, -1:]
        exp_rem = torch.exp(L_last - L)
        S = S * torch.exp(L_last).unsqueeze(-1) + torch.matmul((kc * exp_rem.unsqueeze(-1)).transpose(-1, -2), delta_c)
    return outs, S


def deltanet_decode_step(S, q, k, v, dec, beta):
    S_dec = S * dec[:, :, None, None]
    kv_mem = torch.matmul(k.unsqueeze(-2), S_dec).squeeze(-2)
    delta = (v - kv_mem) * beta[:, :, None]
    S_next = S_dec + k.unsqueeze(-1) * delta.unsqueeze(-2)
    out = torch.matmul(q.unsqueeze(-2), S_next).squeeze(-2)
    return S_next, out


def sparse_dist_np(
    logits_1d: np.ndarray,
    temperature: float = 0.60,
    top_p: float = 0.95,
    top_k: int = 20,
    presence_penalty: float = 0.75,
    seen_ids: set[int] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[int, float]]:
    """Exact sparse sampling distribution (matching `sample_token_from_logits_np`) for lossless MTP rejection sampling."""
    lg = np.array(logits_1d, dtype=np.float32, copy=True)
    if presence_penalty != 0.0 and seen_ids:
        idx_seen = np.fromiter(seen_ids, dtype=np.int64, count=len(seen_ids))
        lg[idx_seen] -= np.float32(presence_penalty)
    if temperature <= 1e-7:
        best = int(np.argmax(lg))
        return np.array([best], dtype=np.int64), np.array([1.0], dtype=np.float64), {best: 1.0}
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
        cand_idx = cand_idx[keep]
        probs_c = probs_c[keep]
        probs_c /= probs_c.sum()
    pmap = {int(i): float(p) for i, p in zip(cand_idx, probs_c)}
    return cand_idx, probs_c, pmap


def sparse_dist_from_topk_np(
    top_vals_1d: np.ndarray,
    top_ids_1d: np.ndarray,
    temperature: float = 0.60,
    top_p: float = 0.95,
) -> tuple[np.ndarray, np.ndarray, dict[int, float]]:
    """Exact sparse distribution from GPU-sorted top_k logits (10000x less PCIe transfer, identical to sparse_dist_np!)."""
    if temperature <= 1e-7 or len(top_ids_1d) == 1:
        best = int(top_ids_1d[0])
        return np.array([best], dtype=np.int64), np.array([1.0], dtype=np.float64), {best: 1.0}
    cand_idx = np.asarray(top_ids_1d, dtype=np.int64)
    cand_lg = (np.asarray(top_vals_1d, dtype=np.float64) * (1.0 / float(temperature)))
    cand_lg = cand_lg - cand_lg[0]
    probs_c = np.exp(cand_lg)
    probs_c /= probs_c.sum()
    if 0.0 < top_p < 1.0:
        csum = np.cumsum(probs_c)
        keep = (csum - probs_c) < top_p
        keep[0] = True
        cand_idx = cand_idx[keep]
        probs_c = probs_c[keep]
        probs_c /= probs_c.sum()
    pmap = {int(i): float(p) for i, p in zip(cand_idx, probs_c)}
    return cand_idx, probs_c, pmap


def sample_token_from_logits_np(
    logits_1d: np.ndarray,
    temperature: float = 0.60,
    top_p: float = 0.95,
    top_k: int = 20,
    presence_penalty: float = 0.75,
    seen_ids: set[int] | None = None,
    rng: np.random.Generator | None = None,
) -> int:
    cand_idx, probs_c, _ = sparse_dist_np(logits_1d, temperature, top_p, top_k, presence_penalty, seen_ids)
    if len(cand_idx) == 1:
        return int(cand_idx[0])
    g = rng if rng is not None else np.random.default_rng()
    pick_pos = min(int(np.searchsorted(np.cumsum(probs_c), float(g.random()), side="right")), len(cand_idx) - 1)
    return int(cand_idx[pick_pos])


_HAS_TRITON = False
try:
    import triton
    import triton.language as tl

    @triton.jit
    def _u4_deq_s63_kernel(u4_ptr, gam_ptr, lut_ptr, out_ptr, N_bytes, sc_half: tl.constexpr, IS_BF16: tl.constexpr, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < N_bytes
        b = tl.load(u4_ptr + offs, mask=m, other=0)
        g = tl.load(gam_ptr + (offs // sc_half), mask=m, other=0.0).to(tl.float32)
        lo = tl.load(lut_ptr + (b & 15).to(tl.int32)) * g
        hi = tl.load(lut_ptr + (b >> 4).to(tl.int32)) * g
        out_offs = pid * (BLOCK * 2) + tl.arange(0, BLOCK * 2)
        m_out = out_offs < (N_bytes * 2)
        if IS_BF16:
            tl.store(out_ptr + out_offs, tl.interleave(lo.to(tl.bfloat16), hi.to(tl.bfloat16)), mask=m_out)
        else:
            tl.store(out_ptr + out_offs, tl.interleave(lo.to(tl.float16), hi.to(tl.float16)), mask=m_out)

    @triton.jit
    def _i8_deq_s255_kernel(i8_ptr, gam_ptr, out_ptr, N_elems, sc_grp: tl.constexpr, IS_BF16: tl.constexpr, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < N_elems
        q = tl.load(i8_ptr + offs, mask=m, other=0).to(tl.float32)
        g = tl.load(gam_ptr + (offs // sc_grp), mask=m, other=0.0).to(tl.float32) * (1.0 / 127.0)
        v = q * g
        if IS_BF16:
            tl.store(out_ptr + offs, v.to(tl.bfloat16), mask=m)
        else:
            tl.store(out_ptr + offs, v.to(tl.float16), mask=m)

    @triton.jit
    def _s63_reg_lut(idx):
        """Pure-register odd-symmetric S63 4-bit LUT decoder (ZERO global memory loads!)."""
        pos = idx >= 8
        m = tl.where(pos, idx - 8, 7 - idx)
        v01 = tl.where(m == 0, 0.04814, 0.14543)
        v23 = tl.where(m == 2, 0.24589, 0.35224)
        v45 = tl.where(m == 4, 0.46844, 0.60124)
        v67 = tl.where(m == 6, 0.76462, 1.00000)
        lo4 = tl.where(m < 2, v01, v23)
        hi4 = tl.where(m < 6, v45, v67)
        mag = tl.where(m < 4, lo4, hi4)
        return tl.where(pos, mag, -mag)

    @triton.jit
    def _s63_zu_gemm_kernel(
        x_ptr, u4_ptr, gam_ptr, y_ptr,
        M, R, K: tl.constexpr, N_GROUPS: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        """Fused Zero-Unpack S63_FP16 (4-bit sg=64) Small-M GEMM with register LUT: y[M,R] = x[M,K] @ W[R,K].T"""
        pid_n = tl.program_id(0)
        pid_m = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_h = tl.arange(0, 32)
        m_mask = offs_m < M
        n_mask = offs_n < R
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        K_HALF: tl.constexpr = K // 2
        for g_idx in range(0, N_GROUPS):
            k0 = g_idx * 64
            xe = tl.load(x_ptr + offs_m[:, None] * K + k0 + offs_h[None, :] * 2, mask=m_mask[:, None], other=0.0)
            xo = tl.load(x_ptr + offs_m[:, None] * K + k0 + offs_h[None, :] * 2 + 1, mask=m_mask[:, None], other=0.0)
            u4 = tl.load(u4_ptr + offs_n[:, None] * K_HALF + g_idx * 32 + offs_h[None, :], mask=n_mask[:, None], other=0)
            g = tl.load(gam_ptr + offs_n * N_GROUPS + g_idx, mask=n_mask, other=0.0).to(tl.float32)
            w_lo = _s63_reg_lut(u4 & 15).to(xe.dtype)
            w_hi = _s63_reg_lut(u4 >> 4).to(xe.dtype)
            acc += (tl.dot(xe, tl.trans(w_lo)) + tl.dot(xo, tl.trans(w_hi))) * g[None, :]
        tl.store(y_ptr + offs_m[:, None] * R + offs_n[None, :], acc.to(y_ptr.dtype.element_ty), mask=m_mask[:, None] & n_mask[None, :])

    @triton.jit
    def _s255_zu_gemm_kernel(
        x_ptr, i8_ptr, gam_ptr, y_ptr,
        M, R, K: tl.constexpr, N_GROUPS: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        """Fused Zero-Unpack S255_FP16 (8-bit sg=64) Small-M GEMM: y[M,R] = x[M,K] @ W[R,K].T"""
        pid_n = tl.program_id(0)
        pid_m = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, 64)
        m_mask = offs_m < M
        n_mask = offs_n < R
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for g_idx in range(0, N_GROUPS):
            k0 = g_idx * 64
            xb = tl.load(x_ptr + offs_m[:, None] * K + k0 + offs_k[None, :], mask=m_mask[:, None], other=0.0)
            wi = tl.load(i8_ptr + offs_n[:, None] * K + k0 + offs_k[None, :], mask=n_mask[:, None], other=0).to(xb.dtype)
            g = tl.load(gam_ptr + offs_n * N_GROUPS + g_idx, mask=n_mask, other=0.0).to(tl.float32) * (1.0 / 127.0)
            acc += tl.dot(xb, tl.trans(wi)) * g[None, :]
        tl.store(y_ptr + offs_m[:, None] * R + offs_n[None, :], acc.to(y_ptr.dtype.element_ty), mask=m_mask[:, None] & n_mask[None, :])

    @triton.jit
    def _s63_zu_gemm_idx_kernel(
        x_ptr, u4_ptr, gam_ptr, row_idx_ptr, y_ptr,
        M, R_sub, K: tl.constexpr, N_GROUPS: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        """Zero-Copy Indexed S63_FP16 (4-bit sg=64) Small-M GEMM for draft_lm_head (0 MiB extra weight VRAM!)."""
        pid_n = tl.program_id(0)
        pid_m = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_h = tl.arange(0, 32)
        m_mask = offs_m < M
        n_mask = offs_n < R_sub
        row_id = tl.load(row_idx_ptr + offs_n, mask=n_mask, other=0).to(tl.int64)
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        K_HALF: tl.constexpr = K // 2
        for g_idx in range(0, N_GROUPS):
            k0 = g_idx * 64
            xe = tl.load(x_ptr + offs_m[:, None] * K + k0 + offs_h[None, :] * 2, mask=m_mask[:, None], other=0.0)
            xo = tl.load(x_ptr + offs_m[:, None] * K + k0 + offs_h[None, :] * 2 + 1, mask=m_mask[:, None], other=0.0)
            u4 = tl.load(u4_ptr + row_id[:, None] * K_HALF + g_idx * 32 + offs_h[None, :], mask=n_mask[:, None], other=0)
            g = tl.load(gam_ptr + row_id * N_GROUPS + g_idx, mask=n_mask, other=0.0).to(tl.float32)
            w_lo = _s63_reg_lut(u4 & 15).to(xe.dtype)
            w_hi = _s63_reg_lut(u4 >> 4).to(xe.dtype)
            acc += (tl.dot(xe, tl.trans(w_lo)) + tl.dot(xo, tl.trans(w_hi))) * g[None, :]
        tl.store(y_ptr + offs_m[:, None] * R_sub + offs_n[None, :], acc.to(y_ptr.dtype.element_ty), mask=m_mask[:, None] & n_mask[None, :])

    @triton.jit
    def _s255_zu_gemm_idx_kernel(
        x_ptr, i8_ptr, gam_ptr, row_idx_ptr, y_ptr,
        M, R_sub, K: tl.constexpr, N_GROUPS: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        """Zero-Copy Indexed S255_FP16 (8-bit sg=64) Small-M GEMM for draft_lm_head (0 MiB extra weight VRAM!)."""
        pid_n = tl.program_id(0)
        pid_m = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, 64)
        m_mask = offs_m < M
        n_mask = offs_n < R_sub
        row_id = tl.load(row_idx_ptr + offs_n, mask=n_mask, other=0).to(tl.int64)
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for g_idx in range(0, N_GROUPS):
            k0 = g_idx * 64
            xb = tl.load(x_ptr + offs_m[:, None] * K + k0 + offs_k[None, :], mask=m_mask[:, None], other=0.0)
            wi = tl.load(i8_ptr + row_id[:, None] * K + k0 + offs_k[None, :], mask=n_mask[:, None], other=0).to(xb.dtype)
            g = tl.load(gam_ptr + row_id * N_GROUPS + g_idx, mask=n_mask, other=0.0).to(tl.float32) * (1.0 / 127.0)
            acc += tl.dot(xb, tl.trans(wi)) * g[None, :]
        tl.store(y_ptr + offs_m[:, None] * R_sub + offs_n[None, :], acc.to(y_ptr.dtype.element_ty), mask=m_mask[:, None] & n_mask[None, :])

    @triton.jit
    def _wd_s63_zu_kernel(
        c_ptr, u4_ptr, gam_ptr, part_ptr,
        M, K: tl.constexpr, N: tl.constexpr, N_GROUPS: tl.constexpr,
        SPLIT_K: tl.constexpr, BLOCK_M: tl.constexpr,
    ):
        """Fused Zero-Unpack Split-K W_down (4-bit sg=64 along N) with register LUT: part[SPLIT_K,M,N] = c[M,K] @ Wd[K,N]"""
        pid_n = tl.program_id(0)
        pid_k = tl.program_id(1)
        pid_m = tl.program_id(2)
        K_PER: tl.constexpr = K // SPLIT_K
        k_start = pid_k * K_PER
        k_end = k_start + K_PER
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_h = tl.arange(0, 32)
        m_mask = offs_m < M
        N_HALF: tl.constexpr = N // 2
        acc_e = tl.zeros((BLOCK_M, 32), dtype=tl.float32)
        acc_o = tl.zeros((BLOCK_M, 32), dtype=tl.float32)
        for k0 in range(k_start, k_end, 32):
            offs_k = k0 + tl.arange(0, 32)
            cb = tl.load(c_ptr + offs_m[:, None] * K + offs_k[None, :], mask=m_mask[:, None], other=0.0).to(tl.float32)
            gb = tl.load(gam_ptr + offs_k * N_GROUPS + pid_n).to(tl.float32)
            cg = (cb * gb[None, :]).to(c_ptr.dtype.element_ty)
            u4 = tl.load(u4_ptr + offs_k[:, None] * N_HALF + pid_n * 32 + offs_h[None, :])
            w_lo = _s63_reg_lut(u4 & 15).to(cg.dtype)
            w_hi = _s63_reg_lut(u4 >> 4).to(cg.dtype)
            acc_e += tl.dot(cg, w_lo)
            acc_o += tl.dot(cg, w_hi)
        p_base = pid_k * M * N + offs_m[:, None] * N + pid_n * 64
        tl.store(part_ptr + p_base + offs_h[None, :] * 2, acc_e, mask=m_mask[:, None])
        tl.store(part_ptr + p_base + offs_h[None, :] * 2 + 1, acc_o, mask=m_mask[:, None])

    @triton.jit
    def _wd_s255_zu_kernel(
        c_ptr, i8_ptr, gam_ptr, part_ptr,
        M, K: tl.constexpr, N: tl.constexpr, N_GROUPS: tl.constexpr,
        SPLIT_K: tl.constexpr, BLOCK_M: tl.constexpr,
    ):
        """Fused Zero-Unpack Split-K W_down (8-bit sg=64 along N): part[SPLIT_K,M,N] = c[M,K] @ Wd[K,N]"""
        pid_n = tl.program_id(0)
        pid_k = tl.program_id(1)
        pid_m = tl.program_id(2)
        K_PER: tl.constexpr = K // SPLIT_K
        k_start = pid_k * K_PER
        k_end = k_start + K_PER
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n64 = tl.arange(0, 64)
        m_mask = offs_m < M
        acc = tl.zeros((BLOCK_M, 64), dtype=tl.float32)
        for k0 in range(k_start, k_end, 32):
            offs_k = k0 + tl.arange(0, 32)
            cb = tl.load(c_ptr + offs_m[:, None] * K + offs_k[None, :], mask=m_mask[:, None], other=0.0).to(tl.float32)
            gb = tl.load(gam_ptr + offs_k * N_GROUPS + pid_n).to(tl.float32) * (1.0 / 127.0)
            cg = (cb * gb[None, :]).to(c_ptr.dtype.element_ty)
            wi = tl.load(i8_ptr + offs_k[:, None] * N + pid_n * 64 + offs_n64[None, :]).to(cg.dtype)
            acc += tl.dot(cg, wi)
        p_base = pid_k * M * N + offs_m[:, None] * N + pid_n * 64
        tl.store(part_ptr + p_base + offs_n64[None, :], acc, mask=m_mask[:, None])

    _HAS_TRITON = True
except Exception:
    _HAS_TRITON = False

_SCRATCH_BUF: dict[tuple[str, int], torch.Tensor] = {}


@torch.no_grad()
def dequant_u4_rot(
    packed_u8: torch.Tensor,
    gam: torch.Tensor,
    sc_grp: int,
    out_dtype: torch.dtype,
    lut16: torch.Tensor,
    planar32: bool = False,
) -> torch.Tensor:
    if planar32 and _TC_MOD is not None:
        return _TC_MOD.dequant_u4_planar32(packed_u8, gam, sc_grp, out_dtype, lut16, _SCRATCH_BUF)
    R, Ch = packed_u8.shape
    C = Ch * 2
    if _HAS_TRITON and packed_u8.is_cuda and out_dtype in (torch.float16, torch.bfloat16):
        N_bytes = R * Ch
        key = (str(packed_u8.device), int(out_dtype == torch.bfloat16))
        buf = _SCRATCH_BUF.get(key)
        need = R * C
        if buf is None or buf.numel() < need:
            buf = torch.empty((need,), dtype=out_dtype, device=packed_u8.device)
            _SCRATCH_BUF[key] = buf
        out = buf[:need].view(R, C)
        _u4_deq_s63_kernel[((N_bytes + 1023) // 1024,)](
            packed_u8.contiguous(), gam.contiguous(), lut16.contiguous(), out, N_bytes,
            sc_half=(sc_grp // 2), IS_BF16=(out_dtype == torch.bfloat16), BLOCK=1024,
        )
        return out
    lo = lut16[(packed_u8 & 0x0F).long()]
    hi = lut16[(packed_u8 >> 4).long()]
    return (torch.stack((lo, hi), dim=-1).reshape(-1, sc_grp) * gam.float().unsqueeze(-1)).to(out_dtype).reshape(R, C)


@torch.no_grad()
def dequant_i8_rot(packed_i8: torch.Tensor, gam: torch.Tensor, sc_grp: int, out_dtype: torch.dtype) -> torch.Tensor:
    R, C = packed_i8.shape
    if _HAS_TRITON and packed_i8.is_cuda and out_dtype in (torch.float16, torch.bfloat16):
        N_elems = R * C
        key = (str(packed_i8.device), int(out_dtype == torch.bfloat16))
        buf = _SCRATCH_BUF.get(key)
        if buf is None or buf.numel() < N_elems:
            buf = torch.empty((N_elems,), dtype=out_dtype, device=packed_i8.device)
            _SCRATCH_BUF[key] = buf
        out = buf[:N_elems].view(R, C)
        _i8_deq_s255_kernel[((N_elems + 1023) // 1024,)](
            packed_i8.contiguous(), gam.contiguous(), out, N_elems,
            sc_grp=sc_grp, IS_BF16=(out_dtype == torch.bfloat16), BLOCK=1024,
        )
        return out
    return (packed_i8.float().reshape(-1, sc_grp) * (gam.float().unsqueeze(-1) * (1.0 / 127.0))).to(out_dtype).reshape(R, C)


@torch.no_grad()
def dequant_qspec(qspec: dict[str, Any], out_dtype: torch.dtype, lut16: torch.Tensor) -> torch.Tensor:
    if qspec.get("bits", 4) == 8:
        return dequant_i8_rot(qspec["i8"], qspec["gam"], qspec["sc_g"], out_dtype)
    return dequant_u4_rot(qspec["u4"], qspec["gam"], qspec["sc_g"], out_dtype, lut16, planar32=bool(qspec.get("planar32", False)))


_ZU_ENV = os.environ.get("SPH3_ZERO_UNPACK", "auto").lower()
_USE_ZERO_UNPACK = (_ZU_ENV != "0")


@torch.no_grad()
def zero_unpack_linear(x: torch.Tensor, qspec: dict[str, Any], lut16: torch.Tensor, out_dtype: torch.dtype | None = None) -> torch.Tensor:
    """Zero-Unpack fused Triton GEMM for decode/MTP (M <= 128): routes to 1-pass Tensor-Core W4A16 Planar-32 if loaded!"""
    if _TC_MOD is not None and _TC_MOD.HAS_TRITON_W4A16 and qspec.get("sc_g") == 64:
        return _TC_MOD.tc_w4a16_linear(x, qspec, lut16, out_dtype=out_dtype)
    orig = x.shape
    K = orig[-1]
    M = x.numel() // K
    x2 = x.reshape(M, K).contiguous()
    bits = qspec.get("bits", 4)
    R = qspec["i8"].shape[0] if bits == 8 else qspec["u4"].shape[0]
    y_dt = out_dtype if out_dtype is not None else x.dtype
    y = torch.empty((M, R), dtype=y_dt, device=x.device)
    BM = 16 if M <= 16 else (32 if M <= 32 else 64)
    BN = 64 if R >= 4096 else 32
    n_g = K // 64
    grid = ((R + BN - 1) // BN, (M + BM - 1) // BM)
    if bits == 8:
        _s255_zu_gemm_kernel[grid](x2, qspec["i8"], qspec["gam"], y, M, R, K=K, N_GROUPS=n_g, BLOCK_M=BM, BLOCK_N=BN, num_warps=4, num_stages=2)
    else:
        _s63_zu_gemm_kernel[grid](x2, qspec["u4"], qspec["gam"], y, M, R, K=K, N_GROUPS=n_g, BLOCK_M=BM, BLOCK_N=BN, num_warps=4, num_stages=2)
    return y.reshape(*orig[:-1], R)


@torch.no_grad()
def zero_unpack_linear_indexed(
    x: torch.Tensor,
    qspec: dict[str, Any],
    row_idx_t: torch.Tensor,
    lut16: torch.Tensor,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Zero-Copy Indexed Zero-Unpack Triton GEMM (`0 MiB` extra weight VRAM, ~3.0x faster draft_lm_head!)."""
    if _TC_MOD is not None and _TC_MOD.HAS_TRITON_W4A16 and qspec.get("sc_g") == 64:
        return _TC_MOD.tc_w4a16_linear_indexed(x, qspec, row_idx_t, lut16, out_dtype=out_dtype)
    orig = x.shape
    K = orig[-1]
    M = x.numel() // K
    x2 = x.reshape(M, K).contiguous()
    bits = qspec.get("bits", 4)
    R_sub = int(row_idx_t.shape[0])
    y_dt = out_dtype if out_dtype is not None else x.dtype
    y = torch.empty((M, R_sub), dtype=y_dt, device=x.device)
    BM = 16 if M <= 16 else (32 if M <= 32 else 64)
    BN = 64
    n_g = K // 64
    grid = ((R_sub + BN - 1) // BN, (M + BM - 1) // BM)
    if bits == 8:
        _s255_zu_gemm_idx_kernel[grid](x2, qspec["i8"], qspec["gam"], row_idx_t, y, M, R_sub, K=K, N_GROUPS=n_g, BLOCK_M=BM, BLOCK_N=BN, num_warps=4, num_stages=2)
    else:
        _s63_zu_gemm_idx_kernel[grid](x2, qspec["u4"], qspec["gam"], row_idx_t, y, M, R_sub, K=K, N_GROUPS=n_g, BLOCK_M=BM, BLOCK_N=BN, num_warps=4, num_stages=2)
    return y.reshape(*orig[:-1], R_sub)


@torch.no_grad()
def zero_unpack_wdown(c: torch.Tensor, wd_spec: dict[str, Any], lut16: torch.Tensor) -> torch.Tensor:
    """Zero-Unpack fused Split-K Triton W_down GEMM for decode/MTP (M <= 128)."""
    if _TC_MOD is not None and _TC_MOD.HAS_TRITON_W4A16 and wd_spec.get("sc_g") == 64:
        return _TC_MOD.tc_w4a16_wdown(c, wd_spec, lut16)
    orig = c.shape
    K = orig[-1]
    M = c.numel() // K
    c2 = c.reshape(M, K).contiguous()
    bits = wd_spec.get("bits", 4)
    N = wd_spec["i8"].shape[1] if bits == 8 else wd_spec["u4"].shape[1] * 2
    n_g = N // 64
    BM = 16 if M <= 16 else (32 if M <= 32 else 64)
    SPLIT_K = 4
    part = torch.empty((SPLIT_K, M, N), dtype=torch.float32, device=c.device)
    grid = (n_g, SPLIT_K, (M + BM - 1) // BM)
    if bits == 8:
        _wd_s255_zu_kernel[grid](c2, wd_spec["i8"], wd_spec["gam"], part, M, K=K, N=N, N_GROUPS=n_g, SPLIT_K=SPLIT_K, BLOCK_M=BM, num_warps=4, num_stages=2)
    else:
        _wd_s63_zu_kernel[grid](c2, wd_spec["u4"], wd_spec["gam"], part, M, K=K, N=N, N_GROUPS=n_g, SPLIT_K=SPLIT_K, BLOCK_M=BM, num_warps=4, num_stages=2)
    return part.sum(dim=0).to(c.dtype).reshape(*orig[:-1], N)


class UniversalSph3CUDAEngine:
    def __init__(
        self,
        sph_path: Path,
        tokenizer_path: Path,
        device: torch.device | None = None,
        max_pos_cache: int = 131072,
        mtp_path: Path | None = None,
    ):
        t0 = time.time()
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = Tokenizer.from_file(str(tokenizer_path))

        # Native BF16 + fast Zero-Unpack Triton Tensor Cores (`mma.sync` + `cp.async`) on SM80+ (A100/L4/H100);
        # on SM75 (T4), Triton 3.x emits mma=0 (SIMT FMA), so auto mode keeps cuBLAS Turing HMMA (6.0ms vs 12.7ms)!
        has_hw_bf16 = (self.device.type == "cuda" and torch.cuda.get_device_capability(self.device)[0] >= 8)
        has_tc_w4a16 = bool(_TC_MOD is not None and _TC_MOD.HAS_TRITON_W4A16)
        self.mat_dtype = torch.bfloat16 if has_hw_bf16 else (torch.float16 if self.device.type == "cuda" else torch.float32)
        self.use_zu = bool(_USE_ZERO_UNPACK and _HAS_TRITON and (_ZU_ENV == "1" or has_hw_bf16))
        # 64-layer A100 profiling showed 1-pass W4A16 beats
        # 2-pass dequant+cuBLAS through M=64 (`B=6 M=24`: -19.8ms/step, `B=12 M=48`: -18.9ms/step)
        # by avoiding 384 extra kernel launches & HBM scratch writes; above M=64, cuBLAS wins on MLP!
        default_max_m = 64 if (has_hw_bf16 and has_tc_w4a16) else 32
        self.zu_max_m = int(os.environ.get("SPH3_ZU_MAX_M", str(default_max_m)))

        with sph_path.open("rb") as f:
            magic = f.read(8)
            ver, hdr_len = struct.unpack("<II", f.read(8))
            assert magic == SPH3_MAGIC and ver == 3, f"Unsupported container: {magic!r} v{ver}"
            self.header = json.loads(f.read(hdr_len).decode("utf-8"))
            data_base = 16 + hdr_len
            toc = {e["name"]: e for e in self.header["toc"]}

            # Auto-detect architecture from header (fallback to 9B if legacy header without arch)
            arch = self.header.get("arch")
            if arch is None:
                emb_sh = toc["embed_tokens"]["shape"]
                d_m = int(emb_sh[1])
                n_l = sum(1 for e in self.header["toc"] if e["name"].endswith(".in_ln"))
                arch = {
                    "n_layers": n_l,
                    "full_layers": [l for l in range(n_l) if l % 4 == 3],
                    "d_model": d_m,
                    "d_ffn": int(toc["L0.wg"]["shape"][0]),
                    "vocab_size": int(emb_sh[0]),
                    "n_attn_heads": 24 if d_m == 5120 else 16,
                    "n_kv_heads": 4,
                    "attn_hd": 256,
                    "rotary_dim": 64,
                    "rope_base": 10_000_000.0,
                    "dn_key_heads": 16,
                    "dn_val_heads": 48 if d_m == 5120 else 32,
                    "dn_hd": 128,
                    "rms_eps": 1e-6,
                }
            self.N_LAYERS = int(arch["n_layers"])
            self.FULL_LAYERS = set(int(x) for x in arch["full_layers"])
            self.D_MODEL = int(arch["d_model"])
            self.D_FFN = int(arch["d_ffn"])
            self.VOCAB_SIZE = int(arch["vocab_size"])
            self.N_ATTN_HEADS = int(arch["n_attn_heads"])
            self.N_KV_HEADS = int(arch["n_kv_heads"])
            self.ATTN_HD = int(arch["attn_hd"])
            self.ATTN_GQA_REP = self.N_ATTN_HEADS // self.N_KV_HEADS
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

            lut_arr = np.array(self.header.get("lut16", S63_LUT_NP.tolist()), dtype=np.float32)
            self.lut16 = torch.from_numpy(lut_arr).to(device=self.device, dtype=torch.float32)
            self.H64 = make_fwht64_matrix(self.device, self.mat_dtype)

            def read_raw(name: str) -> torch.Tensor:
                e = toc[name]
                f.seek(data_base + e["offset"])
                arr = np.frombuffer(f.read(e["nbytes"]), dtype=np.float32).copy().reshape(e["shape"])
                return torch.from_numpy(arr).to(device=self.device, dtype=torch.float32)

            def read_q(name: str, on_cpu: bool = False, pin: bool = False) -> dict[str, Any]:
                e = toc[name]
                R_s, C_s = e["stored_shape"]
                f.seek(data_base + e["off_w"])
                raw_w = f.read(e["len_w"])
                f.seek(data_base + e["off_sc"])
                sc = np.frombuffer(f.read(e["len_sc"]), dtype=np.float16).copy()
                dst = torch.device("cpu") if on_cpu else self.device
                do_pin = bool(on_cpu and pin and self.device.type == "cuda")
                if e.get("fmt") == "sph3_i8_fp16":
                    i8 = np.frombuffer(raw_w, dtype=np.int8).copy().reshape(R_s, C_s)
                    wt = torch.from_numpy(i8).to(device=dst, dtype=torch.int8)
                    gt = torch.from_numpy(sc).to(device=dst, dtype=self.mat_dtype)
                    if do_pin:
                        wt = wt.pin_memory(); gt = gt.pin_memory()
                    return {
                        "bits": 8,
                        "i8": wt,
                        "gam": gt,
                        "sc_g": int(e["scale_group"]),
                        "on_cpu": bool(on_cpu),
                    }
                u4 = np.frombuffer(raw_w, dtype=np.uint8).copy().reshape(R_s, C_s // 2)
                wt = torch.from_numpy(u4)
                is_planar = False
                if self.use_zu and has_tc_w4a16 and int(e["scale_group"]) == 64 and name != "embed_tokens":
                    wt = _TC_MOD.repack_u4_interleaved_to_planar32(wt)
                    is_planar = True
                wt = wt.to(device=dst, dtype=torch.uint8)
                gt = torch.from_numpy(sc).to(device=dst, dtype=self.mat_dtype)
                if do_pin:
                    wt = wt.pin_memory(); gt = gt.pin_memory()
                return {
                    "bits": 4,
                    "u4": wt,
                    "gam": gt,
                    "sc_g": int(e["scale_group"]),
                    "on_cpu": bool(on_cpu),
                    "planar32": is_planar,
                }

            vram_tot = torch.cuda.get_device_properties(self.device).total_memory if self.device.type == "cuda" else 0
            self.t4_offload = bool(self.device.type == "cuda" and vram_tot < 17 * (1024**3) and self.D_MODEL >= 5120)
            offload_mlp_from = (self.N_LAYERS - 18) if self.t4_offload else self.N_LAYERS
            print(
                f"[SPH3-ENGINE] Loading {sph_path.name} (L={self.N_LAYERS}, H={self.D_MODEL}, I={self.D_FFN}, "
                f"Attn={self.N_ATTN_HEADS}x{self.ATTN_HD}/{self.N_KV_HEADS}, GDN={self.DN_VAL_HEADS}x{self.DN_HD}) "
                f"onto {self.device} ({self.mat_dtype}, triton={_HAS_TRITON}, t4_offload={self.t4_offload})...",
                flush=True,
            )
            embed_on_cpu = (vram_tot < 30 * (1024**3))
            self.embed_q = read_q("embed_tokens", on_cpu=embed_on_cpu)
            self.final_ln = read_raw("final_ln")
            self.lm_head_q = read_q("lm_head", on_cpu=self.t4_offload, pin=self.t4_offload)

            self.layers: list[dict[str, Any]] = []
            for l in range(self.N_LAYERS):
                mlp_cpu = (l >= offload_mlp_from)
                lp: dict[str, Any] = {
                    "is_full": (l in self.FULL_LAYERS),
                    "in_ln": read_raw(f"L{l}.in_ln"),
                    "po_ln": read_raw(f"L{l}.po_ln"),
                    "wg": read_q(f"L{l}.wg", on_cpu=mlp_cpu, pin=mlp_cpu),
                    "wu": read_q(f"L{l}.wu", on_cpu=mlp_cpu, pin=mlp_cpu),
                    "wd": read_q(f"L{l}.wd", on_cpu=mlp_cpu, pin=mlp_cpu),
                }
                if lp["is_full"]:
                    lp.update({
                        "qn": read_raw(f"L{l}.qn"),
                        "kn": read_raw(f"L{l}.kn"),
                        "wq": read_q(f"L{l}.wq"),
                        "wk": read_q(f"L{l}.wk"),
                        "wv": read_q(f"L{l}.wv"),
                        "wo": read_q(f"L{l}.wo"),
                    })
                else:
                    a_log = read_raw(f"L{l}.A_log")
                    lp.update({
                        "wa": read_raw(f"L{l}.wa"),
                        "wb": read_raw(f"L{l}.wb"),
                        "conv_w": read_raw(f"L{l}.conv_w"),
                        "neg_exp_A": -torch.exp(a_log),
                        "dt_bias": read_raw(f"L{l}.dt_bias"),
                        "la_n": read_raw(f"L{l}.la_n"),
                        "wqkv": read_q(f"L{l}.wqkv"),
                        "wz": read_q(f"L{l}.wz"),
                        "wout": read_q(f"L{l}.wout"),
                    })
                self.layers.append(lp)

        # Exact FP64 rem2pi RoPE table
        inv_freq = 1.0 / (self.ROPE_BASE ** (np.arange(0, self.ROTARY_DIM, 2, dtype=np.float64) / float(self.ROTARY_DIM)))
        pos = np.arange(max_pos_cache, dtype=np.float64)[:, None]
        ang = np.remainder(pos * inv_freq[None, :], 2.0 * math.pi)
        self.rope_cos = torch.from_numpy(np.cos(ang).astype(np.float32)).to(self.device)
        self.rope_sin = torch.from_numpy(np.sin(ang).astype(np.float32)).to(self.device)

        self.mtp: dict[str, Any] | None = None
        self.mtp_emb_first: bool = True
        self.mtp_rope_offset: int = 0
        if mtp_path is not None and Path(mtp_path).exists():
            self._load_mtp(Path(mtp_path))

        gc.collect()
        vram = torch.cuda.memory_allocated(self.device) / (1024**3) if self.device.type == "cuda" else 0.0
        print(f"[SPH3-ENGINE READY in {time.time()-t0:.1f}s] Resident GPU VRAM = {vram:.2f} GiB (MTP={self.mtp is not None})", flush=True)

    def _load_mtp(self, mtp_path: Path) -> None:
        with mtp_path.open("rb") as f:
            magic = f.read(8)
            ver, hdr_len = struct.unpack("<II", f.read(8))
            assert magic == SPH3_MAGIC and ver == 3, f"Unsupported MTP container: {magic!r} v{ver}"
            hdr = json.loads(f.read(hdr_len).decode("utf-8"))
            dbase = 16 + hdr_len
            toc = {e["name"]: e for e in hdr["toc"]}
            self.mtp_emb_first = bool(hdr.get("emb_first", True))
            self.mtp_rope_offset = int(hdr.get("rope_offset", 0))

            def r_raw(name: str) -> torch.Tensor:
                e = toc[name]
                f.seek(dbase + e["offset"])
                arr = np.frombuffer(f.read(e["nbytes"]), dtype=np.float32).copy().reshape(e["shape"])
                return torch.from_numpy(arr).to(device=self.device, dtype=torch.float32)

            def r_q(name: str) -> dict[str, Any]:
                e = toc[name]
                R_s, C_s = e["stored_shape"]
                f.seek(dbase + e["off_w"])
                raw_w = f.read(e["len_w"])
                f.seek(dbase + e["off_sc"])
                sc = np.frombuffer(f.read(e["len_sc"]), dtype=np.float16).copy()
                if e.get("fmt") == "sph3_i8_fp16":
                    i8 = np.frombuffer(raw_w, dtype=np.int8).copy().reshape(R_s, C_s)
                    return {"bits": 8, "i8": torch.from_numpy(i8).to(device=self.device, dtype=torch.int8), "gam": torch.from_numpy(sc).to(device=self.device, dtype=self.mat_dtype), "sc_g": int(e["scale_group"])}
                u4 = np.frombuffer(raw_w, dtype=np.uint8).copy().reshape(R_s, C_s // 2)
                wt_m = torch.from_numpy(u4)
                is_pl_m = False
                if self.use_zu and _TC_MOD is not None and _TC_MOD.HAS_TRITON_W4A16 and int(e["scale_group"]) == 64:
                    wt_m = _TC_MOD.repack_u4_interleaved_to_planar32(wt_m)
                    is_pl_m = True
                return {"bits": 4, "u4": wt_m.to(device=self.device, dtype=torch.uint8), "gam": torch.from_numpy(sc).to(device=self.device, dtype=self.mat_dtype), "sc_g": int(e["scale_group"]), "planar32": is_pl_m}

            self.mtp = {
                "pre_e": r_raw("mtp.pre_fc_norm_embedding"),
                "pre_h": r_raw("mtp.pre_fc_norm_hidden"),
                "in_ln": r_raw("mtp.in_ln"),
                "po_ln": r_raw("mtp.po_ln"),
                "qn": r_raw("mtp.qn"),
                "kn": r_raw("mtp.kn"),
                "norm": r_raw("mtp.norm"),
                "fc": r_q("mtp.fc"),
                "wq": r_q("mtp.wq"),
                "wk": r_q("mtp.wk"),
                "wv": r_q("mtp.wv"),
                "wo": r_q("mtp.wo"),
                "wg": r_q("mtp.wg"),
                "wu": r_q("mtp.wu"),
                "wd": r_q("mtp.wd"),
            }

    @torch.no_grad()
    def _ensure_rope_cache(self, req_len: int) -> None:
        if req_len <= int(self.rope_cos.shape[0]):
            return
        new_len = max(req_len + 1024, int(self.rope_cos.shape[0]) * 2)
        inv_freq = 1.0 / (self.ROPE_BASE ** (np.arange(0, self.ROTARY_DIM, 2, dtype=np.float64) / float(self.ROTARY_DIM)))
        pos = np.arange(new_len, dtype=np.float64)[:, None]
        ang = np.remainder(pos * inv_freq[None, :], 2.0 * math.pi)
        self.rope_cos = torch.from_numpy(np.cos(ang).astype(np.float32)).to(self.device)
        self.rope_sin = torch.from_numpy(np.sin(ang).astype(np.float32)).to(self.device)

    @torch.no_grad()
    def embed_lookup(self, tok_ids: torch.Tensor) -> torch.Tensor:
        orig_sh = tok_ids.shape
        sc_g = self.embed_q["sc_g"]
        g_row = self.D_MODEL // sc_g
        gam_all = self.embed_q["gam"].view(-1, g_row)
        if not self.embed_q.get("on_cpu", True):
            flat_dev = tok_ids.reshape(-1).to(device=self.device, dtype=torch.long)
            N_tot = int(flat_dev.shape[0])
            if N_tot <= 4096:
                sub_u4 = self.embed_q["u4"].index_select(0, flat_dev)
                gam_2d = gam_all.index_select(0, flat_dev)
                lo = self.lut16[(sub_u4 & 0x0F).long()]
                hi = self.lut16[(sub_u4 >> 4).long()]
                w_rot = (torch.stack((lo, hi), dim=-1).reshape(N_tot, g_row, sc_g) * gam_2d.float().unsqueeze(-1)).to(self.mat_dtype).reshape(N_tot, self.D_MODEL)
                return fwht64_last(w_rot, self.H64).reshape(*orig_sh, self.D_MODEL)
            out = torch.empty((N_tot, self.D_MODEL), dtype=self.mat_dtype, device=self.device)
            for c0 in range(0, N_tot, 4096):
                c1 = min(N_tot, c0 + 4096)
                fc = flat_dev[c0:c1]
                sub_u4 = self.embed_q["u4"].index_select(0, fc)
                gam_2d = gam_all.index_select(0, fc)
                lo = self.lut16[(sub_u4 & 0x0F).long()]
                hi = self.lut16[(sub_u4 >> 4).long()]
                w_rot = (torch.stack((lo, hi), dim=-1).reshape(c1 - c0, g_row, sc_g) * gam_2d.float().unsqueeze(-1)).to(self.mat_dtype).reshape(c1 - c0, self.D_MODEL)
                out[c0:c1] = fwht64_last(w_rot, self.H64)
            return out.reshape(*orig_sh, self.D_MODEL)
        flat_cpu = tok_ids.reshape(-1).cpu()
        N_tot = int(flat_cpu.shape[0])
        if N_tot <= 4096:
            sub_u4 = self.embed_q["u4"][flat_cpu].to(self.device)
            gam_2d = gam_all[flat_cpu].to(self.device)
            lo = self.lut16[(sub_u4 & 0x0F).long()]
            hi = self.lut16[(sub_u4 >> 4).long()]
            w_rot = (torch.stack((lo, hi), dim=-1).reshape(N_tot, g_row, sc_g) * gam_2d.float().unsqueeze(-1)).to(self.mat_dtype).reshape(N_tot, self.D_MODEL)
            return fwht64_last(w_rot, self.H64).reshape(*orig_sh, self.D_MODEL)
        out = torch.empty((N_tot, self.D_MODEL), dtype=self.mat_dtype, device=self.device)
        for c0 in range(0, N_tot, 4096):
            c1 = min(N_tot, c0 + 4096)
            fc = flat_cpu[c0:c1]
            sub_u4 = self.embed_q["u4"][fc].to(self.device)
            gam_2d = gam_all[fc].to(self.device)
            lo = self.lut16[(sub_u4 & 0x0F).long()]
            hi = self.lut16[(sub_u4 >> 4).long()]
            w_rot = (torch.stack((lo, hi), dim=-1).reshape(c1 - c0, g_row, sc_g) * gam_2d.float().unsqueeze(-1)).to(self.mat_dtype).reshape(c1 - c0, self.D_MODEL)
            out[c0:c1] = fwht64_last(w_rot, self.H64)
        return out.reshape(*orig_sh, self.D_MODEL)

    @torch.no_grad()
    def _q_to_dev(self, qspec: dict[str, Any]) -> dict[str, Any]:
        if not qspec.get("on_cpu", False):
            return qspec
        if qspec.get("bits", 4) == 8:
            return {"bits": 8, "i8": qspec["i8"].to(self.device, non_blocking=True), "gam": qspec["gam"].to(self.device, non_blocking=True), "sc_g": qspec["sc_g"]}
        return {"bits": 4, "u4": qspec["u4"].to(self.device, non_blocking=True), "gam": qspec["gam"].to(self.device, non_blocking=True), "sc_g": qspec["sc_g"], "planar32": bool(qspec.get("planar32", False))}

    @torch.no_grad()
    def lin_rot(self, x_rot: torch.Tensor, qspec: dict[str, Any]) -> torch.Tensor:
        qd = self._q_to_dev(qspec)
        if self.use_zu and x_rot.is_cuda and qd["sc_g"] == 64:
            K = x_rot.shape[-1]
            M = x_rot.numel() // K
            if 1 <= M <= self.zu_max_m and (K % 64 == 0):
                return zero_unpack_linear(x_rot, qd, self.lut16)
        W_rot = dequant_qspec(qd, self.mat_dtype, self.lut16)
        return F.linear(x_rot, W_rot)

    @torch.no_grad()
    def mlp_forward(self, xf: torch.Tensor, lp: dict[str, Any], out_c_last: list[torch.Tensor] | None = None) -> torch.Tensor:
        x_rot = fwht64_last(xf, self.H64)
        a_gate = F.silu(self.lin_rot(x_rot, lp["wg"]).float())
        u_all = self.lin_rot(x_rot, lp["wu"]).float()
        c_f = a_gate * u_all
        if out_c_last is not None:
            out_c_last.append(c_f[0, -1, :].cpu())
        c_m = (c_f.clamp(-65500.0, 65500.0) if self.mat_dtype == torch.float16 else c_f).to(self.mat_dtype)
        M = c_m.numel() // self.D_FFN
        wd_d = self._q_to_dev(lp["wd"])
        if self.use_zu and c_m.is_cuda and wd_d["sc_g"] == 64 and 1 <= M <= self.zu_max_m and (self.D_FFN % 128 == 0):
            return fwht64_last(zero_unpack_wdown(c_m, wd_d, self.lut16), self.H64)
        WdT = dequant_qspec(wd_d, self.mat_dtype, self.lut16)
        return fwht64_last(torch.matmul(c_m, WdT), self.H64)

    @torch.no_grad()
    def _get_draft_vocab(self) -> dict[str, Any]:
        """Build deduplicated EN+Code+Math+RU+Special draft vocabulary (~84K rows, multiple of 64, 0 duplicates!)."""
        dv = getattr(self, "_draft_vocab_cache", None)
        if dv is not None:
            return dv
        is_i8 = (self.lm_head_q.get("bits", 4) == 8)
        V = int(self.lm_head_q["i8"].shape[0] if is_i8 else self.lm_head_q["u4"].shape[0])
        keep: list[int] = []
        for tid in range(V):
            if tid < 65536 or tid >= 248000:
                keep.append(tid)
            else:
                s = self.tok.id_to_token(tid)
                if s and (("\u00d0" in s) or ("\u00d1" in s)):
                    keep.append(tid)
        keep_set = set(keep)
        pad_id = 65536
        while len(keep) % 64 != 0:
            while pad_id in keep_set:
                pad_id += 1
            keep.append(pad_id)
            keep_set.add(pad_id)
            pad_id += 1
        assert len(keep) == len(keep_set), "Duplicate IDs in draft_lm_head!"
        orig_np = np.array(keep, dtype=np.int32)
        orig_t = torch.from_numpy(orig_np).to(device=self.device, dtype=torch.int32).contiguous()
        rev_np = np.full(V, -1, dtype=np.int32)
        for sub_i, orig_i in enumerate(orig_np):
            rev_np[int(orig_i)] = sub_i
        dv = {"orig_ids_np": orig_np, "orig_ids_t": orig_t, "rev_map_np": rev_np, "R_sub": len(keep)}
        self._draft_vocab_cache = dv
        return dv

    @torch.no_grad()
    def _gpu_sparse_dists(
        self,
        logits: torch.Tensor,      # [N, V_or_Rsub] fp32 on GPU/CPU
        temperature: float,
        top_p: float,
        top_k: int,
        presence_penalty: float,
        seen_list: list[set[int]],
        orig_ids_np: np.ndarray | None = None,
        rev_map_np: np.ndarray | None = None,
    ) -> list[tuple[np.ndarray, np.ndarray, dict[int, float]]]:
        """Exact GPU-accelerated top_k/argmax sparse distributions (<10 KB PCIe transfer vs 24 MB!)."""
        N, V = logits.shape
        lg = logits
        if presence_penalty != 0.0:
            lg = logits.clone()
            for bi in range(N):
                s_ids = seen_list[bi]
                if not s_ids:
                    continue
                if rev_map_np is not None:
                    sub_ids = [int(rev_map_np[t]) for t in s_ids if t < len(rev_map_np) and rev_map_np[t] >= 0]
                    if sub_ids:
                        idx_t = torch.tensor(sub_ids, dtype=torch.long, device=lg.device)
                        lg[bi, idx_t] -= float(presence_penalty)
                else:
                    idx_t = torch.tensor(list(s_ids), dtype=torch.long, device=lg.device)
                    lg[bi, idx_t] -= float(presence_penalty)

        if temperature <= 1e-7:
            best_ids = torch.argmax(lg, dim=-1).cpu().numpy()
            out = []
            for bi in range(N):
                bid = int(orig_ids_np[best_ids[bi]]) if orig_ids_np is not None else int(best_ids[bi])
                out.append((np.array([bid], dtype=np.int64), np.array([1.0], dtype=np.float64), {bid: 1.0}))
            return out

        if 0 < top_k < V:
            tv, ti = torch.topk(lg, k=top_k, dim=-1, sorted=True)
            tv_np = tv.cpu().numpy()
            ti_np = ti.cpu().numpy()
            out = []
            for bi in range(N):
                ids_row = orig_ids_np[ti_np[bi]] if orig_ids_np is not None else ti_np[bi]
                out.append(sparse_dist_from_topk_np(tv_np[bi], ids_row, temperature, top_p))
            return out

        # Full-vocab fallback when top_k <= 0
        lg_np = lg.cpu().numpy()
        out = []
        for bi in range(N):
            c_ids, c_prs, c_map = sparse_dist_np(lg_np[bi], temperature, top_p, 0, 0.0, None)
            if orig_ids_np is not None:
                c_ids = orig_ids_np[c_ids].astype(np.int64)
                c_map = {int(i): float(p) for i, p in zip(c_ids, c_prs)}
            out.append((c_ids, c_prs, c_map))
        return out

    @torch.no_grad()
    def lm_head_forward(
        self,
        h_end: torch.Tensor,
        norm_w: torch.Tensor | None = None,
        row_idx_t: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hl = rms_norm_fp32(h_end, self.final_ln if norm_w is None else norm_w, self.RMS_EPS).to(self.mat_dtype)
        hl_rot = fwht64_last(hl, self.H64)
        M = hl_rot.numel() // self.D_MODEL
        lm_cpu = self.lm_head_q.get("on_cpu", False)
        lm_pl = bool(self.lm_head_q.get("planar32", False))
        if row_idx_t is not None:
            if (not lm_cpu) and self.use_zu and hl_rot.is_cuda and self.lm_head_q["sc_g"] == 64 and 1 <= M <= max(32, self.zu_max_m):
                return zero_unpack_linear_indexed(hl_rot, self.lm_head_q, row_idx_t, self.lut16, out_dtype=torch.float32)
            sc_g = self.lm_head_q["sc_g"]
            g_row = self.D_MODEL // sc_g
            is_i8 = (self.lm_head_q.get("bits", 4) == 8)
            if lm_cpu:
                # Cache packed pinned CPU slice for the fixed 84K draft vocab once (zero per-step gather!)
                dc = getattr(self, "_lm_head_draft_cpu", None)
                if dc is None or dc["n"] != int(row_idx_t.shape[0]):
                    idx_cpu = row_idx_t.cpu().long()
                    gam_2d_c = self.lm_head_q["gam"].view(-1, g_row)
                    wk = "i8" if is_i8 else "u4"
                    w_sub = self.lm_head_q[wk].index_select(0, idx_cpu).contiguous().pin_memory()
                    g_sub = gam_2d_c.index_select(0, idx_cpu).contiguous().pin_memory()
                    dc = {"n": int(row_idx_t.shape[0]), "w": w_sub, "g": g_sub}
                    self._lm_head_draft_cpu = dc
                R_sub = dc["n"]
                outs = []
                for r0 in range(0, R_sub, 32768):
                    r1 = min(R_sub, r0 + 32768)
                    wc_d = dc["w"][r0:r1].to(self.device, non_blocking=True)
                    gc_d = dc["g"][r0:r1].to(self.device, non_blocking=True).reshape(-1)
                    if self.use_zu and hl_rot.is_cuda and sc_g == 64 and 1 <= M <= self.zu_max_m:
                        q_tmp = {"bits": 8, "i8": wc_d, "gam": gc_d, "sc_g": sc_g} if is_i8 else {"bits": 4, "u4": wc_d, "gam": gc_d, "sc_g": sc_g, "planar32": lm_pl}
                        outs.append(zero_unpack_linear(hl_rot, q_tmp, self.lut16, out_dtype=torch.float32))
                    else:
                        W_c = dequant_i8_rot(wc_d, gc_d, sc_g, self.mat_dtype) if is_i8 else dequant_u4_rot(wc_d, gc_d, sc_g, self.mat_dtype, self.lut16, planar32=lm_pl)
                        outs.append(F.linear(hl_rot, W_c).float())
                return torch.cat(outs, dim=-1)
            gam_2d = self.lm_head_q["gam"].view(-1, g_row)
            R_sub = int(row_idx_t.shape[0])
            outs = []
            for r0 in range(0, R_sub, 32768):
                r1 = min(R_sub, r0 + 32768)
                idx_c = row_idx_t[r0:r1].long()
                if is_i8:
                    W_c = dequant_i8_rot(self.lm_head_q["i8"].index_select(0, idx_c), gam_2d.index_select(0, idx_c).reshape(-1), sc_g, self.mat_dtype)
                else:
                    W_c = dequant_u4_rot(self.lm_head_q["u4"].index_select(0, idx_c), gam_2d.index_select(0, idx_c).reshape(-1), sc_g, self.mat_dtype, self.lut16, planar32=lm_pl)
                outs.append(F.linear(hl_rot, W_c).float())
            return torch.cat(outs, dim=-1)
        if (not lm_cpu) and self.use_zu and hl_rot.is_cuda and self.lm_head_q["sc_g"] == 64 and 1 <= M <= self.zu_max_m:
            return zero_unpack_linear(hl_rot, self.lm_head_q, self.lut16, out_dtype=torch.float32)
        sc_g = self.lm_head_q["sc_g"]
        g_row = self.D_MODEL // sc_g
        gam_2d = self.lm_head_q["gam"].view(-1, g_row)
        is_i8 = (self.lm_head_q.get("bits", 4) == 8)
        V = self.lm_head_q["i8"].shape[0] if is_i8 else self.lm_head_q["u4"].shape[0]
        outs = []
        for r0 in range(0, V, 32768):
            r1 = min(V, r0 + 32768)
            if is_i8:
                wc_d = self.lm_head_q["i8"][r0:r1].to(self.device, non_blocking=True) if lm_cpu else self.lm_head_q["i8"][r0:r1]
                gc_d = (gam_2d[r0:r1].to(self.device, non_blocking=True) if lm_cpu else gam_2d[r0:r1]).reshape(-1)
                if self.use_zu and hl_rot.is_cuda and sc_g == 64 and 1 <= M <= self.zu_max_m:
                    outs.append(zero_unpack_linear(hl_rot, {"bits": 8, "i8": wc_d, "gam": gc_d, "sc_g": sc_g}, self.lut16, out_dtype=torch.float32))
                else:
                    W_c = dequant_i8_rot(wc_d, gc_d, sc_g, self.mat_dtype)
                    outs.append(F.linear(hl_rot, W_c).float())
            else:
                wc_d = self.lm_head_q["u4"][r0:r1].to(self.device, non_blocking=True) if lm_cpu else self.lm_head_q["u4"][r0:r1]
                gc_d = (gam_2d[r0:r1].to(self.device, non_blocking=True) if lm_cpu else gam_2d[r0:r1]).reshape(-1)
                if self.use_zu and hl_rot.is_cuda and sc_g == 64 and 1 <= M <= self.zu_max_m:
                    outs.append(zero_unpack_linear(hl_rot, {"bits": 4, "u4": wc_d, "gam": gc_d, "sc_g": sc_g, "planar32": lm_pl}, self.lut16, out_dtype=torch.float32))
                else:
                    W_c = dequant_u4_rot(wc_d, gc_d, sc_g, self.mat_dtype, self.lut16, planar32=lm_pl)
                    outs.append(F.linear(hl_rot, W_c).float())
        return torch.cat(outs, dim=-1)

    @torch.no_grad()
    def allocate_caches(self, B: int, max_total_len: int):
        n_full = len(self.FULL_LAYERS)
        n_gdn = self.N_LAYERS - n_full
        kv_k = [torch.empty((B, self.N_KV_HEADS, max_total_len, self.ATTN_HD), dtype=self.mat_dtype, device=self.device) for _ in range(n_full)]
        kv_v = [torch.empty((B, self.N_KV_HEADS, max_total_len, self.ATTN_HD), dtype=self.mat_dtype, device=self.device) for _ in range(n_full)]
        dn_S = [torch.zeros((B, self.DN_VAL_HEADS, self.DN_HD, self.DN_HD), dtype=torch.float32, device=self.device) for _ in range(n_gdn)]
        dn_conv = [torch.zeros((B, self.DN_QKV_DIM, 3), dtype=torch.float32, device=self.device) for _ in range(n_gdn)]
        return kv_k, kv_v, dn_S, dn_conv

    @torch.no_grad()
    def allocate_tiered_caches(
        self,
        B: int,
        max_total_len: int,
        kv_mode: str = "k4v4_s63",
        use_mtp: bool = False,
        sink_n: int = 16,
        recent_n: int = 256,
        anchor_top_b_prefill: int = 0,
        anchor_top_b_decode: int = 0,
        anchor_min_far: int = 2048,
    ) -> dict[str, Any]:
        """Allocate dense OR 4-bit/8-bit Spherical TieredKV caches (+ optional MTP KV cache)."""
        n_full = len(self.FULL_LAYERS)
        n_gdn = self.N_LAYERS - n_full
        dn_S = [torch.zeros((B, self.DN_VAL_HEADS, self.DN_HD, self.DN_HD), dtype=torch.float32, device=self.device) for _ in range(n_gdn)]
        dn_conv = [torch.zeros((B, self.DN_QKV_DIM, 3), dtype=torch.float32, device=self.device) for _ in range(n_gdn)]

        kv_k = kv_v = kv_layers = None
        mtp_k = mtp_v = mtp_kv = None
        if kv_mode == "dense":
            kv_k = [torch.empty((B, self.N_KV_HEADS, max_total_len, self.ATTN_HD), dtype=self.mat_dtype, device=self.device) for _ in range(n_full)]
            kv_v = [torch.empty((B, self.N_KV_HEADS, max_total_len, self.ATTN_HD), dtype=self.mat_dtype, device=self.device) for _ in range(n_full)]
            if use_mtp:
                mtp_k = torch.empty((B, self.N_KV_HEADS, max_total_len, self.ATTN_HD), dtype=self.mat_dtype, device=self.device)
                mtp_v = torch.empty((B, self.N_KV_HEADS, max_total_len, self.ATTN_HD), dtype=self.mat_dtype, device=self.device)
        else:
            assert _TKV_MOD is not None, "04b_spherical_tiered_kv_triton.py not found!"
            h64_f32 = _TKV_MOD.make_h64_f32(self.device)
            mids15 = torch.from_numpy(_TKV_MOD.S63_MIDS_NP).to(device=self.device, dtype=torch.float32)
            rk_m = rv_m = None
            if "_rope192_" in kv_mode:
                rk_m = torch.from_numpy(_TKV_MOD.build_sym_rope64_nope192_np(20261202)).to(device=self.device, dtype=torch.float32)
                rv_m = torch.from_numpy(_TKV_MOD.build_sym_h256_np(20261203)).to(device=self.device, dtype=torch.float32)
            elif "_h256_" in kv_mode:
                rk_m = torch.from_numpy(_TKV_MOD.build_sym_h256_np(20261202)).to(device=self.device, dtype=torch.float32)
                rv_m = torch.from_numpy(_TKV_MOD.build_sym_h256_np(20261203)).to(device=self.device, dtype=torch.float32)
            kv_layers = [
                _TKV_MOD.SphericalTieredKVLayer(
                    B, self.N_KV_HEADS, max_total_len, self.device, self.mat_dtype,
                    mode=kv_mode, sink_n=sink_n, recent_n=recent_n,
                    H64=h64_f32, lut16=self.lut16, mids15=mids15,
                    rk_mat=rk_m, rv_mat=rv_m,
                    anchor_top_b_prefill=anchor_top_b_prefill,
                    anchor_top_b_decode=anchor_top_b_decode,
                    anchor_min_far=anchor_min_far,
                )
                for _ in range(n_full)
            ]
            if use_mtp:
                mtp_kv = _TKV_MOD.SphericalTieredKVLayer(
                    B, self.N_KV_HEADS, max_total_len, self.device, self.mat_dtype,
                    mode=kv_mode, sink_n=sink_n, recent_n=recent_n,
                    H64=h64_f32, lut16=self.lut16, mids15=mids15,
                    rk_mat=rk_m, rv_mat=rv_m,
                    anchor_top_b_prefill=anchor_top_b_prefill,
                    anchor_top_b_decode=anchor_top_b_decode,
                    anchor_min_far=anchor_min_far,
                )
        return {
            "kv_mode": kv_mode,
            "kv_k": kv_k, "kv_v": kv_v, "kv_layers": kv_layers,
            "dn_S": dn_S, "dn_conv": dn_conv,
            "mtp_k": mtp_k, "mtp_v": mtp_v, "mtp_kv": mtp_kv,
        }

    @torch.no_grad()
    def clone_slot_caches(
        self,
        caches: dict[str, Any],
        src: int,
        dst: int,
        pos_len: int,
        mtp_len: int | None = None,
    ) -> None:
        """Bit-exact GPU-to-GPU clone of KV + GDN + MTP caches from `src` to `dst` for shared-prefix caching."""
        if src == dst:
            return
        kv_layers = caches["kv_layers"]
        if kv_layers is not None:
            for kvl in kv_layers:
                kvl.clone_slot(src, dst)
        else:
            for fi in range(len(caches["kv_k"])):
                caches["kv_k"][fi][dst, :, :pos_len, :].copy_(caches["kv_k"][fi][src, :, :pos_len, :])
                caches["kv_v"][fi][dst, :, :pos_len, :].copy_(caches["kv_v"][fi][src, :, :pos_len, :])
        for di in range(len(caches["dn_S"])):
            caches["dn_S"][di][dst].copy_(caches["dn_S"][di][src])
            caches["dn_conv"][di][dst].copy_(caches["dn_conv"][di][src])
        mtp_kv = caches["mtp_kv"]
        if mtp_kv is not None:
            mtp_kv.clone_slot(src, dst)
        elif caches["mtp_k"] is not None and mtp_len and mtp_len > 0:
            caches["mtp_k"][dst, :, :mtp_len, :].copy_(caches["mtp_k"][src, :, :mtp_len, :])
            caches["mtp_v"][dst, :, :mtp_len, :].copy_(caches["mtp_v"][src, :, :mtp_len, :])

    def _make_far_cache(self, cap: int) -> dict[str, Any] | None:
        """Allocate a temporary layer-local BF16/FP16 far-tier decode cache if enough free VRAM exists."""
        if cap <= 0:
            return None
        need_bytes = 2 * self.N_KV_HEADS * cap * self.ATTN_HD * 2
        if self.device.type == "cuda":
            free_b, _ = torch.cuda.mem_get_info(self.device)
            if free_b < need_bytes + 1536 * 1024 * 1024:
                return None
        return {
            "k": torch.empty((self.N_KV_HEADS, cap, self.ATTN_HD), dtype=self.mat_dtype, device=self.device),
            "v": torch.empty((self.N_KV_HEADS, cap, self.ATTN_HD), dtype=self.mat_dtype, device=self.device),
            "len": 0,
        }

    @torch.no_grad()
    def _rms_and_rot64(self, h: torch.Tensor, w_ln: torch.Tensor, need_x: bool = False):
        """Overridable RMSNorm + FWHT-64 hook (patched with fused Triton kernel by `04e_cuda_turbo_b12.py`)."""
        x = rms_norm_fp32(h, w_ln, self.RMS_EPS).to(self.mat_dtype)
        xr = fwht64_last(x, self.H64)
        return (x, xr) if need_x else (None, xr)

    @torch.no_grad()
    def prefill_single(
        self,
        pids: list[int],
        slot: int,
        kv_k,
        kv_v,
        dn_S,
        dn_conv,
        record_last_h: list[torch.Tensor] | None = None,
        record_mlp_c: dict[int, torch.Tensor] | None = None,
        kv_layers=None,
        return_all_h: bool = False,
        start_pos: int = 0,
        mtp_window: int | None = None,
    ):
        def _rr(t: torch.Tensor, w_ln: torch.Tensor, need_x: bool = False):
            fn = getattr(self, "_rms_and_rot64", None)
            if fn is not None:
                return fn(t, w_ln, need_x=need_x)
            x = rms_norm_fp32(t, w_ln, self.RMS_EPS).to(self.mat_dtype)
            xr = fwht64_last(x, self.H64)
            return (x, xr) if need_x else (None, xr)

        Tp = len(pids)
        self._ensure_rope_cache(start_pos + Tp + 64)
        idx = torch.tensor(pids, dtype=torch.long, device=self.device)
        h = self.embed_lookup(idx).unsqueeze(0)  # [1, Tp, D]
        cos_p = self.rope_cos[start_pos:start_pos + Tp].view(1, Tp, 1, self.ROTARY_DIM // 2)
        sin_p = self.rope_sin[start_pos:start_pos + Tp].view(1, Tp, 1, self.ROTARY_DIM // 2)
        fi = di = 0
        last_layer_idx = len(self.layers) - 1
        for l, lp in enumerate(self.layers):
            if lp["is_full"]:
                if start_pos == 0 and kv_layers is not None:
                    kv_layers[fi].reset_slot(slot)
                # P0.3 Exact M103 on final layer L63 (`not return_all_h` -> 0.000000 KLD!):
                # Compute K/V on `0..Tp-1`, and Q/SDPA(1 x tot)/O/MLP ONLY on the single last token `Tp-1`!
                if l == last_layer_idx and (not return_all_h):
                    x_rot_last = None
                    for c0 in range(0, Tp, 1024):
                        c1 = min(Tp, c0 + 1024)
                        Tc = c1 - c0
                        g0 = start_pos + c0
                        g1 = start_pos + c1
                        _, xc_rot = _rr(h[:, c0:c1, :], lp["in_ln"], need_x=False)
                        k = rms_norm_fp32(self.lin_rot(xc_rot, lp["wk"]).view(1, Tc, self.N_KV_HEADS, self.ATTN_HD), lp["kn"], self.RMS_EPS).to(self.mat_dtype)
                        v = self.lin_rot(xc_rot, lp["wv"]).view(1, Tc, self.N_KV_HEADS, self.ATTN_HD)
                        k = apply_partial_neox_rope_4d(k, cos_p[:, c0:c1], sin_p[:, c0:c1], self.ROTARY_DIM)
                        kc_t = k[0].transpose(0, 1)
                        vc_t = v[0].transpose(0, 1)
                        if c1 < Tp:
                            if kv_layers is not None:
                                kv_layers[fi].append_prefill_chunk(slot, kc_t, vc_t)
                            else:
                                kv_k[fi][slot, :, g0:g1, :] = kc_t
                                kv_v[fi][slot, :, g0:g1, :] = vc_t
                        else:
                            x_rot_last = xc_rot[:, -1:, :]
                            if kv_layers is not None:
                                if Tc > 1:
                                    kv_layers[fi].append_prefill_chunk(slot, kc_t[:, :-1, :], vc_t[:, :-1, :])
                                k_last_t, v_last_t = kc_t[:, -1:, :], vc_t[:, -1:, :]
                            else:
                                kv_k[fi][slot, :, g0:g1, :] = kc_t
                                kv_v[fi][slot, :, g0:g1, :] = vc_t
                    assert x_rot_last is not None
                    qg = self.lin_rot(x_rot_last, lp["wq"]).view(1, 1, self.N_ATTN_HEADS, 2 * self.ATTN_HD)
                    q_l = rms_norm_fp32(qg[..., :self.ATTN_HD], lp["qn"], self.RMS_EPS).to(self.mat_dtype)
                    gate_l = qg[..., self.ATTN_HD:].reshape(1, 1, self.FULL_O_DIM)
                    q_l = apply_partial_neox_rope_4d(q_l, cos_p[:, -1:], sin_p[:, -1:], self.ROTARY_DIM)
                    qh_l = q_l.transpose(1, 2)
                    if kv_layers is not None:
                        att_l = kv_layers[fi].prefill_attend_chunk(slot, qh_l, k_last_t, v_last_t, self.ATTN_SCALE, exact_tail=True)
                        kv_layers[fi].append_prefill_chunk(slot, k_last_t, v_last_t)
                        att_l = att_l * torch.sigmoid(gate_l.float()).to(self.mat_dtype)
                    else:
                        tot_k = start_pos + Tp
                        att_l = sdpa_gqa(
                            qh_l,
                            kv_k[fi][slot, :, :tot_k, :].unsqueeze(0),
                            kv_v[fi][slot, :, :tot_k, :].unsqueeze(0),
                            is_causal=False, scale=self.ATTN_SCALE,
                        )
                        att_l = att_l.transpose(1, 2).reshape(1, 1, self.FULL_O_DIM) * torch.sigmoid(gate_l.float()).to(self.mat_dtype)
                    h_last = h[:, -1:, :] + self.lin_rot(fwht64_last(att_l, self.H64), lp["wo"])
                    xf_l = rms_norm_fp32(h_last, lp["po_ln"], self.RMS_EPS).to(self.mat_dtype)
                    rec_c = [] if (record_mlp_c is not None and l >= 52) else None
                    h_last = h_last + self.mlp_forward(xf_l, lp, out_c_last=rec_c)
                    if rec_c:
                        record_mlp_c[l] = rec_c[0]
                    h = h_last
                    if record_last_h is not None:
                        record_last_h.append(h[0, -1, :].float().cpu())
                    fi += 1
                    continue

                if start_pos == 0 and Tp <= 4096 and not (l == last_layer_idx and mtp_window is not None and Tp > mtp_window):
                    _, x_rot = _rr(h, lp["in_ln"], need_x=False)
                    qg = self.lin_rot(x_rot, lp["wq"]).view(1, Tp, self.N_ATTN_HEADS, 2 * self.ATTN_HD)
                    q = rms_norm_fp32(qg[..., :self.ATTN_HD], lp["qn"], self.RMS_EPS).to(self.mat_dtype)
                    gate = qg[..., self.ATTN_HD:].reshape(1, Tp, self.FULL_O_DIM)
                    k = rms_norm_fp32(self.lin_rot(x_rot, lp["wk"]).view(1, Tp, self.N_KV_HEADS, self.ATTN_HD), lp["kn"], self.RMS_EPS).to(self.mat_dtype)
                    v = self.lin_rot(x_rot, lp["wv"]).view(1, Tp, self.N_KV_HEADS, self.ATTN_HD)
                    q = apply_partial_neox_rope_4d(q, cos_p, sin_p, self.ROTARY_DIM)
                    k = apply_partial_neox_rope_4d(k, cos_p, sin_p, self.ROTARY_DIM)
                    if kv_layers is not None:
                        kv_layers[fi].write_prefill(slot, k[0].transpose(0, 1), v[0].transpose(0, 1))
                    else:
                        kv_k[fi][slot, :, :Tp, :] = k[0].transpose(0, 1)
                        kv_v[fi][slot, :, :Tp, :] = v[0].transpose(0, 1)
                    att = sdpa_gqa(
                        q.transpose(1, 2),
                        k.transpose(1, 2),
                        v.transpose(1, 2),
                        is_causal=(Tp > 1), scale=self.ATTN_SCALE,
                    )
                    att = att.transpose(1, 2).reshape(1, Tp, self.FULL_O_DIM) * torch.sigmoid(gate.float()).to(self.mat_dtype)
                    h = h + self.lin_rot(fwht64_last(att, self.H64), lp["wo"])
                else:
                    # Chunked Zero-Mask FlashAttention-2 / Spherical TieredKV prefill (handles up to 262K + start_pos continuation cleanly!)
                    chunk = 1024
                    use_anc_p = (kv_layers is not None and getattr(kv_layers[fi], "anchor_top_b_prefill", 0) > 0)
                    far_cache = self._make_far_cache(start_pos + Tp) if (kv_layers is not None and Tp > 2048 and not use_anc_p) else None
                    l63_cut = (Tp - mtp_window) if (l == last_layer_idx and mtp_window is not None) else 0
                    for c0 in range(0, Tp, chunk):
                        c1 = min(Tp, c0 + chunk)
                        Tc = c1 - c0
                        g0 = start_pos + c0
                        g1 = start_pos + c1
                        _, xc_rot = _rr(h[:, c0:c1, :], lp["in_ln"], need_x=False)
                        k = rms_norm_fp32(self.lin_rot(xc_rot, lp["wk"]).view(1, Tc, self.N_KV_HEADS, self.ATTN_HD), lp["kn"], self.RMS_EPS).to(self.mat_dtype)
                        v = self.lin_rot(xc_rot, lp["wv"]).view(1, Tc, self.N_KV_HEADS, self.ATTN_HD)
                        k = apply_partial_neox_rope_4d(k, cos_p[:, c0:c1], sin_p[:, c0:c1], self.ROTARY_DIM)
                        kc_t = k[0].transpose(0, 1)
                        vc_t = v[0].transpose(0, 1)
                        if l63_cut > 0 and c1 <= l63_cut:
                            if kv_layers is not None:
                                kv_layers[fi].append_prefill_chunk(slot, kc_t, vc_t)
                            else:
                                kv_k[fi][slot, :, g0:g1, :] = kc_t
                                kv_v[fi][slot, :, g0:g1, :] = vc_t
                            continue
                        qg = self.lin_rot(xc_rot, lp["wq"]).view(1, Tc, self.N_ATTN_HEADS, 2 * self.ATTN_HD)
                        q = rms_norm_fp32(qg[..., :self.ATTN_HD], lp["qn"], self.RMS_EPS).to(self.mat_dtype)
                        gate = qg[..., self.ATTN_HD:].reshape(1, Tc, self.FULL_O_DIM)
                        q = apply_partial_neox_rope_4d(q, cos_p[:, c0:c1], sin_p[:, c0:c1], self.ROTARY_DIM)
                        qh = q.transpose(1, 2)
                        if kv_layers is not None:
                            att = kv_layers[fi].prefill_attend_chunk(slot, qh, kc_t, vc_t, self.ATTN_SCALE, far_cache=far_cache, exact_tail=((Tp - c1) < 64))
                            kv_layers[fi].append_prefill_chunk(slot, kc_t, vc_t)
                            att = att * torch.sigmoid(gate.float()).to(self.mat_dtype)
                        else:
                            kv_k[fi][slot, :, g0:g1, :] = kc_t
                            kv_v[fi][slot, :, g0:g1, :] = vc_t
                            k_full = kv_k[fi][slot, :, :g1, :]
                            v_full = kv_v[fi][slot, :, :g1, :]
                            if g0 == 0:
                                att = sdpa_gqa(qh, k_full.unsqueeze(0), v_full.unsqueeze(0), is_causal=(Tc > 1), scale=self.ATTN_SCALE)
                            else:
                                use_fa2 = (self.device.type == "cuda" and torch.cuda.get_device_capability(self.device)[0] >= 8 and qh.dtype in (torch.float16, torch.bfloat16))
                                if use_fa2:
                                    o_acc = None
                                    lse_acc = None
                                    for s0 in range(0, g0, 4096):
                                        s1 = min(g0, s0 + 4096)
                                        kb = k_full[:, s0:s1, :].unsqueeze(0).repeat_interleave(self.ATTN_GQA_REP, dim=1)
                                        vb = v_full[:, s0:s1, :].unsqueeze(0).repeat_interleave(self.ATTN_GQA_REP, dim=1)
                                        ob, lseb = torch.ops.aten._scaled_dot_product_flash_attention(qh, kb, vb, 0.0, False, False, scale=self.ATTN_SCALE)[:2]
                                        lseb = lseb[:, :, :Tc].float()
                                        if o_acc is None:
                                            o_acc, lse_acc = ob.float(), lseb
                                        else:
                                            m = torch.maximum(lse_acc, lseb)
                                            w1, w2 = torch.exp(lse_acc - m), torch.exp(lseb - m)
                                            denom = w1 + w2
                                            o_acc = (o_acc * w1.unsqueeze(-1) + ob.float() * w2.unsqueeze(-1)) / denom.unsqueeze(-1)
                                            lse_acc = m + torch.log(denom)
                                    kc = k_full[:, g0:g1, :].unsqueeze(0).repeat_interleave(self.ATTN_GQA_REP, dim=1)
                                    vc = v_full[:, g0:g1, :].unsqueeze(0).repeat_interleave(self.ATTN_GQA_REP, dim=1)
                                    oc, lsec = torch.ops.aten._scaled_dot_product_flash_attention(qh, kc, vc, 0.0, True, False, scale=self.ATTN_SCALE)[:2]
                                    lsec = lsec[:, :, :Tc].float()
                                    m = torch.maximum(lse_acc, lsec)
                                    w1, w2 = torch.exp(lse_acc - m), torch.exp(lsec - m)
                                    att = ((o_acc * w1.unsqueeze(-1) + oc.float() * w2.unsqueeze(-1)) / (w1 + w2).unsqueeze(-1)).to(self.mat_dtype)
                                else:
                                    qi_m = torch.arange(g0, g1, device=self.device)[:, None]
                                    ki_m = torch.arange(0, g1, device=self.device)[None, :]
                                    att = sdpa_gqa(
                                        qh, k_full.unsqueeze(0), v_full.unsqueeze(0),
                                        attn_mask=(ki_m <= qi_m), scale=self.ATTN_SCALE,
                                    )
                            att = att.transpose(1, 2).reshape(1, Tc, self.FULL_O_DIM) * torch.sigmoid(gate.float()).to(self.mat_dtype)
                        h[:, c0:c1, :] = h[:, c0:c1, :] + self.lin_rot(fwht64_last(att, self.H64), lp["wo"])
                    far_cache = None
                fi += 1
            else:
                if start_pos > 0:
                    conv_hist = dn_conv[di][slot].unsqueeze(0).clone()
                    S_cur = dn_S[di][slot].unsqueeze(0).clone()
                else:
                    conv_hist = torch.zeros((1, self.DN_QKV_DIM, 3), dtype=torch.float32, device=self.device)
                    S_cur = None
                for c0 in range(0, Tp, 4096):
                    c1 = min(Tp, c0 + 4096)
                    Tc = c1 - c0
                    xc, xc_rot = _rr(h[:, c0:c1, :], lp["in_ln"], need_x=True)
                    qkv_c = self.lin_rot(xc_rot, lp["wqkv"]).float()
                    z_c = self.lin_rot(xc_rot, lp["wz"]).float().view(1, Tc, self.DN_VAL_HEADS, self.DN_HD)
                    a_raw = F.linear(xc.float(), lp["wa"])
                    b_raw = F.linear(xc.float(), lp["wb"])
                    qkv_cat = torch.cat([conv_hist, qkv_c.transpose(1, 2)], dim=2)
                    conv_hist = qkv_cat[:, :, -3:].contiguous()
                    c_act = F.silu(F.conv1d(qkv_cat, lp["conv_w"].unsqueeze(1), groups=self.DN_QKV_DIM)).transpose(1, 2)
                    qr = c_act[..., :self.DN_Q_DIM].view(1, Tc, self.DN_KEY_HEADS, self.DN_HD)
                    kr = c_act[..., self.DN_Q_DIM:self.DN_Q_DIM + self.DN_K_DIM].view(1, Tc, self.DN_KEY_HEADS, self.DN_HD)
                    qr = qr * torch.rsqrt(qr.pow(2).sum(dim=-1, keepdim=True) + self.RMS_EPS) * self.DN_Q_SCALE
                    kr = kr * torch.rsqrt(kr.pow(2).sum(dim=-1, keepdim=True) + self.RMS_EPS)
                    vr = c_act[..., self.DN_Q_DIM + self.DN_K_DIM:].view(1, Tc, self.DN_VAL_HEADS, self.DN_HD)
                    g_log = lp["neg_exp_A"].view(1, 1, -1) * F.softplus(a_raw + lp["dt_bias"].view(1, 1, -1))
                    beta = torch.sigmoid(b_raw)
                    # P0.1/P0.4: pass unrepeated 16-head `qr, kr` (3x fewer `kk/qk` matmuls!) + fused Triton recurrence!
                    core, S_cur = deltanet_prefill_chunkwise(qr, kr, vr, g_log, beta, S_init=S_cur, chunk_size=64)
                    gf = rms_norm_fp32(core, lp["la_n"], self.RMS_EPS) * F.silu(z_c)
                    if self.mat_dtype == torch.float16:
                        gf = gf.clamp(-65500.0, 65500.0)
                    gated = gf.reshape(1, Tc, self.DN_O_DIM).to(self.mat_dtype)
                    h[:, c0:c1, :] = h[:, c0:c1, :] + self.lin_rot(fwht64_last(gated, self.H64), lp["wout"])
                dn_conv[di][slot].copy_(conv_hist[0])
                assert S_cur is not None
                dn_S[di][slot].copy_(S_cur[0])
                di += 1

            mlp_c0 = (max(0, Tp - mtp_window) if (l == last_layer_idx and mtp_window is not None) else 0)
            for c0 in range(mlp_c0, Tp, 4096):
                c1 = min(Tp, c0 + 4096)
                xf_c = rms_norm_fp32(h[:, c0:c1, :], lp["po_ln"], self.RMS_EPS).to(self.mat_dtype)
                rec_c = [] if (record_mlp_c is not None and l >= 52 and c1 == Tp) else None
                h[:, c0:c1, :] = h[:, c0:c1, :] + self.mlp_forward(xf_c, lp, out_c_last=rec_c)
                if rec_c:
                    record_mlp_c[l] = rec_c[0]
            if record_last_h is not None:
                record_last_h.append(h[0, -1, :].float().cpu())
        lg = self.lm_head_forward(h[:, -1, :])[0]
        if return_all_h:
            return lg, h
        return lg

    @torch.no_grad()
    def mtp_prefill_single(
        self,
        next_tok_ids: list[int],
        h_all: torch.Tensor,
        slot: int,
        caches: dict[str, Any],
        return_u: bool = False,
        row_idx_t: torch.Tensor | None = None,
        start_pos: int = 0,
        priming_only: bool = False,
    ):
        """Prime 1-layer native MTP head with exact P0.2 M103 (K/V on `0..Tp-1`, Q/SDPA(1 x tot)/O/MLP ONLY on `Tp-1`, KLD=0.000000!)."""
        def _rr(t: torch.Tensor, w_ln: torch.Tensor, need_x: bool = False):
            fn = getattr(self, "_rms_and_rot64", None)
            if fn is not None:
                return fn(t, w_ln, need_x=need_x)
            x = rms_norm_fp32(t, w_ln, self.RMS_EPS).to(self.mat_dtype)
            xr = fwht64_last(x, self.H64)
            return (x, xr) if need_x else (None, xr)

        mp = self.mtp
        assert mp is not None
        Tp = len(next_tok_ids)
        mtp_kv = caches["mtp_kv"]
        if start_pos == 0 and mtp_kv is not None:
            mtp_kv.reset_slot(slot)
        r0 = self.mtp_rope_offset + start_pos
        self._ensure_rope_cache(r0 + Tp + 64)
        if Tp <= 2048:
            emb = self.embed_lookup(torch.tensor(next_tok_ids, dtype=torch.long, device=self.device)).unsqueeze(0)
            _, er = _rr(emb, mp["pre_e"], need_x=False)
            _, hr = _rr(h_all, mp["pre_h"], need_x=False)
            fc_in = torch.cat((er, hr), dim=-1) if self.mtp_emb_first else torch.cat((hr, er), dim=-1)
            u = self.lin_rot(fc_in, mp["fc"])
        else:
            u = torch.empty((1, Tp, self.D_MODEL), dtype=self.mat_dtype, device=self.device)
            nt_t = torch.tensor(next_tok_ids, dtype=torch.long, device=self.device)
            for c0 in range(0, Tp, 2048):
                c1 = min(Tp, c0 + 2048)
                emb_c = self.embed_lookup(nt_t[c0:c1]).unsqueeze(0)
                _, er_c = _rr(emb_c, mp["pre_e"], need_x=False)
                _, hr_c = _rr(h_all[:, c0:c1, :], mp["pre_h"], need_x=False)
                fc_c = torch.cat((er_c, hr_c), dim=-1) if self.mtp_emb_first else torch.cat((hr_c, er_c), dim=-1)
                u[:, c0:c1, :] = self.lin_rot(fc_c, mp["fc"])
        cos_p = self.rope_cos[r0:r0 + Tp].view(1, Tp, 1, self.ROTARY_DIM // 2)
        sin_p = self.rope_sin[r0:r0 + Tp].view(1, Tp, 1, self.ROTARY_DIM // 2)

        # P0.2 Exact M103: compute ONLY K/V on `0..Tp-1`, and Q/SDPA(1 x tot)/O/MLP ONLY on `Tp-1`!
        xmr_last = None
        k_last_t = v_last_t = None
        for c0 in range(0, Tp, 1024):
            c1 = min(Tp, c0 + 1024)
            Tc = c1 - c0
            g0 = start_pos + c0
            g1 = start_pos + c1
            _, xmr = _rr(u[:, c0:c1, :], mp["in_ln"], need_x=False)
            k = rms_norm_fp32(self.lin_rot(xmr, mp["wk"]).view(1, Tc, self.N_KV_HEADS, self.ATTN_HD), mp["kn"], self.RMS_EPS).to(self.mat_dtype)
            v = self.lin_rot(xmr, mp["wv"]).view(1, Tc, self.N_KV_HEADS, self.ATTN_HD)
            k = apply_partial_neox_rope_4d(k, cos_p[:, c0:c1], sin_p[:, c0:c1], self.ROTARY_DIM)
            kc_t = k[0].transpose(0, 1)
            vc_t = v[0].transpose(0, 1)
            if priming_only or c1 < Tp:
                if mtp_kv is not None:
                    mtp_kv.append_prefill_chunk(slot, kc_t, vc_t)
                else:
                    caches["mtp_k"][slot, :, g0:g1, :] = kc_t
                    caches["mtp_v"][slot, :, g0:g1, :] = vc_t
            else:
                xmr_last = xmr[:, -1:, :]
                if mtp_kv is not None:
                    if Tc > 1:
                        mtp_kv.append_prefill_chunk(slot, kc_t[:, :-1, :], vc_t[:, :-1, :])
                    k_last_t, v_last_t = kc_t[:, -1:, :], vc_t[:, -1:, :]
                else:
                    caches["mtp_k"][slot, :, g0:g1, :] = kc_t
                    caches["mtp_v"][slot, :, g0:g1, :] = vc_t
        if priming_only:
            return None

        assert xmr_last is not None
        qg = self.lin_rot(xmr_last, mp["wq"]).view(1, 1, self.N_ATTN_HEADS, 2 * self.ATTN_HD)
        q_l = rms_norm_fp32(qg[..., :self.ATTN_HD], mp["qn"], self.RMS_EPS).to(self.mat_dtype)
        gate_l = qg[..., self.ATTN_HD:].reshape(1, 1, self.FULL_O_DIM)
        q_l = apply_partial_neox_rope_4d(q_l, cos_p[:, -1:], sin_p[:, -1:], self.ROTARY_DIM)
        qh_l = q_l.transpose(1, 2)
        if mtp_kv is not None:
            att_l = mtp_kv.prefill_attend_chunk(slot, qh_l, k_last_t, v_last_t, self.ATTN_SCALE, exact_tail=True)
            mtp_kv.append_prefill_chunk(slot, k_last_t, v_last_t)
            att_l = att_l * torch.sigmoid(gate_l.float()).to(self.mat_dtype)
        else:
            tot_k = start_pos + Tp
            att_l = sdpa_gqa(
                qh_l,
                caches["mtp_k"][slot, :, :tot_k, :].unsqueeze(0),
                caches["mtp_v"][slot, :, :tot_k, :].unsqueeze(0),
                is_causal=False, scale=self.ATTN_SCALE,
            )
            att_l = att_l.transpose(1, 2).reshape(1, 1, self.FULL_O_DIM) * torch.sigmoid(gate_l.float()).to(self.mat_dtype)
        u_last = u[:, -1:, :] + self.lin_rot(fwht64_last(att_l, self.H64), mp["wo"])
        xf_last = rms_norm_fp32(u_last, mp["po_ln"], self.RMS_EPS).to(self.mat_dtype)
        u_last = u_last + self.mlp_forward(xf_last, mp)
        lg_out = self.lm_head_forward(u_last[:, 0, :], norm_w=mp["norm"], row_idx_t=row_idx_t)[0]
        if return_u:
            return lg_out, u_last[:, 0, :]
        return lg_out

    @torch.no_grad()
    def decode_step_batch(self, tok_ids, slot_idx, pos_idx, max_L, kv_k, kv_v, dn_S, dn_conv, kv_layers=None, slots_py: list[int] | None = None) -> torch.Tensor:
        Ba = tok_ids.shape[0]
        h = self.embed_lookup(tok_ids).unsqueeze(1)
        cos_p = self.rope_cos[pos_idx].view(Ba, 1, 1, self.ROTARY_DIM // 2)
        sin_p = self.rope_sin[pos_idx].view(Ba, 1, 1, self.ROTARY_DIM // 2)
        if kv_layers is None:
            ar = torch.arange(max_L, device=self.device).unsqueeze(0)
            attn_bias = torch.where(ar <= pos_idx.unsqueeze(1), 0.0, float("-inf")).view(Ba, 1, 1, max_L)
        else:
            slots_list = slots_py if slots_py is not None else slot_idx.tolist()
            ones_acc = [1] * Ba
        fi = di = 0
        for lp in self.layers:
            x = rms_norm_fp32(h, lp["in_ln"], self.RMS_EPS).to(self.mat_dtype)
            x_rot = fwht64_last(x, self.H64)
            if lp["is_full"]:
                qg = self.lin_rot(x_rot, lp["wq"]).view(Ba, 1, self.N_ATTN_HEADS, 2 * self.ATTN_HD)
                q = rms_norm_fp32(qg[..., :self.ATTN_HD], lp["qn"], self.RMS_EPS).to(self.mat_dtype)
                gate = qg[..., self.ATTN_HD:].reshape(Ba, 1, self.FULL_O_DIM)
                k = rms_norm_fp32(self.lin_rot(x_rot, lp["wk"]).view(Ba, 1, self.N_KV_HEADS, self.ATTN_HD), lp["kn"], self.RMS_EPS).to(self.mat_dtype)
                v = self.lin_rot(x_rot, lp["wv"]).view(Ba, 1, self.N_KV_HEADS, self.ATTN_HD)
                q = apply_partial_neox_rope_4d(q, cos_p, sin_p, self.ROTARY_DIM)
                k = apply_partial_neox_rope_4d(k, cos_p, sin_p, self.ROTARY_DIM)
                if kv_layers is not None:
                    q5 = q.view(Ba, 1, self.N_KV_HEADS, self.ATTN_GQA_REP, self.ATTN_HD)
                    att = kv_layers[fi].attend_with_staged(q5, k, v, slots_list, self.ATTN_SCALE)
                    kv_layers[fi].commit_tokens_batch(slots_list, k, v, ones_acc)
                else:
                    kv_k[fi][slot_idx, :, pos_idx, :] = k[:, 0]
                    kv_v[fi][slot_idx, :, pos_idx, :] = v[:, 0]
                    k_act = kv_k[fi][slot_idx, :, :max_L, :]
                    v_act = kv_v[fi][slot_idx, :, :max_L, :]
                    q_grp = q[:, 0].view(Ba, self.N_KV_HEADS, self.ATTN_GQA_REP, self.ATTN_HD)
                    scores = torch.matmul(q_grp, k_act.transpose(-1, -2)).float() * self.ATTN_SCALE + attn_bias
                    probs = F.softmax(scores, dim=-1)
                    att = torch.matmul(probs.to(v_act.dtype), v_act).reshape(Ba, 1, self.FULL_O_DIM)
                att = att * torch.sigmoid(gate.float()).to(self.mat_dtype)
                y_mix = self.lin_rot(fwht64_last(att, self.H64), lp["wo"])
                fi += 1
            else:
                qkv = self.lin_rot(x_rot, lp["wqkv"]).float()[:, 0, :]
                z = self.lin_rot(x_rot, lp["wz"]).float().view(Ba, self.DN_VAL_HEADS, self.DN_HD)
                a_raw = F.linear(x.float(), lp["wa"])[:, 0, :]
                b_raw = F.linear(x.float(), lp["wb"])[:, 0, :]
                hist = dn_conv[di][slot_idx]
                cw = lp["conv_w"]
                co = hist[:, :, 0] * cw[:, 0] + hist[:, :, 1] * cw[:, 1] + hist[:, :, 2] * cw[:, 2] + qkv * cw[:, 3]
                dn_conv[di][slot_idx] = torch.cat([hist[:, :, 1:], qkv.unsqueeze(-1)], dim=-1)
                c_act = F.silu(co)
                qr = c_act[:, :self.DN_Q_DIM].view(Ba, self.DN_KEY_HEADS, self.DN_HD)
                kr = c_act[:, self.DN_Q_DIM:self.DN_Q_DIM + self.DN_K_DIM].view(Ba, self.DN_KEY_HEADS, self.DN_HD)
                qr = qr * torch.rsqrt(qr.pow(2).sum(dim=-1, keepdim=True) + self.RMS_EPS) * self.DN_Q_SCALE
                kr = kr * torch.rsqrt(kr.pow(2).sum(dim=-1, keepdim=True) + self.RMS_EPS)
                vr = c_act[:, self.DN_Q_DIM + self.DN_K_DIM:].view(Ba, self.DN_VAL_HEADS, self.DN_HD)
                qr = qr.repeat_interleave(self.DN_GQA_REP, dim=1)
                kr = kr.repeat_interleave(self.DN_GQA_REP, dim=1)
                dec = torch.exp(lp["neg_exp_A"].unsqueeze(0) * F.softplus(a_raw + lp["dt_bias"].unsqueeze(0)))
                beta = torch.sigmoid(b_raw)
                S_next, core = deltanet_decode_step(dn_S[di][slot_idx], qr, kr, vr, dec, beta)
                dn_S[di][slot_idx] = S_next
                gf = rms_norm_fp32(core, lp["la_n"], self.RMS_EPS) * F.silu(z)
                if self.mat_dtype == torch.float16:
                    gf = gf.clamp(-65500.0, 65500.0)
                gated = gf.reshape(Ba, 1, self.DN_O_DIM).to(self.mat_dtype)
                y_mix = self.lin_rot(fwht64_last(gated, self.H64), lp["wout"])
                di += 1

            hm = h + y_mix
            xf = rms_norm_fp32(hm, lp["po_ln"], self.RMS_EPS).to(self.mat_dtype)
            h = hm + self.mlp_forward(xf, lp)
        return self.lm_head_forward(h[:, 0, :])

    @torch.no_grad()
    def decode_step_verify2_batch(self, tok_pairs: torch.Tensor, slots: list[int], pos_idx: torch.Tensor, caches: dict[str, Any]):
        """
        Zero-Rollback Batched 2-Token MTP Verify Step (`M = 2 * Ba`) with Rank-1 Zero-Copy GDN Commit:
          - Token 0 (`cur_tok`) is ALWAYS committed in-place to `dn_S` and `dn_conv` (saves 2.25+ GiB VRAM!).
          - For Token 1 (`draft_tok`), saves ONLY the tiny rank-1 vectors `(k1, delta1, dec1)` (`~1 MB` total!)
            and `c2` so accepted slots apply the exact rank-1 update in-place with zero extra `[B,H,K,V]` copies!
          - `kv_layers` is NOT mutated (zero-rollback staged attention).
          Returns `(logits2 [Ba,2,V], h_out [Ba,2,D], staged_k, staged_v, gdn_r1, c2_l)`.
        """
        Ba = tok_pairs.shape[0]
        slot_t = torch.tensor(slots, dtype=torch.long, device=self.device)
        kv_layers = caches["kv_layers"]
        kv_k, kv_v = caches["kv_k"], caches["kv_v"]
        dn_S, dn_conv = caches["dn_S"], caches["dn_conv"]

        h = self.embed_lookup(tok_pairs)  # [Ba, 2, D]
        pos2 = torch.stack((pos_idx, pos_idx + 1), dim=1)  # [Ba, 2]
        cos2 = self.rope_cos[pos2].unsqueeze(2)  # [Ba, 2, 1, rot_dim//2]
        sin2 = self.rope_sin[pos2].unsqueeze(2)

        if kv_layers is None:
            max_L = int(pos_idx.max().item()) + 2
            ar = torch.arange(max_L, device=self.device).view(1, 1, 1, max_L)
            attn_bias2 = torch.where(ar <= pos2.view(Ba, 1, 2, 1), 0.0, float("-inf"))

        staged_k, staged_v = [], []
        gdn_r1, c2_l = [], []
        fi = di = 0
        for lp in self.layers:
            x = rms_norm_fp32(h, lp["in_ln"], self.RMS_EPS).to(self.mat_dtype)
            x_rot = fwht64_last(x, self.H64)
            if lp["is_full"]:
                qg = self.lin_rot(x_rot, lp["wq"]).view(Ba, 2, self.N_ATTN_HEADS, 2 * self.ATTN_HD)
                q = rms_norm_fp32(qg[..., :self.ATTN_HD], lp["qn"], self.RMS_EPS).to(self.mat_dtype)
                gate = qg[..., self.ATTN_HD:].reshape(Ba, 2, self.FULL_O_DIM)
                k = rms_norm_fp32(self.lin_rot(x_rot, lp["wk"]).view(Ba, 2, self.N_KV_HEADS, self.ATTN_HD), lp["kn"], self.RMS_EPS).to(self.mat_dtype)
                v = self.lin_rot(x_rot, lp["wv"]).view(Ba, 2, self.N_KV_HEADS, self.ATTN_HD)
                q = apply_partial_neox_rope_4d(q, cos2, sin2, self.ROTARY_DIM)
                k = apply_partial_neox_rope_4d(k, cos2, sin2, self.ROTARY_DIM)
                staged_k.append(k)
                staged_v.append(v)
                if kv_layers is not None:
                    q5 = q.view(Ba, 2, self.N_KV_HEADS, self.ATTN_GQA_REP, self.ATTN_HD)
                    att = kv_layers[fi].attend_with_staged(q5, k, v, slots, self.ATTN_SCALE)
                else:
                    kv_k[fi][slot_t, :, pos_idx, :] = k[:, 0]
                    kv_v[fi][slot_t, :, pos_idx, :] = v[:, 0]
                    kv_k[fi][slot_t, :, pos_idx + 1, :] = k[:, 1]
                    kv_v[fi][slot_t, :, pos_idx + 1, :] = v[:, 1]
                    k_act = kv_k[fi][slot_t, :, :max_L, :]
                    v_act = kv_v[fi][slot_t, :, :max_L, :]
                    q_grp = q.view(Ba, 2, self.N_KV_HEADS, self.ATTN_GQA_REP, self.ATTN_HD).permute(0, 2, 1, 3, 4)
                    sc = torch.einsum("bnqgd,bnkd->bnqgk", q_grp.float(), k_act.float()) * self.ATTN_SCALE
                    sc = sc + attn_bias2.unsqueeze(3)
                    pr = F.softmax(sc, dim=-1)
                    att = torch.einsum("bnqgk,bnkd->bnqgd", pr, v_act.float()).to(self.mat_dtype)
                    att = att.permute(0, 2, 1, 3, 4).reshape(Ba, 2, self.FULL_O_DIM)
                att = att * torch.sigmoid(gate.float()).to(self.mat_dtype)
                y_mix = self.lin_rot(fwht64_last(att, self.H64), lp["wo"])
                fi += 1
            else:
                qkv = self.lin_rot(x_rot, lp["wqkv"]).float()  # [Ba, 2, DN_QKV_DIM]
                z = self.lin_rot(x_rot, lp["wz"]).float().view(Ba, 2, self.DN_VAL_HEADS, self.DN_HD)
                a_raw = F.linear(x.float(), lp["wa"])  # [Ba, 2, DN_VH]
                b_raw = F.linear(x.float(), lp["wb"])
                hist = dn_conv[di][slot_t]  # [Ba, DN_QKV_DIM, 3]
                xp = torch.cat((hist, qkv.transpose(1, 2)), dim=2)  # [Ba, DN_QKV_DIM, 5]
                cw = lp["conv_w"]  # [DN_QKV_DIM, 4]
                co0 = xp[:, :, 0] * cw[:, 0] + xp[:, :, 1] * cw[:, 1] + xp[:, :, 2] * cw[:, 2] + xp[:, :, 3] * cw[:, 3]
                co1 = xp[:, :, 1] * cw[:, 0] + xp[:, :, 2] * cw[:, 1] + xp[:, :, 3] * cw[:, 2] + xp[:, :, 4] * cw[:, 3]
                # Token 0 conv state is ALWAYS committed!
                dn_conv[di][slot_t] = xp[:, :, 1:4]
                c2_l.append(xp[:, :, 2:5].contiguous())
                c_act = F.silu(torch.stack((co0, co1), dim=1))  # [Ba, 2, DN_QKV_DIM]
                qr = c_act[..., :self.DN_Q_DIM].view(Ba, 2, self.DN_KEY_HEADS, self.DN_HD)
                kr = c_act[..., self.DN_Q_DIM:self.DN_Q_DIM + self.DN_K_DIM].view(Ba, 2, self.DN_KEY_HEADS, self.DN_HD)
                qr = qr * torch.rsqrt(qr.pow(2).sum(dim=-1, keepdim=True) + self.RMS_EPS) * self.DN_Q_SCALE
                kr = kr * torch.rsqrt(kr.pow(2).sum(dim=-1, keepdim=True) + self.RMS_EPS)
                vr = c_act[..., self.DN_Q_DIM + self.DN_K_DIM:].view(Ba, 2, self.DN_VAL_HEADS, self.DN_HD)
                qr = qr.repeat_interleave(self.DN_GQA_REP, dim=2)
                kr = kr.repeat_interleave(self.DN_GQA_REP, dim=2)
                dec = torch.exp(lp["neg_exp_A"].view(1, 1, -1) * F.softplus(a_raw + lp["dt_bias"].view(1, 1, -1)))
                beta = torch.sigmoid(b_raw)
                # Token 0 + Token 1 GDN step (Fused 1-read Triton kernel when available -> 4x less DRAM traffic!)
                dec1 = dec[:, 1]
                k1 = kr[:, 1]
                if self.device.type == "cuda" and _GDN_MOD is not None and _GDN_MOD.HAS_TRITON and self.DN_HD == 128:
                    core, delta1 = _GDN_MOD.deltanet_verify2_fused(dn_S[di], slot_t, qr, kr, vr, dec, beta)
                    gdn_r1.append((k1, delta1, dec1))
                else:
                    S1, core0 = deltanet_decode_step(dn_S[di][slot_t], qr[:, 0], kr[:, 0], vr[:, 0], dec[:, 0], beta[:, 0])
                    dn_S[di][slot_t] = S1
                    S1_dec = S1 * dec1[:, :, None, None]
                    kv_mem1 = torch.matmul(k1.unsqueeze(-2), S1_dec).squeeze(-2)
                    delta1 = (vr[:, 1] - kv_mem1) * beta[:, 1, :, None]
                    S2 = S1_dec + k1.unsqueeze(-1) * delta1.unsqueeze(-2)
                    core1 = torch.matmul(qr[:, 1].unsqueeze(-2), S2).squeeze(-2)
                    del S1, S1_dec, S2
                    gdn_r1.append((k1, delta1, dec1))
                    core = torch.stack((core0, core1), dim=1)
                gf = rms_norm_fp32(core, lp["la_n"], self.RMS_EPS) * F.silu(z)
                if self.mat_dtype == torch.float16:
                    gf = gf.clamp(-65500.0, 65500.0)
                gated = gf.reshape(Ba, 2, self.DN_O_DIM).to(self.mat_dtype)
                y_mix = self.lin_rot(fwht64_last(gated, self.H64), lp["wout"])
                di += 1

            hm = h + y_mix
            xf = rms_norm_fp32(hm, lp["po_ln"], self.RMS_EPS).to(self.mat_dtype)
            h = hm + self.mlp_forward(xf, lp)

        logits2 = self.lm_head_forward(h)  # [Ba, 2, V]
        return logits2, h, staged_k, staged_v, gdn_r1, c2_l

    @torch.no_grad()
    def mtp_step_batch(
        self,
        mtp_toks: torch.Tensor,   # [Ba, 2] (for n_acc==1, col 1 is dummy & NOT committed!)
        h_pairs: torch.Tensor,    # [Ba, 2, D]
        slots: list[int],
        pos_idx: torch.Tensor,    # [Ba] (position of col 0 in MTP cache)
        n_acc: list[int],         # [Ba], each in {1, 2}
        caches: dict[str, Any],
    ) -> torch.Tensor:
        """
        Batched Zero-Rollback MTP Draft Step across mixed accept (`n_acc=2`) and reject (`n_acc=1`) slots!
        Returns draft logits `[Ba, V]` from `u[:, n_acc[bi] - 1, :]` and commits strictly `n_acc[bi]` tokens.
        """
        def _rr(t: torch.Tensor, w_ln: torch.Tensor, need_x: bool = False):
            fn = getattr(self, "_rms_and_rot64", None)
            if fn is not None:
                return fn(t, w_ln, need_x=need_x)
            x = rms_norm_fp32(t, w_ln, self.RMS_EPS).to(self.mat_dtype)
            xr = fwht64_last(x, self.H64)
            return (x, xr) if need_x else (None, xr)

        mp = self.mtp
        assert mp is not None
        Ba = mtp_toks.shape[0]
        slot_t = torch.tensor(slots, dtype=torch.long, device=self.device)
        mtp_kv = caches["mtp_kv"]

        emb = self.embed_lookup(mtp_toks)  # [Ba, 2, D]
        er = fwht64_last(rms_norm_fp32(emb, mp["pre_e"], self.RMS_EPS).to(self.mat_dtype), self.H64)
        hr = fwht64_last(rms_norm_fp32(h_pairs, mp["pre_h"], self.RMS_EPS).to(self.mat_dtype), self.H64)
        fc_in = torch.cat((er, hr), dim=-1) if self.mtp_emb_first else torch.cat((hr, er), dim=-1)
        u = self.lin_rot(fc_in, mp["fc"])

        xm = rms_norm_fp32(u, mp["in_ln"], self.RMS_EPS).to(self.mat_dtype)
        xmr = fwht64_last(xm, self.H64)
        pos2 = torch.stack((pos_idx, pos_idx + 1), dim=1)
        pos2_r = pos2 + self.mtp_rope_offset
        cos2 = self.rope_cos[pos2_r].unsqueeze(2)
        sin2 = self.rope_sin[pos2_r].unsqueeze(2)

        qg = self.lin_rot(xmr, mp["wq"]).view(Ba, 2, self.N_ATTN_HEADS, 2 * self.ATTN_HD)
        q = rms_norm_fp32(qg[..., :self.ATTN_HD], mp["qn"], self.RMS_EPS).to(self.mat_dtype)
        gate = qg[..., self.ATTN_HD:].reshape(Ba, 2, self.FULL_O_DIM)
        k = rms_norm_fp32(self.lin_rot(xmr, mp["wk"]).view(Ba, 2, self.N_KV_HEADS, self.ATTN_HD), mp["kn"], self.RMS_EPS).to(self.mat_dtype)
        v = self.lin_rot(xmr, mp["wv"]).view(Ba, 2, self.N_KV_HEADS, self.ATTN_HD)
        q = apply_partial_neox_rope_4d(q, cos2, sin2, self.ROTARY_DIM)
        k = apply_partial_neox_rope_4d(k, cos2, sin2, self.ROTARY_DIM)

        if mtp_kv is not None:
            q5 = q.view(Ba, 2, self.N_KV_HEADS, self.ATTN_GQA_REP, self.ATTN_HD)
            att = mtp_kv.attend_with_staged(q5, k, v, slots, self.ATTN_SCALE)
            mtp_kv.commit_tokens_batch(slots, k, v, n_acc)
        else:
            mk, mv = caches["mtp_k"], caches["mtp_v"]
            max_L = int(pos_idx.max().item()) + 2
            mk[slot_t, :, pos_idx, :] = k[:, 0]
            mv[slot_t, :, pos_idx, :] = v[:, 0]
            mk[slot_t, :, pos_idx + 1, :] = k[:, 1]
            mv[slot_t, :, pos_idx + 1, :] = v[:, 1]
            k_act = mk[slot_t, :, :max_L, :]
            v_act = mv[slot_t, :, :max_L, :]
            ar = torch.arange(max_L, device=self.device).view(1, 1, 1, max_L)
            bias2 = torch.where(ar <= pos2.view(Ba, 1, 2, 1), 0.0, float("-inf"))
            q_grp = q.view(Ba, 2, self.N_KV_HEADS, self.ATTN_GQA_REP, self.ATTN_HD).permute(0, 2, 1, 3, 4)
            sc = torch.einsum("bnqgd,bnkd->bnqgk", q_grp.float(), k_act.float()) * self.ATTN_SCALE + bias2.unsqueeze(3)
            pr = F.softmax(sc, dim=-1)
            att = torch.einsum("bnqgk,bnkd->bnqgd", pr, v_act.float()).to(self.mat_dtype)
            att = att.permute(0, 2, 1, 3, 4).reshape(Ba, 2, self.FULL_O_DIM)

        att = att * torch.sigmoid(gate.float()).to(self.mat_dtype)
        u = u + self.lin_rot(fwht64_last(att, self.H64), mp["wo"])
        pick = torch.tensor([na - 1 for na in n_acc], dtype=torch.long, device=self.device)
        u_sel = u[torch.arange(Ba, device=self.device), pick, :]  # [Ba, D]
        xf = rms_norm_fp32(u_sel, mp["po_ln"], self.RMS_EPS).to(self.mat_dtype)
        u_sel = u_sel + self.mlp_forward(xf, mp)
        return self.lm_head_forward(u_sel, norm_w=mp["norm"])

    @torch.no_grad()
    def decode_step_verify_chain_batch(
        self,
        tok_chain: torch.Tensor,   # [Ba, M] (M = K + 1 in {2..5})
        slots: list[int],
        pos_idx: torch.Tensor,     # [Ba]
        caches: dict[str, Any],
    ):
        """
        Zero-Rollback Batched M-Token MTP Chain Verify (`M = K + 1 in {2..5}`) with Rank-1 Zero-Copy GDN:
          - ZERO mutations to `dn_S`, `dn_conv`, or `kv_layers` during verify (`0 GiB` extra VRAM!).
          - `deltanet_verify_chain_fused` reads `dn_S` ONCE and returns tiny `(core, dv)` for single-pass commit!
          - Full `248 320` `lm_head_forward` guarantees exact `KL = 0.0000` target distribution.
          Returns `(logits_m [Ba,M,V], h_out [Ba,M,D], staged_k, staged_v, gdn_chain_l, conv_xp_l)`.
        """
        Ba, M = tok_chain.shape
        slot_t = torch.tensor(slots, dtype=torch.long, device=self.device)
        kv_layers = caches["kv_layers"]
        kv_k, kv_v = caches["kv_k"], caches["kv_v"]
        dn_S, dn_conv = caches["dn_S"], caches["dn_conv"]

        h = self.embed_lookup(tok_chain)  # [Ba, M, D]
        offs_m = torch.arange(M, dtype=torch.long, device=self.device)
        pos_m = pos_idx[:, None] + offs_m[None, :]  # [Ba, M]
        cos_m = self.rope_cos[pos_m].unsqueeze(2)   # [Ba, M, 1, rot_dim//2]
        sin_m = self.rope_sin[pos_m].unsqueeze(2)

        if kv_layers is None:
            max_L = int(pos_idx.max().item()) + M
            ar = torch.arange(max_L, device=self.device).view(1, 1, 1, max_L)
            attn_bias_m = torch.where(ar <= pos_m.view(Ba, 1, M, 1), 0.0, float("-inf"))
            kv_step_meta = None
        else:
            kv_step_meta = kv_layers[0].make_step_meta(slots, M)

        use_gdn_tri = (self.device.type == "cuda" and _GDN_MOD is not None and _GDN_MOD.HAS_TRITON and self.DN_HD == 128)
        staged_k, staged_v = [], []
        gdn_chain_l, conv_xp_l = [], []
        fi = di = 0
        for lp in self.layers:
            x = rms_norm_fp32(h, lp["in_ln"], self.RMS_EPS).to(self.mat_dtype)
            x_rot = fwht64_last(x, self.H64)
            if lp["is_full"]:
                qg = self.lin_rot(x_rot, lp["wq"]).view(Ba, M, self.N_ATTN_HEADS, 2 * self.ATTN_HD)
                q = rms_norm_fp32(qg[..., :self.ATTN_HD], lp["qn"], self.RMS_EPS).to(self.mat_dtype)
                gate = qg[..., self.ATTN_HD:].reshape(Ba, M, self.FULL_O_DIM)
                k = rms_norm_fp32(self.lin_rot(x_rot, lp["wk"]).view(Ba, M, self.N_KV_HEADS, self.ATTN_HD), lp["kn"], self.RMS_EPS).to(self.mat_dtype)
                v = self.lin_rot(x_rot, lp["wv"]).view(Ba, M, self.N_KV_HEADS, self.ATTN_HD)
                q = apply_partial_neox_rope_4d(q, cos_m, sin_m, self.ROTARY_DIM)
                k = apply_partial_neox_rope_4d(k, cos_m, sin_m, self.ROTARY_DIM)
                staged_k.append(k)
                staged_v.append(v)
                if kv_layers is not None:
                    q5 = q.view(Ba, M, self.N_KV_HEADS, self.ATTN_GQA_REP, self.ATTN_HD)
                    att = kv_layers[fi].attend_with_staged(q5, k, v, slots, self.ATTN_SCALE, step_meta=kv_step_meta)
                else:
                    for mi in range(M):
                        kv_k[fi][slot_t, :, pos_idx + mi, :] = k[:, mi]
                        kv_v[fi][slot_t, :, pos_idx + mi, :] = v[:, mi]
                    k_act = kv_k[fi][slot_t, :, :max_L, :]
                    v_act = kv_v[fi][slot_t, :, :max_L, :]
                    q_grp = q.view(Ba, M, self.N_KV_HEADS, self.ATTN_GQA_REP, self.ATTN_HD).permute(0, 2, 1, 3, 4)
                    sc = torch.einsum("bnqgd,bnkd->bnqgk", q_grp.float(), k_act.float()) * self.ATTN_SCALE
                    sc = sc + attn_bias_m.unsqueeze(3)
                    pr = F.softmax(sc, dim=-1)
                    att = torch.einsum("bnqgk,bnkd->bnqgd", pr, v_act.float()).to(self.mat_dtype)
                    att = att.permute(0, 2, 1, 3, 4).reshape(Ba, M, self.FULL_O_DIM)
                att = att * torch.sigmoid(gate.float()).to(self.mat_dtype)
                y_mix = self.lin_rot(fwht64_last(att, self.H64), lp["wo"])
                fi += 1
            else:
                qkv = self.lin_rot(x_rot, lp["wqkv"]).float()  # [Ba, M, DN_QKV_DIM]
                z = self.lin_rot(x_rot, lp["wz"]).float().view(Ba, M, self.DN_VAL_HEADS, self.DN_HD)
                a_raw = F.linear(x.float(), lp["wa"])
                b_raw = F.linear(x.float(), lp["wb"])
                hist = dn_conv[di][slot_t]  # [Ba, DN_QKV_DIM, 3]
                xp = torch.cat((hist, qkv.transpose(1, 2)), dim=2)  # [Ba, DN_QKV_DIM, 3 + M]
                cw = lp["conv_w"]  # [DN_QKV_DIM, 4]
                co = (
                    xp[:, :, 0:M] * cw[None, :, 0:1]
                    + xp[:, :, 1:M + 1] * cw[None, :, 1:2]
                    + xp[:, :, 2:M + 2] * cw[None, :, 2:3]
                    + xp[:, :, 3:M + 3] * cw[None, :, 3:4]
                ).transpose(1, 2)  # [Ba, M, DN_QKV_DIM]
                conv_xp_l.append(xp)
                c_act = F.silu(co)
                qr = c_act[..., :self.DN_Q_DIM].view(Ba, M, self.DN_KEY_HEADS, self.DN_HD)
                kr = c_act[..., self.DN_Q_DIM:self.DN_Q_DIM + self.DN_K_DIM].view(Ba, M, self.DN_KEY_HEADS, self.DN_HD)
                qr = qr * torch.rsqrt(qr.pow(2).sum(dim=-1, keepdim=True) + self.RMS_EPS) * self.DN_Q_SCALE
                kr = kr * torch.rsqrt(kr.pow(2).sum(dim=-1, keepdim=True) + self.RMS_EPS)
                vr = c_act[..., self.DN_Q_DIM + self.DN_K_DIM:].view(Ba, M, self.DN_VAL_HEADS, self.DN_HD)
                qr = qr.repeat_interleave(self.DN_GQA_REP, dim=2)
                kr = kr.repeat_interleave(self.DN_GQA_REP, dim=2)
                dec = torch.exp(lp["neg_exp_A"].view(1, 1, -1) * F.softplus(a_raw + lp["dt_bias"].view(1, 1, -1)))
                beta = torch.sigmoid(b_raw)
                if use_gdn_tri:
                    core, dv = _GDN_MOD.deltanet_verify_chain_fused(dn_S[di], slot_t, qr, kr, vr, dec, beta)
                else:
                    S_cur = dn_S[di][slot_t].clone()
                    cores_l, dvs_l = [], []
                    for mi in range(M):
                        S_cur = S_cur * dec[:, mi, :, None, None]
                        kv_m = torch.matmul(kr[:, mi].unsqueeze(-2), S_cur).squeeze(-2)
                        dv_m = (vr[:, mi] - kv_m) * beta[:, mi, :, None]
                        S_cur = S_cur + kr[:, mi].unsqueeze(-1) * dv_m.unsqueeze(-2)
                        cores_l.append(torch.matmul(qr[:, mi].unsqueeze(-2), S_cur).squeeze(-2))
                        dvs_l.append(dv_m)
                    del S_cur
                    core = torch.stack(cores_l, dim=1)
                    dv = torch.stack(dvs_l, dim=1)
                gdn_chain_l.append((kr, dv, dec))
                gf = rms_norm_fp32(core, lp["la_n"], self.RMS_EPS) * F.silu(z)
                if self.mat_dtype == torch.float16:
                    gf = gf.clamp(-65500.0, 65500.0)
                gated = gf.reshape(Ba, M, self.DN_O_DIM).to(self.mat_dtype)
                y_mix = self.lin_rot(fwht64_last(gated, self.H64), lp["wout"])
                di += 1

            hm = h + y_mix
            xf = rms_norm_fp32(hm, lp["po_ln"], self.RMS_EPS).to(self.mat_dtype)
            h = hm + self.mlp_forward(xf, lp)

        logits_m = self.lm_head_forward(h)  # [Ba, M, V] (full exact vocab!)
        return logits_m, h, staged_k, staged_v, gdn_chain_l, conv_xp_l

    @torch.no_grad()
    def mtp_draft_readonly_tail_batch(
        self,
        d1_ids: list[int],
        u_cur: torch.Tensor,         # [Ba, D] (mat_dtype)
        slots: list[int],
        pos_base_t: torch.Tensor,    # [Ba] int64 (current committed mtp_kv seq_len!)
        caches: dict[str, Any],
        k_extra: int,                # number of extra draft tokens d2..d_{k_extra+1}
        temperature: float,
        top_p: float,
        top_k: int,
        presence_penalty: float,
        seen_steps: list[set[int]],  # already includes d1! (mutated in-place as d2..dK are sampled)
        rng_list: list[np.random.Generator],
        row_idx_t: torch.Tensor | None = None,
        orig_ids_np: np.ndarray | None = None,
        rev_map_np: np.ndarray | None = None,
    ) -> tuple[list[list[int]], list[list[dict[int, float]]]]:
        """
        Zero-Clone Read-Only Auto-Regressive MTP Tail (`d2..d_K`):
          NEVER mutates `mtp_kv` or `mtp_k/mtp_v`! Accumulates only tiny `k_spec/v_spec` (~30 KB)
          and merges with committed `mtp_kv` via `attend_readonly_with_spec`!
        """
        Ba = len(slots)
        extra_ids: list[list[int]] = [[] for _ in range(Ba)]
        extra_qmaps: list[list[dict[int, float]]] = [[] for _ in range(Ba)]
        if k_extra <= 0 or Ba == 0:
            return extra_ids, extra_qmaps

        def _rr(t: torch.Tensor, w_ln: torch.Tensor, need_x: bool = False):
            fn = getattr(self, "_rms_and_rot64", None)
            if fn is not None:
                return fn(t, w_ln, need_x=need_x)
            x = rms_norm_fp32(t, w_ln, self.RMS_EPS).to(self.mat_dtype)
            xr = fwht64_last(x, self.H64)
            return (x, xr) if need_x else (None, xr)

        mp = self.mtp
        assert mp is not None
        mtp_kv = caches["mtp_kv"]
        slot_t = torch.tensor(slots, dtype=torch.long, device=self.device)
        prev_toks = torch.tensor(d1_ids, dtype=torch.long, device=self.device)  # [Ba]
        u_in = u_cur.reshape(Ba, 1, self.D_MODEL)  # [Ba, 1, D]
        k_spec = None
        v_spec = None

        for step_d in range(k_extra):
            emb = self.embed_lookup(prev_toks).unsqueeze(1)  # [Ba, 1, D]
            er = fwht64_last(rms_norm_fp32(emb, mp["pre_e"], self.RMS_EPS).to(self.mat_dtype), self.H64)
            hr = fwht64_last(rms_norm_fp32(u_in, mp["pre_h"], self.RMS_EPS).to(self.mat_dtype), self.H64)
            fc_in = torch.cat((er, hr), dim=-1) if self.mtp_emb_first else torch.cat((hr, er), dim=-1)
            u = self.lin_rot(fc_in, mp["fc"])

            xm = rms_norm_fp32(u, mp["in_ln"], self.RMS_EPS).to(self.mat_dtype)
            xmr = fwht64_last(xm, self.H64)
            pos_r = (pos_base_t + step_d + self.mtp_rope_offset).unsqueeze(1)  # [Ba, 1]
            cos1 = self.rope_cos[pos_r].unsqueeze(2)
            sin1 = self.rope_sin[pos_r].unsqueeze(2)

            qg = self.lin_rot(xmr, mp["wq"]).view(Ba, 1, self.N_ATTN_HEADS, 2 * self.ATTN_HD)
            q = rms_norm_fp32(qg[..., :self.ATTN_HD], mp["qn"], self.RMS_EPS).to(self.mat_dtype)
            gate = qg[..., self.ATTN_HD:].reshape(Ba, 1, self.FULL_O_DIM)
            k = rms_norm_fp32(self.lin_rot(xmr, mp["wk"]).view(Ba, 1, self.N_KV_HEADS, self.ATTN_HD), mp["kn"], self.RMS_EPS).to(self.mat_dtype)
            v = self.lin_rot(xmr, mp["wv"]).view(Ba, 1, self.N_KV_HEADS, self.ATTN_HD)
            q = apply_partial_neox_rope_4d(q, cos1, sin1, self.ROTARY_DIM)
            k = apply_partial_neox_rope_4d(k, cos1, sin1, self.ROTARY_DIM)

            k_spec = k if k_spec is None else torch.cat((k_spec, k), dim=1)
            v_spec = v if v_spec is None else torch.cat((v_spec, v), dim=1)

            if mtp_kv is not None:
                q5 = q.view(Ba, 1, self.N_KV_HEADS, self.ATTN_GQA_REP, self.ATTN_HD)
                att = mtp_kv.attend_readonly_with_spec(q5, k_spec, v_spec, slots, self.ATTN_SCALE)
            else:
                mk, mv = caches["mtp_k"], caches["mtp_v"]
                max_L = int(pos_base_t.max().item())
                S_d = k_spec.shape[1]
                k_past = mk[slot_t, :, :max_L, :]
                v_past = mv[slot_t, :, :max_L, :]
                k_all = torch.cat((k_past, k_spec.transpose(1, 2)), dim=2)
                v_all = torch.cat((v_past, v_spec.transpose(1, 2)), dim=2)
                ar_p = torch.arange(max_L, device=self.device).view(1, max_L)
                m_past = ar_p < pos_base_t[:, None]
                m_spec = torch.ones((Ba, S_d), dtype=torch.bool, device=self.device)
                m_all = torch.cat((m_past, m_spec), dim=1).view(Ba, 1, 1, 1, max_L + S_d)
                q_grp = q.view(Ba, 1, self.N_KV_HEADS, self.ATTN_GQA_REP, self.ATTN_HD).permute(0, 2, 1, 3, 4)
                sc = torch.einsum("bnqgd,bnkd->bnqgk", q_grp.float(), k_all.float()) * self.ATTN_SCALE
                sc = sc.masked_fill(~m_all, float("-inf"))
                pr = F.softmax(sc, dim=-1)
                att = torch.einsum("bnqgk,bnkd->bnqgd", pr, v_all.float()).to(self.mat_dtype)
                att = att.permute(0, 2, 1, 3, 4).reshape(Ba, 1, self.FULL_O_DIM)

            att = att * torch.sigmoid(gate.float()).to(self.mat_dtype)
            u = u + self.lin_rot(fwht64_last(att, self.H64), mp["wo"])
            xf = rms_norm_fp32(u, mp["po_ln"], self.RMS_EPS).to(self.mat_dtype)
            u_in = u + self.mlp_forward(xf, mp)  # [Ba, 1, D]

            lg_step = self.lm_head_forward(u_in[:, 0, :], norm_w=mp["norm"], row_idx_t=row_idx_t)
            dists = self._gpu_sparse_dists(lg_step, temperature, top_p, top_k, presence_penalty, seen_steps, orig_ids_np, rev_map_np)
            nxt_ids = []
            for bi in range(Ba):
                c_ids, c_prs, c_map = dists[bi]
                if len(c_ids) == 1:
                    tk = int(c_ids[0])
                else:
                    tk = int(c_ids[min(int(np.searchsorted(np.cumsum(c_prs), float(rng_list[bi].random()), side="right")), len(c_ids) - 1)])
                nxt_ids.append(tk)
                extra_ids[bi].append(tk)
                extra_qmaps[bi].append(c_map)
                seen_steps[bi].add(tk)
            prev_toks = torch.tensor(nxt_ids, dtype=torch.long, device=self.device)

        return extra_ids, extra_qmaps

    @torch.no_grad()
    def mtp_commit_and_draft_chain_batch(
        self,
        mtp_toks: torch.Tensor,      # [Ba, K_MAX] (padded with last valid emitted tok for m >= n_acc[bi])
        h_win: torch.Tensor,         # [Ba, K_MAX, D]
        slots: list[int],
        pos_idx: torch.Tensor,       # [Ba] int64 (position BEFORE this commit)
        n_acc: list[int],            # [Ba], each in {1..K_MAX}
        caches: dict[str, Any],
        k_draft: int,                # desired draft chain length K (1..4)
        temperature: float,
        top_p: float,
        top_k: int,
        presence_penalty: float,
        seen_list: list[set[int]],
        rng_list: list[np.random.Generator],
        use_draft_vocab: bool = True,
    ) -> tuple[list[list[int]], list[list[dict[int, float]]]]:
        """
        SINGLE write per step into `mtp_kv` for `n_acc` accepted tokens, followed by
        Zero-Clone Read-Only drafting of `d1..d_K` via indexed `draft_lm_head` (`KL = 0.0000`)!
        """
        def _rr(t: torch.Tensor, w_ln: torch.Tensor, need_x: bool = False):
            fn = getattr(self, "_rms_and_rot64", None)
            if fn is not None:
                return fn(t, w_ln, need_x=need_x)
            x = rms_norm_fp32(t, w_ln, self.RMS_EPS).to(self.mat_dtype)
            xr = fwht64_last(x, self.H64)
            return (x, xr) if need_x else (None, xr)

        mp = self.mtp
        assert mp is not None
        Ba, K_MAX = mtp_toks.shape
        slot_t = torch.tensor(slots, dtype=torch.long, device=self.device)
        mtp_kv = caches["mtp_kv"]

        dv = self._get_draft_vocab() if use_draft_vocab else None
        row_idx_t = dv["orig_ids_t"] if dv is not None else None
        orig_ids_np = dv["orig_ids_np"] if dv is not None else None
        rev_map_np = dv["rev_map_np"] if dv is not None else None

        emb = self.embed_lookup(mtp_toks)  # [Ba, K_MAX, D]
        er = fwht64_last(rms_norm_fp32(emb, mp["pre_e"], self.RMS_EPS).to(self.mat_dtype), self.H64)
        hr = fwht64_last(rms_norm_fp32(h_win, mp["pre_h"], self.RMS_EPS).to(self.mat_dtype), self.H64)
        fc_in = torch.cat((er, hr), dim=-1) if self.mtp_emb_first else torch.cat((hr, er), dim=-1)
        u = self.lin_rot(fc_in, mp["fc"])

        xm = rms_norm_fp32(u, mp["in_ln"], self.RMS_EPS).to(self.mat_dtype)
        xmr = fwht64_last(xm, self.H64)
        offs_k = torch.arange(K_MAX, dtype=torch.long, device=self.device)
        pos_k = pos_idx[:, None] + offs_k[None, :]  # [Ba, K_MAX]
        pos_kr = pos_k + self.mtp_rope_offset
        cos_k = self.rope_cos[pos_kr].unsqueeze(2)
        sin_k = self.rope_sin[pos_kr].unsqueeze(2)

        qg = self.lin_rot(xmr, mp["wq"]).view(Ba, K_MAX, self.N_ATTN_HEADS, 2 * self.ATTN_HD)
        q = rms_norm_fp32(qg[..., :self.ATTN_HD], mp["qn"], self.RMS_EPS).to(self.mat_dtype)
        gate = qg[..., self.ATTN_HD:].reshape(Ba, K_MAX, self.FULL_O_DIM)
        k = rms_norm_fp32(self.lin_rot(xmr, mp["wk"]).view(Ba, K_MAX, self.N_KV_HEADS, self.ATTN_HD), mp["kn"], self.RMS_EPS).to(self.mat_dtype)
        v = self.lin_rot(xmr, mp["wv"]).view(Ba, K_MAX, self.N_KV_HEADS, self.ATTN_HD)
        q = apply_partial_neox_rope_4d(q, cos_k, sin_k, self.ROTARY_DIM)
        k = apply_partial_neox_rope_4d(k, cos_k, sin_k, self.ROTARY_DIM)

        if mtp_kv is not None:
            q5 = q.view(Ba, K_MAX, self.N_KV_HEADS, self.ATTN_GQA_REP, self.ATTN_HD)
            att = mtp_kv.attend_with_staged(q5, k, v, slots, self.ATTN_SCALE)
            mtp_kv.commit_tokens_batch(slots, k, v, n_acc)
        else:
            mk, mv = caches["mtp_k"], caches["mtp_v"]
            n_acc_t_d = torch.tensor(n_acc, dtype=torch.long, device=self.device)
            for mi in range(K_MAX):
                m_mask = mi < n_acc_t_d
                if m_mask.any():
                    mk[slot_t[m_mask], :, pos_idx[m_mask] + mi, :] = k[m_mask, mi]
                    mv[slot_t[m_mask], :, pos_idx[m_mask] + mi, :] = v[m_mask, mi]
            max_L = int((pos_idx + n_acc_t_d).max().item())
            k_act = mk[slot_t, :, :max_L, :]
            v_act = mv[slot_t, :, :max_L, :]
            ar = torch.arange(max_L, device=self.device).view(1, 1, 1, max_L)
            bias_k = torch.where(ar <= pos_k.view(Ba, 1, K_MAX, 1), 0.0, float("-inf"))
            q_grp = q.view(Ba, K_MAX, self.N_KV_HEADS, self.ATTN_GQA_REP, self.ATTN_HD).permute(0, 2, 1, 3, 4)
            sc = torch.einsum("bnqgd,bnkd->bnqgk", q_grp.float(), k_act.float()) * self.ATTN_SCALE + bias_k.unsqueeze(3)
            pr = F.softmax(sc, dim=-1)
            att = torch.einsum("bnqgk,bnkd->bnqgd", pr, v_act.float()).to(self.mat_dtype)
            att = att.permute(0, 2, 1, 3, 4).reshape(Ba, K_MAX, self.FULL_O_DIM)

        att = att * torch.sigmoid(gate.float()).to(self.mat_dtype)
        u = u + self.lin_rot(fwht64_last(att, self.H64), mp["wo"])
        pick = torch.tensor([na - 1 for na in n_acc], dtype=torch.long, device=self.device)
        u_sel = u[torch.arange(Ba, device=self.device), pick, :]  # [Ba, D]
        xf = rms_norm_fp32(u_sel, mp["po_ln"], self.RMS_EPS).to(self.mat_dtype)
        u_sel = u_sel + self.mlp_forward(xf, mp)  # [Ba, D]

        lg_d1 = self.lm_head_forward(u_sel, norm_w=mp["norm"], row_idx_t=row_idx_t)
        seen_steps = [set(s) for s in seen_list]
        d1_dists = self._gpu_sparse_dists(lg_d1, temperature, top_p, top_k, presence_penalty, seen_steps, orig_ids_np, rev_map_np)
        d1_ids: list[int] = []
        d1_qmaps: list[dict[int, float]] = []
        for bi in range(Ba):
            c_ids, c_prs, c_map = d1_dists[bi]
            if len(c_ids) == 1:
                tk = int(c_ids[0])
            else:
                tk = int(c_ids[min(int(np.searchsorted(np.cumsum(c_prs), float(rng_list[bi].random()), side="right")), len(c_ids) - 1)])
            d1_ids.append(tk)
            d1_qmaps.append(c_map)
            seen_steps[bi].add(tk)

        n_acc_t = torch.tensor(n_acc, dtype=torch.long, device=self.device)
        ex_ids, ex_qmaps = self.mtp_draft_readonly_tail_batch(
            d1_ids, u_sel, slots, pos_idx + n_acc_t, caches, k_draft - 1,
            temperature, top_p, top_k, presence_penalty, seen_steps, rng_list,
            row_idx_t=row_idx_t, orig_ids_np=orig_ids_np, rev_map_np=rev_map_np,
        )
        chains = [[d1_ids[bi]] + ex_ids[bi] for bi in range(Ba)]
        qmaps = [[d1_qmaps[bi]] + ex_qmaps[bi] for bi in range(Ba)]
        return chains, qmaps

    @torch.no_grad()
    def run_continuous_batch(
        self,
        tasks: list[dict[str, Any]],
        out_jsonl: Path,
        batch_size: int = 8,
        max_new_tokens: int = 8192,
        max_total_len: int = 12288,
        temperature: float = 0.60,
        presence_penalty: float = 0.75,
        top_p: float = 0.95,
        top_k: int = 20,
        seed: int = 42,
        reasoning_effort: str = "xhigh",
        enable_thinking: bool = True,
        pulse_sec: float = 40.0,
        kv_mode: str = "dense",
        use_mtp: bool = False,
        mtp_k: int = 3,
        use_draft_vocab: bool = True,
        anchor_top_b_prefill: int = 0,
        anchor_top_b_decode: int = 0,
        anchor_min_far: int = 2048,
    ) -> list[dict[str, Any]]:
        """
        Continuous-Refill batched evaluation supporting:
          - Spherical TieredKV (`k4v4_s63` / `k8v4_s63`)
          - Batched Zero-Rollback Multi-Step MTP Chain (`mtp_k = 1..4`, default `K=3` -> `M=4`)
          - Zero-Clone Read-Only `mtp_kv` + Zero-Copy Indexed `draft_lm_head` + Rank-1 Triton GDN
          - Exact `SpecInfer` (`KL = 0.0000`) with GPU `top_k` (<10 KB PCIe per step!).
        """
        out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        ckpt_jsonl = out_jsonl.parent / f"{out_jsonl.stem}.inflight_ckpt.jsonl"
        done_ids: set[str] = set()
        results: list[dict[str, Any]] = []
        if out_jsonl.exists():
            for ln in out_jsonl.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    rec = json.loads(ln)
                    done_ids.add(str(rec["task_id"]))
                    results.append(rec)

        # Load any saved partial checkpoints (INFLIGHT_CHECKPOINT + CONTINUE_FROM_PREFIX)
        ckpt_map: dict[str, list[int]] = {}
        if ckpt_jsonl.exists():
            for ln in ckpt_jsonl.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    try:
                        cr = json.loads(ln)
                        tid_c = str(cr["task_id"])
                        gids_c = cr.get("gen_ids")
                        if not gids_c and cr.get("output_text"):
                            gids_c = self.tok.encode(str(cr["output_text"]), add_special_tokens=False).ids
                        if gids_c and len(gids_c) > len(ckpt_map.get(tid_c, [])):
                            ckpt_map[tid_c] = [int(x) for x in gids_c]
                    except Exception:
                        pass

        pending = [t for t in tasks if str(t["task_id"]) not in done_ids]
        if not pending:
            print(f"[BATCH] All {len(tasks)} tasks already completed in {out_jsonl.name}!", flush=True)
            return results

        # Group-order pending tasks by prefix_group_id when shared prefixes exist (e.g. AA-LCR 3.30x prefill reduction!)
        grp_counts: dict[str, int] = {}
        for t in pending:
            gid_t = t.get("prefix_group_id")
            if gid_t:
                gs = str(gid_t)
                grp_counts[gs] = grp_counts.get(gs, 0) + 1
        has_shared_prefix = any(c >= 2 for c in grp_counts.values())
        if has_shared_prefix:
            grp_order: list[str] = []
            grp_buckets: dict[str, list[dict[str, Any]]] = {}
            no_grp: list[dict[str, Any]] = []
            for t in pending:
                gid_t = t.get("prefix_group_id")
                if gid_t:
                    gs = str(gid_t)
                    if gs not in grp_buckets:
                        grp_order.append(gs)
                        grp_buckets[gs] = []
                    grp_buckets[gs].append(t)
                else:
                    no_grp.append(t)
            pending = [t for gs in grp_order for t in grp_buckets[gs]] + no_grp

        mtp_on = bool(use_mtp and self.mtp is not None)
        k_draft = max(1, min(4, int(mtp_k))) if mtp_on else 0
        m_verify = k_draft + 1 if mtp_on else 1
        dv = self._get_draft_vocab() if (mtp_on and use_draft_vocab) else None
        dv_idx_t = dv["orig_ids_t"] if dv is not None else None
        dv_orig_np = dv["orig_ids_np"] if dv is not None else None
        dv_rev_np = dv["rev_map_np"] if dv is not None else None

        self._ensure_rope_cache(max_total_len + 256)
        B_alloc = min(batch_size, len(pending))
        use_prefix_cache = bool(has_shared_prefix and B_alloc >= 2)
        if use_prefix_cache:
            B = B_alloc - 1
            pref_slot = B  # Dedicated prefix cache slot inside B_alloc budget (0 extra VRAM!)
            print(f"[PREFIX-CACHE] Enabled for {sum(1 for c in grp_counts.values() if c >= 2)} shared groups (B_work={B} + 1 cache slot = {B_alloc})", flush=True)
        else:
            B = B_alloc
            pref_slot = -1
        caches = self.allocate_tiered_caches(
            B_alloc, max_total_len, kv_mode=kv_mode, use_mtp=mtp_on,
            anchor_top_b_prefill=anchor_top_b_prefill,
            anchor_top_b_decode=anchor_top_b_decode,
            anchor_min_far=anchor_min_far,
        )
        kv_k, kv_v, kv_layers = caches["kv_k"], caches["kv_v"], caches["kv_layers"]
        dn_S, dn_conv = caches["dn_S"], caches["dn_conv"]

        active: list[dict[str, Any] | None] = [None] * B
        pref_state: dict[str, Any] = {"gid": None, "pref_ids": None, "h_last": None}
        q_idx = 0
        t0 = time.time()
        last_pulse = t0
        last_ckpt = t0
        tot_gen = 0
        last_gen = 0
        tot_drafted = 0
        tot_accepted = 0
        tot_slot_vsteps = 0
        greedy = (temperature <= 1e-7)
        use_gdn_tri = (self.device.type == "cuda" and _GDN_MOD is not None and _GDN_MOD.HAS_TRITON and self.DN_HD == 128)

        def _sample_from_sparse(ids_arr: np.ndarray, probs_arr: np.ndarray, rng: np.random.Generator) -> int:
            if len(ids_arr) == 1:
                return int(ids_arr[0])
            return int(ids_arr[min(int(np.searchsorted(np.cumsum(probs_arr), float(rng.random()), side="right")), len(ids_arr) - 1)])

        def _save_inflight_ckpt(live_list: list[dict[str, Any]]) -> None:
            try:
                tmp_p = ckpt_jsonl.with_suffix(".tmp")
                lines_c = []
                for a in live_list:
                    txt_c = self.tok.decode(a["gen_ids"], skip_special_tokens=False)
                    lines_c.append(json.dumps({
                        "task_id": a["task"]["task_id"],
                        "gen_tokens": len(a["gen_ids"]),
                        "closed_think": a["closed_think"],
                        "ts": round(time.time(), 1),
                        "gen_ids": a["gen_ids"],
                        "output_text": txt_c,
                    }, ensure_ascii=False))
                tmp_p.write_text("\n".join(lines_c) + ("\n" if lines_c else ""), encoding="utf-8")
                tmp_p.replace(ckpt_jsonl)
            except Exception:
                pass

        def _encode_task_prompt(t_obj: dict[str, Any]) -> list[int]:
            rp = t_obj.get("formatted_prompt") or t_obj.get("prompt_formatted_exact") or format_qwen38_prompt(
                t_obj.get("prompt") or t_obj.get("prompt_raw", ""),
                system_prompt=t_obj.get("system_prompt", ""),
                enable_thinking=enable_thinking,
                reasoning_effort=reasoning_effort,
            )
            return self.tok.encode(rp, add_special_tokens=False).ids

        def fill_slot(s: int) -> bool:
            nonlocal q_idx, pref_state
            if q_idx >= len(pending):
                active[s] = None
                return False
            task = pending[q_idx]
            q_idx += 1
            tid_s = str(task["task_id"])
            pids_prompt = _encode_task_prompt(task)
            # Continue from saved prefix (either inflight checkpoint or explicit task prefix)
            prefix_ids: list[int] = []
            if tid_s in ckpt_map:
                prefix_ids = list(ckpt_map[tid_s])
            elif task.get("continue_prefix_ids"):
                prefix_ids = [int(x) for x in task["continue_prefix_ids"]]
            elif task.get("continue_prefix_text"):
                prefix_ids = self.tok.encode(str(task["continue_prefix_text"]), add_special_tokens=False).ids
            # Ensure prefix fits inside max_total_len with room for generation
            max_pref = max(0, max_total_len - len(pids_prompt) - 128)
            if len(prefix_ids) > max_pref:
                prefix_ids = prefix_ids[:max_pref]
            pids = pids_prompt + prefix_ids
            if len(pids) + 64 >= max_total_len:
                keep_p = max(1, max_total_len - 256) if max_total_len > 256 else max(1, max_total_len - 64)
                pids = pids[-keep_p:]
            ts = time.time()

            # Shared-prefix caching for multi-question document sets (e.g. AA-LCR 3.30x prefill speedup)
            used_pc = False
            pc_P = 0
            suf_ids: list[int] = []
            gid_s = str(task["prefix_group_id"]) if (use_prefix_cache and task.get("prefix_group_id")) else ""
            if gid_s:
                if pref_state["gid"] != gid_s:
                    # Collect remaining peers of this group right ahead in grouped `pending`
                    peers: list[dict[str, Any]] = []
                    for j_p in range(q_idx, len(pending)):
                        if str(pending[j_p].get("prefix_group_id", "")) == gid_s:
                            peers.append(pending[j_p])
                        else:
                            break
                    if peers:
                        peer_encs = [_encode_task_prompt(pt) for pt in peers]
                        min_l = min(len(pids), *(len(pe) for pe in peer_encs))
                        lcp = 0
                        while lcp < min_l - 1:
                            v0 = pids[lcp]
                            if all(pe[lcp] == v0 for pe in peer_encs):
                                lcp += 1
                            else:
                                break
                        if lcp >= 1024:
                            t_pc0 = time.time()
                            p_ids = pids[:lcp]
                            if mtp_on:
                                _, h_pref = self.prefill_single(p_ids, pref_slot, kv_k, kv_v, dn_S, dn_conv, kv_layers=kv_layers, return_all_h=True)
                                self.mtp_prefill_single(p_ids[1:], h_pref[:, :-1, :], pref_slot, caches, priming_only=True)
                                h_pref_last = h_pref[:, -1:, :].clone()
                                del h_pref
                            else:
                                self.prefill_single(p_ids, pref_slot, kv_k, kv_v, dn_S, dn_conv, kv_layers=kv_layers, return_all_h=False)
                                h_pref_last = None
                            pref_state = {"gid": gid_s, "pref_ids": p_ids, "h_last": h_pref_last}
                            print(f"  [PREFIX-CACHE PRIME] group={gid_s[:44]} members={1+len(peers)} shared={lcp} toks in {time.time()-t_pc0:.1f}s", flush=True)
                if pref_state["gid"] == gid_s and pref_state["pref_ids"] is not None:
                    p_cached = pref_state["pref_ids"]
                    P_c = len(p_cached)
                    if len(pids) > P_c and pids[:P_c] == p_cached:
                        self.clone_slot_caches(caches, pref_slot, s, pos_len=P_c, mtp_len=(P_c - 1 if mtp_on else 0))
                        suf_ids = pids[P_c:]
                        if mtp_on:
                            lg0, h_all = self.prefill_single(suf_ids, s, kv_k, kv_v, dn_S, dn_conv, kv_layers=kv_layers, return_all_h=True, start_pos=P_c)
                        else:
                            lg0 = self.prefill_single(suf_ids, s, kv_k, kv_v, dn_S, dn_conv, kv_layers=kv_layers, return_all_h=False, start_pos=P_c)
                            h_all = None
                        used_pc = True
                        pc_P = P_c

            if not used_pc:
                if mtp_on:
                    lg0, h_all = self.prefill_single(pids, s, kv_k, kv_v, dn_S, dn_conv, kv_layers=kv_layers, return_all_h=True)
                else:
                    lg0 = self.prefill_single(pids, s, kv_k, kv_v, dn_S, dn_conv, kv_layers=kv_layers, return_all_h=False)
                    h_all = None
            rng = np.random.default_rng(seed + (zlib.crc32(tid_s.encode("utf-8")) % 1000003) + len(prefix_ids))
            seen: set[int] = set(prefix_ids)
            t1_ids, t1_prs, _ = self._gpu_sparse_dists(lg0.unsqueeze(0), temperature, top_p, top_k, presence_penalty, [seen])[0]
            t1 = _sample_from_sparse(t1_ids, t1_prs, rng)
            seen.add(t1)
            gen_init = list(prefix_ids) + [t1]
            closed_init = (TID_CLOSE in gen_init)
            think_init = (gen_init.index(TID_CLOSE) + 1) if closed_init else len(gen_init)
            draft_chain: list[int] = [0] * k_draft
            q_maps: list[dict[int, float]] = [{} for _ in range(k_draft)]
            cap_s = int(max_new_tokens)
            if mtp_on and (t1 not in EOS_IDS) and len(gen_init) < cap_s:
                assert h_all is not None
                if used_pc:
                    h_mtp_in = torch.cat((pref_state["h_last"], h_all), dim=1)
                    lg_m0, u_m0 = self.mtp_prefill_single(suf_ids + [t1], h_mtp_in, s, caches, return_u=True, row_idx_t=dv_idx_t, start_pos=pc_P - 1)
                else:
                    lg_m0, u_m0 = self.mtp_prefill_single(pids[1:] + [t1], h_all, s, caches, return_u=True, row_idx_t=dv_idx_t)
                q1_ids, q1_prs, q1_map = self._gpu_sparse_dists(
                    lg_m0.unsqueeze(0), temperature, top_p, top_k, presence_penalty, [seen], dv_orig_np, dv_rev_np
                )[0]
                d1 = _sample_from_sparse(q1_ids, q1_prs, rng)
                if k_draft == 1:
                    draft_chain = [d1]
                    q_maps = [q1_map]
                else:
                    seen_st = set(seen)
                    seen_st.add(d1)
                    pos_b_t = torch.tensor([len(pids)], dtype=torch.long, device=self.device)
                    ex_ids, ex_qmaps = self.mtp_draft_readonly_tail_batch(
                        [d1], u_m0.unsqueeze(0), [s], pos_b_t, caches, k_draft - 1,
                        temperature, top_p, top_k, presence_penalty, [seen_st], [rng],
                        row_idx_t=dv_idx_t, orig_ids_np=dv_orig_np, rev_map_np=dv_rev_np,
                    )
                    draft_chain = [d1] + ex_ids[0]
                    q_maps = [q1_map] + ex_qmaps[0]
            ttft = time.time() - ts
            if used_pc:
                print(f"  [PREFIX-CACHE HIT] {tid_s}: cloned {pc_P} + suf {len(suf_ids)} toks in {ttft:.2f}s", flush=True)
            if prefix_ids:
                print(f"  [RESUME-PREFIX] {tid_s}: prefilled prompt({len(pids_prompt)}) + prefix({len(prefix_ids)}) in {ttft:.1f}s -> continuing to {cap_s}", flush=True)
            active[s] = {
                "task": task, "slot": s, "p_len": len(pids_prompt), "pos": len(pids),
                "cur_tok": t1, "draft_chain": draft_chain, "q_maps": q_maps,
                "gen_ids": gen_init, "seen": seen, "rng": rng,
                "t_start": ts, "ttft": ttft, "closed_think": closed_init,
                "think_toks": think_init, "resumed_from": len(prefix_ids),
                "cap": cap_s,
            }
            return True

        def _is_done(st: dict[str, Any]) -> bool:
            margin = m_verify if mtp_on else 1
            return (st["cur_tok"] in EOS_IDS) or (len(st["gen_ids"]) >= st["cap"]) or (st["pos"] + margin >= max_total_len)

        def _flush_finished(fout) -> None:
            for s in range(B):
                while active[s] is not None and _is_done(active[s]):
                    st = active[s]
                    txt = self.tok.decode(st["gen_ids"], skip_special_tokens=False)
                    rec = {
                        "task_id": st["task"]["task_id"],
                        "domain": st["task"].get("domain") or st["task"].get("benchmark") or st["task"].get("sphere") or "general",
                        "temperature": temperature, "presence_penalty": presence_penalty,
                        "top_p": top_p, "top_k": top_k, "seed": seed,
                        "reasoning_effort": reasoning_effort,
                        "kv_mode": kv_mode, "use_mtp": mtp_on, "mtp_k": k_draft,
                        "prompt_tokens": st["p_len"], "gen_tokens": len(st["gen_ids"]),
                        "resumed_from_toks": int(st.get("resumed_from", 0)),
                        "closed_think": st["closed_think"], "think_tokens": st["think_toks"],
                        "hit_eos": (st["cur_tok"] in EOS_IDS),
                        "ttft_s": round(st["ttft"], 2), "elapsed_s": round(time.time() - st["t_start"], 2),
                        "output_text": txt,
                    }
                    if "answer" in st["task"]:
                        rec["answer"] = st["task"]["answer"]
                    elif "gold_answer" in st["task"]:
                        rec["answer"] = st["task"]["gold_answer"]
                    if "grader" in st["task"]:
                        rec["grader"] = st["task"]["grader"]
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
                    results.append(rec)
                    fill_slot(s)

        for s in range(B):
            fill_slot(s)

        with out_jsonl.open("a", encoding="utf-8") as fout:
            while any(a is not None for a in active):
                _flush_finished(fout)
                live = [a for a in active if a is not None]
                if not live:
                    break

                if not mtp_on:
                    tok_t = torch.tensor([a["cur_tok"] for a in live], dtype=torch.long, device=self.device)
                    slots_py = [a["slot"] for a in live]
                    slot_t = torch.tensor(slots_py, dtype=torch.long, device=self.device)
                    pos_t = torch.tensor([a["pos"] for a in live], dtype=torch.long, device=self.device)
                    max_L = max(a["pos"] for a in live) + 1
                    logits = self.decode_step_batch(tok_t, slot_t, pos_t, max_L, kv_k, kv_v, dn_S, dn_conv, kv_layers=kv_layers, slots_py=slots_py)
                    dists = self._gpu_sparse_dists(logits, temperature, top_p, top_k, presence_penalty, [a["seen"] for a in live])
                    for i, st in enumerate(live):
                        c_ids, c_prs, _ = dists[i]
                        nxt = _sample_from_sparse(c_ids, c_prs, st["rng"])
                        st["pos"] += 1
                        st["cur_tok"] = nxt
                        st["gen_ids"].append(nxt)
                        st["seen"].add(nxt)
                        if nxt == TID_CLOSE and not st["closed_think"]:
                            st["closed_think"] = True
                            st["think_toks"] = len(st["gen_ids"])
                        elif not st["closed_think"]:
                            st["think_toks"] = len(st["gen_ids"])
                    tot_gen += len(live)
                    tot_slot_vsteps += len(live)
                else:
                    Ba_l = len(live)
                    slots_py = [a["slot"] for a in live]
                    slot_t = torch.tensor(slots_py, dtype=torch.long, device=self.device)
                    pos_t = torch.tensor([a["pos"] for a in live], dtype=torch.long, device=self.device)
                    tok_chain = torch.tensor([[a["cur_tok"]] + a["draft_chain"] for a in live], dtype=torch.long, device=self.device)

                    logits_m, h_out, staged_k, staged_v, gdn_chain_l, conv_xp_l = self.decode_step_verify_chain_batch(
                        tok_chain, slots_py, pos_t, caches
                    )

                    # Exact GPU top_k across all [Ba_l * M] positions (with per-position sequential seen if pp != 0!)
                    seen_flat: list[set[int]] = []
                    for st in live:
                        s_acc = set(st["seen"]) if presence_penalty != 0.0 else st["seen"]
                        seen_flat.append(s_acc)
                        for j_p in range(k_draft):
                            if presence_penalty != 0.0:
                                s_acc = set(s_acc)
                                s_acc.add(st["draft_chain"][j_p])
                            seen_flat.append(s_acc)
                    dists_flat = self._gpu_sparse_dists(
                        logits_m.reshape(Ba_l * m_verify, -1), temperature, top_p, top_k, presence_penalty, seen_flat
                    )

                    n_acc_list: list[int] = []
                    emitted_rows: list[list[int]] = []
                    step_emitted = 0

                    for i, st in enumerate(live):
                        base_d = i * m_verify
                        emitted: list[int] = []
                        hit_end = False
                        all_acc = True
                        for j in range(k_draft):
                            tot_drafted += 1
                            d_tok = st["draft_chain"][j]
                            q_map_j = st["q_maps"][j]
                            p_ids, p_probs, p_map = dists_flat[base_d + j]
                            if greedy:
                                t_best = int(p_ids[0])
                                accepted = (t_best == d_tok)
                            else:
                                p_d = p_map.get(d_tok, 0.0)
                                q_d = q_map_j.get(d_tok, 0.0)
                                accepted = (q_d > 0.0 and float(st["rng"].random()) < min(1.0, p_d / q_d))

                            if accepted:
                                tot_accepted += 1
                                emitted.append(d_tok)
                                st["gen_ids"].append(d_tok)
                                st["seen"].add(d_tok)
                                if d_tok == TID_CLOSE and not st["closed_think"]:
                                    st["closed_think"] = True
                                    st["think_toks"] = len(st["gen_ids"])
                                elif not st["closed_think"]:
                                    st["think_toks"] = len(st["gen_ids"])
                                if (d_tok in EOS_IDS) or (len(st["gen_ids"]) >= st["cap"]):
                                    hit_end = True
                                    all_acc = False
                                    break
                            else:
                                all_acc = False
                                if greedy:
                                    t_ver = t_best
                                else:
                                    res = np.array([max(0.0, float(pr) - q_map_j.get(int(ix), 0.0)) for ix, pr in zip(p_ids, p_probs)], dtype=np.float64)
                                    rs = float(res.sum())
                                    res = (res / rs) if rs > 1e-12 else p_probs
                                    t_ver = _sample_from_sparse(p_ids, res, st["rng"])
                                emitted.append(t_ver)
                                st["gen_ids"].append(t_ver)
                                st["seen"].add(t_ver)
                                if t_ver == TID_CLOSE and not st["closed_think"]:
                                    st["closed_think"] = True
                                    st["think_toks"] = len(st["gen_ids"])
                                elif not st["closed_think"]:
                                    st["think_toks"] = len(st["gen_ids"])
                                if (t_ver in EOS_IDS) or (len(st["gen_ids"]) >= st["cap"]):
                                    hit_end = True
                                break

                        if all_acc and not hit_end:
                            # All K drafts accepted -> emit free bonus token from target position K!
                            p_ids_b, p_probs_b, _ = dists_flat[base_d + k_draft]
                            t_bonus = _sample_from_sparse(p_ids_b, p_probs_b, st["rng"])
                            emitted.append(t_bonus)
                            st["gen_ids"].append(t_bonus)
                            st["seen"].add(t_bonus)
                            if t_bonus == TID_CLOSE and not st["closed_think"]:
                                st["closed_think"] = True
                                st["think_toks"] = len(st["gen_ids"])
                            elif not st["closed_think"]:
                                st["think_toks"] = len(st["gen_ids"])

                        k_com = len(emitted)
                        n_acc_list.append(k_com)
                        emitted_rows.append(emitted)
                        step_emitted += k_com
                        st["cur_tok"] = emitted[-1]
                        st["pos"] += k_com

                    # Single-pass Zero-Rollback Rank-1 Commit for GDN + Conv1D + Spherical TieredKV!
                    n_acc_t = torch.tensor(n_acc_list, dtype=torch.int32, device=self.device)
                    ar3_t = torch.arange(3, dtype=torch.long, device=self.device)
                    conv_gather_idx = (n_acc_t.long()[:, None, None] + ar3_t[None, None, :]).expand(Ba_l, self.DN_QKV_DIM, 3)
                    for di_i in range(len(dn_S)):
                        kr_i, dv_i, dec_i = gdn_chain_l[di_i]
                        if use_gdn_tri:
                            _GDN_MOD.deltanet_rank1_chain_commit_fused(dn_S[di_i], slot_t, n_acc_t, kr_i, dv_i, dec_i)
                        else:
                            for bi_c in range(Ba_l):
                                sl_c = slots_py[bi_c]
                                s_c = dn_S[di_i][sl_c]
                                for mi_c in range(n_acc_list[bi_c]):
                                    s_c = s_c * dec_i[bi_c, mi_c, :, None, None] + kr_i[bi_c, mi_c].unsqueeze(-1) * dv_i[bi_c, mi_c].unsqueeze(-2)
                                dn_S[di_i][sl_c] = s_c
                        dn_conv[di_i].index_copy_(0, slot_t, torch.gather(conv_xp_l[di_i], 2, conv_gather_idx))

                    if kv_layers is not None:
                        _TKV_MOD.commit_kv_layers_batch(kv_layers, slots_py, staged_k, staged_v, n_acc_list)

                    # Batched Zero-Clone MTP commit + K-step draft ONLY for slots that are still alive!
                    keep_idx = [i for i, st in enumerate(live) if not _is_done(st)]
                    if keep_idx:
                        k_slots = [slots_py[i] for i in keep_idx]
                        k_nacc = [n_acc_list[i] for i in keep_idx]
                        k_max_com = max(k_nacc)
                        k_idx_t = torch.tensor(keep_idx, dtype=torch.long, device=self.device)
                        pad_rows = [emitted_rows[i] + [emitted_rows[i][-1]] * (k_max_com - len(emitted_rows[i])) for i in keep_idx]
                        k_mtoks = torch.tensor(pad_rows, dtype=torch.long, device=self.device)
                        new_chains, new_qmaps = self.mtp_commit_and_draft_chain_batch(
                            k_mtoks, h_out[k_idx_t, :k_max_com, :], k_slots, pos_t[k_idx_t], k_nacc, caches,
                            k_draft=k_draft, temperature=temperature, top_p=top_p, top_k=top_k,
                            presence_penalty=presence_penalty,
                            seen_list=[live[i]["seen"] for i in keep_idx],
                            rng_list=[live[i]["rng"] for i in keep_idx],
                            use_draft_vocab=use_draft_vocab,
                        )
                        for j_k, i in enumerate(keep_idx):
                            live[i]["draft_chain"] = new_chains[j_k]
                            live[i]["q_maps"] = new_qmaps[j_k]

                    tot_gen += step_emitted
                    tot_slot_vsteps += Ba_l

                now = time.time()
                if now - last_pulse >= pulse_sec:
                    inst_tps = (tot_gen - last_gen) / max(now - last_pulse, 1e-6)
                    avg_tps = tot_gen / max(now - t0, 1e-6)
                    max_g = max(len(a["gen_ids"]) for a in live)
                    if mtp_on:
                        tps_step = tot_gen / max(tot_slot_vsteps, 1)
                        mtp_str = f" | mtp=K{k_draft}({tps_step:.2f}t/st,acc={100*tot_accepted/max(tot_drafted,1):4.1f}%)"
                    else:
                        mtp_str = ""
                    print(
                        f"  [PULSE {(now-t0)/60:5.1f}m] done={len(results)}/{len(tasks)} | B_act={len(live)} | "
                        f"kv={kv_mode}{mtp_str} | max_g={max_g} | inst={inst_tps:5.1f} tok/s | avg={avg_tps:5.1f} tok/s",
                        flush=True,
                    )
                    try:
                        snap = [
                            {
                                "task_id": a["task"]["task_id"],
                                "gen": len(a["gen_ids"]),
                                "closed": a["closed_think"],
                                "tail": self.tok.decode(a["gen_ids"][-24:], skip_special_tokens=False).replace("\n", "\\n")[-90:],
                            }
                            for a in live
                        ]
                        (out_jsonl.parent / f"{out_jsonl.stem}.inflight.json").write_text(
                            json.dumps({"ts": round(now, 1), "done": len(results), "total": len(tasks), "slots": snap}, ensure_ascii=False),
                            encoding="utf-8",
                        )
                    except Exception:
                        pass
                    if now - last_ckpt >= 240.0:
                        _save_inflight_ckpt(live)
                        last_ckpt = now
                    last_pulse = now
                    last_gen = tot_gen

        if ckpt_jsonl.exists() and len(results) >= len(tasks):
            try:
                ckpt_jsonl.unlink()
            except Exception:
                pass
        del caches, kv_k, kv_v, kv_layers, dn_S, dn_conv
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return results
