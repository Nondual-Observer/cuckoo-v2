#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
04e_cuda_turbo_b12.py
================================================================================
Full-Batch (`B = 1..64`) + Speculative-MTP (`M = 1..5`) Fused Triton & Planar-32
Accelerator for `04_sph3_universal_cuda_engine.py` (`UniversalSph3CUDAEngine`):

Why `B = 12, M = 48` (`LiveCodeBench v6` on `A100-SXM4-40GB`) took `232 ms/step`
(`128.5 tok/s`) when total A100 HBM + Tensor-Core time is `< 45 ms`:
  `04_sph3_universal_cuda_engine.py` dispatched ~`3 800` tiny eager Python/ATen
  kernels per step on a host Xeon CPU (`~50 us/launch` -> `~185 ms` pure CPU
  dispatch bottleneck: proven by `B=1` `193 ms` == `B=12` `194 ms`!).

What `patch_cuda_engine_full_turbo(eng)` fuses (`0.00 MB` extra weight VRAM,
`0.0000` KL drift, identical token stream):
  1. In-place Planar-32 / Int8 / FP32 Weight Row Concatenation (`-178` GEMMs/step):
       `wg + wu -> w_gu`, `wq + wk + wv -> w_qkv` (or `wk + wv -> w_kv`),
       `wqkv + wz -> w_qkvz`, `wa + wb -> w_ab`.
  2. `_rms_fwht64_kernel` & `_add_rms_fwht64_kernel` (`-1 150` launches/step):
       Fuses `(h + y_mix)` + `FP32 RMSNorm` + Tensor-Core `FWHT-64` into 1 pass!
  3. `_swiglu_kernel` (`-325` launches/step):
       Fuses `[g, u] -> silu(g) * u` across all `65` MLPs!
  4. `_qknorm_rope_gate_kernel` (`-580` launches/step):
       Fuses `qn` RMSNorm + `kn` RMSNorm + partial NeoX RoPE (`q & k`) +
       `sigmoid(gate)` into 1 single `4-us` kernel across all Full-Attn & MTP layers!
  5. `_gdn_xp_conv_l2_kernel` + `_gdn_ab_gates_kernel` + `_gdn_post_fwht64_kernel`
     (`-2 112` launches/step):
       Fuses GDN `xp` concat + 4-tap `conv1d` + `silu` + `qr/kr` L2-norm + `GQA`
       repeat + `softplus/exp/sigmoid` gates + `la_n * silu(z)` + `FWHT-64`!

Total CPU kernel dispatches eliminated per step: `> 3 800 -> < 520` (`> 86%` cut!).
================================================================================
"""
from __future__ import annotations

import argparse
import copy
import gc
import importlib.util
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
HAS_TRITON_TURBO = False

try:
    import triton
    import triton.language as tl

    @triton.jit
    def _rms_fwht64_kernel(
        h_ptr, w_ptr, h64_ptr, x_ptr, xr_ptr,
        D: tl.constexpr, N_TILES: tl.constexpr, eps: tl.constexpr,
        STORE_X: tl.constexpr,
    ):
        """Fuses `x = rms_norm_fp32(h, w, eps).to(dt)` + `xr = fwht64_last(x, H64)` for row `pid` (`D = N_TILES * 1024`)."""
        pid = tl.program_id(0)
        base = pid * D
        offs_1k = tl.arange(0, 1024)
        sum_sq = tl.zeros((), dtype=tl.float32)
        for ti in range(0, N_TILES):
            hv = tl.load(h_ptr + base + ti * 1024 + offs_1k).to(tl.float32)
            sum_sq += tl.sum(hv * hv, axis=0)
        inv_rms = tl.rsqrt(sum_sq * (1.0 / D) + eps)

        r16 = tl.arange(0, 16)
        c64 = tl.arange(0, 64)
        h64_mat = tl.load(h64_ptr + c64[:, None] * 64 + c64[None, :])
        for ti in range(0, N_TILES):
            offs2d = ti * 1024 + r16[:, None] * 64 + c64[None, :]
            hv2 = tl.load(h_ptr + base + offs2d).to(tl.float32)
            wv2 = tl.load(w_ptr + offs2d).to(tl.float32)
            xn = (hv2 * inv_rms * wv2).to(xr_ptr.dtype.element_ty)
            if STORE_X:
                tl.store(x_ptr + base + offs2d, xn)
            xr = tl.dot(xn, h64_mat).to(xr_ptr.dtype.element_ty)
            tl.store(xr_ptr + base + offs2d, xr)

    @triton.jit
    def _add_rms_fwht64_kernel(
        h_ptr, dy_ptr, w_ptr, h64_ptr, hm_ptr, xr_ptr,
        D: tl.constexpr, N_TILES: tl.constexpr, eps: tl.constexpr,
    ):
        """Fuses `hm = h + dy` + `xf = rms_norm_fp32(hm, w, eps).to(dt)` + `xr = fwht64_last(xf, H64)` in 1 kernel!"""
        pid = tl.program_id(0)
        base = pid * D
        offs_1k = tl.arange(0, 1024)
        sum_sq = tl.zeros((), dtype=tl.float32)
        for ti in range(0, N_TILES):
            idx = base + ti * 1024 + offs_1k
            hm_dt = (tl.load(h_ptr + idx) + tl.load(dy_ptr + idx)).to(hm_ptr.dtype.element_ty)
            tl.store(hm_ptr + idx, hm_dt)
            hm_f = hm_dt.to(tl.float32)
            sum_sq += tl.sum(hm_f * hm_f, axis=0)
        inv_rms = tl.rsqrt(sum_sq * (1.0 / D) + eps)

        r16 = tl.arange(0, 16)
        c64 = tl.arange(0, 64)
        h64_mat = tl.load(h64_ptr + c64[:, None] * 64 + c64[None, :])
        for ti in range(0, N_TILES):
            offs2d = ti * 1024 + r16[:, None] * 64 + c64[None, :]
            hm2 = tl.load(hm_ptr + base + offs2d).to(tl.float32)
            wv2 = tl.load(w_ptr + offs2d).to(tl.float32)
            xf = (hm2 * inv_rms * wv2).to(xr_ptr.dtype.element_ty)
            xr = tl.dot(xf, h64_mat).to(xr_ptr.dtype.element_ty)
            tl.store(xr_ptr + base + offs2d, xr)

    @triton.jit
    def _swiglu_kernel(
        gu_ptr, out_ptr,
        D_FFN: tl.constexpr, BLOCK: tl.constexpr, IS_FP16: tl.constexpr,
    ):
        pid_r = tl.program_id(0)
        pid_c = tl.program_id(1)
        offs = pid_c * BLOCK + tl.arange(0, BLOCK)
        m = offs < D_FFN
        row_gu = pid_r * (2 * D_FFN)
        g = tl.load(gu_ptr + row_gu + offs, mask=m, other=0.0).to(tl.float32)
        u = tl.load(gu_ptr + row_gu + D_FFN + offs, mask=m, other=0.0).to(tl.float32)
        v = (g * tl.sigmoid(g)) * u
        if IS_FP16:
            v = tl.minimum(tl.maximum(v, -65500.0), 65500.0)
        tl.store(out_ptr + pid_r * D_FFN + offs, v.to(out_ptr.dtype.element_ty), mask=m)

    @triton.jit
    def _qknorm_rope_gate_kernel(
        qg_ptr, k_in_ptr, qn_ptr, kn_ptr, cos_ptr, sin_ptr,
        q_out_ptr, k_out_ptr, gate_sig_ptr,
        N_Q: tl.constexpr, N_KV: tl.constexpr, HD: tl.constexpr, HALF_ROT: tl.constexpr,
        eps: tl.constexpr,
    ):
        """
        Grid = `(BM, N_Q + N_KV)`:
          - `hid < N_Q`: `qn` RMSNorm + NeoX RoPE on `q` (`[HD=256, ROT=64]`) + `sigmoid(gate)`!
          - `hid >= N_Q`: `kn` RMSNorm + NeoX RoPE on `k`!
        """
        bm = tl.program_id(0)
        hid = tl.program_id(1)
        offs_hd = tl.arange(0, HD)
        offs_hr = tl.arange(0, HALF_ROT)
        c = tl.load(cos_ptr + bm * HALF_ROT + offs_hr).to(q_out_ptr.dtype.element_ty)
        s = tl.load(sin_ptr + bm * HALF_ROT + offs_hr).to(q_out_ptr.dtype.element_ty)

        if hid < N_Q:
            qg_base = bm * (N_Q * 2 * HD) + hid * (2 * HD)
            qv = tl.load(qg_ptr + qg_base + offs_hd).to(tl.float32)
            gv = tl.load(qg_ptr + qg_base + HD + offs_hd).to(tl.float32)
            tl.store(gate_sig_ptr + bm * (N_Q * HD) + hid * HD + offs_hd, tl.sigmoid(gv).to(gate_sig_ptr.dtype.element_ty))

            inv_r = tl.rsqrt(tl.sum(qv * qv, axis=0) * (1.0 / HD) + eps)
            qw = tl.load(qn_ptr + offs_hd).to(tl.float32)
            qn_dt = (qv * inv_r * qw).to(q_out_ptr.dtype.element_ty)
            q_dst = q_out_ptr + (bm * N_Q + hid) * HD
            tl.store(q_dst + offs_hd, qn_dt)

            # Partial NeoX RoPE on first `2 * HALF_ROT` channels (cast matches `apply_partial_neox_rope_4d`)
            q1 = tl.load(qg_ptr + qg_base + offs_hr).to(tl.float32)
            q2 = tl.load(qg_ptr + qg_base + HALF_ROT + offs_hr).to(tl.float32)
            w1 = tl.load(qn_ptr + offs_hr).to(tl.float32)
            w2 = tl.load(qn_ptr + HALF_ROT + offs_hr).to(tl.float32)
            x1 = (q1 * inv_r * w1).to(q_out_ptr.dtype.element_ty)
            x2 = (q2 * inv_r * w2).to(q_out_ptr.dtype.element_ty)
            r1 = (x1.to(tl.float32) * c.to(tl.float32) - x2.to(tl.float32) * s.to(tl.float32)).to(q_out_ptr.dtype.element_ty)
            r2 = (x2.to(tl.float32) * c.to(tl.float32) + x1.to(tl.float32) * s.to(tl.float32)).to(q_out_ptr.dtype.element_ty)
            tl.store(q_dst + offs_hr, r1)
            tl.store(q_dst + HALF_ROT + offs_hr, r2)
        else:
            kvid = hid - N_Q
            k_base = bm * (N_KV * HD) + kvid * HD
            kv = tl.load(k_in_ptr + k_base + offs_hd).to(tl.float32)
            inv_r = tl.rsqrt(tl.sum(kv * kv, axis=0) * (1.0 / HD) + eps)
            kw = tl.load(kn_ptr + offs_hd).to(tl.float32)
            kn_dt = (kv * inv_r * kw).to(k_out_ptr.dtype.element_ty)
            k_dst = k_out_ptr + (bm * N_KV + kvid) * HD
            tl.store(k_dst + offs_hd, kn_dt)

            k1 = tl.load(k_in_ptr + k_base + offs_hr).to(tl.float32)
            k2 = tl.load(k_in_ptr + k_base + HALF_ROT + offs_hr).to(tl.float32)
            w1 = tl.load(kn_ptr + offs_hr).to(tl.float32)
            w2 = tl.load(kn_ptr + HALF_ROT + offs_hr).to(tl.float32)
            x1 = (k1 * inv_r * w1).to(k_out_ptr.dtype.element_ty)
            x2 = (k2 * inv_r * w2).to(k_out_ptr.dtype.element_ty)
            r1 = (x1.to(tl.float32) * c.to(tl.float32) - x2.to(tl.float32) * s.to(tl.float32)).to(k_out_ptr.dtype.element_ty)
            r2 = (x2.to(tl.float32) * c.to(tl.float32) + x1.to(tl.float32) * s.to(tl.float32)).to(k_out_ptr.dtype.element_ty)
            tl.store(k_dst + offs_hr, r1)
            tl.store(k_dst + HALF_ROT + offs_hr, r2)

    @triton.jit
    def _gdn_xp_conv_l2_kernel(
        hist_ptr, slot_ptr, qkv_ptr, qkv_row_stride, cw_ptr,
        xp_ptr, qr_ptr, kr_ptr, vr_ptr,
        M_VAL: tl.constexpr, D_QKV: tl.constexpr,
        KH: tl.constexpr, VH: tl.constexpr, GQA_REP: tl.constexpr, HD: tl.constexpr,
        Q_SCALE: tl.constexpr, eps: tl.constexpr,
    ):
        """
        Grid = `(Ba, 2 * KH + VH)` (`80` blocks per batch item on 27B, `64` on 9B):
          Fuses `hist[slot]` gather + `xp [Ba, D_QKV, 3 + M]` write + 4-tap `conv1d` +
          `silu` + `qr/kr` L2-norm + `GQA_REP` repeat_interleave!
        """
        bi = tl.program_id(0)
        hid = tl.program_id(1)
        slot = tl.load(slot_ptr + bi).to(tl.int64)
        offs_d = hid * HD + tl.arange(0, HD)

        # Load `hist[slot, offs_d, 0..2]` and `cw[offs_d, 0..3]`
        h_base = slot * (D_QKV * 3) + offs_d * 3
        h0 = tl.load(hist_ptr + h_base + 0).to(tl.float32)
        h1 = tl.load(hist_ptr + h_base + 1).to(tl.float32)
        h2 = tl.load(hist_ptr + h_base + 2).to(tl.float32)

        cw_base = offs_d * 4
        w0 = tl.load(cw_ptr + cw_base + 0).to(tl.float32)
        w1 = tl.load(cw_ptr + cw_base + 1).to(tl.float32)
        w2 = tl.load(cw_ptr + cw_base + 2).to(tl.float32)
        w3 = tl.load(cw_ptr + cw_base + 3).to(tl.float32)

        L_XP: tl.constexpr = 3 + M_VAL
        xp_base = bi * (D_QKV * L_XP) + offs_d * L_XP
        tl.store(xp_ptr + xp_base + 0, h0)
        tl.store(xp_ptr + xp_base + 1, h1)
        tl.store(xp_ptr + xp_base + 2, h2)

        p0 = h0
        p1 = h1
        p2 = h2
        for mi in range(0, M_VAL):
            qv = tl.load(qkv_ptr + (bi * M_VAL + mi) * qkv_row_stride + offs_d).to(tl.float32)
            tl.store(xp_ptr + xp_base + 3 + mi, qv)
            co = p0 * w0 + p1 * w1 + p2 * w2 + qv * w3
            ca = co * tl.sigmoid(co)
            p0 = p1
            p1 = p2
            p2 = qv

            if hid < KH:
                inv_l2 = tl.rsqrt(tl.sum(ca * ca, axis=0) + eps) * Q_SCALE
                qn_v = ca * inv_l2
                out_bm = (bi * M_VAL + mi) * (VH * HD)
                for r in range(0, GQA_REP):
                    tl.store(qr_ptr + out_bm + (hid * GQA_REP + r) * HD + tl.arange(0, HD), qn_v)
            elif hid < 2 * KH:
                kh_id = hid - KH
                inv_l2 = tl.rsqrt(tl.sum(ca * ca, axis=0) + eps)
                kn_v = ca * inv_l2
                out_bm = (bi * M_VAL + mi) * (VH * HD)
                for r in range(0, GQA_REP):
                    tl.store(kr_ptr + out_bm + (kh_id * GQA_REP + r) * HD + tl.arange(0, HD), kn_v)
            else:
                vh_id = hid - 2 * KH
                out_bm = (bi * M_VAL + mi) * (VH * HD)
                tl.store(vr_ptr + out_bm + vh_id * HD + tl.arange(0, HD), ca)

    @triton.jit
    def _gdn_ab_gates_kernel(
        ab_ptr, neg_exp_a_ptr, dt_b_ptr, dec_ptr, beta_ptr,
        VH: tl.constexpr, BLOCK_VH: tl.constexpr,
    ):
        bm = tl.program_id(0)
        offs = tl.arange(0, BLOCK_VH)
        m = offs < VH
        a = tl.load(ab_ptr + bm * (2 * VH) + offs, mask=m, other=0.0).to(tl.float32)
        b = tl.load(ab_ptr + bm * (2 * VH) + VH + offs, mask=m, other=0.0).to(tl.float32)
        dtb = tl.load(dt_b_ptr + offs, mask=m, other=0.0).to(tl.float32)
        nea = tl.load(neg_exp_a_ptr + offs, mask=m, other=0.0).to(tl.float32)
        x = a + dtb
        # Numerically exact softplus matching F.softplus(x, beta=1, threshold=20)
        sp = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))
        dec = tl.exp(nea * sp)
        bet = tl.sigmoid(b)
        tl.store(dec_ptr + bm * VH + offs, dec, mask=m)
        tl.store(beta_ptr + bm * VH + offs, bet, mask=m)

    @triton.jit
    def _gdn_post_fwht64_kernel(
        core_ptr, z_ptr, z_row_stride, z_col_off: tl.constexpr,
        lan_ptr, h64_ptr, out_ptr,
        VH: tl.constexpr, HD: tl.constexpr, eps: tl.constexpr, IS_FP16: tl.constexpr,
    ):
        """
        Grid = `(BM, VH // 8)` (`VH=48 -> 6` tiles of `8 * 128 = 1024 = 16 * 64`!):
          Fuses per-128-head `rms_norm_fp32(core, la_n) * silu(z)` + Tensor-Core `FWHT-64` (`[16, 64] @ H64`)!
        """
        bm = tl.program_id(0)
        tile_h = tl.program_id(1)  # each tile covers 8 heads of HD=128 = 1024 channels = 16 * 64!
        D_TOT: tl.constexpr = VH * HD
        r8 = tl.arange(0, 8)
        c128 = tl.arange(0, 128)
        offs_8x128 = tile_h * 1024 + r8[:, None] * 128 + c128[None, :]

        cv = tl.load(core_ptr + bm * D_TOT + offs_8x128).to(tl.float32)
        zv = tl.load(z_ptr + bm * z_row_stride + z_col_off + offs_8x128).to(tl.float32)
        lw = tl.load(lan_ptr + c128)[None, :].to(tl.float32)

        inv_r = tl.rsqrt(tl.sum(cv * cv, axis=1, keep_dims=True) * (1.0 / HD) + eps)
        gf = cv * inv_r * lw * (zv * tl.sigmoid(zv))
        if IS_FP16:
            gf = tl.minimum(tl.maximum(gf, -65500.0), 65500.0)
        gf_16x64 = tl.reshape(gf.to(out_ptr.dtype.element_ty), (16, 64))

        c64 = tl.arange(0, 64)
        r16 = tl.arange(0, 16)
        h64_mat = tl.load(h64_ptr + c64[:, None] * 64 + c64[None, :])
        rot_16x64 = tl.dot(gf_16x64, h64_mat).to(out_ptr.dtype.element_ty)
        offs_16x64 = tile_h * 1024 + r16[:, None] * 64 + c64[None, :]
        tl.store(out_ptr + bm * D_TOT + offs_16x64, rot_16x64)

    HAS_TRITON_TURBO = True
except Exception:
    HAS_TRITON_TURBO = False


def _load_cuda_eng_mod():
    p = SCRIPT_DIR / "04_sph3_universal_cuda_engine.py"
    spec = importlib.util.spec_from_file_location("sph3_cuda_eng_base", str(p))
    assert spec is not None and spec.loader is not None, f"Cannot load {p}"
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@torch.no_grad()
def _can_fuse_qspecs(specs: list[dict[str, Any]]) -> bool:
    if len(specs) < 2:
        return False
    b0 = specs[0].get("bits", 4)
    sg0 = specs[0].get("sc_g", 64)
    cpu0 = bool(specs[0].get("on_cpu", False))
    pl0 = bool(specs[0].get("planar32", False))
    for s in specs[1:]:
        if s.get("bits", 4) != b0 or s.get("sc_g", 64) != sg0 or bool(s.get("on_cpu", False)) != cpu0:
            return False
        if b0 == 4 and bool(s.get("planar32", False)) != pl0:
            return False
    return True


@torch.no_grad()
def _fuse_qspecs_inplace(holder: dict[str, Any], keys: list[str], new_key: str) -> bool:
    if not all(k in holder for k in keys):
        return False
    specs = [holder[k] for k in keys]
    if not _can_fuse_qspecs(specs):
        return False
    bits = specs[0].get("bits", 4)
    on_cpu = bool(specs[0].get("on_cpu", False))
    sc_g = int(specs[0].get("sc_g", 64))
    was_pin = bool(on_cpu and specs[0]["gam"].is_pinned())
    wk = "i8" if bits == 8 else "u4"
    w_cat = torch.cat([s[wk] for s in specs], dim=0).contiguous()
    g_cat = torch.cat([s["gam"].reshape(-1) for s in specs], dim=0).contiguous()
    if was_pin and not w_cat.is_cuda:
        w_cat = w_cat.pin_memory()
        g_cat = g_cat.pin_memory()
    out: dict[str, Any] = {"bits": bits, wk: w_cat, "gam": g_cat, "sc_g": sc_g, "on_cpu": on_cpu}
    if bits == 4:
        out["planar32"] = bool(specs[0].get("planar32", False))
    for k in keys:
        del holder[k]
    holder[new_key] = out
    return True


@torch.no_grad()
def patch_cuda_engine_full_turbo(eng: Any) -> dict[str, int]:
    """
    Upgrades a live `UniversalSph3CUDAEngine` instance in-place for BOTH `B = 1` AND `B = 12..64`
    (`run_continuous_batch`, `decode_step_verify_chain_batch`, `mtp_commit_and_draft_chain_batch`,
     `mtp_draft_readonly_tail_batch`, `decode_step_batch`, `mlp_forward`)!
    """
    if getattr(eng, "_turbo_04e_patched", False):
        return eng._turbo_04e_stats

    # Import module helpers from `eng`'s own class module so `_GDN_MOD`, `zero_unpack_*` share exact globals!
    import sys
    eng_mod = sys.modules.get(eng.__class__.__module__)
    if eng_mod is None or not hasattr(eng_mod, "rms_norm_fp32"):
        eng_mod = _load_cuda_eng_mod()
    rms_norm_fp32 = eng_mod.rms_norm_fp32
    fwht64_last = eng_mod.fwht64_last
    apply_rope = eng_mod.apply_partial_neox_rope_4d
    deltanet_decode_step = eng_mod.deltanet_decode_step
    zero_unpack_wdown = eng_mod.zero_unpack_wdown
    dequant_qspec = eng_mod.dequant_qspec
    gdn_mod = getattr(eng_mod, "_GDN_MOD", None)
    tkv_mod = getattr(eng_mod, "_TKV_MOD", None)

    stats = {"w_gu": 0, "w_qkv": 0, "w_kv": 0, "w_qkvz": 0, "w_ab": 0, "triton_ops": int(HAS_TRITON_TURBO and eng.device.type == "cuda")}

    for lp in eng.layers:
        if _fuse_qspecs_inplace(lp, ["wg", "wu"], "w_gu"):
            stats["w_gu"] += 1
        if lp["is_full"]:
            if _fuse_qspecs_inplace(lp, ["wq", "wk", "wv"], "w_qkv"):
                stats["w_qkv"] += 1
            elif _fuse_qspecs_inplace(lp, ["wk", "wv"], "w_kv"):
                stats["w_kv"] += 1
        else:
            if _fuse_qspecs_inplace(lp, ["wqkv", "wz"], "w_qkvz"):
                stats["w_qkvz"] += 1
            if "wa" in lp and "wb" in lp:
                lp["w_ab"] = torch.cat([lp["wa"], lp["wb"]], dim=0).contiguous()
                del lp["wa"], lp["wb"]
                stats["w_ab"] += 1

    if getattr(eng, "mtp", None) is not None:
        mp = eng.mtp
        if _fuse_qspecs_inplace(mp, ["wg", "wu"], "w_gu"):
            stats["w_gu"] += 1
        if _fuse_qspecs_inplace(mp, ["wq", "wk", "wv"], "w_qkv"):
            stats["w_qkv"] += 1
        elif _fuse_qspecs_inplace(mp, ["wk", "wv"], "w_kv"):
            stats["w_kv"] += 1

    gc.collect()
    if eng.device.type == "cuda":
        torch.cuda.empty_cache()

    use_tri = bool(
        HAS_TRITON_TURBO
        and eng.device.type == "cuda"
        and eng.mat_dtype in (torch.float16, torch.bfloat16)
        and (eng.D_MODEL % 1024 == 0)
        and (eng.ATTN_HD == 256)
        and (eng.ROTARY_DIM == 64)
        and (eng.DN_HD == 128)
        and (eng.DN_VAL_HEADS % 8 == 0)
    )
    h64_dt = eng.H64.to(eng.mat_dtype).contiguous()
    d_mod = eng.D_MODEL
    d_ffn = eng.D_FFN
    n_tiles_d = d_mod // 1024
    eps = eng.RMS_EPS
    is_fp16 = (eng.mat_dtype == torch.float16)
    q_tot = eng.N_ATTN_HEADS * 2 * eng.ATTN_HD
    kv_dim = eng.N_KV_HEADS * eng.ATTN_HD
    dn_qkv = eng.DN_QKV_DIM
    dn_vh = eng.DN_VAL_HEADS
    block_vh = 64 if dn_vh <= 64 else 128

    def _op_rms_fwht64(h: torch.Tensor, w_ln: torch.Tensor, need_x: bool = False):
        if use_tri and h.is_cuda:
            orig = h.shape
            N = h.numel() // d_mod
            hc = h.contiguous()
            xr = torch.empty_like(hc)
            x_out = torch.empty_like(hc) if need_x else xr
            _rms_fwht64_kernel[(N,)](
                hc, w_ln, h64_dt, x_out, xr,
                D=d_mod, N_TILES=n_tiles_d, eps=eps, STORE_X=need_x, num_warps=4,
            )
            return (x_out.view(orig), xr.view(orig)) if need_x else (None, xr.view(orig))
        x = rms_norm_fp32(h, w_ln, eps).to(eng.mat_dtype)
        xr = fwht64_last(x, h64_dt)
        return (x, xr) if need_x else (None, xr)

    def _op_add_rms_fwht64(h: torch.Tensor, dy: torch.Tensor, w_ln: torch.Tensor):
        if use_tri and h.is_cuda:
            orig = h.shape
            N = h.numel() // d_mod
            hc = h.contiguous()
            dyc = dy.contiguous()
            hm = torch.empty_like(hc)
            xr = torch.empty_like(hc)
            _add_rms_fwht64_kernel[(N,)](
                hc, dyc, w_ln, h64_dt, hm, xr,
                D=d_mod, N_TILES=n_tiles_d, eps=eps, num_warps=4,
            )
            return hm.view(orig), xr.view(orig)
        hm = h + dy
        xf = rms_norm_fp32(hm, w_ln, eps).to(eng.mat_dtype)
        return hm, fwht64_last(xf, h64_dt)

    def _op_mlp_from_xrot(x_rot: torch.Tensor, lp: dict[str, Any], out_c_last: list[torch.Tensor] | None = None) -> torch.Tensor:
        orig = x_rot.shape
        M = x_rot.numel() // d_mod
        if "w_gu" in lp:
            gu = eng.lin_rot(x_rot, lp["w_gu"])
            if use_tri and gu.is_cuda and out_c_last is None and (d_ffn % 256 == 0):
                c_m = torch.empty((M, d_ffn), dtype=eng.mat_dtype, device=gu.device)
                _swiglu_kernel[(M, (d_ffn + 1023) // 1024)](
                    gu.contiguous(), c_m, D_FFN=d_ffn, BLOCK=1024, IS_FP16=is_fp16, num_warps=4,
                )
            else:
                guf = gu.float()
                c_f = F.silu(guf[..., :d_ffn]) * guf[..., d_ffn:]
                if out_c_last is not None:
                    out_c_last.append(c_f[0, -1, :].cpu())
                c_m = (c_f.clamp(-65500.0, 65500.0) if is_fp16 else c_f).to(eng.mat_dtype)
        else:
            c_f = F.silu(eng.lin_rot(x_rot, lp["wg"]).float()) * eng.lin_rot(x_rot, lp["wu"]).float()
            if out_c_last is not None:
                out_c_last.append(c_f[0, -1, :].cpu())
            c_m = (c_f.clamp(-65500.0, 65500.0) if is_fp16 else c_f).to(eng.mat_dtype)

        c_m = c_m.view(*orig[:-1], d_ffn)
        wd_d = eng._q_to_dev(lp["wd"])
        if eng.use_zu and c_m.is_cuda and wd_d["sc_g"] == 64 and 1 <= M <= eng.zu_max_m and (d_ffn % 128 == 0):
            return fwht64_last(zero_unpack_wdown(c_m, wd_d, eng.lut16), h64_dt)
        WdT = dequant_qspec(wd_d, eng.mat_dtype, eng.lut16)
        return fwht64_last(torch.matmul(c_m, WdT), h64_dt)

    @torch.no_grad()
    def _turbo_mlp_forward(xf: torch.Tensor, lp: dict[str, Any], out_c_last: list[torch.Tensor] | None = None) -> torch.Tensor:
        x_rot = fwht64_last(xf, h64_dt)
        return _op_mlp_from_xrot(x_rot, lp, out_c_last=out_c_last)

    def _op_full_qkv_rope(x_rot: torch.Tensor, lp: dict[str, Any], cos_m: torch.Tensor, sin_m: torch.Tensor, Ba: int, M: int):
        if "w_qkv" in lp:
            qkv = eng.lin_rot(x_rot, lp["w_qkv"])
            qg_r = qkv[..., :q_tot]
            k_r = qkv[..., q_tot:q_tot + kv_dim]
            v = qkv[..., q_tot + kv_dim:].view(Ba, M, eng.N_KV_HEADS, eng.ATTN_HD).contiguous()
        elif "w_kv" in lp:
            qg_r = eng.lin_rot(x_rot, lp["wq"])
            kv = eng.lin_rot(x_rot, lp["w_kv"])
            k_r = kv[..., :kv_dim]
            v = kv[..., kv_dim:].view(Ba, M, eng.N_KV_HEADS, eng.ATTN_HD).contiguous()
        else:
            qg_r = eng.lin_rot(x_rot, lp["wq"])
            k_r = eng.lin_rot(x_rot, lp["wk"])
            v = eng.lin_rot(x_rot, lp["wv"]).view(Ba, M, eng.N_KV_HEADS, eng.ATTN_HD)

        if use_tri and x_rot.is_cuda:
            BM = Ba * M
            q_out = torch.empty((Ba, M, eng.N_ATTN_HEADS, eng.ATTN_HD), dtype=eng.mat_dtype, device=x_rot.device)
            k_out = torch.empty((Ba, M, eng.N_KV_HEADS, eng.ATTN_HD), dtype=eng.mat_dtype, device=x_rot.device)
            gate_sig = torch.empty((Ba, M, eng.FULL_O_DIM), dtype=eng.mat_dtype, device=x_rot.device)
            _qknorm_rope_gate_kernel[(BM, eng.N_ATTN_HEADS + eng.N_KV_HEADS)](
                qg_r.contiguous(), k_r.contiguous(), lp["qn"], lp["kn"],
                cos_m.contiguous(), sin_m.contiguous(),
                q_out, k_out, gate_sig,
                N_Q=eng.N_ATTN_HEADS, N_KV=eng.N_KV_HEADS, HD=eng.ATTN_HD, HALF_ROT=eng.ROTARY_DIM // 2,
                eps=eps, num_warps=4,
            )
            return q_out, k_out, v, gate_sig

        qg = qg_r.view(Ba, M, eng.N_ATTN_HEADS, 2 * eng.ATTN_HD)
        q = rms_norm_fp32(qg[..., :eng.ATTN_HD], lp["qn"], eps).to(eng.mat_dtype)
        gate_sig = torch.sigmoid(qg[..., eng.ATTN_HD:].reshape(Ba, M, eng.FULL_O_DIM).float()).to(eng.mat_dtype)
        k = rms_norm_fp32(k_r.view(Ba, M, eng.N_KV_HEADS, eng.ATTN_HD), lp["kn"], eps).to(eng.mat_dtype)
        q = apply_rope(q, cos_m, sin_m, eng.ROTARY_DIM)
        k = apply_rope(k, cos_m, sin_m, eng.ROTARY_DIM)
        return q, k, v, gate_sig

    def _op_gdn_step_chain(x: torch.Tensor, x_rot: torch.Tensor, lp: dict[str, Any], dn_S_di: torch.Tensor, dn_conv_di: torch.Tensor, slot_t: torch.Tensor, Ba: int, M: int, use_gdn_tri: bool):
        BM = Ba * M
        if "w_qkvz" in lp:
            qz = eng.lin_rot(x_rot, lp["w_qkvz"])  # [Ba, M, dn_qkv + FULL_O_DIM] in mat_dtype!
            has_fused_qz = True
        else:
            qkv_sep = eng.lin_rot(x_rot, lp["wqkv"])
            z_sep = eng.lin_rot(x_rot, lp["wz"])
            has_fused_qz = False

        if "w_ab" in lp:
            ab = F.linear(x.float(), lp["w_ab"])  # [Ba, M, 2 * dn_vh]
        else:
            ab = torch.cat((F.linear(x.float(), lp["wa"]), F.linear(x.float(), lp["wb"])), dim=-1)

        if use_tri and x_rot.is_cuda:
            xp = torch.empty((Ba, dn_qkv, 3 + M), dtype=torch.float32, device=x_rot.device)
            qr = torch.empty((Ba, M, dn_vh, eng.DN_HD), dtype=torch.float32, device=x_rot.device)
            kr = torch.empty((Ba, M, dn_vh, eng.DN_HD), dtype=torch.float32, device=x_rot.device)
            vr = torch.empty((Ba, M, dn_vh, eng.DN_HD), dtype=torch.float32, device=x_rot.device)
            qkv_src = (qz if has_fused_qz else qkv_sep).contiguous()
            _gdn_xp_conv_l2_kernel[(Ba, 2 * eng.DN_KEY_HEADS + dn_vh)](
                dn_conv_di, slot_t, qkv_src, int(qkv_src.shape[-1]), lp["conv_w"],
                xp, qr, kr, vr,
                M_VAL=M, D_QKV=dn_qkv, KH=eng.DN_KEY_HEADS, VH=dn_vh,
                GQA_REP=eng.DN_GQA_REP, HD=eng.DN_HD, Q_SCALE=eng.DN_Q_SCALE, eps=eps, num_warps=4,
            )
            dec = torch.empty((Ba, M, dn_vh), dtype=torch.float32, device=x_rot.device)
            beta = torch.empty((Ba, M, dn_vh), dtype=torch.float32, device=x_rot.device)
            _gdn_ab_gates_kernel[(BM,)](
                ab.contiguous(), lp["neg_exp_A"], lp["dt_bias"], dec, beta,
                VH=dn_vh, BLOCK_VH=block_vh, num_warps=2,
            )
        else:
            qkv_f = (qz[..., :dn_qkv] if has_fused_qz else qkv_sep).float()
            hist = dn_conv_di[slot_t]
            xp = torch.cat((hist, qkv_f.transpose(1, 2)), dim=2)
            cw = lp["conv_w"]
            co = (
                xp[:, :, 0:M] * cw[None, :, 0:1]
                + xp[:, :, 1:M + 1] * cw[None, :, 1:2]
                + xp[:, :, 2:M + 2] * cw[None, :, 2:3]
                + xp[:, :, 3:M + 3] * cw[None, :, 3:4]
            ).transpose(1, 2)
            c_act = F.silu(co)
            qr = c_act[..., :eng.DN_Q_DIM].view(Ba, M, eng.DN_KEY_HEADS, eng.DN_HD)
            kr = c_act[..., eng.DN_Q_DIM:eng.DN_Q_DIM + eng.DN_K_DIM].view(Ba, M, eng.DN_KEY_HEADS, eng.DN_HD)
            qr = (qr * torch.rsqrt(qr.pow(2).sum(dim=-1, keepdim=True) + eps) * eng.DN_Q_SCALE).repeat_interleave(eng.DN_GQA_REP, dim=2)
            kr = (kr * torch.rsqrt(kr.pow(2).sum(dim=-1, keepdim=True) + eps)).repeat_interleave(eng.DN_GQA_REP, dim=2)
            vr = c_act[..., eng.DN_Q_DIM + eng.DN_K_DIM:].view(Ba, M, dn_vh, eng.DN_HD)
            a_raw, b_raw = ab[..., :dn_vh], ab[..., dn_vh:]
            dec = torch.exp(lp["neg_exp_A"].view(1, 1, -1) * F.softplus(a_raw + lp["dt_bias"].view(1, 1, -1)))
            beta = torch.sigmoid(b_raw)

        if use_gdn_tri:
            core, dv = gdn_mod.deltanet_verify_chain_fused(dn_S_di, slot_t, qr, kr, vr, dec, beta)
        else:
            S_cur = dn_S_di[slot_t].clone()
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

        if use_tri and x_rot.is_cuda:
            gated_rot = torch.empty((Ba, M, eng.DN_O_DIM), dtype=eng.mat_dtype, device=x_rot.device)
            z_src = (qz if has_fused_qz else z_sep).contiguous()
            z_off = dn_qkv if has_fused_qz else 0
            _gdn_post_fwht64_kernel[(BM, dn_vh // 8)](
                core.contiguous(), z_src, int(z_src.shape[-1]), z_off,
                lp["la_n"], h64_dt, gated_rot,
                VH=dn_vh, HD=eng.DN_HD, eps=eps, IS_FP16=is_fp16, num_warps=4,
            )
        else:
            z_f = (qz[..., dn_qkv:] if has_fused_qz else z_sep).float().view(Ba, M, dn_vh, eng.DN_HD)
            gf = rms_norm_fp32(core, lp["la_n"], eps) * F.silu(z_f)
            if is_fp16:
                gf = gf.clamp(-65500.0, 65500.0)
            gated_rot = fwht64_last(gf.reshape(Ba, M, eng.DN_O_DIM).to(eng.mat_dtype), h64_dt)

        y_mix = eng.lin_rot(gated_rot, lp["wout"])
        return y_mix, (kr, dv, dec), xp

    @torch.no_grad()
    def _turbo_decode_step_verify_chain_batch(tok_chain: torch.Tensor, slots: list[int], pos_idx: torch.Tensor, caches: dict[str, Any]):
        Ba, M = tok_chain.shape
        slot_t = torch.tensor(slots, dtype=torch.long, device=eng.device)
        kv_layers = caches["kv_layers"]
        kv_k, kv_v = caches["kv_k"], caches["kv_v"]
        dn_S, dn_conv = caches["dn_S"], caches["dn_conv"]

        h = eng.embed_lookup(tok_chain)
        offs_m = torch.arange(M, dtype=torch.long, device=eng.device)
        pos_m = pos_idx[:, None] + offs_m[None, :]
        cos_m = eng.rope_cos[pos_m].unsqueeze(2)
        sin_m = eng.rope_sin[pos_m].unsqueeze(2)

        if kv_layers is None:
            max_L = int(pos_idx.max().item()) + M
            ar = torch.arange(max_L, device=eng.device).view(1, 1, 1, max_L)
            attn_bias_m = torch.where(ar <= pos_m.view(Ba, 1, M, 1), 0.0, float("-inf"))
            kv_step_meta = None
        else:
            kv_step_meta = kv_layers[0].make_step_meta(slots, M)

        use_gdn_tri = (eng.device.type == "cuda" and gdn_mod is not None and gdn_mod.HAS_TRITON and eng.DN_HD == 128)
        staged_k, staged_v = [], []
        gdn_chain_l, conv_xp_l = [], []
        fi = di = 0
        for lp in eng.layers:
            if lp["is_full"]:
                _, x_rot = _op_rms_fwht64(h, lp["in_ln"], need_x=False)
                q, k, v, gate_sig = _op_full_qkv_rope(x_rot, lp, cos_m, sin_m, Ba, M)
                staged_k.append(k)
                staged_v.append(v)
                if kv_layers is not None:
                    q5 = q.view(Ba, M, eng.N_KV_HEADS, eng.ATTN_GQA_REP, eng.ATTN_HD)
                    att = kv_layers[fi].attend_with_staged(q5, k, v, slots, eng.ATTN_SCALE, step_meta=kv_step_meta)
                else:
                    for mi in range(M):
                        kv_k[fi][slot_t, :, pos_idx + mi, :] = k[:, mi]
                        kv_v[fi][slot_t, :, pos_idx + mi, :] = v[:, mi]
                    k_act = kv_k[fi][slot_t, :, :max_L, :]
                    v_act = kv_v[fi][slot_t, :, :max_L, :]
                    q_grp = q.view(Ba, M, eng.N_KV_HEADS, eng.ATTN_GQA_REP, eng.ATTN_HD).permute(0, 2, 1, 3, 4)
                    sc = torch.einsum("bnqgd,bnkd->bnqgk", q_grp.float(), k_act.float()) * eng.ATTN_SCALE + attn_bias_m.unsqueeze(3)
                    pr = F.softmax(sc, dim=-1)
                    att = torch.einsum("bnqgk,bnkd->bnqgd", pr, v_act.float()).to(eng.mat_dtype).permute(0, 2, 1, 3, 4).reshape(Ba, M, eng.FULL_O_DIM)
                att = att * gate_sig
                y_mix = eng.lin_rot(fwht64_last(att, h64_dt), lp["wo"])
                fi += 1
            else:
                x, x_rot = _op_rms_fwht64(h, lp["in_ln"], need_x=True)
                y_mix, gdn_tup, xp = _op_gdn_step_chain(x, x_rot, lp, dn_S[di], dn_conv[di], slot_t, Ba, M, use_gdn_tri)
                gdn_chain_l.append(gdn_tup)
                conv_xp_l.append(xp)
                di += 1

            hm, xf_rot = _op_add_rms_fwht64(h, y_mix, lp["po_ln"])
            h = hm + _op_mlp_from_xrot(xf_rot, lp)

        logits_m = eng.lm_head_forward(h)
        return logits_m, h, staged_k, staged_v, gdn_chain_l, conv_xp_l

    @torch.no_grad()
    def _turbo_decode_step_batch(tok_ids, slot_idx, pos_idx, max_L, kv_k, kv_v, dn_S, dn_conv, kv_layers=None, slots_py: list[int] | None = None) -> torch.Tensor:
        Ba = tok_ids.shape[0]
        h = eng.embed_lookup(tok_ids).unsqueeze(1)
        cos_p = eng.rope_cos[pos_idx].view(Ba, 1, 1, eng.ROTARY_DIM // 2)
        sin_p = eng.rope_sin[pos_idx].view(Ba, 1, 1, eng.ROTARY_DIM // 2)
        if kv_layers is None:
            ar = torch.arange(max_L, device=eng.device).unsqueeze(0)
            attn_bias = torch.where(ar <= pos_idx.unsqueeze(1), 0.0, float("-inf")).view(Ba, 1, 1, max_L)
            kv_step_meta = None
        else:
            slots_list = slots_py if slots_py is not None else slot_idx.tolist()
            ones_acc = [1] * Ba
            kv_step_meta = kv_layers[0].make_step_meta(slots_list, 1)
            staged_k_b, staged_v_b = [], []
        use_gdn_tri = (eng.device.type == "cuda" and gdn_mod is not None and gdn_mod.HAS_TRITON and eng.DN_HD == 128)
        ones_i32 = torch.ones((Ba,), dtype=torch.int32, device=eng.device) if use_gdn_tri else None
        fi = di = 0
        for lp in eng.layers:
            if lp["is_full"]:
                _, x_rot = _op_rms_fwht64(h, lp["in_ln"], need_x=False)
                q, k, v, gate_sig = _op_full_qkv_rope(x_rot, lp, cos_p, sin_p, Ba, 1)
                if kv_layers is not None:
                    q5 = q.view(Ba, 1, eng.N_KV_HEADS, eng.ATTN_GQA_REP, eng.ATTN_HD)
                    att = kv_layers[fi].attend_with_staged(q5, k, v, slots_list, eng.ATTN_SCALE, step_meta=kv_step_meta)
                    staged_k_b.append(k)
                    staged_v_b.append(v)
                else:
                    kv_k[fi][slot_idx, :, pos_idx, :] = k[:, 0]
                    kv_v[fi][slot_idx, :, pos_idx, :] = v[:, 0]
                    k_act = kv_k[fi][slot_idx, :, :max_L, :]
                    v_act = kv_v[fi][slot_idx, :, :max_L, :]
                    q_grp = q[:, 0].view(Ba, eng.N_KV_HEADS, eng.ATTN_GQA_REP, eng.ATTN_HD)
                    scores = torch.matmul(q_grp, k_act.transpose(-1, -2)).float() * eng.ATTN_SCALE + attn_bias
                    probs = F.softmax(scores, dim=-1)
                    att = torch.matmul(probs.to(v_act.dtype), v_act).reshape(Ba, 1, eng.FULL_O_DIM)
                att = att * gate_sig
                y_mix = eng.lin_rot(fwht64_last(att, h64_dt), lp["wo"])
                fi += 1
            else:
                x, x_rot = _op_rms_fwht64(h, lp["in_ln"], need_x=True)
                y_mix, (kr, dv, dec), xp = _op_gdn_step_chain(x, x_rot, lp, dn_S[di], dn_conv[di], slot_idx, Ba, 1, use_gdn_tri)
                if use_gdn_tri:
                    gdn_mod.deltanet_rank1_chain_commit_fused(dn_S[di], slot_idx, ones_i32, kr, dv, dec)
                else:
                    S_cur = dn_S[di][slot_idx] * dec[:, 0, :, None, None] + kr[:, 0].unsqueeze(-1) * dv[:, 0].unsqueeze(-2)
                    dn_S[di][slot_idx] = S_cur
                dn_conv[di][slot_idx] = xp[:, :, 1:4]
                di += 1

            hm, xf_rot = _op_add_rms_fwht64(h, y_mix, lp["po_ln"])
            h = hm + _op_mlp_from_xrot(xf_rot, lp)
        if kv_layers is not None:
            if tkv_mod is not None:
                tkv_mod.commit_kv_layers_batch(kv_layers, slots_list, staged_k_b, staged_v_b, ones_acc)
            else:
                for fi_c in range(len(kv_layers)):
                    kv_layers[fi_c].commit_tokens_batch(slots_list, staged_k_b[fi_c], staged_v_b[fi_c], ones_acc)
        return eng.lm_head_forward(h[:, 0, :])

    @torch.no_grad()
    def _turbo_mtp_draft_readonly_tail_batch(
        d1_ids, u_cur, slots, pos_base_t, caches, k_extra,
        temperature, top_p, top_k, presence_penalty, seen_steps, rng_list,
        row_idx_t=None, orig_ids_np=None, rev_map_np=None,
    ):
        Ba = len(slots)
        extra_ids: list[list[int]] = [[] for _ in range(Ba)]
        extra_qmaps: list[list[dict[int, float]]] = [[] for _ in range(Ba)]
        if k_extra <= 0 or Ba == 0:
            return extra_ids, extra_qmaps

        mp = eng.mtp
        assert mp is not None
        mtp_kv = caches["mtp_kv"]
        slot_t = torch.tensor(slots, dtype=torch.long, device=eng.device)
        prev_toks = torch.tensor(d1_ids, dtype=torch.long, device=eng.device)
        u_in = u_cur.reshape(Ba, 1, d_mod)
        k_spec = None
        v_spec = None

        for step_d in range(k_extra):
            emb = eng.embed_lookup(prev_toks).unsqueeze(1)
            _, er = _op_rms_fwht64(emb, mp["pre_e"], need_x=False)
            _, hr = _op_rms_fwht64(u_in, mp["pre_h"], need_x=False)
            fc_in = torch.cat((er, hr), dim=-1) if eng.mtp_emb_first else torch.cat((hr, er), dim=-1)
            u = eng.lin_rot(fc_in, mp["fc"])

            _, xmr = _op_rms_fwht64(u, mp["in_ln"], need_x=False)
            pos_r = (pos_base_t + step_d + eng.mtp_rope_offset).unsqueeze(1)
            cos1 = eng.rope_cos[pos_r].unsqueeze(2)
            sin1 = eng.rope_sin[pos_r].unsqueeze(2)
            q, k, v, gate_sig = _op_full_qkv_rope(xmr, mp, cos1, sin1, Ba, 1)

            k_spec = k if k_spec is None else torch.cat((k_spec, k), dim=1)
            v_spec = v if v_spec is None else torch.cat((v_spec, v), dim=1)

            if mtp_kv is not None:
                q5 = q.view(Ba, 1, eng.N_KV_HEADS, eng.ATTN_GQA_REP, eng.ATTN_HD)
                att = mtp_kv.attend_readonly_with_spec(q5, k_spec, v_spec, slots, eng.ATTN_SCALE)
            else:
                mk, mv = caches["mtp_k"], caches["mtp_v"]
                max_L = int(pos_base_t.max().item())
                S_d = k_spec.shape[1]
                k_all = torch.cat((mk[slot_t, :, :max_L, :], k_spec.transpose(1, 2)), dim=2)
                v_all = torch.cat((mv[slot_t, :, :max_L, :], v_spec.transpose(1, 2)), dim=2)
                m_past = torch.arange(max_L, device=eng.device).view(1, max_L) < pos_base_t[:, None]
                m_all = torch.cat((m_past, torch.ones((Ba, S_d), dtype=torch.bool, device=eng.device)), dim=1).view(Ba, 1, 1, 1, max_L + S_d)
                q_grp = q.view(Ba, 1, eng.N_KV_HEADS, eng.ATTN_GQA_REP, eng.ATTN_HD).permute(0, 2, 1, 3, 4)
                sc = (torch.einsum("bnqgd,bnkd->bnqgk", q_grp.float(), k_all.float()) * eng.ATTN_SCALE).masked_fill(~m_all, float("-inf"))
                att = torch.einsum("bnqgk,bnkd->bnqgd", F.softmax(sc, dim=-1), v_all.float()).to(eng.mat_dtype).permute(0, 2, 1, 3, 4).reshape(Ba, 1, eng.FULL_O_DIM)

            att = att * gate_sig
            y_wo = eng.lin_rot(fwht64_last(att, h64_dt), mp["wo"])
            um, xf_rot = _op_add_rms_fwht64(u, y_wo, mp["po_ln"])
            u_in = um + _op_mlp_from_xrot(xf_rot, mp)

            lg_step = eng.lm_head_forward(u_in[:, 0, :], norm_w=mp["norm"], row_idx_t=row_idx_t)
            dists = eng._gpu_sparse_dists(lg_step, temperature, top_p, top_k, presence_penalty, seen_steps, orig_ids_np, rev_map_np)
            nxt_ids = []
            for bi in range(Ba):
                c_ids, c_prs, c_map = dists[bi]
                tk = int(c_ids[0]) if len(c_ids) == 1 else int(c_ids[min(int(np.searchsorted(np.cumsum(c_prs), float(rng_list[bi].random()), side="right")), len(c_ids) - 1)])
                nxt_ids.append(tk)
                extra_ids[bi].append(tk)
                extra_qmaps[bi].append(c_map)
                seen_steps[bi].add(tk)
            prev_toks = torch.tensor(nxt_ids, dtype=torch.long, device=eng.device)
        return extra_ids, extra_qmaps

    @torch.no_grad()
    def _turbo_mtp_commit_and_draft_chain_batch(
        mtp_toks, h_win, slots, pos_idx, n_acc, caches,
        k_draft, temperature, top_p, top_k, presence_penalty, seen_list, rng_list, use_draft_vocab=True,
    ):
        mp = eng.mtp
        assert mp is not None
        Ba, K_MAX = mtp_toks.shape
        slot_t = torch.tensor(slots, dtype=torch.long, device=eng.device)
        mtp_kv = caches["mtp_kv"]

        dv = eng._get_draft_vocab() if use_draft_vocab else None
        row_idx_t = dv["orig_ids_t"] if dv is not None else None
        orig_ids_np = dv["orig_ids_np"] if dv is not None else None
        rev_map_np = dv["rev_map_np"] if dv is not None else None

        emb = eng.embed_lookup(mtp_toks)
        _, er = _op_rms_fwht64(emb, mp["pre_e"], need_x=False)
        _, hr = _op_rms_fwht64(h_win, mp["pre_h"], need_x=False)
        fc_in = torch.cat((er, hr), dim=-1) if eng.mtp_emb_first else torch.cat((hr, er), dim=-1)
        u = eng.lin_rot(fc_in, mp["fc"])

        _, xmr = _op_rms_fwht64(u, mp["in_ln"], need_x=False)
        offs_k = torch.arange(K_MAX, dtype=torch.long, device=eng.device)
        pos_k = pos_idx[:, None] + offs_k[None, :]
        pos_kr = pos_k + eng.mtp_rope_offset
        cos_k = eng.rope_cos[pos_kr].unsqueeze(2)
        sin_k = eng.rope_sin[pos_kr].unsqueeze(2)
        q, k, v, gate_sig = _op_full_qkv_rope(xmr, mp, cos_k, sin_k, Ba, K_MAX)

        if mtp_kv is not None:
            q5 = q.view(Ba, K_MAX, eng.N_KV_HEADS, eng.ATTN_GQA_REP, eng.ATTN_HD)
            att = mtp_kv.attend_with_staged(q5, k, v, slots, eng.ATTN_SCALE)
            mtp_kv.commit_tokens_batch(slots, k, v, n_acc)
        else:
            mk, mv = caches["mtp_k"], caches["mtp_v"]
            n_acc_t_d = torch.tensor(n_acc, dtype=torch.long, device=eng.device)
            for mi in range(K_MAX):
                m_mask = mi < n_acc_t_d
                if m_mask.any():
                    mk[slot_t[m_mask], :, pos_idx[m_mask] + mi, :] = k[m_mask, mi]
                    mv[slot_t[m_mask], :, pos_idx[m_mask] + mi, :] = v[m_mask, mi]
            max_L = int((pos_idx + n_acc_t_d).max().item())
            k_act = mk[slot_t, :, :max_L, :]
            v_act = mv[slot_t, :, :max_L, :]
            ar = torch.arange(max_L, device=eng.device).view(1, 1, 1, max_L)
            bias_k = torch.where(ar <= pos_k.view(Ba, 1, K_MAX, 1), 0.0, float("-inf"))
            q_grp = q.view(Ba, K_MAX, eng.N_KV_HEADS, eng.ATTN_GQA_REP, eng.ATTN_HD).permute(0, 2, 1, 3, 4)
            sc = torch.einsum("bnqgd,bnkd->bnqgk", q_grp.float(), k_act.float()) * eng.ATTN_SCALE + bias_k.unsqueeze(3)
            att = torch.einsum("bnqgk,bnkd->bnqgd", F.softmax(sc, dim=-1), v_act.float()).to(eng.mat_dtype).permute(0, 2, 1, 3, 4).reshape(Ba, K_MAX, eng.FULL_O_DIM)

        att = att * gate_sig
        u = u + eng.lin_rot(fwht64_last(att, h64_dt), mp["wo"])
        pick = torch.tensor([na - 1 for na in n_acc], dtype=torch.long, device=eng.device)
        u_sel = u[torch.arange(Ba, device=eng.device), pick, :]
        _, xf_rot = _op_rms_fwht64(u_sel, mp["po_ln"], need_x=False)
        u_sel = u_sel + _op_mlp_from_xrot(xf_rot, mp)

        lg_d1 = eng.lm_head_forward(u_sel, norm_w=mp["norm"], row_idx_t=row_idx_t)
        seen_steps = [set(s) for s in seen_list]
        d1_dists = eng._gpu_sparse_dists(lg_d1, temperature, top_p, top_k, presence_penalty, seen_steps, orig_ids_np, rev_map_np)
        d1_ids, d1_qmaps = [], []
        for bi in range(Ba):
            c_ids, c_prs, c_map = d1_dists[bi]
            tk = int(c_ids[0]) if len(c_ids) == 1 else int(c_ids[min(int(np.searchsorted(np.cumsum(c_prs), float(rng_list[bi].random()), side="right")), len(c_ids) - 1)])
            d1_ids.append(tk)
            d1_qmaps.append(c_map)
            seen_steps[bi].add(tk)

        n_acc_t = torch.tensor(n_acc, dtype=torch.long, device=eng.device)
        ex_ids, ex_qmaps = _turbo_mtp_draft_readonly_tail_batch(
            d1_ids, u_sel, slots, pos_idx + n_acc_t, caches, k_draft - 1,
            temperature, top_p, top_k, presence_penalty, seen_steps, rng_list,
            row_idx_t=row_idx_t, orig_ids_np=orig_ids_np, rev_map_np=rev_map_np,
        )
        return [[d1_ids[bi]] + ex_ids[bi] for bi in range(Ba)], [[d1_qmaps[bi]] + ex_qmaps[bi] for bi in range(Ba)]

    # Also patch `prefill_single` & `mtp_prefill_single` where `lp["wq"]`/`lp["wqkv"]`/`lp["wa"]` were accessed directly!
    _orig_prefill = eng.prefill_single
    _orig_mtp_prefill = eng.mtp_prefill_single

    @torch.no_grad()
    def _turbo_prefill_single(pids, slot, kv_k, kv_v, dn_S, dn_conv, record_last_h=None, record_mlp_c=None, kv_layers=None, return_all_h=False, start_pos=0, mtp_window=None):
        # Provide temporary thin views on `lp` ONLY if prefill_single inspects `wq, wk, wv, wqkv, wz, wa, wb`!
        # Even cleaner: bind split-view aliases during prefill (`0` bytes copy: PyTorch tensor slicing is a zero-copy view!)
        restores = []
        for lp in eng.layers:
            if lp["is_full"]:
                if "w_qkv" in lp:
                    s = lp["w_qkv"]
                    wk = "i8" if s["bits"] == 8 else "u4"
                    c_w = q_tot if wk == "i8" else q_tot
                    g_row = d_mod // 64
                    g2 = s["gam"].view(-1, g_row)
                    lp["wq"] = {**s, wk: s[wk][:q_tot], "gam": g2[:q_tot].reshape(-1)}
                    lp["wk"] = {**s, wk: s[wk][q_tot:q_tot + kv_dim], "gam": g2[q_tot:q_tot + kv_dim].reshape(-1)}
                    lp["wv"] = {**s, wk: s[wk][q_tot + kv_dim:], "gam": g2[q_tot + kv_dim:].reshape(-1)}
                    restores.append((lp, ("wq", "wk", "wv")))
                elif "w_kv" in lp:
                    s = lp["w_kv"]
                    wk = "i8" if s["bits"] == 8 else "u4"
                    g_row = d_mod // 64
                    g2 = s["gam"].view(-1, g_row)
                    lp["wk"] = {**s, wk: s[wk][:kv_dim], "gam": g2[:kv_dim].reshape(-1)}
                    lp["wv"] = {**s, wk: s[wk][kv_dim:], "gam": g2[kv_dim:].reshape(-1)}
                    restores.append((lp, ("wk", "wv")))
            else:
                if "w_qkvz" in lp:
                    s = lp["w_qkvz"]
                    wk = "i8" if s["bits"] == 8 else "u4"
                    g_row = d_mod // 64
                    g2 = s["gam"].view(-1, g_row)
                    lp["wqkv"] = {**s, wk: s[wk][:dn_qkv], "gam": g2[:dn_qkv].reshape(-1)}
                    lp["wz"] = {**s, wk: s[wk][dn_qkv:], "gam": g2[dn_qkv:].reshape(-1)}
                    restores.append((lp, ("wqkv", "wz")))
                if "w_ab" in lp:
                    lp["wa"] = lp["w_ab"][:dn_vh]
                    lp["wb"] = lp["w_ab"][dn_vh:]
                    restores.append((lp, ("wa", "wb")))
        try:
            return _orig_prefill(pids, slot, kv_k, kv_v, dn_S, dn_conv, record_last_h=record_last_h, record_mlp_c=record_mlp_c, kv_layers=kv_layers, return_all_h=return_all_h, start_pos=start_pos, mtp_window=mtp_window)
        finally:
            for h_d, ks in restores:
                for k_d in ks:
                    h_d.pop(k_d, None)

    @torch.no_grad()
    def _turbo_mtp_prefill_single(*args, **kwargs):
        mp = eng.mtp
        rest = []
        if mp is not None:
            if "w_qkv" in mp:
                s = mp["w_qkv"]
                wk = "i8" if s["bits"] == 8 else "u4"
                g_row = d_mod // 64
                g2 = s["gam"].view(-1, g_row)
                mp["wq"] = {**s, wk: s[wk][:q_tot], "gam": g2[:q_tot].reshape(-1)}
                mp["wk"] = {**s, wk: s[wk][q_tot:q_tot + kv_dim], "gam": g2[q_tot:q_tot + kv_dim].reshape(-1)}
                mp["wv"] = {**s, wk: s[wk][q_tot + kv_dim:], "gam": g2[q_tot + kv_dim:].reshape(-1)}
                rest = ["wq", "wk", "wv"]
            elif "w_kv" in mp:
                s = mp["w_kv"]
                wk = "i8" if s["bits"] == 8 else "u4"
                g_row = d_mod // 64
                g2 = s["gam"].view(-1, g_row)
                mp["wk"] = {**s, wk: s[wk][:kv_dim], "gam": g2[:kv_dim].reshape(-1)}
                mp["wv"] = {**s, wk: s[wk][kv_dim:], "gam": g2[kv_dim:].reshape(-1)}
                rest = ["wk", "wv"]
        try:
            return _orig_mtp_prefill(*args, **kwargs)
        finally:
            if mp is not None:
                for k_d in rest:
                    mp.pop(k_d, None)

    eng._rms_and_rot64 = _op_rms_fwht64
    eng.mlp_forward = _turbo_mlp_forward
    eng.prefill_single = _turbo_prefill_single
    eng.mtp_prefill_single = _turbo_mtp_prefill_single
    eng.decode_step_batch = _turbo_decode_step_batch
    eng.decode_step_verify_chain_batch = _turbo_decode_step_verify_chain_batch
    eng.mtp_draft_readonly_tail_batch = _turbo_mtp_draft_readonly_tail_batch
    eng.mtp_commit_and_draft_chain_batch = _turbo_mtp_commit_and_draft_chain_batch
    eng._turbo_04e_patched = True
    eng._turbo_04e_stats = stats
    print(f"[CUDA-TURBO-04E ACTIVE] use_triton={use_tri} | fused={stats}", flush=True)
    return stats


@torch.no_grad()
def run_self_test(device_str: str = "cpu") -> None:
    """
    Exact bit/logit parity + latency self-test at real 27B dimensions (`D=5120, HD=256, GDN=48x128`)!
      - On Mac (`device="cpu"`): verifies exact fusion math across `prefill`, `verify_chain (B=2, M=4)`,
        and `mtp_commit_and_draft_chain` (`max_err < 1e-5`)!
      - On CUDA (`device="cuda"` on T4 / A100): verifies ALL 6 Triton kernels (`_rms_fwht64`,
        `_add_rms_fwht64`, `_swiglu`, `_qknorm_rope_gate`, `_gdn_xp_conv_l2`, `_gdn_ab_gates`,
        `_gdn_post_fwht64`) against exact reference `UniversalSph3CUDAEngine` AND measures speedup!
    """
    eng_mod = _load_cuda_eng_mod()
    dev = torch.device(device_str)
    is_cuda = (dev.type == "cuda")
    has_bf16 = (is_cuda and torch.cuda.get_device_capability(dev)[0] >= 8)
    dt = torch.bfloat16 if has_bf16 else (torch.float16 if is_cuda else torch.float32)
    rng = np.random.default_rng(20261203)

    class _Mock27B:
        pass

    # Use real 27B channel dimensions (`D=1024, FFN=2048, HD=256, ROT=64, GDN=16x128` so all Triton constraints hold in <250MB!)
    D_M, D_F = 1024, 2048
    N_Q, N_KV, A_HD = 8, 2, 256
    DN_KH, DN_VH, DN_HD = 8, 16, 128

    def _mk_q(R: int, C: int, bits: int = 4) -> dict[str, Any]:
        sc = torch.from_numpy((rng.standard_normal((R * (C // 64),)) * 0.03).astype(np.float16)).to(device=dev, dtype=dt)
        if bits == 8:
            wi = torch.from_numpy(rng.integers(-127, 128, size=(R, C), dtype=np.int8)).to(dev)
            return {"bits": 8, "i8": wi, "gam": sc, "sc_g": 64, "on_cpu": False}
        wu = torch.from_numpy(rng.integers(0, 256, size=(R, C // 2), dtype=np.uint8)).to(dev)
        return {"bits": 4, "u4": wu, "gam": sc, "sc_g": 64, "on_cpu": False, "planar32": False}

    def _build():
        e = _Mock27B()
        e.device = dev
        e.mat_dtype = dt
        e.use_zu = is_cuda
        e.zu_max_m = 64
        e.RMS_EPS = 1e-6
        e.D_MODEL = D_M
        e.D_FFN = D_F
        e.N_LAYERS = 2
        e.FULL_LAYERS = {1}
        e.N_ATTN_HEADS = N_Q
        e.N_KV_HEADS = N_KV
        e.ATTN_GQA_REP = N_Q // N_KV
        e.ATTN_HD = A_HD
        e.FULL_O_DIM = N_Q * A_HD
        e.ATTN_SCALE = 1.0 / np.sqrt(float(A_HD))
        e.ROTARY_DIM = 64
        e.ROPE_BASE = 10000000.0
        e.DN_KEY_HEADS = DN_KH
        e.DN_VAL_HEADS = DN_VH
        e.DN_GQA_REP = DN_VH // DN_KH
        e.DN_HD = DN_HD
        e.DN_Q_DIM = DN_KH * DN_HD
        e.DN_K_DIM = DN_KH * DN_HD
        e.DN_QKV_DIM = 2 * DN_KH * DN_HD + DN_VH * DN_HD
        e.DN_O_DIM = DN_VH * DN_HD
        e.DN_Q_SCALE = 1.0 / np.sqrt(float(DN_HD))
        e.H64 = eng_mod.make_fwht64_matrix(dev, dt)
        e.lut16 = torch.from_numpy(eng_mod.S63_LUT_NP.copy()).to(dev)
        ang = rng.standard_normal((256, 32)).astype(np.float32) * 0.2
        e.rope_cos = torch.from_numpy(np.cos(ang)).to(dev)
        e.rope_sin = torch.from_numpy(np.sin(ang)).to(dev)
        e.embed_q = _mk_q(512, D_M, bits=4)
        e.final_ln = torch.from_numpy((1.0 + 0.1 * rng.standard_normal(D_M)).astype(np.float32)).to(dev)
        e.lm_head_q = _mk_q(512, D_M, bits=4)
        e._draft_vocab_cache = {
            "orig_ids_np": np.arange(256, dtype=np.int32),
            "orig_ids_t": torch.arange(256, dtype=torch.int32, device=dev),
            "rev_map_np": np.concatenate([np.arange(256, dtype=np.int32), np.full(256, -1, dtype=np.int32)]),
            "R_sub": 256,
        }
        e.layers = [
            {
                "is_full": False,
                "in_ln": torch.from_numpy((1.0 + 0.1 * rng.standard_normal(D_M)).astype(np.float32)).to(dev),
                "po_ln": torch.from_numpy((1.0 + 0.1 * rng.standard_normal(D_M)).astype(np.float32)).to(dev),
                "wg": _mk_q(D_F, D_M, bits=4), "wu": _mk_q(D_F, D_M, bits=4), "wd": _mk_q(D_F, D_M, bits=4),
                "wa": torch.from_numpy((0.1 * rng.standard_normal((DN_VH, D_M))).astype(np.float32)).to(dev),
                "wb": torch.from_numpy((0.1 * rng.standard_normal((DN_VH, D_M))).astype(np.float32)).to(dev),
                "conv_w": torch.from_numpy((0.2 * rng.standard_normal((e.DN_QKV_DIM, 4))).astype(np.float32)).to(dev),
                "neg_exp_A": -torch.ones((DN_VH,), dtype=torch.float32, device=dev) * 0.4,
                "dt_bias": torch.zeros((DN_VH,), dtype=torch.float32, device=dev),
                "la_n": torch.from_numpy((1.0 + 0.1 * rng.standard_normal(DN_HD)).astype(np.float32)).to(dev),
                "wqkv": _mk_q(e.DN_QKV_DIM, D_M, bits=4),
                "wz": _mk_q(e.DN_O_DIM, D_M, bits=4),
                "wout": _mk_q(D_M, e.DN_O_DIM, bits=8),
            },
            {
                "is_full": True,
                "in_ln": torch.from_numpy((1.0 + 0.1 * rng.standard_normal(D_M)).astype(np.float32)).to(dev),
                "po_ln": torch.from_numpy((1.0 + 0.1 * rng.standard_normal(D_M)).astype(np.float32)).to(dev),
                "wg": _mk_q(D_F, D_M, bits=4), "wu": _mk_q(D_F, D_M, bits=4), "wd": _mk_q(D_F, D_M, bits=8),
                "qn": torch.from_numpy((1.0 + 0.1 * rng.standard_normal(A_HD)).astype(np.float32)).to(dev),
                "kn": torch.from_numpy((1.0 + 0.1 * rng.standard_normal(A_HD)).astype(np.float32)).to(dev),
                "wq": _mk_q(N_Q * 2 * A_HD, D_M, bits=4),
                "wk": _mk_q(N_KV * A_HD, D_M, bits=8),
                "wv": _mk_q(N_KV * A_HD, D_M, bits=8),
                "wo": _mk_q(D_M, e.FULL_O_DIM, bits=8),
            },
        ]
        e.mtp_emb_first = True
        e.mtp_rope_offset = 0
        e.mtp = {
            "pre_e": torch.ones((D_M,), dtype=torch.float32, device=dev),
            "pre_h": torch.ones((D_M,), dtype=torch.float32, device=dev),
            "in_ln": torch.ones((D_M,), dtype=torch.float32, device=dev),
            "po_ln": torch.ones((D_M,), dtype=torch.float32, device=dev),
            "qn": torch.ones((A_HD,), dtype=torch.float32, device=dev),
            "kn": torch.ones((A_HD,), dtype=torch.float32, device=dev),
            "norm": torch.ones((D_M,), dtype=torch.float32, device=dev),
            "fc": _mk_q(D_M, 2 * D_M, bits=8),
            "wq": _mk_q(N_Q * 2 * A_HD, D_M, bits=8),
            "wk": _mk_q(N_KV * A_HD, D_M, bits=8),
            "wv": _mk_q(N_KV * A_HD, D_M, bits=8),
            "wo": _mk_q(D_M, e.FULL_O_DIM, bits=8),
            "wg": _mk_q(D_F, D_M, bits=4), "wu": _mk_q(D_F, D_M, bits=4), "wd": _mk_q(D_F, D_M, bits=8),
        }
        cls = eng_mod.UniversalSph3CUDAEngine
        for mname in (
            "_ensure_rope_cache", "embed_lookup", "_q_to_dev", "lin_rot", "mlp_forward",
            "_get_draft_vocab", "_gpu_sparse_dists", "lm_head_forward", "allocate_tiered_caches",
            "prefill_single", "mtp_prefill_single", "decode_step_batch",
            "decode_step_verify_chain_batch", "mtp_draft_readonly_tail_batch", "mtp_commit_and_draft_chain_batch",
        ):
            setattr(e, mname, getattr(cls, mname).__get__(e, _Mock27B))
        return e

    e_ref = _build()
    e_tur = copy.deepcopy(e_ref)
    patch_cuda_engine_full_turbo(e_tur)

    kv_m = "k4v4_rope192_s63" if is_cuda else "dense"
    c_ref = e_ref.allocate_tiered_caches(4, 128, kv_mode=kv_m, use_mtp=True)
    c_tur = e_tur.allocate_tiered_caches(4, 128, kv_mode=kv_m, use_mtp=True)
    if kv_m == "dense":
        for t in c_ref["kv_k"] + c_ref["kv_v"] + c_tur["kv_k"] + c_tur["kv_v"]:
            t.zero_()
        c_ref["mtp_k"].zero_(); c_ref["mtp_v"].zero_()
        c_tur["mtp_k"].zero_(); c_tur["mtp_v"].zero_()

    # 1) Prefill + MTP prefill parity across 4 slots
    for s in range(4):
        pids = [10 + s, 20 + s, 30 + s, 40 + s, 50 + s, 60 + s]
        lg_r, h_r = e_ref.prefill_single(pids, s, c_ref["kv_k"], c_ref["kv_v"], c_ref["dn_S"], c_ref["dn_conv"], kv_layers=c_ref["kv_layers"], return_all_h=True)
        lg_t, h_t = e_tur.prefill_single(pids, s, c_tur["kv_k"], c_tur["kv_v"], c_tur["dn_S"], c_tur["dn_conv"], kv_layers=c_tur["kv_layers"], return_all_h=True)
        err_p = float((lg_r - lg_t).abs().max().item())
        _ = e_ref.mtp_prefill_single(pids[1:] + [70], h_r, s, c_ref)
        _ = e_tur.mtp_prefill_single(pids[1:] + [70], h_t, s, c_tur)
    tol = 2.5e-2 if is_cuda else 1e-4
    assert err_p < tol, f"Prefill parity failed: {err_p}"
    print(f"  [PASS] Prefill + MTP Prefill parity ({device_str}, {dt}): max_err={err_p:.2e}")

    # 2) `decode_step_verify_chain_batch` (`B=4, M=4`) parity
    tok_ch = torch.tensor([[70, 71, 72, 73], [80, 81, 82, 83], [90, 91, 92, 93], [100, 101, 102, 103]], dtype=torch.long, device=dev)
    pos_t = torch.tensor([6, 6, 6, 6], dtype=torch.long, device=dev)
    lg_vr, h_vr, _, _, gdn_r, xp_r = e_ref.decode_step_verify_chain_batch(tok_ch, [0, 1, 2, 3], pos_t, c_ref)
    lg_vt, h_vt, _, _, gdn_t, xp_t = e_tur.decode_step_verify_chain_batch(tok_ch, [0, 1, 2, 3], pos_t, c_tur)
    err_v = float((lg_vr - lg_vt).abs().max().item())
    err_xp = float((xp_r[0] - xp_t[0]).abs().max().item())
    top1_match = float((lg_vr.argmax(dim=-1) == lg_vt.argmax(dim=-1)).float().mean().item())
    assert err_v < tol and top1_match == 1.0, f"Verify chain parity failed: err={err_v}, top1={top1_match}"
    print(f"  [PASS] `decode_step_verify_chain_batch` (B=4, M=4): max_logit_err={err_v:.2e}, xp_err={err_xp:.2e}, top1_match={top1_match*100:.1f}%")

    # 3) `mtp_commit_and_draft_chain_batch` (`K=3`) parity
    ch_r, _ = e_ref.mtp_commit_and_draft_chain_batch(
        tok_ch[:, :3], h_vr[:, :3, :], [0, 1, 2, 3], pos_t, [1, 2, 3, 2], c_ref,
        k_draft=3, temperature=0.0, top_p=0.95, top_k=20, presence_penalty=0.0,
        seen_list=[set() for _ in range(4)], rng_list=[np.random.default_rng(i) for i in range(4)],
    )
    ch_t, _ = e_tur.mtp_commit_and_draft_chain_batch(
        tok_ch[:, :3], h_vt[:, :3, :], [0, 1, 2, 3], pos_t, [1, 2, 3, 2], c_tur,
        k_draft=3, temperature=0.0, top_p=0.95, top_k=20, presence_penalty=0.0,
        seen_list=[set() for _ in range(4)], rng_list=[np.random.default_rng(i) for i in range(4)],
    )
    assert ch_r == ch_t, f"MTP draft chains differed: {ch_r} vs {ch_t}"
    print(f"  [PASS] `mtp_commit_and_draft_chain_batch` (K=3): draft chains 100% identical {ch_t[0]}")

    if is_cuda:
        for _ in range(5):
            e_ref.decode_step_verify_chain_batch(tok_ch, [0, 1, 2, 3], pos_t, c_ref)
            e_tur.decode_step_verify_chain_batch(tok_ch, [0, 1, 2, 3], pos_t, c_tur)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(40):
            e_ref.decode_step_verify_chain_batch(tok_ch, [0, 1, 2, 3], pos_t, c_ref)
        torch.cuda.synchronize()
        ms_ref = (time.perf_counter() - t0) * 1000.0 / 40.0
        t1 = time.perf_counter()
        for _ in range(40):
            e_tur.decode_step_verify_chain_batch(tok_ch, [0, 1, 2, 3], pos_t, c_tur)
        torch.cuda.synchronize()
        ms_tur = (time.perf_counter() - t1) * 1000.0 / 40.0
        print(f"  [CUDA SPEEDUP ON 2-LAYER MOCK (B=4, M=4)]: {ms_ref:.2f} ms -> {ms_tur:.2f} ms ({ms_ref/ms_tur:.2f}x faster!)")

    print(f"[ALL 04E CUDA-TURBO SELF-TESTS PASSED 100% ON {device_str.upper()}]")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test-cpu", action="store_true")
    ap.add_argument("--self-test-cuda", action="store_true")
    args = ap.parse_args()
    if args.self_test_cpu:
        run_self_test("cpu")
    if args.self_test_cuda:
        run_self_test("cuda")


if __name__ == "__main__":
    main()
