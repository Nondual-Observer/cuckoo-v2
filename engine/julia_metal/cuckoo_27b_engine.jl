# cuckoo_27b_engine.jl
# ==============================================================================
# Julia + Apple Metal (`Metal.jl` + custom MSL kernels, `0` Python, `0` MLX) Inference Engine for
# `Cuckoo v2` (`Qwen3.8-27B`, `v35_148G_SGNE49.sph`, `64L = 48 GDN + 16 FullAttn`).
#
# Unified Subgraphs Shared Across `M=1` Decode, `Kt=2..4` Speculative Verify,
# `Tc=256` Chunked Prefill, and `MTP` Sidecar:
#   - `_enc_qmm!`: zero-copy multi-part `u4` + `i8` row-split `swz8` projections
#   - `_enc_ffn!`: fused `h += y` + `RMSNorm` + `FWHT64` + `SwiGLU` + `W_down` (`u4` & `i8`)
#   - `_enc_fullattn_sublayer!`: Direct-Indexed `k4v4_h256_s63` Spherical TieredKV
#     + `CAT(0) v2` 2-Pole 32-tok (`m_H`) (`4K -> 256K` in `4.67 GiB` across 17 layers!)
#   - `_enc_logits!`: `RMSNorm` + `lm_head` + 2-stage GPU Argmax
# ==============================================================================

include(joinpath(@__DIR__, "cuckoo_27b_sph_loader.jl"))
include(joinpath(@__DIR__, "cuckoo_27b_metal_kernels.jl"))

const MAX_CAT0_BLKS_27B = 4608 # up to 294,912 tokens!

struct Cuckoo27BScratch
    max_chunk::Int
    tok_ids::MtlShVec{Int32}
    h::MtlVec{Float16}          # [C * 5120]
    x_f32::MtlVec{Float32}      # [C * 5120]
    xr::MtlVec{Float16}         # [C * 6144] (holds 5120 and 6144!)
    y_tmp::MtlVec{Float16}      # [C * 5120]
    qkv::MtlVec{Float16}        # [C * 14336]
    q_att::MtlVec{Float16}      # [C * 24 * 256]
    q_rot::MtlVec{Float16}      # [C * 24 * 256]
    gate_s::MtlVec{Float16}     # [C * 6144]
    att_out::MtlVec{Float16}    # [C * 6144]
    pm::MtlVec{Float32}         # [4 * 24 * 20]
    pl::MtlVec{Float32}         # [4 * 24 * 20]
    pacc::MtlVec{Float32}       # [4 * 24 * 20 * 256]
    qkvz::MtlVec{Float16}       # [C * 16384]
    ab::MtlVec{Float32}         # [C * 96]
    ca::MtlVec{Float32}         # [C * 10240]
    qr::MtlVec{Float32}         # [C * 48 * 128]
    kr::MtlVec{Float32}         # [C * 48 * 128]
    vr::MtlVec{Float32}         # [C * 48 * 128]
    dec::MtlVec{Float32}        # [C * 48]
    bet::MtlVec{Float32}        # [C * 48]
    ot::MtlVec{Float32}         # [C * 48 * 128]
    gu::MtlVec{Float16}         # [C * 34816]
    c_act::MtlVec{Float16}      # [C * 17408]
    wd_part::MtlVec{Float32}    # [4 * 4 * 5120]
    logits::MtlShVec{Float32}   # [4 * VOCAB]
    am_val::MtlVec{Float32}     # [4 * 256]
    am_idx::MtlVec{Int32}       # [4 * 256]
    out_tok::MtlShVec{Int32}    # [4]
    q_pool4::MtlVec{Float16}    # [4 * 24 * 256]
    cat0_sc::MtlVec{Float32}    # [4 * 4 * 6 * MAX_CAT0_BLKS_27B]
    cat0_best::MtlVec{Float32}  # [4 * 4 * MAX_CAT0_BLKS_27B]
    cat0_top16::MtlVec{Int32}   # [4 * 4 * 64] (CAT(0) v2 Top-64 Fair Round-Robin!)
end

function alloc_scratch_27b(max_chunk::Int=256)::Cuckoo27BScratch
    C = max_chunk
    tok_sh = MtlShVec{Int32}(undef, C);              fill!(tok_sh, Int32(0))
    lg_sh  = MtlShVec{Float32}(undef, 4 * VOCAB_SIZE_27B); fill!(lg_sh, 0.0f0)
    out_sh = MtlShVec{Int32}(undef, 4);              fill!(out_sh, Int32(0))
    return Cuckoo27BScratch(
        C, tok_sh,
        Metal.zeros(Float16, C * D_MODEL_27B),
        Metal.zeros(Float32, C * D_MODEL_27B),
        Metal.zeros(Float16, C * FULL_O_DIM_27B),
        Metal.zeros(Float16, C * D_MODEL_27B),
        Metal.zeros(Float16, C * 14336),
        Metal.zeros(Float16, C * N_ATTN_HEADS_27B * ATTN_HD_27B),
        Metal.zeros(Float16, C * N_ATTN_HEADS_27B * ATTN_HD_27B),
        Metal.zeros(Float16, C * FULL_O_DIM_27B),
        Metal.zeros(Float16, C * FULL_O_DIM_27B),
        Metal.zeros(Float32, 4 * N_ATTN_HEADS_27B * 20),
        Metal.zeros(Float32, 4 * N_ATTN_HEADS_27B * 20),
        Metal.zeros(Float32, 4 * N_ATTN_HEADS_27B * 20 * ATTN_HD_27B),
        Metal.zeros(Float16, C * 16384),
        Metal.zeros(Float32, C * 96),
        Metal.zeros(Float32, C * DN_QKV_DIM_27B),
        Metal.zeros(Float32, C * DN_VAL_HEADS_27B * DN_HD_27B),
        Metal.zeros(Float32, C * DN_VAL_HEADS_27B * DN_HD_27B),
        Metal.zeros(Float32, C * DN_VAL_HEADS_27B * DN_HD_27B),
        Metal.zeros(Float32, C * DN_VAL_HEADS_27B),
        Metal.zeros(Float32, C * DN_VAL_HEADS_27B),
        Metal.zeros(Float32, C * DN_VAL_HEADS_27B * DN_HD_27B),
        Metal.zeros(Float16, C * 2 * D_FFN_27B),
        Metal.zeros(Float16, C * D_FFN_27B),
        Metal.zeros(Float32, 4 * 4 * D_MODEL_27B),
        lg_sh,
        Metal.zeros(Float32, 4 * 256),
        Metal.zeros(Int32, 4 * 256),
        out_sh,
        Metal.zeros(Float16, 4 * N_ATTN_HEADS_27B * ATTN_HD_27B),
        Metal.zeros(Float32, 4 * 4 * 6 * MAX_CAT0_BLKS_27B),
        Metal.zeros(Float32, 4 * 4 * MAX_CAT0_BLKS_27B),
        Metal.zeros(Int32, 4 * 4 * 64),
    )
end

struct TieredKVLayer27B
    sink_k::MtlVec{Float16}     # [4 * 64 * 256]
    sink_v::MtlVec{Float16}     # [4 * 64 * 256]
    rec_k::MtlVec{Float16}      # [4 * 1024 * 256]
    rec_v::MtlVec{Float16}      # [4 * 1024 * 256]
    k_code::MtlVec{UInt32}      # [4 * max_seq * 32]
    k_sc::MtlVec{Float16}       # [4 * max_seq * 4]
    v_code::MtlVec{UInt32}      # [4 * max_seq * 32]
    v_sc::MtlVec{Float16}       # [4 * max_seq * 4]
    cat0_poles::MtlVec{Float16} # [4 * max_blks * 2 * 192] (CAT(0) v2 2-Pole 32-tok m_H barycenters)
end

function alloc_tkv_layer_27b(max_seq::Int, max_blks::Int)::TieredKVLayer27B
    return TieredKVLayer27B(
        Metal.zeros(Float16, N_KV_HEADS_27B * 64 * ATTN_HD_27B),
        Metal.zeros(Float16, N_KV_HEADS_27B * 64 * ATTN_HD_27B),
        Metal.zeros(Float16, N_KV_HEADS_27B * 1024 * ATTN_HD_27B),
        Metal.zeros(Float16, N_KV_HEADS_27B * 1024 * ATTN_HD_27B),
        Metal.zeros(UInt32,  N_KV_HEADS_27B * max_seq * 32),
        Metal.zeros(Float16, N_KV_HEADS_27B * max_seq * 4),
        Metal.zeros(UInt32,  N_KV_HEADS_27B * max_seq * 32),
        Metal.zeros(Float16, N_KV_HEADS_27B * max_seq * 4),
        Metal.zeros(Float16, N_KV_HEADS_27B * max_blks * 2 * 192),
    )
end

function tkv_layer_bytes(kv::TieredKVLayer27B)::Int64
    return Int64(sizeof(kv.sink_k) + sizeof(kv.sink_v) + sizeof(kv.rec_k) + sizeof(kv.rec_v) +
                 sizeof(kv.k_code) + sizeof(kv.k_sc) + sizeof(kv.v_code) + sizeof(kv.v_sc) + sizeof(kv.cat0_poles))
end

mutable struct Cuckoo27BKVState
    max_seq::Int
    max_blks::Int
    poles_built::Int
    kv_layers::Vector{TieredKVLayer27B} # 16 FullAttn layers
    dn_S::Vector{MtlVec{Float32}}       # 48 x [48 * 128 * 128] FP32
    dn_conv::Vector{MtlVec{Float32}}    # 48 x [3 * 10240] FP32
    cos_tbl::MtlVec{Float32}
    sin_tbl::MtlVec{Float32}
end

function build_rope_tables_27b(max_seq::Int)
    n_pos   = max_seq + 32
    inv_f64 = 1.0 ./ (ROPE_BASE_27B .^ (collect(0:2:(ROTARY_DIM_27B - 2)) ./ ROTARY_DIM_27B))
    cos_arr = Vector{Float32}(undef, n_pos * ROTARY_DIM_27B)
    sin_arr = Vector{Float32}(undef, n_pos * ROTARY_DIM_27B)
    half_d  = ROTARY_DIM_27B ÷ 2
    @inbounds for p in 0:(n_pos - 1)
        base = p * ROTARY_DIM_27B
        for i in 1:half_d
            ang = mod(Float64(p) * inv_f64[i], 2.0 * pi)
            c, s = Float32(cos(ang)), Float32(sin(ang))
            cos_arr[base + i] = c; cos_arr[base + half_d + i] = c
            sin_arr[base + i] = s; sin_arr[base + half_d + i] = s
        end
    end
    return MtlVector(cos_arr), MtlVector(sin_arr)
end

function alloc_kv_state_27b(max_seq::Int)::Cuckoo27BKVState
    max_blks = max(1, (max_seq + 63) ÷ 64)
    @assert max_blks <= MAX_CAT0_BLKS_27B "max_seq=$max_seq exceeds MAX_CAT0_BLKS_27B=$MAX_CAT0_BLKS_27B"
    kv_layers = [alloc_tkv_layer_27b(max_seq, max_blks) for _ in 1:16]
    dn_S      = [Metal.zeros(Float32, DN_VAL_HEADS_27B * DN_HD_27B * DN_HD_27B) for _ in 1:48]
    dn_conv   = [Metal.zeros(Float32, 3 * DN_QKV_DIM_27B) for _ in 1:48]
    cos_tbl, sin_tbl = build_rope_tables_27b(max_seq)
    return Cuckoo27BKVState(max_seq, max_blks, 0, kv_layers, dn_S, dn_conv, cos_tbl, sin_tbl)
end

function reset_kv_state_27b!(st::Cuckoo27BKVState)
    st.poles_built = 0
    for i in 1:48
        fill!(st.dn_S[i], 0.0f0)
        fill!(st.dn_conv[i], 0.0f0)
    end
    Metal.synchronize()
end

mutable struct Cuckoo27BEngine
    dev::MTL.MTLDeviceInstance
    queue::MTL.MTLCommandQueueInstance
    weights::Cuckoo27BWeights
    pipes::Cuckoo27BMetalPipelines
    scratch::Cuckoo27BScratch
    u32_args::Vector{UInt32}
end

function Cuckoo27BEngine(sph_path::AbstractString; max_chunk::Int=256)
    dev   = Metal.device()
    queue = Metal.global_queue(dev)
    w     = load_cuckoo_27b_sph(sph_path)
    pipes = compile_cuckoo_27b_pipelines(dev, w.lut16)
    scr   = alloc_scratch_27b(max_chunk)
    return Cuckoo27BEngine(dev, queue, w, pipes, scr, zeros(UInt32, 4))
end

@inline _sh_ptr(::Type{T}, v::MtlShVec{T}) where {T} =
    Ptr{T}(MTL.contents(getfield(getfield(getfield(v, :data), :rc), :obj)))

@inline function _arg1!(eng::Cuckoo27BEngine, enc::MTL.MTLComputeCommandEncoderInstance, a::UInt32, idx::Int)
    u = eng.u32_args
    @inbounds u[1] = a
    GC.@preserve u set_bytes_ptr!(enc, pointer(u), 1, idx)
end

@inline function _arg4!(eng::Cuckoo27BEngine, enc::MTL.MTLComputeCommandEncoderInstance, a::UInt32, b::UInt32, c::UInt32, d::UInt32, idx::Int)
    u = eng.u32_args
    @inbounds begin u[1] = a; u[2] = b; u[3] = c; u[4] = d end
    GC.@preserve u set_bytes_ptr!(enc, pointer(u), 4, idx)
end

# ------------------------------------------------------------------------------
# FULLATTN-ONLY GEODESIC IMPULSE-CRUISE STEERING (`||h|| = const`, 0 alloc/turn)
# ------------------------------------------------------------------------------
mutable struct SteerSpec27B
    has_aux::Bool
    has_steer::Bool
    aux_active::Vector{Bool}          # [64]
    steer_active::Vector{Bool}          # [64]
    aux_u::MtlShVec{Float32}          # [64 * 5120]
    steer_u::MtlShVec{Float32}          # [64 * 5120]
    aux_eff::Vector{Float32}          # [64]
    steer_eff::Vector{Float32}          # [64]
    aux_cs::MtlShVec{Float32}         # [64 * 2]  (c_th, s_th)
    steer_prefill_cs::MtlShVec{Float32} # [64 * 2]  (c_th, s_th)
    steer_dec_cs::MtlShVec{Float32}     # [64 * 8]  (c_th, s_th) x up to Kt=4
    alpha_geo::Float32
    theta_cap::Float32
    env_tau::Float32
    env_floor::Float32
end

function alloc_steer_spec_27b()::SteerSpec27B
    mu = MtlShVec{Float32}(undef, N_LAYERS_27B * D_MODEL_27B); fill!(mu, 0.0f0)
    su = MtlShVec{Float32}(undef, N_LAYERS_27B * D_MODEL_27B); fill!(su, 0.0f0)
    mc = MtlShVec{Float32}(undef, N_LAYERS_27B * 2);           fill!(mc, 0.0f0)
    pc = MtlShVec{Float32}(undef, N_LAYERS_27B * 2);           fill!(pc, 0.0f0)
    dc = MtlShVec{Float32}(undef, N_LAYERS_27B * 8);           fill!(dc, 0.0f0)
    return SteerSpec27B(
        false, false,
        falses(N_LAYERS_27B), falses(N_LAYERS_27B),
        mu, su,
        zeros(Float32, N_LAYERS_27B), zeros(Float32, N_LAYERS_27B),
        mc, pc, dc,
        0.26f0, 0.28f0, 16.0f0, 0.50f0,
    )
end

function clear_steer_spec!(sp::SteerSpec27B; alpha_geo::Float32=0.26f0, theta_cap::Float32=0.28f0, env_tau::Float32=16.0f0, env_floor::Float32=0.50f0)
    sp.has_aux = false
    sp.has_steer = false
    fill!(sp.aux_active, false)
    fill!(sp.steer_active, false)
    fill!(sp.aux_eff, 0.0f0)
    fill!(sp.steer_eff, 0.0f0)
    sp.alpha_geo = alpha_geo
    sp.theta_cap = theta_cap
    sp.env_tau   = env_tau
    sp.env_floor = env_floor
    return sp
end

function set_steer_layer!(sp::SteerSpec27B, l_1idx::Int, u_vec::AbstractVector{Float32}, eff_n::Float32; is_aux::Bool=false, prefill_gain::Float32=(is_aux ? 0.55f0 : 1.0f0))
    @assert 1 <= l_1idx <= N_LAYERS_27B "layer index $l_1idx out of [1, $N_LAYERS_27B]"
    @assert length(u_vec) == D_MODEL_27B "u_vec length $(length(u_vec)) != $D_MODEL_27B"
    raw_th = Float64(sp.alpha_geo) * Float64(eff_n) * Float64(prefill_gain)
    if raw_th <= 1e-7
        return
    end
    th = Float64(sp.theta_cap) * tanh(raw_th / Float64(sp.theta_cap))
    c_th = Float32(cos(th))
    s_th = Float32(sin(th))
    dst_u = _sh_ptr(Float32, is_aux ? sp.aux_u : sp.steer_u)
    base_u = (l_1idx - 1) * D_MODEL_27B
    @inbounds for i in 1:D_MODEL_27B
        unsafe_store!(dst_u, u_vec[i], base_u + i)
    end
    dst_cs = _sh_ptr(Float32, is_aux ? sp.aux_cs : sp.steer_prefill_cs)
    base_c = (l_1idx - 1) * 2
    unsafe_store!(dst_cs, c_th, base_c + 1)
    unsafe_store!(dst_cs, s_th, base_c + 2)
    if is_aux
        sp.aux_eff[l_1idx]    = eff_n
        sp.aux_active[l_1idx] = true
        sp.has_aux            = true
    else
        sp.steer_eff[l_1idx]    = eff_n
        sp.steer_active[l_1idx] = true
        sp.has_steer            = true
    end
end

@inline function update_steer_decode_cs!(sp::SteerSpec27B, step_base::Int, Kt::Int)
    if !sp.has_steer
        return
    end
    dst = _sh_ptr(Float32, sp.steer_dec_cs)
    ag  = Float64(sp.alpha_geo)
    tc  = Float64(sp.theta_cap)
    tau = Float64(sp.env_tau)
    flr = Float64(sp.env_floor)
    @inbounds for l in 1:N_LAYERS_27B
        if sp.steer_active[l]
            ef = Float64(sp.steer_eff[l])
            base_c = (l - 1) * 8
            for m in 0:(Kt - 1)
                t_m = Float64(step_base + m)
                g_m = tau > 1e-6 ? (flr + (1.0 - flr) * exp(-t_m / tau)) : 1.0
                raw_th = ag * ef * g_m
                th = raw_th > 1e-7 ? (tc * tanh(raw_th / tc)) : 0.0
                unsafe_store!(dst, Float32(cos(th)), base_c + 2 * m + 1)
                unsafe_store!(dst, Float32(sin(th)), base_c + 2 * m + 2)
            end
        end
    end
end

@inline function _enc_steer_prefill!(eng::Cuckoo27BEngine, enc::MTL.MTLComputeCommandEncoderInstance, h_io::MtlVec{Float16}, l::Int, Tc::Int, is_last::Bool, sp::SteerSpec27B)
    p = eng.pipes
    if sp.has_aux && @inbounds(sp.aux_active[l])
        set_pso!(enc, p.geodesic_rotate_f16)
        set_buf!(enc, h_io, 1)
        set_buf!(enc, sp.aux_u, 2, (l - 1) * D_MODEL_27B * sizeof(Float32))
        set_buf!(enc, sp.aux_cs, 3, (l - 1) * 2 * sizeof(Float32))
        _arg4!(eng, enc, UInt32(0), UInt32(0), UInt32(0), UInt32(0), 4)
        dispatch_tg!(enc, Tc, 1, 256, 1)
    end
    if is_last && sp.has_steer && @inbounds(sp.steer_active[l])
        set_pso!(enc, p.geodesic_rotate_f16)
        set_buf!(enc, h_io, 1)
        set_buf!(enc, sp.steer_u, 2, (l - 1) * D_MODEL_27B * sizeof(Float32))
        set_buf!(enc, sp.steer_prefill_cs, 3, (l - 1) * 2 * sizeof(Float32))
        _arg4!(eng, enc, UInt32(Tc - 1), UInt32(0), UInt32(0), UInt32(0), 4)
        dispatch_tg!(enc, 1, 1, 256, 1)
    end
end

@inline function _enc_steer_decode!(eng::Cuckoo27BEngine, enc::MTL.MTLComputeCommandEncoderInstance, h_io::MtlVec{Float16}, l::Int, Kt::Int, sp::SteerSpec27B)
    p = eng.pipes
    set_pso!(enc, p.geodesic_rotate_f16)
    set_buf!(enc, h_io, 1)
    set_buf!(enc, sp.steer_u, 2, (l - 1) * D_MODEL_27B * sizeof(Float32))
    set_buf!(enc, sp.steer_dec_cs, 3, (l - 1) * 8 * sizeof(Float32))
    _arg4!(eng, enc, UInt32(0), UInt32(1), UInt32(0), UInt32(0), 4)
    dispatch_tg!(enc, Kt, 1, 256, 1)
end

# Unified `swz8` projection supporting `u4`, `i8`, AND zero-copy 2-part `mixed` (`u4 + i8`)!
@inline function _enc_qmm!(eng::Cuckoo27BEngine, enc::MTL.MTLComputeCommandEncoderInstance, x_in::Tx, mat::Swz8Matrix27B, y_out::Ty, m_act::Int; f32_out::Bool=false) where {Tx, Ty}
    p = eng.pipes
    out_stride = mat.r_total
    elem_sz    = f32_out ? sizeof(Float32) : sizeof(Float16)

    @inbounds for part in mat.parts
        y_byte_off = part.col_off * elem_sz
        if m_act <= 4
            pso = if !part.is_i8
                if m_act == 1
                    f32_out ? p.sph_qmv_swz8_u4_m1_f32out : p.sph_qmv_swz8_u4_m1
                elseif m_act == 2
                    f32_out ? p.sph_qmv_swz8_u4_m2_f32out : p.sph_qmv_swz8_u4_m2
                elseif m_act == 3
                    f32_out ? p.sph_qmv_swz8_u4_m3_f32out : p.sph_qmv_swz8_u4_m3
                else
                    f32_out ? p.sph_qmv_swz8_u4_m4_f32out : p.sph_qmv_swz8_u4_m4
                end
            else
                @assert !f32_out "i8 swz8 uses Float16 output"
                m_act == 1 ? p.sph_qmv_swz8_i8_m1 : (m_act == 2 ? p.sph_qmv_swz8_i8_m2 : (m_act == 3 ? p.sph_qmv_swz8_i8_m3 : p.sph_qmv_swz8_i8_m4))
            end
            set_pso!(enc, pso)
            set_buf!(enc, x_in, 1)
            set_buf!(enc, part.w_swz, 2)
            set_buf!(enc, part.g_swz, 3)
            set_buf!(enc, y_out, 4, y_byte_off)
            _arg4!(eng, enc, part.n_rblk, part.r_orig, part.n_kg, out_stride, 5)
            dispatch_tg!(enc, 1, (Int(part.n_rblk) + 1) ÷ 2, 32, 2)
        else
            @assert !f32_out "SGMM prefill expects Float16 output"
            set_pso!(enc, part.is_i8 ? p.sph_prefill_swz8_i8 : p.sph_prefill_swz8_u4)
            set_buf!(enc, x_in, 1)
            set_buf!(enc, part.w_swz, 2)
            set_buf!(enc, part.g_swz, 3)
            set_buf!(enc, y_out, 4, y_byte_off)
            _arg4!(eng, enc, part.n_rblk, part.r_orig, UInt32(m_act), part.n_kg, 5)
            _arg1!(eng, enc, out_stride, 6)
            dispatch_tg!(enc, (Int(part.n_rblk) + 3) ÷ 4, (m_act + 63) ÷ 64, 32, 4)
        end
    end
end

# Unified FFN block (`u4` & `i8` `W_down`, `M = 1..256`)
@inline function _enc_ffn!(eng::Cuckoo27BEngine, enc::MTL.MTLComputeCommandEncoderInstance, h_io::MtlVec{Float16}, po_ln::MtlVec{Float32}, w_gu::Swz8Matrix27B, wd::Swz32WDown27B, m_act::Int)
    p = eng.pipes; s = eng.scratch
    m_u = UInt32(m_act)

    set_pso!(enc, p.fused_res_rms_rot64)
    set_buf!(enc, h_io, 1); set_buf!(enc, s.y_tmp, 2); set_buf!(enc, po_ln, 3); set_buf!(enc, s.xr, 4)
    dispatch_tg!(enc, m_act, 1, 256, 1)

    _enc_qmm!(eng, enc, s.xr, w_gu, s.gu, m_act)

    set_pso!(enc, p.swiglu_f16)
    set_buf!(enc, s.gu, 1); set_buf!(enc, s.c_act, 2); _arg1!(eng, enc, m_u, 3)
    dispatch_tg!(enc, 68, m_act, 256, 1) # 68 * 256 = 17408!

    if m_act <= 4
        pso_wd = if !wd.is_i8
            m_act == 1 ? p.sph_wdown_swz32_u4_m1 : (m_act == 2 ? p.sph_wdown_swz32_u4_m2 : (m_act == 3 ? p.sph_wdown_swz32_u4_m3 : p.sph_wdown_swz32_u4_m4))
        else
            m_act == 1 ? p.sph_wdown_swz32_i8_m1 : (m_act == 2 ? p.sph_wdown_swz32_i8_m2 : (m_act == 3 ? p.sph_wdown_swz32_i8_m3 : p.sph_wdown_swz32_i8_m4))
        end
        set_pso!(enc, pso_wd)
        set_buf!(enc, s.c_act, 1); set_buf!(enc, wd.w_swz32, 2); set_buf!(enc, wd.g_swz32, 3); set_buf!(enc, s.wd_part, 4)
        dispatch_tg!(enc, 80, 4, 32, 8) # 80 * 64 = 5120!

        set_pso!(enc, p.wdown_reduce_rot64_add_m1)
        set_buf!(enc, s.wd_part, 1); set_buf!(enc, h_io, 2)
        dispatch_tg!(enc, 80, m_act, 64, 1)
    else
        set_pso!(enc, wd.is_i8 ? p.sph_wdown_prefill_swz32_i8 : p.sph_wdown_prefill_swz32_u4)
        set_buf!(enc, s.c_act, 1); set_buf!(enc, wd.w_swz32, 2); set_buf!(enc, wd.g_swz32, 3); set_buf!(enc, s.y_tmp, 4)
        _arg1!(eng, enc, m_u, 5)
        dispatch_tg!(enc, 80, (m_act + 31) ÷ 32, 32, 4)

        set_pso!(enc, p.rot64_add_f16)
        set_buf!(enc, s.y_tmp, 1); set_buf!(enc, h_io, 2)
        dispatch_tg!(enc, 80, m_act, 64, 1)
    end
end

@inline function _enc_cat0_poles_tkv!(eng::Cuckoo27BEngine, enc::MTL.MTLComputeCommandEncoderInstance, kv::TieredKVLayer27B, poles_built::Int, build_cnt::Int, max_blks_u::UInt32)
    if build_cnt > 0
        @assert build_cnt <= 16 "CAT(0) pole build_cnt=$build_cnt exceeds 1024-token rec_k ring capacity (16 blocks)!"
        set_pso!(enc, eng.pipes.cat0_build_poles_ring)
        set_buf!(enc, kv.sink_k, 1); set_buf!(enc, kv.rec_k, 2); set_buf!(enc, kv.cat0_poles, 3)
        _arg4!(eng, enc, UInt32(poles_built), max_blks_u, UInt32(0), UInt32(0), 4)
        dispatch_tg!(enc, build_cnt, 4, 192, 1)
    end
end

# Compute exact `(recent_st, n_blks_cat0, n_far_toks, use_cat0)` partition for any `(kv_pos, m_act)`
@inline function _tkv_partition(kv_pos::Int, m_act::Int, cat0_sparse::Bool)
    seq_after = kv_pos + m_act
    if seq_after <= 768 || kv_pos < 320
        return 0, 0, 0, false
    end
    recent_st   = (kv_pos - 256) & ~63 # >= 64, aligned to 64, `(seq_after - recent_st) <= 575 < 1024`!
    n_blks_cat0 = recent_st >> 6       # blocks `0..n_blks_cat0-1` (`0` = Sink, `1..n_blks_cat0-1` = Far)
    n_far_blks  = max(0, n_blks_cat0 - 1)
    use_cat0    = cat0_sparse && (n_far_blks > 64)
    n_far_toks  = n_far_blks == 0 ? 0 : (use_cat0 ? 4096 : (n_far_blks * 64))
    return recent_st, n_blks_cat0, n_far_toks, use_cat0
end

# Unified Full-Attention + `k4v4_h256_s63` TieredKV + `CAT(0)` 1-Pole Sublayer (`M=1`, `Kt=2..4`, `Tc=256`)
@inline function _enc_fullattn_sublayer!(
    eng::Cuckoo27BEngine, enc::MTL.MTLComputeCommandEncoderInstance,
    h_in::MtlVec{Float16}, in_ln::MtlVec{Float32}, qn::MtlVec{Float32}, kn::MtlVec{Float32},
    w_qkv::Swz8Matrix27B, wo::Swz8Matrix27B,
    kv::TieredKVLayer27B, cos_tbl::MtlVec{Float32}, sin_tbl::MtlVec{Float32},
    kv_pos::Int, rope_pos::Int, m_act::Int,
    max_seq_u::UInt32, max_blks_u::UInt32,
    poles_built::Int, build_cnt::Int, cat0_sparse::Bool, q_stride::UInt32;
    poles_before_attn::Bool=true,
)
    p = eng.pipes; s = eng.scratch
    kv_pos_u   = UInt32(kv_pos)
    rope_pos_u = UInt32(rope_pos)

    set_pso!(enc, p.rms_rot64_only)
    set_buf!(enc, h_in, 1); set_buf!(enc, in_ln, 2); set_buf!(enc, s.xr, 3)
    dispatch_tg!(enc, m_act, 1, 256, 1)

    _enc_qmm!(eng, enc, s.xr, w_qkv, s.qkv, m_act)

    set_pso!(enc, p.fullattn_qkv_prep_write_tkv)
    set_buf!(enc, s.qkv, 1);    set_buf!(enc, qn, 2);       set_buf!(enc, kn, 3)
    set_buf!(enc, cos_tbl, 4);  set_buf!(enc, sin_tbl, 5)
    set_buf!(enc, s.q_att, 6);  set_buf!(enc, s.q_rot, 7);  set_buf!(enc, s.gate_s, 8)
    set_buf!(enc, kv.sink_k, 9);  set_buf!(enc, kv.sink_v, 10)
    set_buf!(enc, kv.rec_k, 11);  set_buf!(enc, kv.rec_v, 12)
    set_buf!(enc, kv.k_code, 13); set_buf!(enc, kv.k_sc, 14)
    set_buf!(enc, kv.v_code, 15); set_buf!(enc, kv.v_sc, 16)
    _arg4!(eng, enc, kv_pos_u, max_seq_u, rope_pos_u, UInt32(0), 17)
    dispatch_tg!(enc, 28, m_act, 256, 1)

    if poles_before_attn
        _enc_cat0_poles_tkv!(eng, enc, kv, poles_built, build_cnt, max_blks_u)
    end

    if m_act <= 4
        max_pos    = kv_pos + m_act - 1
        max_seq_af = kv_pos + m_act
        max_recent = (max_seq_af > 768) ? ((max_pos - 256) & ~63) : 0
        max_n_blks = max_recent >> 6
        if cat0_sparse && (max_n_blks > 65)
            n_blk_tgs = ((max_n_blks - 1) + 63) ÷ 64
            set_pso!(enc, p.cat0_dots_parallel)
            set_buf!(enc, s.q_att, 1); set_buf!(enc, kv.cat0_poles, 2); set_buf!(enc, s.cat0_sc, 3)
            _arg4!(eng, enc, UInt32(max_n_blks), max_blks_u, UInt32(m_act), UInt32(0), 4)
            dispatch_tg!(enc, n_blk_tgs, 4, 64, 1)

            set_pso!(enc, p.cat0_softmax_top16)
            set_buf!(enc, s.cat0_sc, 1); set_buf!(enc, s.cat0_best, 2); set_buf!(enc, s.cat0_top16, 3)
            _arg4!(eng, enc, kv_pos_u, max_blks_u, UInt32(0), UInt32(0), 4)
            dispatch_tg!(enc, 4, m_act, 256, 1)
        end

        # Splits `0..15`: Far `k4v4_h256_s63` (exact per-token `pos_m` & `top_blks[m, kv_h, 0..15]`)
        set_pso!(enc, p.fullattn_far_k4v4_gqa6)
        set_buf!(enc, s.q_rot, 1)
        set_buf!(enc, kv.k_code, 2); set_buf!(enc, kv.k_sc, 3)
        set_buf!(enc, kv.v_code, 4); set_buf!(enc, kv.v_sc, 5)
        set_buf!(enc, s.cat0_top16, 6); set_buf!(enc, s.pm, 7); set_buf!(enc, s.pl, 8); set_buf!(enc, s.pacc, 9)
        _arg4!(eng, enc, kv_pos_u, max_seq_u, UInt32(cat0_sparse ? 1 : 0), UInt32(0), 10)
        dispatch_tg3!(enc, 4, 16, m_act, 32, 6, 1)

        # Splits `16..19`: Hot Exact FP16 (`Sink + Recent`, exact per-token `pos_m`)
        set_pso!(enc, p.fullattn_hot_f16_gqa6)
        set_buf!(enc, s.q_att, 1)
        set_buf!(enc, kv.sink_k, 2); set_buf!(enc, kv.sink_v, 3)
        set_buf!(enc, kv.rec_k, 4);  set_buf!(enc, kv.rec_v, 5)
        set_buf!(enc, s.pm, 6); set_buf!(enc, s.pl, 7); set_buf!(enc, s.pacc, 8)
        _arg4!(eng, enc, kv_pos_u, UInt32(0), UInt32(0), UInt32(0), 9)
        dispatch_tg3!(enc, 4, 4, m_act, 32, 6, 1)

        # Exact FP32 LSE Merge of all 20 splits + Gate + FWHT64 -> `s.xr[m_act, 6144]`
        set_pso!(enc, p.fullattn_merge20_gate_rot64)
        set_buf!(enc, s.pm, 1); set_buf!(enc, s.pl, 2); set_buf!(enc, s.pacc, 3)
        set_buf!(enc, s.gate_s, 4); set_buf!(enc, s.xr, 5)
        dispatch_tg!(enc, 24, m_act, 256, 1)
    else
        recent_st, n_blks_cat0, n_far_toks, use_cat0 = _tkv_partition(kv_pos, m_act, cat0_sparse)
        if use_cat0
            set_pso!(enc, p.cat0_pool_q4)
            set_buf!(enc, s.q_att, 1); set_buf!(enc, s.q_pool4, 2); _arg1!(eng, enc, UInt32(m_act), 3)
            dispatch_tg!(enc, 24, 4, 192, 1)

            n_blk_tgs = ((n_blks_cat0 - 1) + 63) ÷ 64
            set_pso!(enc, p.cat0_dots_parallel)
            set_buf!(enc, s.q_pool4, 1); set_buf!(enc, kv.cat0_poles, 2); set_buf!(enc, s.cat0_sc, 3)
            _arg4!(eng, enc, UInt32(n_blks_cat0), max_blks_u, UInt32(4), UInt32(0), 4)
            dispatch_tg!(enc, n_blk_tgs, 4, 64, 1)

            set_pso!(enc, p.cat0_softmax_top16)
            set_buf!(enc, s.cat0_sc, 1); set_buf!(enc, s.cat0_best, 2); set_buf!(enc, s.cat0_top16, 3)
            _arg4!(eng, enc, UInt32(n_blks_cat0), max_blks_u, UInt32(1), UInt32(0), 4)
            dispatch_tg!(enc, 4, 1, 256, 1)
        end

        set_pso!(enc, p.fullattn_prefill_tkv_gqa6)
        set_buf!(enc, s.q_att, 1);   set_buf!(enc, s.q_rot, 2)
        set_buf!(enc, kv.sink_k, 3); set_buf!(enc, kv.sink_v, 4)
        set_buf!(enc, kv.rec_k, 5);  set_buf!(enc, kv.rec_v, 6)
        set_buf!(enc, kv.k_code, 7); set_buf!(enc, kv.k_sc, 8)
        set_buf!(enc, kv.v_code, 9); set_buf!(enc, kv.v_sc, 10)
        set_buf!(enc, s.gate_s, 11); set_buf!(enc, s.cat0_top16, 12); set_buf!(enc, s.att_out, 13)
        _arg4!(eng, enc, kv_pos_u, max_seq_u, UInt32(recent_st), UInt32(n_far_toks), 14)
        _arg1!(eng, enc, UInt32(use_cat0 ? 1 : 0), 15)
        dispatch_tg!(enc, 4, m_act, 32, 6)

        set_pso!(enc, p.rot64_f16)
        set_buf!(enc, s.att_out, 1); set_buf!(enc, s.xr, 2); _arg1!(eng, enc, UInt32(FULL_O_DIM_27B), 3)
        dispatch_tg!(enc, 96, m_act, 64, 1) # 96 * 64 = 6144!
    end

    if !poles_before_attn
        _enc_cat0_poles_tkv!(eng, enc, kv, poles_built, build_cnt, max_blks_u)
    end

    _enc_qmm!(eng, enc, s.xr, wo, s.y_tmp, m_act)
end

@inline function _enc_logits!(eng::Cuckoo27BEngine, enc::MTL.MTLComputeCommandEncoderInstance, h_buf::MtlVec{Float16}, ln_buf::MtlVec{Float32}, row_base::Int, m_act::Int; do_argmax::Bool=true, out_tok_buf::MtlShVec{Int32}=eng.scratch.out_tok, out_tok_off::Int=0)
    p = eng.pipes; w = eng.weights; s = eng.scratch
    set_pso!(enc, p.rms_rot64_final)
    set_buf!(enc, h_buf, 1); set_buf!(enc, ln_buf, 2); set_buf!(enc, s.xr, 3); _arg1!(eng, enc, UInt32(row_base), 4)
    dispatch_tg!(enc, m_act, 1, 256, 1)

    _enc_qmm!(eng, enc, s.xr, w.lm_head, s.logits, m_act; f32_out=true)

    if do_argmax
        set_pso!(enc, p.argmax_stage1)
        set_buf!(enc, s.logits, 1); set_buf!(enc, s.am_val, 2); set_buf!(enc, s.am_idx, 3); _arg1!(eng, enc, UInt32(VOCAB_SIZE_27B), 4)
        dispatch_tg!(enc, 256, m_act, 256, 1)

        set_pso!(enc, p.argmax_stage2)
        set_buf!(enc, s.am_val, 1); set_buf!(enc, s.am_idx, 2); set_buf!(enc, out_tok_buf, 3, out_tok_off * sizeof(Int32))
        dispatch_tg!(enc, m_act, 1, 256, 1)
    end
end

# ------------------------------------------------------------------------------
# SINGLE-COMMAND-BUFFER ZERO-ALLOCATION DECODE STEP (`M = 1`)
# ------------------------------------------------------------------------------
function decode_step_greedy!(eng::Cuckoo27BEngine, st::Cuckoo27BKVState, tok_id::Int32, pos::Int; cat0_sparse::Bool=true)::Int32
    @assert 0 <= Int(tok_id) < VOCAB_SIZE_27B "tok_id=$tok_id out of vocab bounds [0, $VOCAB_SIZE_27B)"
    @assert 0 <= pos < st.max_seq "pos=$pos out of KV state bounds [0, $(st.max_seq))"
    p = eng.pipes; w = eng.weights; s = eng.scratch
    max_seq_u  = UInt32(st.max_seq)
    max_blks_u = UInt32(st.max_blks)
    seq_len    = pos + 1
    new_blks   = seq_len >> 6
    build_cnt  = cat0_sparse ? max(0, new_blks - st.poles_built) : 0
    one_u      = UInt32(1)

    unsafe_store!(_sh_ptr(Int32, s.tok_ids), tok_id)

    cb  = MTL.MTLCommandBuffer(eng.queue)
    enc = MTL.MTLComputeCommandEncoder(cb)
    try
        set_pso!(enc, p.embed_lookup_rot64)
        set_buf!(enc, s.tok_ids, 1); set_buf!(enc, w.embed.w_u32, 2); set_buf!(enc, w.embed.sc_f16, 3); set_buf!(enc, s.h, 4)
        dispatch_tg!(enc, 80, 1, 64, 1)

        @inbounds for l in 1:N_LAYERS_27B
            sub = w.layer_subidx[l]
            if w.is_full[l]
                fl = w.full_layers[sub]
                _enc_fullattn_sublayer!(
                    eng, enc, s.h, fl.in_ln, fl.qn, fl.kn, fl.w_qkv, fl.wo,
                    st.kv_layers[sub], st.cos_tbl, st.sin_tbl,
                    pos, pos, 1, max_seq_u, max_blks_u,
                    st.poles_built, build_cnt, cat0_sparse, one_u;
                    poles_before_attn=true,
                )
                _enc_ffn!(eng, enc, s.h, fl.po_ln, fl.w_gu, fl.wd, 1)
            else
                gl = w.gdn_layers[sub]
                set_pso!(enc, p.rms_rot64_f32_f16)
                set_buf!(enc, s.h, 1); set_buf!(enc, gl.in_ln, 2); set_buf!(enc, s.x_f32, 3); set_buf!(enc, s.xr, 4)
                dispatch_tg!(enc, 1, 1, 256, 1)

                _enc_qmm!(eng, enc, s.xr, gl.w_qkvz, s.qkvz, 1)

                set_pso!(enc, p.dn_ab_proj_m1)
                set_buf!(enc, s.x_f32, 1); set_buf!(enc, gl.w_ab, 2); set_buf!(enc, s.ab, 3)
                dispatch_tg!(enc, 96, 1, 128, 1)

                set_pso!(enc, p.dn_conv_silu_prefill)
                set_buf!(enc, s.qkvz, 1); set_buf!(enc, st.dn_conv[sub], 2); set_buf!(enc, gl.cw, 3)
                set_buf!(enc, s.ca, 4); _arg1!(eng, enc, one_u, 5)
                dispatch_tg!(enc, 40, 1, 256, 1)

                set_pso!(enc, p.dn_prep_qk_db)
                set_buf!(enc, s.ca, 1); set_buf!(enc, s.ab, 2); set_buf!(enc, gl.dt_b, 3); set_buf!(enc, gl.neg_exp_A, 4)
                set_buf!(enc, s.qr, 5); set_buf!(enc, s.kr, 6); set_buf!(enc, s.vr, 7); set_buf!(enc, s.dec, 8); set_buf!(enc, s.bet, 9)
                dispatch_tg!(enc, 48, 1, 128, 1)

                set_pso!(enc, p.dn_recurrence_inplace)
                set_buf!(enc, st.dn_S[sub], 1); set_buf!(enc, s.qr, 2); set_buf!(enc, s.kr, 3); set_buf!(enc, s.vr, 4)
                set_buf!(enc, s.dec, 5); set_buf!(enc, s.bet, 6); set_buf!(enc, s.ot, 7); _arg1!(eng, enc, one_u, 8)
                dispatch_tg!(enc, 4, 48, 128, 1)

                set_pso!(enc, p.dn_post_gate_rot64)
                set_buf!(enc, s.ot, 1); set_buf!(enc, s.qkvz, 2); set_buf!(enc, gl.la_n, 3); set_buf!(enc, s.xr, 4)
                dispatch_tg!(enc, 48, 1, 128, 1)

                _enc_qmm!(eng, enc, s.xr, gl.wout, s.y_tmp, 1)
                _enc_ffn!(eng, enc, s.h, gl.po_ln, gl.w_gu, gl.wd, 1)
            end
        end

        _enc_logits!(eng, enc, s.h, w.final_ln, 0, 1; do_argmax=true)
    finally
        close(enc)
    end

    MTL.commit!(cb)
    MTL.wait_completed(cb)
    if build_cnt > 0
        st.poles_built = new_blks
    end
    return unsafe_load(_sh_ptr(Int32, s.out_tok))
end

# ------------------------------------------------------------------------------
# CHUNKED PREFILL (`chunk = 256`, optional `chunk_hook` for M103 0-RAM MTP!)
# ------------------------------------------------------------------------------
function prefill_chunked!(
    eng::Cuckoo27BEngine, st::Cuckoo27BKVState, pids::Vector{Int32};
    chunk_size::Int=256, cat0_sparse::Bool=true, return_logits::Bool=false,
    do_argmax::Bool=true, start_pos::Int=0, emit_final_logits::Bool=true,
    tail_guard::Int=64, chunk_hook=nothing,
    steer::Union{Nothing,SteerSpec27B}=nothing, abort_fn=nothing,
)
    p = eng.pipes; w = eng.weights; s = eng.scratch
    @assert 1 <= chunk_size <= s.max_chunk "chunk_size=$chunk_size outside [1, $(s.max_chunk)]"
    Tp = length(pids)
    @assert Tp >= 1 "pids must be non-empty"
    @assert start_pos >= 0 && st.max_seq >= start_pos + Tp "KV state max_seq=$(st.max_seq) < start_pos + Tp=$(start_pos + Tp)"
    @inbounds for i in 1:Tp
        @assert 0 <= Int(pids[i]) < VOCAB_SIZE_27B "pids[$i]=$(pids[i]) out of vocab bounds [0, $VOCAB_SIZE_27B)"
    end
    max_seq_u  = UInt32(st.max_seq)
    max_blks_u = UInt32(st.max_blks)

    off = 0
    while off < Tp
        if abort_fn !== nothing && abort_fn()
            return Int32(-1), nothing
        end
        Tc        = min(chunk_size, Tp - off)
        c0        = start_pos + off
        c1_local  = off + Tc
        is_last   = (c1_local == Tp)
        Tc_u      = UInt32(Tc)
        new_blks  = (c0 + Tc) >> 6
        build_cnt = cat0_sparse ? max(0, new_blks - st.poles_built) : 0
        # Modular Tail-Window Guard (`Tp - c1 < M_tail` -> full dense far attention)
        chunk_cat0 = cat0_sparse && !(emit_final_logits && tail_guard > 0 && (Tp - c1_local) < tail_guard)
        q_stride   = is_last ? UInt32(1) : UInt32(8)
        ab_gy      = (Tc + 31) ÷ 32

        dst_ptr = _sh_ptr(Int32, s.tok_ids)
        @inbounds for i in 1:Tc
            unsafe_store!(dst_ptr, pids[off + i], i)
        end

        cb  = MTL.MTLCommandBuffer(eng.queue)
        enc = MTL.MTLComputeCommandEncoder(cb)
        try
            set_pso!(enc, p.embed_lookup_rot64)
            set_buf!(enc, s.tok_ids, 1); set_buf!(enc, w.embed.w_u32, 2); set_buf!(enc, w.embed.sc_f16, 3); set_buf!(enc, s.h, 4)
            dispatch_tg!(enc, 80, Tc, 64, 1)

            @inbounds for l in 1:N_LAYERS_27B
                sub = w.layer_subidx[l]
                if w.is_full[l]
                    fl = w.full_layers[sub]
                    _enc_fullattn_sublayer!(
                        eng, enc, s.h, fl.in_ln, fl.qn, fl.kn, fl.w_qkv, fl.wo,
                        st.kv_layers[sub], st.cos_tbl, st.sin_tbl,
                        c0, c0, Tc, max_seq_u, max_blks_u,
                        st.poles_built, build_cnt, chunk_cat0, q_stride;
                        poles_before_attn=false,
                    )
                    _enc_ffn!(eng, enc, s.h, fl.po_ln, fl.w_gu, fl.wd, Tc)
                    if steer !== nothing
                        _enc_steer_prefill!(eng, enc, s.h, l, Tc, is_last, steer)
                    end
                else
                    gl = w.gdn_layers[sub]
                    set_pso!(enc, p.rms_rot64_f32_f16)
                    set_buf!(enc, s.h, 1); set_buf!(enc, gl.in_ln, 2); set_buf!(enc, s.x_f32, 3); set_buf!(enc, s.xr, 4)
                    dispatch_tg!(enc, Tc, 1, 256, 1)

                    _enc_qmm!(eng, enc, s.xr, gl.w_qkvz, s.qkvz, Tc)

                    if Tc <= 4
                        set_pso!(enc, p.dn_ab_proj_m1)
                        set_buf!(enc, s.x_f32, 1); set_buf!(enc, gl.w_ab, 2); set_buf!(enc, s.ab, 3)
                        dispatch_tg!(enc, 96, Tc, 128, 1)
                    else
                        set_pso!(enc, p.dn_ab_prefill_sgmm)
                        set_buf!(enc, s.x_f32, 1); set_buf!(enc, gl.w_ab, 2); set_buf!(enc, s.ab, 3); _arg1!(eng, enc, Tc_u, 4)
                        dispatch_tg!(enc, 6, ab_gy, 32, 4)
                    end

                    set_pso!(enc, p.dn_conv_silu_prefill)
                    set_buf!(enc, s.qkvz, 1); set_buf!(enc, st.dn_conv[sub], 2); set_buf!(enc, gl.cw, 3)
                    set_buf!(enc, s.ca, 4); _arg1!(eng, enc, Tc_u, 5)
                    dispatch_tg!(enc, 40, 1, 256, 1)

                    set_pso!(enc, p.dn_prep_qk_db)
                    set_buf!(enc, s.ca, 1); set_buf!(enc, s.ab, 2); set_buf!(enc, gl.dt_b, 3); set_buf!(enc, gl.neg_exp_A, 4)
                    set_buf!(enc, s.qr, 5); set_buf!(enc, s.kr, 6); set_buf!(enc, s.vr, 7); set_buf!(enc, s.dec, 8); set_buf!(enc, s.bet, 9)
                    dispatch_tg!(enc, 48, Tc, 128, 1)

                    set_pso!(enc, p.dn_recurrence_inplace)
                    set_buf!(enc, st.dn_S[sub], 1); set_buf!(enc, s.qr, 2); set_buf!(enc, s.kr, 3); set_buf!(enc, s.vr, 4)
                    set_buf!(enc, s.dec, 5); set_buf!(enc, s.bet, 6); set_buf!(enc, s.ot, 7); _arg1!(eng, enc, Tc_u, 8)
                    dispatch_tg!(enc, 4, 48, 128, 1)

                    set_pso!(enc, p.dn_post_gate_rot64)
                    set_buf!(enc, s.ot, 1); set_buf!(enc, s.qkvz, 2); set_buf!(enc, gl.la_n, 3); set_buf!(enc, s.xr, 4)
                    dispatch_tg!(enc, 48, Tc, 128, 1)

                    _enc_qmm!(eng, enc, s.xr, gl.wout, s.y_tmp, Tc)
                    _enc_ffn!(eng, enc, s.h, gl.po_ln, gl.w_gu, gl.wd, Tc)
                    if steer !== nothing
                        _enc_steer_prefill!(eng, enc, s.h, l, Tc, is_last, steer)
                    end
                end
            end

            if is_last && emit_final_logits
                _enc_logits!(eng, enc, s.h, w.final_ln, Tc - 1, 1; do_argmax=do_argmax)
            end
            if chunk_hook !== nothing
                chunk_hook(enc, off, c0, Tc, is_last)
            end
        finally
            close(enc)
        end

        MTL.commit!(cb)
        MTL.wait_completed(cb)
        if build_cnt > 0
            st.poles_built = new_blks
        end
        off += Tc
    end

    nxt = (emit_final_logits && do_argmax) ? unsafe_load(_sh_ptr(Int32, s.out_tok)) : Int32(0)
    lg  = (emit_final_logits && return_logits) ? (unsafe_wrap(Array, _sh_ptr(Float32, s.logits), VOCAB_SIZE_27B) |> copy) : nothing
    return nxt, lg
end

function generate_greedy_ids_27b(eng::Cuckoo27BEngine, pids::Vector{Int32}; max_new_tokens::Int=64, chunk_size::Int=256, cat0_sparse::Bool=true, ignore_eos::Bool=false, st::Union{Nothing,Cuckoo27BKVState}=nothing)
    Tp = length(pids)
    own_st = isnothing(st)
    kv = own_st ? alloc_kv_state_27b(Tp + max_new_tokens + 24) : st
    @assert kv.max_seq >= Tp + max_new_tokens "KV state max_seq=$(kv.max_seq) < Tp + max_new_tokens=$(Tp + max_new_tokens)"
    if !own_st
        reset_kv_state_27b!(kv)
    end

    t_p0 = time()
    nxt, _ = prefill_chunked!(eng, kv, pids; chunk_size=chunk_size, cat0_sparse=cat0_sparse, return_logits=false)
    prefill_s = max(1e-6, time() - t_p0)

    gen = Int32[]
    hit_eos = false
    if !ignore_eos && (nxt == STOP_ID_1_27B || nxt == STOP_ID_2_27B)
        hit_eos = true
    else
        push!(gen, nxt)
    end

    t_d0 = time()
    dec_toks = 0
    pos = Tp
    if !hit_eos && max_new_tokens > 1
        for _ in 2:max_new_tokens
            nxt = decode_step_greedy!(eng, kv, nxt, pos; cat0_sparse=cat0_sparse)
            dec_toks += 1
            pos += 1
            if !ignore_eos && (nxt == STOP_ID_1_27B || nxt == STOP_ID_2_27B)
                hit_eos = true
                break
            end
            push!(gen, nxt)
        end
    end
    decode_s = max(1e-6, time() - t_d0)
    return (
        gen_ids        = gen,
        prefill_tokens = Tp,
        prefill_s      = prefill_s,
        prefill_tok_s  = Tp / prefill_s,
        decode_tokens  = dec_toks,
        decode_s       = decode_s,
        decode_tok_s   = dec_toks > 0 ? dec_toks / decode_s : 0.0,
        hit_eos        = hit_eos,
    )
end
